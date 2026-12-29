"""Unit tests for Stage 1 RESOURCE classification, project file search, and safe rewrite preparation."""

from __future__ import annotations

from pathlib import Path

import pytest

from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.application.resource_resolution import ResourceResolutionService
from nb_repro.domain.exception_classifier import classify_error_output
from nb_repro.domain.models import CodeCell, InconsistencyCategory
from nb_repro.domain.resource_manager import (
    ResourceMatchStatus,
    prepare_resource_correction,
)


class _StubFileSystemPort:
    def __init__(self, files: tuple[str, ...] = (), error: OSError | None = None) -> None:
        self._files = files
        self._error = error

    def list_project_files(self, directory: str) -> tuple[str, ...]:
        if self._error is not None:
            raise self._error
        return self._files


class TestResourceExceptionClassifier:
    """Verify conservative FileNotFoundError extraction and non-treatable RESOURCE errors."""

    @pytest.mark.parametrize(
        ("evalue", "expected_path"),
        [
            ("[Errno 2] No such file or directory: 'data/train.csv'", "data/train.csv"),
            ('[Errno 2] No such file or directory: "/tmp/nb_repro/notebooks/data/train.csv"', "/tmp/nb_repro/notebooks/data/train.csv"),
            ("File 'raw/items.parquet' does not exist", "raw/items.parquet"),
        ],
    )
    def test_file_not_found_extracts_reliable_path(self, evalue: str, expected_path: str) -> None:
        res = classify_error_output("FileNotFoundError", evalue, cell_id="c1", cell_index=0)
        assert res.category is InconsistencyCategory.RESOURCE
        assert res.treatable_resource is True
        assert res.missing_resource == expected_path
        assert res.reason == "missing_resource_path"
        inc = res.to_inconsistency(cycle_number=1)
        assert inc.evidence["missing_resource"] == expected_path

    def test_file_not_found_preserves_leading_and_trailing_spaces_in_filename(self) -> None:
        res = classify_error_output(
            "FileNotFoundError",
            "  [Errno 2] No such file or directory: ' data/ train.csv '  ",
        )
        assert res.category is InconsistencyCategory.RESOURCE
        assert res.treatable_resource is True
        assert res.missing_resource == " data/ train.csv "

    def test_file_not_found_without_reliable_path_is_not_treatable(self) -> None:
        res = classify_error_output("FileNotFoundError", "missing file without quotes")
        assert res.category is InconsistencyCategory.RESOURCE
        assert res.treatable_resource is False
        assert res.missing_resource is None
        assert res.reason == "unparseable_resource_error"

    @pytest.mark.parametrize(
        "ename",
        ["PermissionError", "OSError", "IOError", "IsADirectoryError", "NotADirectoryError"],
    )
    def test_other_resource_errors_remain_non_treatable_resource(self, ename: str) -> None:
        res = classify_error_output(ename, "[Errno 13] Permission denied: 'secret.csv'")
        assert res.category is InconsistencyCategory.RESOURCE
        assert res.treatable_resource is False
        assert res.missing_resource is None
        assert res.reason == "non_treatable_resource_error"


class TestFsAdapterListProjectFiles:
    """Verify bounded project file listing inside root without symlinks or excluded dirs."""

    def test_lists_regular_files_excluding_ignored_dirs(self, tmp_path: Path) -> None:
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "train.csv").write_text("a,b\n", encoding="utf-8")
        (tmp_path / "notebooks").mkdir()
        (tmp_path / "notebooks" / "demo.ipynb").write_text("{}", encoding="utf-8")

        for ignored in (".git", ".venv", "__pycache__", ".ipynb_checkpoints"):
            (tmp_path / ignored).mkdir()
            (tmp_path / ignored / "ignored.csv").write_text("x\n", encoding="utf-8")

        fs = FsAdapter()
        listed = fs.list_project_files(str(tmp_path))
        assert listed == ("data/train.csv", "notebooks/demo.ipynb")

    def test_skips_symlinks_when_supported(self, tmp_path: Path) -> None:
        target = tmp_path / "real.csv"
        target.write_text("1\n", encoding="utf-8")
        link = tmp_path / "link.csv"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            pytest.skip("Symlinks not supported in this environment")

        fs = FsAdapter()
        assert fs.list_project_files(str(tmp_path)) == ("real.csv",)

    def test_propagates_os_walk_errors_instead_of_returning_partial_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "ok.csv").write_text("1\n", encoding="utf-8")
        sub = tmp_path / "restricted"
        sub.mkdir()

        original_walk = __import__("os").walk

        def failing_walk(top, topdown=True, onerror=None, followlinks=False):
            for root, dirs, files in original_walk(
                top, topdown=topdown, onerror=onerror, followlinks=followlinks
            ):
                if Path(root) == sub:
                    err = PermissionError("access denied")
                    if onerror is not None:
                        onerror(err)
                yield root, dirs, files

        monkeypatch.setattr("nb_repro.adapters.secondary.fs_adapter.os.walk", failing_walk)
        fs = FsAdapter()
        with pytest.raises(PermissionError, match="access denied"):
            fs.list_project_files(str(tmp_path))


class TestResourceManagerPureMatching:
    """Verify conservative resource diagnosis, ambiguity rules, and UTF-8 AST rewriting."""

    def test_prepares_relative_rewrite_from_nested_workdir_with_absolute_error(self) -> None:
        source = 'import pandas as pd\ndf = pd.read_csv("./data/train.csv")\n'
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource="/tmp/copy_root/notebooks/sub/data/train.csv",
            workdir="/tmp/copy_root/notebooks/sub",
            copy_root="/tmp/copy_root",
            project_files=("notebooks/sub/data/train.csv", "notebooks/sub/demo.ipynb"),
        )
        assert res.status is ResourceMatchStatus.AVAILABLE
        assert res.original_reference == "./data/train.csv"
        assert res.replacement_reference is None
        assert res.matched_project_path == "notebooks/sub/data/train.csv"
        assert res.updated_source is None

    def test_does_not_fallback_to_copy_root_when_missing_from_workdir(self) -> None:
        res = prepare_resource_correction(
            cell_source='open("data/train.csv")\n',
            missing_resource="/tmp/copy_root/notebooks/sub/data/train.csv",
            workdir="/tmp/copy_root/notebooks/sub",
            copy_root="/tmp/copy_root",
            project_files=("data/train.csv",),
        )
        assert res.status is ResourceMatchStatus.NOT_FOUND
        assert res.updated_source is None

    def test_prepares_relative_rewrite_with_windows_paths_and_case_difference(self) -> None:
        source = r'open("data\\train.csv")' + "\n"
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource=r"c:\work\copy_root\notebooks\data\train.csv",
            workdir=r"C:\work\copy_root\notebooks",
            copy_root=r"C:\work\copy_root",
            project_files=("notebooks/data/train.csv",),
        )
        assert res.status is ResourceMatchStatus.AVAILABLE
        assert res.replacement_reference is None
        assert res.matched_project_path == "notebooks/data/train.csv"
        assert res.updated_source is None

    def test_rejects_relative_reference_escaping_copy_root(self) -> None:
        res_rel = prepare_resource_correction(
            cell_source='open("../../outside/secret.csv")\n',
            missing_resource="../../outside/secret.csv",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("outside/secret.csv",),
        )
        assert res_rel.status is ResourceMatchStatus.INCONCLUSIVE
        assert res_rel.decision == "reference_escapes_copy_root"

        res_win = prepare_resource_correction(
            cell_source=r'open("..\\outside\\secret.csv")' + "\n",
            missing_resource=r"C:\work\outside\secret.csv",
            workdir=r"C:\work\copy_root",
            copy_root=r"C:\work\copy_root",
            project_files=("outside/secret.csv",),
        )
        assert res_win.status is ResourceMatchStatus.INCONCLUSIVE
        assert res_win.decision == "reference_escapes_copy_root"

    def test_rejects_suffix_only_match_without_justified_correspondence(self) -> None:
        source = 'open("data/train.csv")\n'
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("archive/data/train.csv", "backup/data/train.csv"),
        )
        assert res.status is ResourceMatchStatus.NOT_FOUND
        assert res.updated_source is None

    def test_does_not_match_by_basename_alone_when_directory_differs(self) -> None:
        source = 'open("old_dir/train.csv")\n'
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource="old_dir/train.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("other_dir/train.csv",),
        )
        assert res.status is ResourceMatchStatus.NOT_FOUND

    def test_rejects_fstring_and_dynamic_concatenation(self) -> None:
        fstring_source = 'name = "train"\nopen(f"data/{name}.csv")\n'
        res_f = prepare_resource_correction(
            cell_source=fstring_source,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/train.csv",),
        )
        assert res_f.status is ResourceMatchStatus.INCONCLUSIVE
        assert res_f.decision == "dynamic_or_unmatched_literal"

        concat_source = 'open("data/" + "train.csv")\n'
        res_c = prepare_resource_correction(
            cell_source=concat_source,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/train.csv",),
        )
        assert res_c.status is ResourceMatchStatus.INCONCLUSIVE

        dynamic_variable = prepare_resource_correction(
            cell_source="open(path)\n",
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("DATA/TRAIN.csv",),
        )
        assert dynamic_variable.status is ResourceMatchStatus.INCONCLUSIVE

    def test_matching_literal_used_only_by_print_is_not_a_resource_reference(self) -> None:
        res = prepare_resource_correction(
            cell_source='print("Data/core/Batting.csv")\nopen(path)\n',
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/core/Batting.csv",),
        )
        assert res.status is ResourceMatchStatus.INCONCLUSIVE
        assert res.updated_source is None

    def test_unrelated_matching_literal_does_not_hide_open_path_argument(self) -> None:
        res = prepare_resource_correction(
            cell_source=(
                'print("Data/core/Batting.csv")\n'
                'open("Data/core/Batting.csv")\n'
            ),
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/core/Batting.csv",),
        )
        assert res.status is ResourceMatchStatus.RELOCATED
        assert res.updated_source == (
            'print("Data/core/Batting.csv")\n'
            'open("data/core/Batting.csv")\n'
        )

    def test_unique_top_level_literal_variable_passed_to_open_can_be_rewritten(self) -> None:
        source = 'resource_path = "Data/core/Batting.csv"\nopen(resource_path)\n'
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/core/Batting.csv",),
        )
        assert res.status is ResourceMatchStatus.RELOCATED
        assert res.updated_source == 'resource_path = "data/core/Batting.csv"\nopen(resource_path)\n'

    def test_variable_with_multiple_uses_is_inconclusive(self) -> None:
        res = prepare_resource_correction(
            cell_source=(
                'resource_path = "Data/core/Batting.csv"\n'
                'print(resource_path)\n'
                'open(resource_path)\n'
            ),
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/core/Batting.csv",),
        )
        assert res.status is ResourceMatchStatus.INCONCLUSIVE
        assert res.updated_source is None

    def test_rejects_external_absolute_and_url_references(self) -> None:
        res_abs = prepare_resource_correction(
            cell_source='open("/etc/passwd")\n',
            missing_resource="/etc/passwd",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("etc/passwd",),
        )
        assert res_abs.status is ResourceMatchStatus.INCONCLUSIVE
        assert res_abs.decision == "external_resource_out_of_scope"

        res_url = prepare_resource_correction(
            cell_source='open("https://example.test/data.csv")\n',
            missing_resource="https://example.test/data.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data.csv",),
        )
        assert res_url.status is ResourceMatchStatus.INCONCLUSIVE

    def test_requires_single_identifiable_literal_in_cell(self) -> None:
        source = 'a = open("data/train.csv")\nb = open("data/train.csv")\n'
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("notebooks/data/train.csv",),
        )
        assert res.status is ResourceMatchStatus.AMBIGUOUS
        assert res.decision == "multiple_matching_static_references"

    def test_preserves_leading_and_trailing_spaces_during_matching(self) -> None:
        res_match = prepare_resource_correction(
            cell_source='open("./ data .csv ")\n',
            missing_resource=" data .csv ",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("notebooks/ data .csv ",),
        )
        assert res_match.status is ResourceMatchStatus.AVAILABLE
        assert res_match.original_reference == "./ data .csv "
        assert res_match.replacement_reference is None
        assert res_match.matched_project_path == "notebooks/ data .csv "
        assert res_match.updated_source is None

        res_missing_leading = prepare_resource_correction(
            cell_source='open("./ data .csv ")\n',
            missing_resource="data .csv ",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("notebooks/ data .csv ",),
        )
        assert res_missing_leading.status is ResourceMatchStatus.INCONCLUSIVE

        res_missing_trailing = prepare_resource_correction(
            cell_source='open("./ data .csv ")\n',
            missing_resource=" data .csv",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("notebooks/ data .csv ",),
        )
        assert res_missing_trailing.status is ResourceMatchStatus.INCONCLUSIVE

    def test_rewrites_respecting_utf8_byte_offsets_and_preserves_other_code(self) -> None:
        source = (
            "título = 'café'; df = read_csv('./data/train.csv')\n"
            "nota = 'data/other.csv'\n"
        )
        res = prepare_resource_correction(
            cell_source=source,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
            project_files=("notebooks/DATA/TRAIN.csv",),
        )
        assert res.status is ResourceMatchStatus.RELOCATED
        assert res.matched_project_path == "notebooks/DATA/TRAIN.csv"
        assert res.updated_source == (
            "título = 'café'; df = read_csv('DATA/TRAIN.csv')\n"
            "nota = 'data/other.csv'\n"
        )

    @pytest.mark.parametrize(
        ("expected", "actual"),
        [
            ("Data/core/Batting.csv", "data/core/Batting.csv"),
            ("Data/core/Batting.csv", "data/CORE/BATTING.CSV"),
        ],
    )
    def test_case_only_difference_in_any_path_components_is_relocated(
        self, expected: str, actual: str
    ) -> None:
        res = prepare_resource_correction(
            cell_source=f'open("{expected}")\n',
            missing_resource=expected,
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=(actual,),
        )
        assert res.status is ResourceMatchStatus.RELOCATED
        assert res.matched_project_path == actual
        assert res.updated_source == f'open("{actual}")\n'

    def test_exact_expected_path_is_available(self) -> None:
        res = prepare_resource_correction(
            cell_source='open("Data/core/Batting.csv")\n',
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("Data/core/Batting.csv",),
        )
        assert res.status is ResourceMatchStatus.AVAILABLE
        assert res.updated_source is None

    def test_basename_only_match_is_not_relocated(self) -> None:
        res = prepare_resource_correction(
            cell_source='open("Data/core/Batting.csv")\n',
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("archive/core/Batting.csv",),
        )
        assert res.status is ResourceMatchStatus.NOT_FOUND

    def test_multiple_case_insensitive_path_matches_are_ambiguous(self) -> None:
        res = prepare_resource_correction(
            cell_source='open("Data/core/Batting.csv")\n',
            missing_resource="Data/core/Batting.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
            project_files=("data/core/Batting.csv", "DATA/CORE/BATTING.CSV"),
        )
        assert res.status is ResourceMatchStatus.AMBIGUOUS
        assert res.updated_source is None


class TestResourceResolutionService:
    """Verify application service coordinates port scan and returns immutable updated cell."""

    def test_prepare_fix_returns_new_cell_without_mutating_original(self) -> None:
        original_cell = CodeCell(id="c1", index=0, source='open("./data/train.csv")')
        service = ResourceResolutionService(_StubFileSystemPort(files=("notebooks/DATA/train.csv",)))  # type: ignore[arg-type]

        result = service.prepare_fix(
            cell=original_cell,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root/notebooks",
            copy_root="/tmp/copy_root",
        )

        assert result.prepared is True
        assert result.status is ResourceMatchStatus.RELOCATED
        assert result.updated_cell is not None
        assert result.updated_cell.source == 'open("DATA/train.csv")'
        assert original_cell.source == 'open("./data/train.csv")'
        assert result.evidence["matched_project_path"] == "notebooks/DATA/train.csv"

    def test_prepare_fix_handles_fs_scan_oserror(self) -> None:
        original_cell = CodeCell(id="c1", index=0, source='open("data/train.csv")')
        service = ResourceResolutionService(_StubFileSystemPort(error=OSError("scan failed")))  # type: ignore[arg-type]

        result = service.prepare_fix(
            cell=original_cell,
            missing_resource="data/train.csv",
            workdir="/tmp/copy_root",
            copy_root="/tmp/copy_root",
        )

        assert result.prepared is False
        assert result.status is ResourceMatchStatus.INCONCLUSIVE
        assert result.decision == "project_scan_failed"
