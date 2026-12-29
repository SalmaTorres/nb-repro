"""Unit tests for FsAdapter (FileSystemPort) and Typer CLI (primary adapter)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import nbformat
import pytest
from typer.testing import CliRunner

from nb_repro.adapters.primary import cli
from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.domain.models import (
    BatchReport,
    CellOutput,
    CellResult,
    CycleRecord,
    DocumentReport,
    ExecutionStatus,
    MatchMethod,
    NotebookDoc,
    NotebookReadError,
    RuntimeConfig,
    SkipReason,
    WorkdirLimitError,
)
from nb_repro.domain.ports import FileSystemPort


def _symlink_or_skip(
    link: Path,
    target: Path,
    *,
    target_is_directory: bool = False,
) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        if (
            isinstance(exc, NotImplementedError)
            or getattr(exc, "winerror", None) == 1314
            or isinstance(exc, PermissionError)
        ):
            pytest.skip(f"El sistema no permite crear enlaces simbólicos: {exc}")
        raise


class TestFsAdapter:
    """Verify deterministic SHA-256 manifests, exclusions, nbformat boundary, and cleanup."""

    def test_implements_filesystem_port_and_hashes_deterministically(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        # Structural Protocol check via attribute usage
        port: FileSystemPort = adapter

        project = tmp_path / "project"
        (project / "sub").mkdir(parents=True)
        (project / "a.txt").write_text("alpha", encoding="utf-8")
        (project / "sub" / "b.txt").write_text("beta", encoding="utf-8")

        manifest_1 = port.compute_directory_manifest(str(project))
        manifest_2 = port.compute_directory_manifest(str(project))
        hash_1 = port.compute_directory_sha256(str(project))
        hash_2 = port.compute_directory_sha256(str(project))

        assert list(manifest_1.keys()) == ["a.txt", "sub/b.txt"]
        assert manifest_1 == manifest_2
        assert hash_1 == hash_2

        # Modifying content alters SHA-256
        (project / "sub" / "b.txt").write_text("beta-modified", encoding="utf-8")
        hash_modified = port.compute_directory_sha256(str(project))
        assert hash_modified != hash_1

        # Renaming a file with identical content alters relative path -> alters SHA-256
        (project / "sub" / "c.txt").write_text("beta-modified", encoding="utf-8")
        (project / "sub" / "b.txt").unlink()
        hash_renamed = port.compute_directory_sha256(str(project))
        assert hash_renamed != hash_modified

    def test_validate_workdir_size_respects_limit(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        project = tmp_path / "proj"
        project.mkdir()
        (project / "data.bin").write_bytes(b"x" * 100)
        # Excluded .venv should not count toward limit
        (project / ".venv").mkdir()
        (project / ".venv" / "heavy.bin").write_bytes(b"y" * 500)

        assert adapter.validate_workdir_size(str(project), max_workdir_bytes=100) == 100
        with pytest.raises(WorkdirLimitError):
            adapter.validate_workdir_size(str(project), max_workdir_bytes=99)

    def test_isolated_copy_excludes_special_dirs_and_preserves_original(
        self, tmp_path: Path
    ) -> None:
        adapter = FsAdapter()
        src = tmp_path / "src_repo"
        src.mkdir()
        (src / "nb.ipynb").write_text("{}", encoding="utf-8")
        (src / "pkg").mkdir()
        (src / "pkg" / "helper.py").write_text("x = 1\n", encoding="utf-8")

        for excluded in (".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"):
            d = src / excluded
            d.mkdir()
            (d / "ignored.txt").write_text("ignore", encoding="utf-8")
        nested_cache = src / "pkg" / "__pycache__"
        nested_cache.mkdir()
        (nested_cache / "helper.cpython-312.pyc").write_bytes(b"pyc")

        before_sha = adapter.compute_directory_sha256(str(src))
        isolated = Path(adapter.create_isolated_copy(str(src)))

        try:
            assert (isolated / "nb.ipynb").is_file()
            assert (isolated / "pkg" / "helper.py").is_file()
            for excluded in (".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"):
                assert not (isolated / excluded).exists()
            assert not (isolated / "pkg" / "__pycache__").exists()
            assert adapter.compute_directory_sha256(str(src)) == before_sha
        finally:
            assert adapter.cleanup_temp_dir(str(isolated), delete_retries=2) is True
            assert not isolated.exists()

    def test_cleanup_temp_dir_retries_transient_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = FsAdapter()
        target = tmp_path / "temp_work"
        target.mkdir()
        (target / "file.txt").write_text("hi", encoding="utf-8")

        attempts = {"count": 0}
        real_rmtree = shutil.rmtree

        def flaky_rmtree(path: Path, **kwargs: object) -> None:
            attempts["count"] += 1
            if attempts["count"] < 2:
                raise PermissionError("locked")
            real_rmtree(path, **kwargs)

        monkeypatch.setattr("nb_repro.adapters.secondary.fs_adapter.shutil.rmtree", flaky_rmtree)
        monkeypatch.setattr("nb_repro.adapters.secondary.fs_adapter.time.sleep", lambda _s: None)

        assert adapter.cleanup_temp_dir(str(target), delete_retries=2) is True
        assert attempts["count"] == 2
        assert not target.exists()

    def test_read_valid_notebook_strips_nbformat_types(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        nb_path = tmp_path / "valid.ipynb"

        nb = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_markdown_cell("# Title"),
                nbformat.v4.new_code_cell(
                    source="print('hi')\n2 + 2",
                    id="cell-1",
                    execution_count=1,
                    outputs=[
                        nbformat.v4.new_output("stream", name="stdout", text="hi\n"),
                        nbformat.v4.new_output("execute_result", data={"text/plain": "4"}),
                    ],
                ),
            ],
            metadata={
                "kernelspec": {
                    "name": "python3",
                    "language": "python",
                    "display_name": "Python 3",
                },
                "language_info": {"name": "python", "version": "3.12.0"},
            },
        )
        nbformat.write(nb, nb_path)

        doc = adapter.read_notebook(str(nb_path))
        assert isinstance(doc, NotebookDoc)
        assert len(doc.cells) == 1
        assert doc.cells[0].id == "cell-1"
        assert doc.cells[0].index == 1
        assert len(doc.cells[0].outputs) == 2
        assert not isinstance(doc.metadata, nbformat.NotebookNode)
        assert not isinstance(doc.language_info, nbformat.NotebookNode)
        assert not isinstance(doc.cells[0].outputs[1].data, nbformat.NotebookNode)

        assert doc.cells[0].source == "print('hi')\n2 + 2"
        assert doc.cells[0].outputs[0].text == "hi\n"

    @pytest.mark.parametrize(
        "content",
        [
            "{not valid json",
            json.dumps({"metadata": {}, "nbformat": 4}),
            json.dumps({"cells": "not-a-list", "metadata": {}, "nbformat": 4, "nbformat_minor": 5}),
        ],
    )
    def test_read_corrupt_notebook_raises_domain_error(
        self, tmp_path: Path, content: str
    ) -> None:
        adapter = FsAdapter()
        bad_nb = tmp_path / "corrupt.ipynb"
        bad_nb.write_text(content, encoding="utf-8")

        with pytest.raises(NotebookReadError):
            adapter.read_notebook(str(bad_nb))

    def test_read_nonexistent_notebook_raises_file_not_found(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        with pytest.raises(FileNotFoundError):
            adapter.read_notebook(str(tmp_path / "missing.ipynb"))

    def test_read_invalid_utf8_notebook_raises_domain_error(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        bad_nb = tmp_path / "invalid_utf8.ipynb"
        bad_nb.write_bytes(b"\xff\xfe\x00\x00{not utf8")

        with pytest.raises(NotebookReadError):
            adapter.read_notebook(str(bad_nb))

    def test_read_notebook_propagates_read_os_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = FsAdapter()
        nb_path = tmp_path / "locked.ipynb"
        nb_path.write_text("{}", encoding="utf-8")

        def fail_read_bytes(self: Path) -> bytes:
            raise PermissionError("simulated permission denied")

        monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)

        with pytest.raises(PermissionError, match="simulated permission denied"):
            adapter.read_notebook(str(nb_path))

    def test_read_notebook_hashes_exact_raw_bytes_without_normalization(
        self, tmp_path: Path
    ) -> None:
        adapter = FsAdapter()
        nb_path = tmp_path / "raw_crlf.ipynb"

        nb_dict = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": 1,
                    "id": "c-raw",
                    "metadata": {},
                    "outputs": [],
                    "source": ["x = 42\n", "x"],
                }
            ],
            "metadata": {
                "language_info": {"name": "python", "version": "3.12.0"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        raw_text = json.dumps(nb_dict, indent=4).replace("\n", "\r\n") + "\r\n"
        raw_bytes = raw_text.encode("utf-8")
        nb_path.write_bytes(raw_bytes)

        doc = adapter.read_notebook(str(nb_path))

        expected_sha = hashlib.sha256(raw_bytes).hexdigest()
        reserialized_sha = hashlib.sha256(
            json.dumps(nb_dict, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        assert expected_sha != reserialized_sha
        assert doc.sha256 == expected_sha
        assert len(doc.cells) == 1
        assert doc.cells[0].id == "c-raw"
        assert doc.cells[0].source == "x = 42\nx"

    def test_read_notebook_reads_file_once_preventing_toctou_mismatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = FsAdapter()
        nb_path = tmp_path / "toctou.ipynb"

        nb_v1 = nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell(source="v = 1", id="v1-cell")],
            metadata={"language_info": {"name": "python", "version": "3.12.0"}},
        )
        nb_v2 = nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell(source="v = 2", id="v2-cell")],
            metadata={"language_info": {"name": "python", "version": "3.12.0"}},
        )
        nbformat.write(nb_v1, nb_path)
        v1_bytes = nb_path.read_bytes()
        expected_v1_sha = hashlib.sha256(v1_bytes).hexdigest()

        orig_read_bytes = Path.read_bytes
        read_calls: list[Path] = []

        def spy_read_bytes_and_mutate_disk(self: Path) -> bytes:
            data = orig_read_bytes(self)
            read_calls.append(self)
            if self == nb_path:
                nbformat.write(nb_v2, nb_path)
            return data

        def fail_if_nbformat_read_reopens(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("nbformat.read should not reopen the file")

        monkeypatch.setattr(Path, "read_bytes", spy_read_bytes_and_mutate_disk)
        monkeypatch.setattr("nb_repro.adapters.secondary.fs_adapter.nbformat.read", fail_if_nbformat_read_reopens)

        doc = adapter.read_notebook(str(nb_path))

        assert read_calls == [nb_path]
        assert doc.sha256 == expected_v1_sha
        assert doc.cells[0].id == "v1-cell"
        assert doc.cells[0].source == "v = 1"

    def test_read_notebook_preserves_code_markdown_raw_metadata_outputs_and_counts(
        self, tmp_path: Path
    ) -> None:
        adapter = FsAdapter()
        nb_path = tmp_path / "full_read.ipynb"

        nb = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_markdown_cell(
                    source="# Analysis\nDetails",
                    id="md-0",
                    metadata={"tags": ["section-1"], "collapsed": False},
                ),
                nbformat.v4.new_raw_cell(
                    source="raw-latex-content",
                    id="raw-1",
                    metadata={"format": "text/latex"},
                ),
                nbformat.v4.new_code_cell(
                    source="a = 21\na * 2",
                    id="code-2",
                    execution_count=7,
                    metadata={"scrolled": True, "tags": ["calc"]},
                    outputs=[
                        nbformat.v4.new_output("stream", name="stdout", text="ok\n"),
                        nbformat.v4.new_output(
                            "execute_result",
                            execution_count=7,
                            data={"text/plain": "42", "text/html": "<b>42</b>"},
                            metadata={"isolated": True},
                        ),
                    ],
                ),
            ],
            metadata={
                "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
                "language_info": {"name": "python", "version": "3.12.0"},
                "custom_nb_flag": {"seed": 99},
            },
        )
        nbformat.write(nb, nb_path)

        doc = adapter.read_notebook(str(nb_path))
        assert len(doc.cells) == 1
        assert len(doc.all_cells) == 3
        assert [cell.cell_type for cell in doc.all_cells] == ["markdown", "raw", "code"]
        assert doc.all_cells[0].source == "# Analysis\nDetails"
        assert doc.all_cells[1].source == "raw-latex-content"
        assert doc.all_cells[2].metadata["tags"] == ("calc",)
        assert doc.cells[0].source == "a = 21\na * 2"
        assert doc.cells[0].execution_count == 7
        assert doc.cells[0].outputs[0].text == "ok\n"
        assert doc.cells[0].outputs[1].data["text/plain"] == "42"
        assert doc.cells[0].outputs[1].metadata["isolated"] is True
        assert doc.metadata["custom_nb_flag"]["seed"] == 99

    def test_discover_notebooks_excludes_vcs_venv_and_output_dir(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        repo = tmp_path / "repo"
        (repo / "sub").mkdir(parents=True)
        (repo / "a.ipynb").write_text("{}", encoding="utf-8")
        (repo / "sub" / "b.ipynb").write_text("{}", encoding="utf-8")
        (repo / ".git").mkdir()
        (repo / ".git" / "ignored.ipynb").write_text("{}", encoding="utf-8")
        (repo / ".venv").mkdir()
        (repo / ".venv" / "ignored.ipynb").write_text("{}", encoding="utf-8")
        out_dir = repo / "nb_repro_output"
        out_dir.mkdir()
        (out_dir / "generated.ipynb").write_text("{}", encoding="utf-8")

        found = adapter.discover_notebooks(str(repo), exclude_dir=str(out_dir))
        assert [Path(p).relative_to(repo).as_posix() for p in found] == ["a.ipynb", "sub/b.ipynb"]

    def test_write_report_creates_json_in_output_dir(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        out_dir = tmp_path / "reports"
        out = CellOutput(output_type="execute_result", data={"text/plain": "42"})
        cell_res = CellResult(
            cell_id="c1",
            index=0,
            status=ExecutionStatus.MATCHED,
            matched=True,
            match_method=MatchMethod.BY_ID,
            original_outputs=(out,),
            executed_outputs=(out,),
        )
        cycle = CycleRecord(
            cycle_number=1,
            status=ExecutionStatus.MATCHED,
            cell_results=(cell_res,),
            matched_cells=1,
            total_cells=1,
        )
        report = DocumentReport(
            document_path="demo.ipynb",
            safety_confirmed=True,
            initial_sha256="aaa",
            final_sha256="aaa",
            final_status=ExecutionStatus.MATCHED,
            total_cells=1,
            matched_cells=1,
            match_rate=1.0,
            exact_match=True,
            cycles=(cycle,),
            notebook_sha256="nb_file_sha256",
        )
        written_path = Path(adapter.write_report(report, str(out_dir), filename="res.json"))
        assert written_path.is_file()
        parsed = json.loads(written_path.read_text(encoding="utf-8"))
        assert parsed["final_status"] == "matched"
        assert parsed["exact_match"] is True
        assert parsed["notebook_sha256"] == "nb_file_sha256"
        assert parsed["cycles"][0]["cell_results"][0]["executed_outputs"][0]["data"] == {
            "text/plain": "42"
        }

    def test_write_report_preserves_existing_file_when_atomic_replace_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = FsAdapter()
        out_dir = tmp_path / "reports"
        out_dir.mkdir()
        dest = out_dir / "report.json"

        original_content = '{"previous": "report"}'
        dest.write_text(original_content, encoding="utf-8")

        report = DocumentReport(
            document_path="demo.ipynb",
            safety_confirmed=True,
            initial_sha256="abc123",
            final_sha256="abc123",
            final_status=ExecutionStatus.MATCHED,
            exact_match=True,
        )

        def fail_replace(source: str, destination: str | Path) -> None:
            raise OSError("Simulated replacement failure")

        monkeypatch.setattr(
            "nb_repro.adapters.secondary.fs_adapter.os.replace",
            fail_replace,
        )

        with pytest.raises(OSError, match="Simulated replacement failure"):
            adapter.write_report(report, str(out_dir))

        assert dest.read_text(encoding="utf-8") == original_content
        assert list(out_dir.iterdir()) == [dest]

    def test_write_report_leaves_no_temporary_files(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        out_dir = tmp_path / "reports"

        report = DocumentReport(
            document_path="demo.ipynb",
            safety_confirmed=True,
            initial_sha256="abc123",
            final_sha256="abc123",
            final_status=ExecutionStatus.MATCHED,
            exact_match=True,
        )

        written_path = Path(adapter.write_report(report, str(out_dir)))

        assert written_path.is_file()
        assert json.loads(written_path.read_text(encoding="utf-8"))["document_path"] == "demo.ipynb"
        assert list(out_dir.iterdir()) == [written_path]

    def test_write_batch_report_creates_json_atomically(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        out_dir = tmp_path / "batch_reports"

        report = BatchReport(
            target_path="demo/",
            safety_confirmed=True,
            total_documents=2,
            matched_documents=1,
            mismatched_documents=0,
            failed_documents=1,
            skipped_documents=0,
            document_reports=(),
        )

        written_path = Path(adapter.write_batch_report(report, str(out_dir)))

        assert written_path.is_file()
        parsed = json.loads(written_path.read_text(encoding="utf-8"))

        assert parsed["target_path"] == "demo/"
        assert parsed["total_documents"] == 2
        assert parsed["matched_documents"] == 1
        assert parsed["failed_documents"] == 1
        assert list(out_dir.iterdir()) == [written_path]

    @pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions only")
    def test_write_report_uses_restrictive_permissions(self, tmp_path: Path) -> None:
        import stat

        adapter = FsAdapter()
        out_dir = tmp_path / "reports"

        report = DocumentReport(
            document_path="demo.ipynb",
            safety_confirmed=True,
            initial_sha256="abc123",
            final_sha256="abc123",
            final_status=ExecutionStatus.MATCHED,
            exact_match=True,
        )

        written_path = Path(adapter.write_report(report, str(out_dir)))

        mode = stat.S_IMODE(written_path.stat().st_mode)
        assert mode == 0o600

    def test_cleanup_failure_does_not_hide_atomic_write_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = FsAdapter()
        out_dir = tmp_path / "reports"
        out_dir.mkdir()

        temporary_files: list[str] = []

        def fail_replace(source: str, destination: str | Path) -> None:
            raise OSError("Original write failure")

        def fail_unlink(path: str | Path) -> None:
            temporary_files.append(str(path))
            raise OSError("Temporary cleanup failure")

        with monkeypatch.context() as patch:
            patch.setattr(
                "nb_repro.adapters.secondary.fs_adapter.os.replace",
                fail_replace,
            )
            patch.setattr(
                "nb_repro.adapters.secondary.fs_adapter.os.unlink",
                fail_unlink,
            )

            with pytest.raises(OSError, match="Original write failure") as exc_info:
                adapter.write_report(
                    DocumentReport(
                        document_path="demo.ipynb",
                        safety_confirmed=True,
                        initial_sha256="abc123",
                        final_sha256="abc123",
                        final_status=ExecutionStatus.MATCHED,
                        exact_match=True,
                    ),
                    str(out_dir),
                )

        assert any(
            "Temporary cleanup failure" in note
            for note in exc_info.value.__notes__
        )

        # Eliminar el temporal que deliberadamente no pudo limpiarse.
        for path in temporary_files:
            Path(path).unlink(missing_ok=True)

    def test_validate_workdir_size_rejects_file_symlink(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()

        target = tmp_path / "target.txt"
        target.write_text("external", encoding="utf-8")
        _symlink_or_skip(project / "linked.txt", target)

        with pytest.raises(OSError, match="Symbolic link"):
            adapter.validate_workdir_size(str(project), 1000)

    def test_broken_symlink_is_rejected_before_copy(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()
        _symlink_or_skip(project / "broken.txt", tmp_path / "missing.txt")
        destination = tmp_path / "copy"

        with pytest.raises(OSError, match="Symbolic link"):
            adapter.validate_workdir_size(str(project), 1000)
        with pytest.raises(OSError, match="Symbolic link"):
            adapter.create_isolated_copy(str(project), str(destination))

        assert not destination.exists()

    def test_failed_copy_removes_temporary_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()
        (project / "data.txt").write_text("original", encoding="utf-8")
        before = adapter.compute_directory_sha256(str(project))
        temporary = tmp_path / "temporary_copy"
        failure = OSError("simulated copy failure")

        def make_temp(*, prefix: str) -> str:
            temporary.mkdir()
            return str(temporary)

        def fail_copy(source: Path, destination: Path, **kwargs: object) -> None:
            assert source == project
            assert destination == temporary
            (destination / "partial.txt").write_text("partial", encoding="utf-8")
            raise failure

        monkeypatch.setattr("nb_repro.adapters.secondary.fs_adapter.tempfile.mkdtemp", make_temp)
        monkeypatch.setattr("nb_repro.adapters.secondary.fs_adapter.shutil.copytree", fail_copy)

        with pytest.raises(OSError, match="simulated copy failure") as exc:
            adapter.create_isolated_copy(str(project))

        assert exc.value is failure
        assert not temporary.exists()
        assert adapter.compute_directory_sha256(str(project)) == before

    def test_create_isolated_copy_rejects_file_symlink(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()

        target = tmp_path / "target.txt"
        target.write_text("external", encoding="utf-8")
        _symlink_or_skip(project / "linked.txt", target)

        destination = tmp_path / "copy"

        with pytest.raises(OSError, match="Symbolic link"):
            adapter.create_isolated_copy(str(project), str(destination))

        assert not destination.exists()
        assert target.read_text(encoding="utf-8") == "external"

    def test_create_isolated_copy_rejects_directory_symlink(self, tmp_path: Path) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()

        target = tmp_path / "external"
        target.mkdir()
        (target / "data.txt").write_text("external", encoding="utf-8")
        _symlink_or_skip(
            project / "linked_dir",
            target,
            target_is_directory=True,
        )

        with pytest.raises(OSError, match="Symbolic link"):
            adapter.create_isolated_copy(str(project))

    def test_isolated_copy_ignores_symlinks_inside_excluded_dirs(
        self, tmp_path: Path
    ) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()

        target = tmp_path / "external.txt"
        target.write_text("external", encoding="utf-8")

        venv = project / ".venv"
        venv.mkdir()
        _symlink_or_skip(venv / "linked.txt", target)

        isolated = Path(adapter.create_isolated_copy(str(project)))

        try:
            assert isolated.is_dir()
            assert not (isolated / ".venv").exists()
        finally:
            assert adapter.cleanup_temp_dir(str(isolated), delete_retries=2)

    def test_validate_workdir_size_rejects_directory_symlink(
        self, tmp_path: Path
    ) -> None:
        adapter = FsAdapter()
        project = tmp_path / "project"
        project.mkdir()

        target = tmp_path / "external"
        target.mkdir()
        (target / "data.txt").write_text("external", encoding="utf-8")

        _symlink_or_skip(
            project / "linked_dir",
            target,
            target_is_directory=True,
        )

        with pytest.raises(OSError, match="Symbolic link"):
            adapter.validate_workdir_size(str(project), 1000)


class TestCliPrimaryAdapter:
    """Verify CLI warnings, confirmation flow, primary-port delegation, and exit codes."""

    @staticmethod
    def _make_report(
        status: ExecutionStatus,
        *,
        exact_match: bool = False,
        skip_reason: SkipReason | None = None,
    ) -> DocumentReport:
        return DocumentReport(
            document_path="nb.ipynb",
            safety_confirmed=True,
            initial_sha256="hash",
            final_sha256="hash",
            final_status=status,
            skip_reason=skip_reason,
            total_cells=1,
            matched_cells=1 if exact_match else 0,
            mismatched_cells=0 if exact_match else 1,
            match_rate=1.0 if exact_match else 0.0,
            exact_match=exact_match,
        )

    def test_cli_yes_success_returns_0_and_prints_safety_warning(self, tmp_path: Path) -> None:
        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")
        out_dir = tmp_path / "out"

        mock_use_case = MagicMock()
        mock_use_case.verify_notebook.return_value = self._make_report(
            ExecutionStatus.MATCHED,
            exact_match=True,
        )

        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)
        result = runner.invoke(
            app,
            [
                str(nb_file), "--output-dir", str(out_dir), "--project-root", str(tmp_path),
                "--environment-file", "environment_py3.yml", "--yes",
            ],
        )

        assert result.exit_code == 0
        assert "permisos del usuario" in result.output.lower()
        assert "no aíslan la red" in result.output.lower()
        mock_use_case.verify_notebook.assert_called_once()
        kwargs = mock_use_case.verify_notebook.call_args.kwargs
        assert kwargs["notebook_path"] == str(nb_file)
        assert kwargs["output_dir"] == str(out_dir)
        assert kwargs["safety_confirmed"] is True
        assert kwargs["project_root"] == str(tmp_path)
        assert kwargs["environment_file"] == "environment_py3.yml"
        assert isinstance(kwargs["config"], RuntimeConfig)

    def test_cli_interactive_confirmation_accepted_and_declined(self, tmp_path: Path) -> None:
        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")

        mock_use_case = MagicMock()
        mock_use_case.verify_notebook.return_value = self._make_report(
            ExecutionStatus.MATCHED,
            exact_match=True,
        )

        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)

        declined = runner.invoke(app, [str(nb_file)], input="n\n")
        assert declined.exit_code == 2
        mock_use_case.verify_notebook.assert_not_called()

        accepted = runner.invoke(app, [str(nb_file)], input="y\n")
        assert accepted.exit_code == 0
        mock_use_case.verify_notebook.assert_called_once()

    @pytest.mark.parametrize(
        ("status", "skip_reason"),
        [
            (ExecutionStatus.SKIPPED, SkipReason.NON_PYTHON_LANGUAGE),
            (ExecutionStatus.MISMATCHED, None),
            (ExecutionStatus.FAILED, None),
            (ExecutionStatus.TIMEOUT, None),
        ],
    )
    def test_cli_skipped_or_unresolved_returns_1(
        self,
        tmp_path: Path,
        status: ExecutionStatus,
        skip_reason: SkipReason | None,
    ) -> None:
        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")

        mock_use_case = MagicMock()
        mock_use_case.verify_notebook.return_value = self._make_report(
            status,
            exact_match=False,
            skip_reason=skip_reason,
        )

        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)
        result = runner.invoke(app, [str(nb_file), "--yes"])

        assert result.exit_code == 1

    def test_cli_argument_errors_return_2(self, tmp_path: Path) -> None:
        runner = CliRunner()
        mock_use_case = MagicMock()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)

        missing = runner.invoke(app, [str(tmp_path / "missing.ipynb"), "--yes"])
        assert missing.exit_code == 2

        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("hi", encoding="utf-8")
        wrong_ext = runner.invoke(app, [str(bad_ext), "--yes"])
        assert wrong_ext.exit_code == 2

        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")
        bad_cfg = runner.invoke(app, [str(nb_file), "--cell-timeout", "-5", "--yes"])
        assert bad_cfg.exit_code == 2

        mock_use_case.verify_notebook.assert_not_called()

    @pytest.mark.parametrize(
        ("option", "value", "field"),
        (
            ("--cell-timeout", "nan", "cell_timeout"),
            ("--doc-timeout", "nan", "doc_timeout"),
            ("--network-timeout", "nan", "network_timeout"),
            ("--rtol", "nan", "rtol"),
            ("--atol", "nan", "atol"),
        ),
    )
    def test_cli_nonfinite_numeric_config_is_reported_as_argument_error(
        self, tmp_path: Path, option: str, value: str, field: str
    ) -> None:
        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")
        mock_use_case = MagicMock()
        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)

        result = runner.invoke(app, [str(nb_file), option, value, "--yes"])

        assert result.exit_code == 2
        assert field in result.output
        mock_use_case.verify_notebook.assert_not_called()

    def test_cli_internal_error_returns_3(self, tmp_path: Path) -> None:
        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")

        mock_use_case = MagicMock()
        mock_use_case.verify_notebook.side_effect = RuntimeError("boom")

        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)
        result = runner.invoke(app, [str(nb_file), "--yes"])

        assert result.exit_code == 3

    def test_cli_keyboard_interrupt_returns_130(self, tmp_path: Path) -> None:
        nb_file = tmp_path / "demo.ipynb"
        nb_file.write_text("{}", encoding="utf-8")

        mock_use_case = MagicMock()
        mock_use_case.verify_notebook.side_effect = KeyboardInterrupt()

        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)
        result = runner.invoke(app, [str(nb_file), "--yes"])

        assert result.exit_code == 130

    def test_cli_directory_target_and_chapter4_options(self, tmp_path: Path) -> None:
        target_dir = tmp_path / "notebooks"
        target_dir.mkdir()
        out_dir = tmp_path / "out"

        doc_report = self._make_report(ExecutionStatus.MATCHED, exact_match=True)
        mock_use_case = MagicMock()
        mock_use_case.verify_target.return_value = BatchReport(
            target_path=str(target_dir),
            safety_confirmed=True,
            total_documents=1,
            matched_documents=1,
            mismatched_documents=0,
            failed_documents=0,
            skipped_documents=0,
            document_reports=(doc_report,),
        )

        runner = CliRunner()
        app = cli.create_app(use_case_factory=lambda: mock_use_case)
        result = runner.invoke(
            app,
            [
                str(target_dir),
                "--output-dir",
                str(out_dir),
                "--environment-file",
                "environment_py3.yml",
                "--yes",
                "--cell-timeout",
                "45",
                "--document-timeout",
                "240",
                "--max-retries",
                "3",
                "--network-timeout",
                "10",
                "--max-workspace-mb",
                "250",
                "--rtol",
                "1e-4",
                "--atol",
                "1e-7",
            ],
        )

        assert result.exit_code == 0, result.output
        mock_use_case.verify_target.assert_called_once()
        cfg = mock_use_case.verify_target.call_args.kwargs["config"]
        assert cfg.cell_timeout == 45.0
        assert cfg.doc_timeout == 240.0
        assert cfg.max_retries == 3
        assert cfg.network_timeout == 10.0
        assert cfg.max_workdir_bytes == 250 * 1024 * 1024
        assert cfg.rtol == 1e-4
        assert cfg.atol == 1e-7
        assert mock_use_case.verify_target.call_args.kwargs["environment_file"] == "environment_py3.yml"

        # Empty or failing batch returns exit code 1
        mock_use_case.verify_target.return_value = BatchReport(
            target_path=str(target_dir),
            safety_confirmed=True,
            total_documents=0,
            matched_documents=0,
            mismatched_documents=0,
            failed_documents=0,
            skipped_documents=0,
        )
        empty_res = runner.invoke(app, [str(target_dir), "--yes"])
        assert empty_res.exit_code == 1
