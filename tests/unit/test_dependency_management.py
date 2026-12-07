"""Unit tests for Increment 2 dependency classification, mapping, wheel selection, and orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from typing import Any

import pytest

from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.adapters.secondary import pypi_adapter
from nb_repro.adapters.secondary.pypi_adapter import PyPIRegistryAdapter
from nb_repro.domain.dependency_manager import (
    evaluate_module_origin,
    is_module_provided_by_wheel,
    select_compatible_wheel,
)
from nb_repro.domain.exception_classifier import (
    classify_error_output,
    classify_first_failed_cell,
)
from nb_repro.domain.models import (
    CellOutput,
    CellResult,
    CodeCell,
    DocumentReport,
    ExecutionStatus,
    KernelExecutionError,
    InconsistencyCategory,
    InvalidRegistryMetadataError,
    NotebookDoc,
    RegistryLookupError,
    ResolutionStatus,
    RuntimeConfig,
)


class TestExceptionClassifier:
    """Verify precise classification of ModuleNotFoundError, ImportError, and deferred errors."""

    def test_module_not_found_extracts_top_and_full_module(self) -> None:
        res = classify_error_output(
            "ModuleNotFoundError",
            "\x1b[31mNo module named 'sklearn.ensemble'\x1b[0m",
            cell_id="c1",
            cell_index=2,
        )
        assert res.category is InconsistencyCategory.DEPENDENCY
        assert res.treatable_dependency is True
        assert res.missing_module == "sklearn.ensemble"
        assert res.top_module == "sklearn"

    def test_module_not_a_package_is_not_treated_as_installable(self) -> None:
        res = classify_error_output(
            "ModuleNotFoundError",
            "No module named 'foo.bar'; 'foo' is not a package",
        )
        assert res.category is InconsistencyCategory.DEPENDENCY
        assert res.treatable_dependency is False
        assert res.reason == "module_not_a_package"

    @pytest.mark.parametrize(
        "evalue",
        [
            "cannot import name 'OldSymbol' from 'pkg' (/venv/pkg/__init__.py)",
            "cannot import name 'x' from partially initialized module 'mod' (most likely due to a circular import)",
            "attempted relative import with no known parent package",
            "DLL load failed while importing _multiarray_umath: The specified module could not be found.",
            "libGL.so.1: cannot open shared object file: No such file or directory",
            "some custom binary load failure",
        ],
    )
    def test_non_installable_import_errors_are_rejected(self, evalue: str) -> None:
        res = classify_error_output("ImportError", evalue)
        assert res.category is InconsistencyCategory.DEPENDENCY
        assert res.treatable_dependency is False
        assert res.reason == "non_installable_import_error"

    def test_import_error_no_module_and_optional_dep_are_treatable(self) -> None:
        r1 = classify_error_output("ImportError", "No module named 'bs4'")
        assert r1.treatable_dependency is True
        assert r1.top_module == "bs4"

        r2 = classify_error_output(
            "ImportError",
            "Missing optional dependency 'openpyxl'. Use pip or conda to install openpyxl.",
        )
        assert r2.treatable_dependency is True
        assert r2.optional_package_hint == "openpyxl"

    def test_resource_state_and_preexisting_matching_errors(self) -> None:
        assert classify_error_output("FileNotFoundError", "x.csv").category is InconsistencyCategory.RESOURCE
        assert classify_error_output("NameError", "name 'x' is not defined").category is InconsistencyCategory.EXECUTION_STATE
        assert classify_error_output("ZeroDivisionError", "division by zero").category is InconsistencyCategory.UNKNOWN

        preexisting = CellResult(
            cell_id="c0",
            index=0,
            status=ExecutionStatus.MATCHED,
            matched=True,
            executed_outputs=(CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'x'"),),
        )
        assert classify_first_failed_cell((preexisting,)) is None


def _make_test_wheel_file(version: str, requires_python: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "filename": f"pkg-{version}-py3-none-any.whl",
        "packagetype": "bdist_wheel",
        "url": f"https://example.test/pkg-{version}.whl",
        "digests": {"sha256": "a" * 64},
    }
    if requires_python is not None:
        record["requires_python"] = requires_python
    return record


class TestDependencyMappingAndWheelSelection:
    """Verify stdlib/local filtering, curated mapping, ambiguity rejection, and PEP 440 selection."""

    def test_stdlib_and_local_modules_are_rejected(self) -> None:
        stdlib = frozenset({"json", "sys", "pathlib"})
        d_std = evaluate_module_origin("json", stdlib_modules=stdlib, has_local_module=False)
        assert d_std.is_external_candidate is False
        assert d_std.reason == "standard_library_module"

        d_loc = evaluate_module_origin("my_helper", stdlib_modules=stdlib, has_local_module=True)
        assert d_loc.is_external_candidate is False
        assert d_loc.reason == "local_module_not_installable"

    @pytest.mark.parametrize(
        ("mod", "expected_pkg"),
        [
            ("yaml", "PyYAML"),
            ("sklearn", "scikit-learn"),
            ("cv2", "opencv-python"),
            ("PIL", "Pillow"),
            ("bs4", "beautifulsoup4"),
        ],
    )
    def test_curated_mapping_divergent_names(self, mod: str, expected_pkg: str) -> None:
        decision = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset(),
            has_local_module=False,
        )
        assert decision.is_external_candidate is True
        assert decision.candidate_packages == (expected_pkg,)
        assert decision.mapping_source == "curated_catalog"

    @pytest.mark.parametrize("mod", ["google", "mpl_toolkits", "azure", "zope", "jaraco", "backports", "ruamel", "sphinxcontrib"])
    def test_ambiguous_mapping_is_rejected(self, mod: str) -> None:
        decision = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset(),
            has_local_module=False,
        )
        assert decision.is_external_candidate is False
        assert decision.is_ambiguous is True
        assert decision.reason == "ambiguous_import_mapping"

    @pytest.mark.parametrize("mod", ["distutils", "imp"])
    def test_retired_stdlib_modules_are_rejected_without_pypi(self, mod: str) -> None:
        # On Python 3.12+, removed stdlib modules are not in stdlib_modules -> PEP 632 rejection
        decision_312 = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset({"json", "sys"}),
            has_local_module=False,
            target_python_version=(3, 12, 0),
        )
        assert decision_312.is_external_candidate is False
        assert decision_312.is_ambiguous is False
        assert decision_312.reason == "retired_stdlib_module_python_incompatibility"

        # On older Python where it still exists in stdlib_modules, stdlib check applies first
        decision_38 = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset({"json", "sys", mod}),
            has_local_module=False,
            target_python_version=(3, 8, 10),
        )
        assert decision_38.is_external_candidate is False
        assert decision_38.reason == "standard_library_module"

    def test_optional_dependency_hint_matches_curated_package_module_in_record(self) -> None:
        decision = evaluate_module_origin(
            "beautifulsoup4",
            stdlib_modules=frozenset(),
            has_local_module=False,
            optional_package_hint="beautifulsoup4",
        )
        assert is_module_provided_by_wheel(decision, frozenset({"bs4"})) is True
        assert is_module_provided_by_wheel(decision, frozenset({"unrelated"})) is False

    def test_optional_dependency_hint_does_not_match_distribution_name_as_module(self) -> None:
        decision = evaluate_module_origin(
            "example_package",
            stdlib_modules=frozenset(),
            has_local_module=False,
            optional_package_hint="example-package",
        )
        assert is_module_provided_by_wheel(
            decision, frozenset({"example_package"})
        ) is True
        assert is_module_provided_by_wheel(
            decision, frozenset({"example-package"})
        ) is False

    def test_select_compatible_wheel_filters_yanked_sdist_python_req_and_tags(self) -> None:
        metadata = {
            "info": {"name": "PyYAML", "requires_python": ">=3.8"},
            "releases": {
                "6.0.0": [
                    {
                        "filename": "PyYAML-6.0.0.tar.gz",
                        "packagetype": "sdist",
                        "url": "https://example.test/PyYAML-6.0.0.tar.gz",
                        "digests": {"sha256": "a" * 64},
                        "yanked": False,
                    },
                    {
                        "filename": "PyYAML-6.0.0-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.0-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "b" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    },
                ],
                "6.0.2": [
                    {
                        "filename": "PyYAML-6.0.2-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.2-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "c" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    },
                    {
                        "filename": "PyYAML-6.0.2-py3-none-any.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.2-py3-none-any.whl",
                        "digests": {"sha256": "d" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    },
                ],
                "6.0.3": [
                    {
                        "filename": "PyYAML-6.0.3-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.3-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "e" * 64},
                        "requires_python": ">=3.8",
                        "yanked": True,  # Yanked must be skipped
                    }
                ],
                "7.0.0": [
                    {
                        "filename": "PyYAML-7.0.0-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-7.0.0-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "f" * 64},
                        "requires_python": ">=3.14",  # Incompatible Python
                        "yanked": False,
                    }
                ],
                "8.0.0a1": [
                    {
                        "filename": "PyYAML-8.0.0a1-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-8.0.0a1-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "1" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    }
                ],
            },
        }
        tags = ("cp312-cp312-win_amd64", "py3-none-any")
        res = select_compatible_wheel(
            metadata,
            package_name="PyYAML",
            target_python_version=(3, 12, 0),
            supported_tags=tags,
        )
        assert res.selected is not None
        assert res.selected.version == "6.0.2"
        assert res.selected.filename == "PyYAML-6.0.2-cp312-cp312-win_amd64.whl"
        assert res.selected.tag_rank == 0

        # Linux tags reject win_amd64 wheel, falling back to py3-none-any
        linux_res = select_compatible_wheel(
            metadata,
            package_name="PyYAML",
            target_python_version=(3, 12, 0),
            supported_tags=("cp312-cp312-manylinux_2_17_x86_64", "py3-none-any"),
        )
        assert linux_res.selected is not None
        assert linux_res.selected.filename == "PyYAML-6.0.2-py3-none-any.whl"

        # Incompatible interpreter tags yield no candidate
        no_match = select_compatible_wheel(
            {"info": {"name": "pkg"}, "releases": {"1.0.0": [{"filename": "pkg-1.0.0-cp311-cp311-win_amd64.whl", "packagetype": "bdist_wheel", "url": "https://example.test/x.whl", "digests": {"sha256": "a" * 64}}]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("cp312-cp312-win_amd64", "py3-none-any"),
        )
        assert no_match.selected is None
        assert no_match.reason == "no_compatible_wheel"

    def test_old_release_uses_its_file_metadata_not_latest_requires_python(self) -> None:
        metadata = {
            "info": {"name": "pkg", "version": "2.0.0", "requires_python": ">=3.9"},
            "releases": {
                "1.0.0": [_make_test_wheel_file("1.0.0")],
                "2.0.0": [_make_test_wheel_file("2.0.0", ">=3.9")],
            },
        }

        result = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 6, 15),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.version == "1.0.0"
        assert result.selected.requires_python is None

    def test_requires_python_is_evaluated_per_release(self) -> None:
        metadata = {
            "info": {"name": "pkg", "version": "2.0.0", "requires_python": ">=3.9"},
            "releases": {
                "1.0.0": [_make_test_wheel_file("1.0.0", ">=3.6")],
                "2.0.0": [_make_test_wheel_file("2.0.0", ">=3.9")],
            },
        }

        result = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.version == "1.0.0"

    def test_matching_info_requires_python_allows_target_python(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0", "requires_python": ">=3.6"},
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.requires_python == ">=3.6"

    def test_matching_info_requires_python_rejects_target_python(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0", "requires_python": ">=3.9"},
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is None
        assert result.reason == "incompatible_python_version"

    def test_matching_info_requires_python_fills_empty_wheel_field(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0", "requires_python": ">=3.6"},
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0", "")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.requires_python == ">=3.6"

    def test_matching_info_with_invalid_requires_python_rejects_wheel(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {
                    "name": "pkg",
                    "version": "1.0.0",
                    "requires_python": ">=not-a-version",
                },
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    @pytest.mark.parametrize("requires_python", [None, ""])
    def test_wheel_without_requires_python_uses_compatible_tags(
        self, requires_python: str | None
    ) -> None:
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [_make_test_wheel_file("1.0.0", requires_python)]}},
            package_name="pkg",
            target_python_version=(3, 6, 15),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.requires_python is None

    def test_wheel_filename_version_must_match_release(self) -> None:
        bad = _make_test_wheel_file("1.0.0")
        bad["filename"] = "pkg-2.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [bad]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    def test_invalid_wheel_does_not_block_valid_wheel_in_same_release(self) -> None:
        invalid = _make_test_wheel_file("1.0.0")
        invalid["filename"] = "pkg-2.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [invalid, _make_test_wheel_file("1.0.0")]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is not None
        assert result.selected.version == "1.0.0"

    def test_invalid_release_does_not_block_valid_wheel_in_another_release(self) -> None:
        invalid = _make_test_wheel_file("1.0.0")
        invalid["filename"] = "pkg-9.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [invalid], "2.0.0": [_make_test_wheel_file("2.0.0")]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is not None
        assert result.selected.version == "2.0.0"

    def test_invalid_metadata_takes_priority_over_tag_mismatch(self) -> None:
        incompatible_tags = _make_test_wheel_file("1.0.0")
        incompatible_tags["filename"] = "pkg-1.0.0-cp311-cp311-win_amd64.whl"
        invalid = _make_test_wheel_file("1.0.0")
        invalid["filename"] = "pkg-2.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [incompatible_tags, invalid]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("cp312-cp312-win_amd64",),
        )
        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    def test_invalid_file_does_not_block_another_valid_file(self) -> None:
        invalid = _make_test_wheel_file("1.0.0")
        invalid["requires_python"] = ">=not-a-version"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [invalid, _make_test_wheel_file("1.0.0")]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is not None

    def test_all_releases_rejected_by_requires_python_are_distinguished(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "2.0.0", "requires_python": ">=3.9"},
                "releases": {"2.0.0": [_make_test_wheel_file("2.0.0", ">=3.9")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == "incompatible_python_version"

    def test_sdist_only_is_distinguished_from_incompatible_wheels(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0"},
                "releases": {
                    "1.0.0": [{
                        "filename": "pkg-1.0.0.tar.gz",
                        "packagetype": "sdist",
                        "url": "https://example.test/pkg-1.0.0.tar.gz",
                        "digests": {"sha256": "a" * 64},
                    }]
                },
            },
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == "source_distribution_only"

    @pytest.mark.parametrize(
        ("metadata", "reason"),
        [
            ({"releases": {"1.0.0": []}}, "release_without_usable_files"),
            ({"releases": "invalid"}, "invalid_metadata"),
            (
                {
                    "info": {"name": "pkg", "version": "1.0.0"},
                    "releases": {"1.0.0": [_make_test_wheel_file("1.0.0", ">=not-a-version")]},
                },
                "invalid_or_insufficient_metadata",
            ),
        ],
    )
    def test_absent_or_invalid_release_metadata_is_distinguished(
        self, metadata: dict[str, Any], reason: str
    ) -> None:
        result = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == reason


def test_orchestrator_does_not_fall_back_to_host_query_results() -> None:
    class HostOnlyEnvironment:
        def get_host_python_version(self) -> tuple[int, int, int]:
            return (3, 12, 1)

    orchestrator = ReproducibilityOrchestrator(None, HostOnlyEnvironment(), None)  # type: ignore[arg-type]

    assert orchestrator._get_python_version("target-python") is None
    assert orchestrator._get_wheel_tags("target-python") is None
    assert orchestrator._get_installed_packages("target-python") is None
    assert orchestrator._get_stdlib_modules("target-python") is None


def test_successful_pypi_response_without_releases_is_invalid_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response(BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    monkeypatch.setattr(
        pypi_adapter.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: Response(b"{}"),
    )

    with pytest.raises(InvalidRegistryMetadataError):
        PyPIRegistryAdapter().get_package_metadata("empty-response")


class _MockFS:
    def __init__(self, doc: NotebookDoc, local_modules: set[str] | None = None) -> None:
        self.doc = doc
        self.local_modules = local_modules or set()
        self.reports: list[DocumentReport] = []

    def is_directory(self, path: str) -> bool:
        return False

    def discover_notebooks(self, directory: str, exclude_dir: str | None = None) -> tuple[str, ...]:
        return ()

    def has_local_module(self, directory: str, module_name: str) -> bool:
        return module_name.split(".")[0] in self.local_modules or module_name in self.local_modules

    def compute_file_sha256(self, path: str) -> str:
        return "sha"

    def compute_directory_manifest(self, directory: str) -> dict[str, str]:
        return {"nb.ipynb": "sha"}

    def compute_directory_sha256(self, directory: str) -> str:
        return "dirsha"

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        return 100

    def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
        return "/tmp/work"

    def read_notebook(self, path: str) -> NotebookDoc:
        return self.doc

    def write_notebook(self, notebook: NotebookDoc, path: str) -> None:
        pass

    def write_report(self, report: DocumentReport, output_dir: str, filename: str = "report.json") -> str:
        self.reports.append(report)
        return f"{output_dir}/{filename}"

    def write_batch_report(self, report: Any, output_dir: str, filename: str = "batch_report.json") -> str:
        return f"{output_dir}/{filename}"

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        return True


class _MockEnv:
    def __init__(
        self,
        *,
        installed: dict[str, str] | None = None,
        install_ok: bool = True,
        install_err: str = "",
    ) -> None:
        self.installed = dict(installed or {})
        self.install_ok = install_ok
        self.install_err = install_err
        self.install_calls: list[str] = []

    def get_host_python_version(self) -> tuple[int, int, int]:
        return (3, 12, 0)

    def discover_python_candidates(self, target_version: tuple[int, int, int] | None = None) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        return (("/usr/bin/python3.12", (3, 12, 0)),)

    def discover_python_interpreters(self, target_version: tuple[int, int, int] | None = None) -> tuple[str, ...]:
        return ("/usr/bin/python3.12",)

    def create_isolated_venv(self, venv_dir: str, python_executable: str | None = None, network_timeout: float = 15.0) -> str:
        return f"{venv_dir}/bin/python"

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        return {"VIRTUAL_ENV": venv_dir, "PIP_REQUIRE_VIRTUALENV": "1", "PYTHONNOUSERSITE": "1"}

    def get_python_version(self, python_executable: str) -> tuple[int, int, int]:
        return (3, 12, 0)

    def get_stdlib_modules(self, python_executable: str) -> frozenset[str]:
        return frozenset({"json", "sys", "os", "math"})

    def get_wheel_tags(self, python_executable: str) -> tuple[str, ...]:
        return ("cp312-cp312-win_amd64", "py3-none-any")

    def get_installed_packages(self, python_executable: str) -> dict[str, str]:
        return dict(self.installed)

    def install_wheel_package(self, python_executable: str, wheel_path: str, network_timeout: float = 15.0) -> tuple[bool, str]:
        self.install_calls.append(wheel_path)
        if self.install_ok:
            self.installed["pyyaml"] = "6.0.2"
        return (self.install_ok, self.install_err)


class _MockRegistry:
    def __init__(
        self,
        metadata_by_pkg: dict[str, Mapping[str, Any]] | None = None,
        wheel_modules: frozenset[str] = frozenset({"yaml"}),
        lookup_error: Exception | None = None,
    ) -> None:
        self.metadata_by_pkg = metadata_by_pkg or {}
        self.wheel_modules = wheel_modules
        self.lookup_error = lookup_error
        self.queried_packages: list[str] = []

    def get_package_metadata(self, package_name: str, network_timeout: float = 15.0) -> Mapping[str, Any]:
        self.queried_packages.append(package_name)
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.metadata_by_pkg.get(package_name, {})

    def download_wheel(self, url: str, dest_path: str, expected_sha256: str, network_timeout: float = 15.0) -> str:
        return dest_path

    def inspect_wheel_modules(self, wheel_path: str) -> frozenset[str]:
        return self.wheel_modules


class _ScriptedKernel:
    def __init__(self, outputs_by_cycle: dict[int, tuple[CellOutput, ...]]) -> None:
        self.outputs_by_cycle = outputs_by_cycle
        self.cycle = 0

    def start(self, python_executable: str, cwd: str, env: Mapping[str, str], startup_timeout: float = 30.0) -> None:
        self.cycle += 1

    def execute_cell(self, cell: CodeCell, cell_timeout: float, max_output_bytes: int) -> CodeCell:
        outs = self.outputs_by_cycle[self.cycle]
        return CodeCell(id=cell.id, index=cell.index, source=cell.source, execution_count=1, outputs=outs)

    def shutdown(self) -> None:
        pass


class _PerCellScriptedKernel:
    def __init__(
        self,
        outputs_by_cycle: dict[int, dict[str, tuple[CellOutput, ...]]],
    ) -> None:
        self.outputs_by_cycle = outputs_by_cycle
        self.cycle = 0

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> None:
        self.cycle += 1

    def execute_cell(
        self,
        cell: CodeCell,
        cell_timeout: float,
        max_output_bytes: int,
    ) -> CodeCell:
        outs = self.outputs_by_cycle[self.cycle][cell.id]
        return CodeCell(
            id=cell.id,
            index=cell.index,
            source=cell.source,
            execution_count=1,
            outputs=outs,
        )

    def shutdown(self) -> None:
        pass



def _yaml_metadata() -> dict[str, Any]:
    return {
        "info": {"name": "PyYAML", "requires_python": ">=3.8"},
        "releases": {
            "6.0.2": [
                {
                    "filename": "PyYAML-6.0.2-py3-none-any.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.test/PyYAML-6.0.2-py3-none-any.whl",
                    "digests": {"sha256": "a" * 64},
                    "requires_python": ">=3.8",
                    "yanked": False,
                }
            ]
        },
    }


def _sample_doc(source: str = "import yaml\nprint('ok')") -> NotebookDoc:
    return NotebookDoc(
        path="/repo/nb.ipynb",
        cells=(
            CodeCell(
                id="c1",
                index=0,
                source=source,
                outputs=(CellOutput(output_type="stream", name="stdout", text="ok\n"),),
            ),
        ),
        metadata={"language_info": {"name": "python", "version": "3.12.0"}},
    )


class TestOrchestratorDependencyTreatment:
    """Verify end-to-end dependency resolution and rejection paths with mocked ports."""

    def test_resolves_divergent_package_and_reexecutes_to_matched(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),),
                2: (CellOutput(output_type="stream", name="stdout", text="ok\n"),),
            }
        )
        orchestrator = ReproducibilityOrchestrator(fs, env, kernel, registry_port=registry)
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert len(report.cycles) == 2
        assert registry.queried_packages == ["PyYAML"]
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)
        assert len(report.inconsistencies) == 1
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[0].evidence["package_name"] == "PyYAML"

    def test_prevents_repetitive_install_when_module_still_missing_after_install(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        # Even after PyYAML is installed in cycle 1, cycle 2 still raises ModuleNotFoundError for 'yaml'
        kernel = _ScriptedKernel(
            {
                1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),),
                2: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),),
            }
        )
        orchestrator = ReproducibilityOrchestrator(fs, env, kernel, registry_port=registry)
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=5),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 2  # Did NOT keep looping up to 6 cycles
        assert len(env.install_calls) == 1
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED
        assert report.inconsistencies[-1].resolution_status is ResolutionStatus.UNRESOLVED

        # The first cycle must reflect the final verification result too.
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.UNRESOLVED
        )

    def test_rejects_local_module_and_non_installable_import_error_without_querying_pypi(self) -> None:
        doc = _sample_doc("import my_local_mod")
        fs = _MockFS(doc, local_modules={"my_local_mod"})
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'my_local_mod'"),)}
        )
        orchestrator = ReproducibilityOrchestrator(fs, env, kernel, registry_port=registry)
        report = orchestrator.verify_notebook("/repo/nb.ipynb", RuntimeConfig(), safety_confirmed=True)

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert registry.queried_packages == []
        assert env.install_calls == []
        assert report.inconsistencies[0].evidence["decision"] == "local_module_not_installable"

        # Non-installable ImportError
        kernel2 = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ImportError", evalue="cannot import name 'Foo' from 'bar'"),)}
        )
        orchestrator2 = ReproducibilityOrchestrator(fs, env, kernel2, registry_port=registry)
        rep2 = orchestrator2.verify_notebook("/repo/nb.ipynb", RuntimeConfig(), safety_confirmed=True)
        assert len(rep2.cycles) == 1
        assert registry.queried_packages == []
        assert rep2.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED

    def test_rejects_wheel_record_mismatch_network_error_and_pip_failure(self) -> None:
        doc = _sample_doc("import custom_pkg")
        fs = _MockFS(doc)
        env = _MockEnv()

        # RECORD does not provide 'custom_pkg'
        reg_mismatch = _MockRegistry(
            metadata_by_pkg={
                "custom-pkg": {
                    "info": {"name": "custom-pkg"},
                    "releases": {
                        "1.0.0": [
                            {
                                "filename": "custom_pkg-1.0.0-py3-none-any.whl",
                                "packagetype": "bdist_wheel",
                                "url": "https://example.test/custom_pkg-1.0.0-py3-none-any.whl",
                                "digests": {"sha256": "a" * 64},
                                "yanked": False,
                            }
                        ]
                    },
                }
            },
            wheel_modules=frozenset({"unrelated_module"}),
        )
        kernel = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'custom_pkg'"),)}
        )
        rep = ReproducibilityOrchestrator(fs, env, kernel, registry_port=reg_mismatch).verify_notebook(
            "/repo/nb.ipynb", RuntimeConfig(), safety_confirmed=True
        )
        assert env.install_calls == []
        assert rep.inconsistencies[0].evidence["decision"] == "wheel_record_module_mismatch"

        # Network error
        reg_net = _MockRegistry(lookup_error=RegistryLookupError("Connection timed out"))
        kernel_net = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'custom_pkg'"),)}
        )
        rep_net = ReproducibilityOrchestrator(fs, env, kernel_net, registry_port=reg_net).verify_notebook(
            "/repo/nb.ipynb", RuntimeConfig(), safety_confirmed=True
        )
        assert rep_net.inconsistencies[0].evidence["decision"] == "registry_lookup_error"
        assert env.install_calls == []

        # pip install failure
        env_fail = _MockEnv(install_ok=False, install_err="ResolutionImpossible")
        reg_ok = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel_fail = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),)}
        )
        rep_pip = ReproducibilityOrchestrator(_MockFS(_sample_doc()), env_fail, kernel_fail, registry_port=reg_ok).verify_notebook(
            "/repo/nb.ipynb", RuntimeConfig(), safety_confirmed=True
        )
        assert rep_pip.final_status is ExecutionStatus.FAILED
        assert len(rep_pip.cycles) == 1
        assert rep_pip.inconsistencies[0].evidence["decision"] == "pip_install_failed"


    def test_verifies_installed_dependency_when_no_retries_are_allowed(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="stream",
                        name="stdout",
                        text="ok\n",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        )
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        # Se ejecuta el ciclo inicial y una reejecución de verificación.
        assert len(report.cycles) == 2
        assert kernel.cycle == 2

        # La dependencia se instala una sola vez.
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)

        # La segunda ejecución supera el error original.
        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True

        # La inconsistencia termina resuelta.
        assert len(report.inconsistencies) == 1
        assert (
            report.inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

        # El primer ciclo refleja también el estado final actualizado.
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

    def test_resolves_dependency_and_detects_next_cell_error(self) -> None:
        doc = NotebookDoc(
            path="/repo/nb.ipynb",
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="import yaml\nprint('ok')",
                    outputs=(
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="ok\n",
                        ),
                    ),
                ),
                CodeCell(
                    id="c2",
                    index=1,
                    source="print('second cell')",
                    outputs=(
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="second ok\n",
                        ),
                    ),
                ),
            ),
            metadata={
                "language_info": {
                    "name": "python",
                    "version": "3.12.0",
                }
            },
        )

        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )

        kernel = _PerCellScriptedKernel(
            {
                1: {
                    "c1": (
                        CellOutput(
                            output_type="error",
                            ename="ModuleNotFoundError",
                            evalue="No module named 'yaml'",
                        ),
                    ),
                    "c2": (
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="second ok\n",
                        ),
                    ),
                },
                2: {
                    "c1": (
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="ok\n",
                        ),
                    ),
                    "c2": (
                        CellOutput(
                            output_type="error",
                            ename="ValueError",
                            evalue="invalid value",
                        ),
                    ),
                },
                3: {
                    "c1": (
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="ok\n",
                        ),
                    ),
                    "c2": (
                        CellOutput(
                            output_type="error",
                            ename="ValueError",
                            evalue="invalid value",
                        ),
                    ),
                },
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs,
            env,
            kernel,
            registry_port=registry,
        )

        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 3
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)

        # La dependencia original fue resuelta tras reejecutar c1.
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[0].cell_id == "c1"
        assert report.inconsistencies[0].cycle_number == 1

        # El ValueError independiente se registra en los ciclos 2 y 3.
        assert len(report.inconsistencies) == 3

        for inconsistency, cycle_number in zip(
            report.inconsistencies[1:], (2, 3)
        ):
            assert inconsistency.cell_id == "c2"
            assert "ValueError" in inconsistency.manifestation
            assert inconsistency.resolution_status is ResolutionStatus.UNRESOLVED
            assert inconsistency.cycle_number == cycle_number

        # El primer ciclo también refleja el estado final de la dependencia.
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

    def test_ambiguous_module_is_not_queried_or_installed(self) -> None:
        doc = _sample_doc("import google")
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'google'",
                    ),
                )
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        )
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            RuntimeConfig(),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert registry.queried_packages == []
        assert env.install_calls == []

        inconsistency = report.inconsistencies[0]
        assert inconsistency.resolution_status is ResolutionStatus.AMBIGUOUS
        assert inconsistency.evidence["decision"] == "ambiguous_import_mapping"
        assert inconsistency.evidence["candidate_packages"]


    def test_does_not_reinstall_dependency_when_verification_fails_with_no_retries(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        )
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.inconsistencies) == 2

        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 2
        assert all(
            item.resolution_status is ResolutionStatus.UNRESOLVED
            for item in dependency_inconsistencies
        )

        assert (
            report.inconsistencies[0].resolution_status
            is ResolutionStatus.UNRESOLVED
        )
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.UNRESOLVED
        )

    def test_keeps_dependency_detected_when_verification_is_inconclusive(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ValueError",
                        evalue="Unexpected error during verification",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        )
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1

        assert report.final_status is ExecutionStatus.FAILED

        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 1
        assert (
            dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

    def test_reports_timeout_when_dependency_verification_times_out(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )

        class _TimeoutOnSecondCycle(_ScriptedKernel):
            def execute_cell(
                self,
                cell: CodeCell,
                cell_timeout: float,
                max_output_bytes: int,
            ) -> CodeCell:
                if self.cycle == 2:
                    raise TimeoutError("Verification timed out")
                return super().execute_cell(
                    cell, cell_timeout, max_output_bytes
                )

        kernel = _TimeoutOnSecondCycle(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        )
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1
        assert report.cycles[-1].status is ExecutionStatus.TIMEOUT
        assert report.final_status is ExecutionStatus.TIMEOUT

        # La dependencia original queda DETECTED porque no pudo verificarse.
        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 1
        assert (
            dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

        # El primer ciclo conserva también el estado DETECTED.
        cycle_dependency_inconsistencies = [
            item
            for item in report.cycles[0].inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(cycle_dependency_inconsistencies) == 1
        assert (
            cycle_dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

    def test_reports_failed_when_dependency_verification_crashes(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )

        class _CrashOnSecondCycle(_ScriptedKernel):
            def execute_cell(
                self,
                cell: CodeCell,
                cell_timeout: float,
                max_output_bytes: int,
            ) -> CodeCell:
                if self.cycle == 2:
                    raise KernelExecutionError("Kernel crashed")
                return super().execute_cell(
                    cell, cell_timeout, max_output_bytes
                )

        kernel = _CrashOnSecondCycle(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        )
        report = orchestrator.verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1
        assert report.cycles[-1].status is ExecutionStatus.FAILED
        assert report.final_status is ExecutionStatus.FAILED

        # La dependencia original queda DETECTED porque no pudo verificarse.
        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 1
        assert (
            dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

        # El primer ciclo conserva también el estado DETECTED.
        cycle_dependency_inconsistencies = [
            item
            for item in report.cycles[0].inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(cycle_dependency_inconsistencies) == 1
        assert (
            cycle_dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

    @pytest.mark.parametrize("mod", ["distutils", "imp"])
    def test_orchestrator_rejects_retired_stdlib_module_without_querying_pypi(
        self, mod: str
    ) -> None:
        doc = _sample_doc(f"import {mod}")
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue=f"No module named '{mod}'",
                    ),
                )
            }
        )

        report = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        ).verify_notebook("/repo/nb.ipynb", RuntimeConfig(), safety_confirmed=True)

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert registry.queried_packages == []
        assert env.install_calls == []
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED
        assert (
            report.inconsistencies[0].evidence["decision"]
            == "retired_stdlib_module_python_incompatibility"
        )

    def test_same_cell_multiple_missing_imports_marks_first_resolved(self) -> None:
        doc = _sample_doc("import yaml\nimport requests\nprint('ok')")
        fs = _MockFS(doc)
        env = _MockEnv()
        requests_meta = {
            "info": {"name": "requests", "requires_python": ">=3.8"},
            "releases": {
                "2.32.3": [
                    {
                        "filename": "requests-2.32.3-py3-none-any.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/requests-2.32.3-py3-none-any.whl",
                        "digests": {"sha256": "b" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    }
                ]
            },
        }
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata(), "requests": requests_meta},
            wheel_modules=frozenset({"yaml", "requests"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'requests'",
                    ),
                ),
                3: (
                    CellOutput(
                        output_type="stream",
                        name="stdout",
                        text="ok\n",
                    ),
                ),
            }
        )

        report = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        ).verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert len(report.cycles) == 3
        assert report.installed_dependencies == ("PyYAML==6.0.2", "requests==2.32.3")
        assert len(report.inconsistencies) == 2
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[1].resolution_status is ResolutionStatus.RESOLVED
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )
        assert (
            report.cycles[1].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

    def test_grace_verification_cycle_does_not_install_new_dependency_when_max_retries_zero(
        self,
    ) -> None:
        doc = _sample_doc("import yaml\nimport requests\nprint('ok')")
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'requests'",
                    ),
                ),
            }
        )

        report = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry
        ).verify_notebook(
            "/repo/nb.ipynb",
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert registry.queried_packages == ["PyYAML"]
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[1].resolution_status is ResolutionStatus.UNRESOLVED
        assert report.inconsistencies[1].evidence["decision"] == "max_retries_exhausted"
