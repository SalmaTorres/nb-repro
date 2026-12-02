"""Unit tests for Increment 2 dependency classification, mapping, wheel selection, and orchestration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.domain.dependency_manager import (
    evaluate_module_origin,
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
    InconsistencyCategory,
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

    def test_ambiguous_mapping_is_rejected(self) -> None:
        decision = evaluate_module_origin(
            "google",
            stdlib_modules=frozenset(),
            has_local_module=False,
        )
        assert decision.is_external_candidate is False
        assert decision.is_ambiguous is True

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
            config=RuntimeConfig(max_retries=3),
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
        assert report.inconsistencies[-1].resolution_status is ResolutionStatus.UNRESOLVED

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
