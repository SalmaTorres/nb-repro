"""Unit tests for ReproducibilityOrchestrator, env whitelist, and kernel iopub consolidation."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from nb_repro.domain.comparator import ComparisonResult
from nb_repro.domain.exception_classifier import classify_error_output
from nb_repro.adapters.secondary import kernel_adapter
from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter
from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.adapters.secondary.manifest_text_reader import UTF8ManifestTextReader
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.domain.models import (
    BatchReport,
    CellOutput,
    CodeCell,
    DocumentReport,
    ExecutionStatus,
    KernelExecutionError,
    NotebookDoc,
    NotebookReadError,
    RuntimeConfig,
    SkipReason,
    CellResult,
    InconsistencyCategory,
    MatchMethod,
    ResolutionStatus,
    WorkdirLimitError,
)

from nb_repro.application.orchestrator import (
    ReproducibilityOrchestrator,
    _extract_cycle_inconsistencies,
)
from nb_repro.application.manifest_constraint_resolver import (
    ManifestConstraintResolver,
    ManifestSearchResult,
    ManifestSearchStatus,
)


class FakeFileSystemPort:
    """In-memory fake implementing FileSystemPort."""

    def __init__(
        self,
        doc: NotebookDoc,
        dir_sha256: str = "dir_hash_v1",
        docs_by_path: dict[str, NotebookDoc | Exception] | None = None,
        project_files: tuple[str, ...] = (),
        project_scan_error: OSError | None = None,
    ) -> None:
        self.doc = doc
        self.docs_by_path = docs_by_path or {}
        self.dir_sha256 = dir_sha256
        self.project_files = project_files
        self.project_scan_error = project_scan_error
        self.workdir_size_bytes = 128
        self.created_copies: list[str] = []
        self.active_temp_dirs: set[str] = set()
        self.cleaned_dirs: list[str] = []
        self.written_reports: list[tuple[DocumentReport, str, str]] = []
        self.written_batch_reports: list[tuple[BatchReport, str, str]] = []
        self._copy_seq = 0

    def is_directory(self, path: str) -> bool:
        return bool(self.docs_by_path) and path not in self.docs_by_path

    def discover_notebooks(
        self,
        directory: str,
        exclude_dir: str | None = None,
    ) -> tuple[str, ...]:
        return tuple(sorted(self.docs_by_path.keys()))

    def compute_file_sha256(self, path: str) -> str:
        return self.doc.sha256 or "file_hash"

    def list_project_files(self, directory: str) -> tuple[str, ...]:
        if self.project_scan_error is not None:
            raise self.project_scan_error
        return self.project_files

    def compute_directory_manifest(self, directory: str) -> dict[str, str]:
        return {"demo.ipynb": self.compute_file_sha256(directory)}

    def compute_directory_sha256(self, directory: str) -> str:
        return self.dir_sha256

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        if self.workdir_size_bytes > max_workdir_bytes:
            raise WorkdirLimitError("Exceeds max_workdir_bytes")
        return self.workdir_size_bytes

    def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
        self._copy_seq += 1
        copy_path = dest_dir or f"/tmp/fake_copy_{self._copy_seq}"
        self.created_copies.append(copy_path)
        self.active_temp_dirs.add(copy_path)
        return copy_path

    def read_notebook(self, path: str) -> NotebookDoc:
        if path in self.docs_by_path:
            entry = self.docs_by_path[path]
            if isinstance(entry, Exception):
                raise entry
            return entry
        return self.doc

    def write_report(
        self,
        report: DocumentReport,
        output_dir: str,
        filename: str = "report.json",
    ) -> str:
        self.written_reports.append((report, output_dir, filename))
        return f"{output_dir}/{filename}"

    def write_batch_report(
        self,
        report: BatchReport,
        output_dir: str,
        filename: str = "batch_report.json",
    ) -> str:
        self.written_batch_reports.append((report, output_dir, filename))
        return f"{output_dir}/{filename}"

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        self.cleaned_dirs.append(path)
        self.active_temp_dirs.discard(path)
        return True


class FakeEnvironmentPort:
    """In-memory fake implementing EnvironmentPort."""

    def __init__(
        self,
        host_version: tuple[int, int, int] = (3, 12, 4),
        fs_port: FakeFileSystemPort | None = None,
        candidates: tuple[tuple[str, tuple[int, int, int]], ...] | None = None,
    ) -> None:
        self.host_version = host_version
        self.fs_port = fs_port
        self.candidates = candidates or (("/usr/bin/python3.12", host_version),)
        self.created_venvs: list[str] = []
        self.selected_executables: list[str | None] = []
        self.built_envs: list[tuple[str, str]] = []

    def get_host_python_version(self) -> tuple[int, int, int]:
        return self.host_version

    def discover_python_candidates(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        return self.candidates

    def discover_python_interpreters(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[str, ...]:
        return tuple(exe for exe, _ver in self.candidates)

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
        network_timeout: float = 15.0,
    ) -> str:
        self.created_venvs.append(venv_dir)
        self.selected_executables.append(python_executable)
        if self.fs_port is not None:
            self.fs_port.active_temp_dirs.add(venv_dir)
        return f"{venv_dir}/bin/python"

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        self.built_envs.append((venv_dir, workdir))
        return {
            "PATH": f"{venv_dir}/bin:/usr/bin",
            "VIRTUAL_ENV": venv_dir,
            "PIP_REQUIRE_VIRTUALENV": "1",
            "PYTHONNOUSERSITE": "1",
            "HOME": workdir,
            "TEMP": workdir,
        }


class FakeKernelPort:
    """In-memory fake implementing KernelPort with scriptable cell behavior."""

    def __init__(
        self,
        cell_handler: Callable[[int, CodeCell], CodeCell] | None = None,
        shutdown_error: Exception | None = None,
    ) -> None:
        self._handler = cell_handler
        self._shutdown_error = shutdown_error
        self.start_calls: list[tuple[str, str, dict[str, str]]] = []
        self.executed_calls: list[tuple[int, CodeCell]] = []
        self.shutdown_calls = 0
        self.is_running = False
        self._cycle_index = 0

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> None:
        self._cycle_index += 1
        self.is_running = True
        self.start_calls.append((python_executable, cwd, dict(env)))

    def execute_cell(
        self,
        cell: CodeCell,
        cell_timeout: float,
        max_output_bytes: int,
    ) -> CodeCell:
        self.executed_calls.append((self._cycle_index, cell))
        if self._handler is not None:
            return self._handler(self._cycle_index, cell)
        return cell

    def shutdown(self) -> None:
        self.is_running = False
        self.shutdown_calls += 1
        if self._shutdown_error is not None:
            raise self._shutdown_error


def _sample_valid_doc() -> NotebookDoc:
    return NotebookDoc(
        path="/repo/demo.ipynb",
        cells=(
            CodeCell(
                id="c1",
                index=0,
                source="x = 21 * 2\nprint(x)",
                execution_count=1,
                outputs=(CellOutput(output_type="stream", name="stdout", text="42\n"),),
            ),
            CodeCell(
                id="c2",
                index=1,
                source="x",
                execution_count=2,
                outputs=(CellOutput(output_type="execute_result", data={"text/plain": "42"}),),
            ),
        ),
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "language_info": {"name": "python", "version": "3.12.4"},
        },
        sha256="nb_sha",
    )


def _resource_failure(cell: CodeCell, cycle: int, resource_path: str) -> CodeCell:
    return CodeCell(
        id=cell.id,
        index=cell.index,
        source=cell.source,
        execution_count=1,
        outputs=(
            CellOutput(
                output_type="error",
                ename="FileNotFoundError",
                evalue=(
                    "[Errno 2] No such file or directory: "
                    f"'/tmp/fake_copy_{cycle}/{resource_path}'"
                ),
            ),
        ),
    )


def _resource_doc(cells: tuple[CodeCell, ...]) -> NotebookDoc:
    return NotebookDoc(
        path="/repo/demo.ipynb",
        cells=cells,
        all_cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "language": "python"},
            "language_info": {"name": "python", "version": "3.12.4"},
        },
        sha256="nb_resource_sha",
    )


def _verify_resource_with_second_comparison(
    monkeypatch: pytest.MonkeyPatch,
    second_comparison: ComparisonResult | Callable[[str], ComparisonResult],
) -> DocumentReport:
    cell = CodeCell(
        id="resource-cell",
        index=0,
        source='open("Data/core/Batting.csv")',
    )
    doc = _resource_doc((cell,))
    fs = FakeFileSystemPort(doc, project_files=("data/core/Batting.csv",))
    env = FakeEnvironmentPort(fs_port=fs)
    kernel = FakeKernelPort(
        cell_handler=lambda cycle, current: _resource_failure(
            current, cycle, "Data/core/Batting.csv"
        )
    )
    orchestrator = ReproducibilityOrchestrator(
        fs_port=fs,
        env_port=env,
        kernel_port=kernel,
        cell_transformer=IPythonCellTransformer(),
        manifest_text_reader=UTF8ManifestTextReader(),
    )
    original_execute = orchestrator._notebook_cycle_executor.execute
    execute_calls = 0

    def execute_with_controlled_verification(
        doc: NotebookDoc,
        venv_python: str,
        workdir: str,
        env: Mapping[str, str],
        config: RuntimeConfig,
        doc_deadline: float,
    ) -> ComparisonResult:
        nonlocal execute_calls
        execute_calls += 1
        if execute_calls == 1:
            return original_execute(
                doc=doc,
                venv_python=venv_python,
                workdir=workdir,
                env=env,
                config=config,
                doc_deadline=doc_deadline,
            )
        return (
            second_comparison(workdir)
            if callable(second_comparison)
            else second_comparison
        )

    monkeypatch.setattr(
        orchestrator._notebook_cycle_executor,
        "execute",
        execute_with_controlled_verification,
    )
    return orchestrator.verify_notebook(
        notebook_path=doc.path,
        config=RuntimeConfig(max_retries=0),
        safety_confirmed=True,
    )


class TestOrchestratorStateMachine:
    """Verify nominal flow, skip flow, controlled-exception restart, and cleanup."""

    def test_extract_cycle_inconsistencies_classifies_secondary_failures(self) -> None:
        first_failure = classify_error_output(
            "ModuleNotFoundError",
            "No module named 'MDAnalysis'",
            cell_id="c1",
            cell_index=1,
        )

        resolved = first_failure.to_inconsistency(
            cycle_number=1,
            resolution_status=ResolutionStatus.RESOLVED,
            detail="Installed MDAnalysis successfully.",
        )

        cell_results = (
            CellResult(
                cell_id="c1",
                index=1,
                status=ExecutionStatus.FAILED,
                matched=False,
                executed_outputs=(
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'MDAnalysis'",
                    ),
                ),
            ),
            CellResult(
                cell_id="c2",
                index=2,
                status=ExecutionStatus.FAILED,
                matched=False,
                executed_outputs=(
                    CellOutput(
                        output_type="error",
                        ename="NameError",
                        evalue="name 'u' is not defined",
                    ),
                ),
            ),
            CellResult(
                cell_id="c3",
                index=3,
                status=ExecutionStatus.FAILED,
                matched=False,
                executed_outputs=(
                    CellOutput(
                        output_type="error",
                        ename="FileNotFoundError",
                        evalue="missing.csv",
                    ),
                ),
            ),
            CellResult(
                cell_id="c4",
                index=4,
                status=ExecutionStatus.FAILED,
                matched=False,
                executed_outputs=(
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'matplotlib'",
                    ),
                ),
            ),
        )

        findings = _extract_cycle_inconsistencies(
            cell_results,
            cycle_number=1,
            classified_failure=first_failure,
            classified_inconsistency=resolved,
        )

        assert len(findings) == 4

        assert findings[0].category is InconsistencyCategory.DEPENDENCY
        assert findings[0].resolution_status is ResolutionStatus.RESOLVED

        assert findings[1].category is InconsistencyCategory.EXECUTION_STATE
        assert findings[1].resolution_status is ResolutionStatus.DETECTED

        assert findings[2].category is InconsistencyCategory.RESOURCE
        assert findings[2].resolution_status is ResolutionStatus.DETECTED

        assert findings[3].category is InconsistencyCategory.DEPENDENCY
        assert findings[3].resolution_status is ResolutionStatus.DETECTED

        assert [item.cell_index for item in findings] == [1, 2, 3, 4]

    def test_nominal_flow_matches_creates_copy_venv_and_cleans_up(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc, dir_sha256="initial_sha")
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert report.match_rate == 1.0
        assert report.initial_sha256 == "initial_sha"
        assert report.final_sha256 == "initial_sha"
        assert report.notebook_sha256 == doc.sha256
        assert len(report.cycles) == 1
        assert len(fs.created_copies) == 1
        assert len(env.created_venvs) == 1
        assert len(kernel.start_calls) == 1
        assert kernel.start_calls[0][1] == fs.created_copies[0]
        assert kernel.start_calls[0][2]["PIP_REQUIRE_VIRTUALENV"] == "1"
        assert kernel.shutdown_calls >= 1
        assert not any("Kernel shutdown failed:" in note for note in report.notes)
        assert fs.active_temp_dirs == set()
        assert len(fs.written_reports) == 1
        assert fs.written_reports[0][1] == "/out"

    def test_resource_diagnostic_is_attached_without_resolving_original_failure(self) -> None:
        source = 'open("Data/core/Batting.csv")'
        cell = CodeCell(id="resource-cell", index=0, source=source)
        doc = _resource_doc((cell,))

        def fail_on_resource(cycle: int, cell: CodeCell) -> CodeCell:
            path = "Data/core/Batting.csv" if cycle == 1 else "data/core/Batting.csv"
            return _resource_failure(cell, cycle, path)

        fs = FakeFileSystemPort(
            doc,
            project_files=("data/core/Batting.csv",),
        )
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort(cell_handler=fail_on_resource)
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path=doc.path,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        inconsistency = report.inconsistencies[0]
        assert inconsistency.category is InconsistencyCategory.RESOURCE
        assert inconsistency.manifestation.startswith("FileNotFoundError:")
        assert inconsistency.evidence["evalue"].endswith("Data/core/Batting.csv'")
        assert inconsistency.evidence["resource_status"] == "relocated"
        assert inconsistency.evidence["matched_project_path"] == "data/core/Batting.csv"
        assert inconsistency.evidence["replacement_reference"] == "data/core/Batting.csv"
        assert inconsistency.resolution_status is ResolutionStatus.UNRESOLVED
        assert len(kernel.start_calls) == 2
        assert kernel.executed_calls[1][1].source == 'open("data/core/Batting.csv")'
        assert doc.cells[0].source == source

    def test_relocated_resource_is_applied_and_resolved_after_verification(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = 'open("Data/core/Batting.csv")'
        resource_cell = CodeCell(id="resource-cell", index=0, source=source)
        later_cell = CodeCell(id="later-cell", index=1, source="print('later')")
        doc = _resource_doc((resource_cell, later_cell))

        def fail_resource_then_find_new_error(cycle: int, cell: CodeCell) -> CodeCell:
            if cycle == 1 and cell.index == 0:
                return _resource_failure(cell, cycle, "Data/core/Batting.csv")
            if cycle == 2 and cell.index == 1:
                return CodeCell(
                    id=cell.id,
                    index=cell.index,
                    source=cell.source,
                    outputs=(
                        CellOutput(
                            output_type="error",
                            ename="NameError",
                            evalue="name 'later_value' is not defined",
                        ),
                    ),
                )
            return cell

        fs = FakeFileSystemPort(doc, project_files=("data/core/Batting.csv",))
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort(cell_handler=fail_resource_then_find_new_error)
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        execution_docs: list[NotebookDoc] = []
        original_execute = orchestrator._notebook_cycle_executor.execute

        def capture_execute(
            doc: NotebookDoc,
            venv_python: str,
            workdir: str,
            env: Mapping[str, str],
            config: RuntimeConfig,
            doc_deadline: float,
        ):
            execution_docs.append(doc)
            return original_execute(
                doc=doc,
                venv_python=venv_python,
                workdir=workdir,
                env=env,
                config=config,
                doc_deadline=doc_deadline,
            )

        monkeypatch.setattr(orchestrator._notebook_cycle_executor, "execute", capture_execute)
        report = orchestrator.verify_notebook(
            notebook_path=doc.path,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(execution_docs) == 2
        assert execution_docs[1].cells[0].source == 'open("data/core/Batting.csv")'
        assert execution_docs[1].all_cells[0].source == 'open("data/core/Batting.csv")'
        assert doc.cells[0].source == source
        assert doc.all_cells[0].source == source
        resource_inconsistency = next(
            item for item in report.inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert resource_inconsistency.resolution_status is ResolutionStatus.RESOLVED
        cycle_resource_inconsistency = next(
            item for item in report.cycles[0].inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert cycle_resource_inconsistency.resolution_status is ResolutionStatus.RESOLVED
        assert any(
            item.category is InconsistencyCategory.EXECUTION_STATE
            and item.cell_index == 1
            for item in report.inconsistencies
        ), report.inconsistencies

    def test_resource_verification_timeout_keeps_inconsistency_unresolved(self) -> None:
        cell = CodeCell(
            id="resource-cell",
            index=0,
            source='open("Data/core/Batting.csv")',
        )
        doc = _resource_doc((cell,))

        def fail_then_timeout(cycle: int, current_cell: CodeCell) -> CodeCell:
            if cycle == 1:
                return _resource_failure(current_cell, cycle, "Data/core/Batting.csv")
            raise TimeoutError("resource verification timed out")

        fs = FakeFileSystemPort(doc, project_files=("data/core/Batting.csv",))
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort(cell_handler=fail_then_timeout)
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path=doc.path,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        resource_inconsistency = next(
            item for item in report.inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert resource_inconsistency.resolution_status is ResolutionStatus.UNRESOLVED
        assert len(kernel.start_calls) == 2
        assert doc.cells[0].source == 'open("Data/core/Batting.csv")'

    def test_unmatched_mismatched_resource_verification_stays_unresolved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cell = CodeCell(
            id="resource-cell",
            index=0,
            source='open("Data/core/Batting.csv")',
        )
        doc = _resource_doc((cell,))

        def fail_resource(cycle: int, current_cell: CodeCell) -> CodeCell:
            return _resource_failure(current_cell, cycle, "Data/core/Batting.csv")

        fs = FakeFileSystemPort(doc, project_files=("data/core/Batting.csv",))
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort(cell_handler=fail_resource)
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        original_execute = orchestrator._notebook_cycle_executor.execute
        execute_calls = 0

        def execute_with_unmatched_result(
            doc: NotebookDoc,
            venv_python: str,
            workdir: str,
            env: Mapping[str, str],
            config: RuntimeConfig,
            doc_deadline: float,
        ) -> ComparisonResult:
            nonlocal execute_calls
            execute_calls += 1
            if execute_calls == 1:
                return original_execute(
                    doc=doc,
                    venv_python=venv_python,
                    workdir=workdir,
                    env=env,
                    config=config,
                    doc_deadline=doc_deadline,
                )
            return ComparisonResult(
                cell_results=(
                    CellResult(
                        cell_id="resource-cell",
                        index=0,
                        status=ExecutionStatus.MISMATCHED,
                        matched=True,
                        match_method=MatchMethod.UNMATCHED,
                        executed_outputs=(),
                    ),
                ),
                total_cells=1,
                matched_cells=0,
                mismatched_cells=1,
                failed_cells=0,
                match_rate=0.0,
                exact_match=False,
            )

        monkeypatch.setattr(
            orchestrator._notebook_cycle_executor,
            "execute",
            execute_with_unmatched_result,
        )
        report = orchestrator.verify_notebook(
            notebook_path=doc.path,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        resource_inconsistency = next(
            item for item in report.inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert resource_inconsistency.resolution_status is ResolutionStatus.UNRESOLVED
        cycle_resource_inconsistency = next(
            item for item in report.cycles[0].inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert cycle_resource_inconsistency.resolution_status is ResolutionStatus.UNRESOLVED

    def test_corrected_resource_path_still_failing_stays_unresolved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        report = _verify_resource_with_second_comparison(
            monkeypatch,
            lambda workdir: ComparisonResult(
                cell_results=(
                    CellResult(
                        cell_id="resource-cell",
                        index=0,
                        status=ExecutionStatus.FAILED,
                        matched=True,
                        match_method=MatchMethod.BY_ID,
                        executed_outputs=(
                            CellOutput(
                                output_type="error",
                                ename="FileNotFoundError",
                                evalue=(
                                    "[Errno 2] No such file or directory: "
                                    f"'{os.path.join(workdir, 'data', 'core', 'Batting.csv')}'"
                                ),
                            ),
                        ),
                    ),
                ),
                total_cells=1,
                matched_cells=0,
                mismatched_cells=0,
                failed_cells=1,
                match_rate=0.0,
                exact_match=False,
            ),
        )

        resource = next(
            item for item in report.inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert resource.resolution_status is ResolutionStatus.UNRESOLVED

    def test_missing_second_comparison_result_stays_unresolved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        report = _verify_resource_with_second_comparison(
            monkeypatch,
            ComparisonResult(
                cell_results=(),
                total_cells=0,
                matched_cells=0,
                mismatched_cells=0,
                failed_cells=0,
                match_rate=0.0,
                exact_match=False,
            ),
        )

        resource = next(
            item for item in report.inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert resource.resolution_status is ResolutionStatus.UNRESOLVED

    def test_matched_mismatch_resolves_original_resource_inconsistency(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        report = _verify_resource_with_second_comparison(
            monkeypatch,
            ComparisonResult(
                cell_results=(
                    CellResult(
                        cell_id="resource-cell",
                        index=0,
                        status=ExecutionStatus.MISMATCHED,
                        matched=False,
                        match_method=MatchMethod.BY_ID,
                    ),
                ),
                total_cells=1,
                matched_cells=0,
                mismatched_cells=1,
                failed_cells=0,
                match_rate=0.0,
                exact_match=False,
            ),
        )

        resource = next(
            item for item in report.inconsistencies
            if item.category is InconsistencyCategory.RESOURCE
        )
        assert resource.resolution_status is ResolutionStatus.RESOLVED

    @pytest.mark.parametrize(
        ("source", "project_files", "expected_status"),
        (
            ('open("Data/core/Batting.csv")', (), "not_found"),
            (
                'open("Data/core/Batting.csv")',
                ("data/core/Batting.csv", "DATA/core/Batting.csv"),
                "ambiguous",
            ),
            ('open(path)', ("data/core/Batting.csv",), "inconclusive"),
        ),
    )
    def test_non_relocated_resource_does_not_apply_correction(
        self,
        source: str,
        project_files: tuple[str, ...],
        expected_status: str,
    ) -> None:
        cell = CodeCell(id="resource-cell", index=0, source=source)
        doc = _resource_doc((cell,))

        def fail_on_resource(cycle: int, current_cell: CodeCell) -> CodeCell:
            return _resource_failure(current_cell, cycle, "Data/core/Batting.csv")

        fs = FakeFileSystemPort(doc, project_files=project_files)
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort(cell_handler=fail_on_resource)
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path=doc.path,
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.inconsistencies[0].evidence["resource_status"] == expected_status
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED
        assert len(kernel.start_calls) == 1
        assert kernel.executed_calls[0][1].source == source
        assert doc.cells[0].source == source

    def test_unidentified_root_copies_notebook_directory(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        searches = []

        def no_root(notebook_path, project_root=None, environment_file=None):
            searches.append((notebook_path, project_root))
            return ManifestSearchResult(ManifestSearchStatus.INCOMPLETE, detail="No project root")

        monkeypatch.setattr(ManifestConstraintResolver, "find_project_manifest_root", staticmethod(no_root))
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)
        copied_from = []
        hashed = []
        sized = []
        original_copy = fs.create_isolated_copy
        original_hash = fs.compute_directory_sha256
        original_size = fs.validate_workdir_size

        def copy(source_dir, dest_dir=None):
            copied_from.append(source_dir)
            return original_copy(source_dir, dest_dir)

        def hash_source(source_dir):
            hashed.append(source_dir)
            return original_hash(source_dir)

        def size_source(source_dir, limit):
            sized.append(source_dir)
            return original_size(source_dir, limit)

        monkeypatch.setattr(fs, "create_isolated_copy", copy)
        monkeypatch.setattr(fs, "compute_directory_sha256", hash_source)
        monkeypatch.setattr(fs, "validate_workdir_size", size_source)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(
            fs, FakeEnvironmentPort(fs_port=fs), kernel,
            cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader(),
        )
        notebook = str(tmp_path / "notebooks" / "demo.ipynb")
        report = orchestrator.verify_notebook(notebook, RuntimeConfig(), safety_confirmed=True)
        source = str(tmp_path / "notebooks")
        assert report.final_status is ExecutionStatus.MATCHED
        assert searches == [(notebook, None)]
        assert copied_from == sized == [source]
        assert hashed == [source, source]
        assert kernel.start_calls[0][1] == fs.created_copies[0]
        assert fs.active_temp_dirs == set()

    def test_skips_invalid_metadata_without_creating_copy_or_kernel(self) -> None:
        doc = NotebookDoc(
            path="/repo/r_nb.ipynb",
            cells=(CodeCell(id="c1", index=0, source="x <- 1"),),
            metadata={"language_info": {"name": "R", "version": "4.3.1"}},
            sha256="r_nb_sha",
        )
        fs = FakeFileSystemPort(doc)
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/r_nb.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.SKIPPED
        assert report.skip_reason is SkipReason.NON_PYTHON_LANGUAGE
        assert report.notebook_sha256 == "r_nb_sha"
        assert fs.created_copies == []
        assert env.created_venvs == []
        assert kernel.start_calls == []
        assert len(fs.written_reports) == 1

    def test_aborts_without_safety_confirmation(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=False,
        )

        assert report.final_status is ExecutionStatus.ABORTED
        assert report.notebook_sha256 == doc.sha256
        assert fs.created_copies == []
        assert kernel.start_calls == []

    def test_skips_workdir_limit_exceeded_preserving_notebook_sha256(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)

        def fail_workdir_limit(_directory: str, _max_workdir_bytes: int) -> int:
            raise WorkdirLimitError("Working directory too large")

        fs.validate_workdir_size = fail_workdir_limit  # type: ignore[method-assign]
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.SKIPPED
        assert report.skip_reason is SkipReason.WORKDIR_LIMIT_EXCEEDED
        assert report.notebook_sha256 == doc.sha256
        assert len(fs.written_reports) == 1

    def test_corrupt_notebook_records_file_sha256_when_readable(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(
            doc,
            docs_by_path={"/repo/corrupt.ipynb": NotebookReadError("bad json")},
        )
        fs.compute_file_sha256 = lambda _path: "corrupt_file_sha"  # type: ignore[method-assign]
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/corrupt.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.SKIPPED
        assert report.skip_reason is SkipReason.CORRUPT_NOTEBOOK
        assert report.notebook_sha256 == "corrupt_file_sha"
        assert len(fs.written_reports) == 1

    def test_corrupt_notebook_leaves_empty_sha256_when_file_unreadable_or_missing(self) -> None:
        doc = _sample_valid_doc()
        for os_err in (FileNotFoundError("missing"), PermissionError("denied")):
            fs = FakeFileSystemPort(
                doc,
                docs_by_path={"/repo/corrupt.ipynb": NotebookReadError("bad json")},
            )

            def fail_file_hash(_path: str, err: OSError = os_err) -> str:
                raise err

            fs.compute_file_sha256 = fail_file_hash  # type: ignore[method-assign]
            env = FakeEnvironmentPort(fs_port=fs)
            kernel = FakeKernelPort()
            orchestrator = ReproducibilityOrchestrator(
                fs_port=fs,
                env_port=env,
                kernel_port=kernel,
                cell_transformer=IPythonCellTransformer(),
                manifest_text_reader=UTF8ManifestTextReader(),
            )

            report = orchestrator.verify_notebook(
                notebook_path="/repo/corrupt.ipynb",
                config=RuntimeConfig(),
                safety_confirmed=True,
                output_dir="/out",
            )

            assert report.final_status is ExecutionStatus.SKIPPED
            assert report.skip_reason is SkipReason.CORRUPT_NOTEBOOK
            assert report.notebook_sha256 == ""
            assert len(fs.written_reports) == 1

    def test_batch_unhandled_read_error_keeps_empty_notebook_sha256(self) -> None:
        valid_doc = _sample_valid_doc()
        fs = FakeFileSystemPort(
            valid_doc,
            docs_by_path={
                "/repo/01_missing.ipynb": FileNotFoundError("gone"),
                "/repo/02_valid.ipynb": valid_doc,
            },
        )
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        batch = orchestrator.verify_target(
            target_path="/repo",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert batch.total_documents == 2
        assert batch.failed_documents == 1
        assert batch.matched_documents == 1
        assert batch.document_reports[0].final_status is ExecutionStatus.FAILED
        assert batch.document_reports[0].notebook_sha256 == ""
        assert batch.document_reports[1].final_status is ExecutionStatus.MATCHED
        assert batch.document_reports[1].notebook_sha256 == valid_doc.sha256

    def test_minimal_restart_cycle_on_controlled_exception(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)
        env = FakeEnvironmentPort(fs_port=fs)

        def flaky_handler(cycle: int, cell: CodeCell) -> CodeCell:
            if cycle == 1 and cell.index == 1:
                raise KernelExecutionError("transient kernel crash")
            return cell

        kernel = FakeKernelPort(cell_handler=flaky_handler)
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(max_retries=1),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert len(report.cycles) == 2
        assert report.cycles[0].status is ExecutionStatus.FAILED
        assert "transient kernel crash" in (report.cycles[0].error_message or "")
        assert report.cycles[1].status is ExecutionStatus.MATCHED
        assert len(fs.created_copies) == 2
        assert kernel.start_calls[0][1] != kernel.start_calls[1][1]
        assert kernel.shutdown_calls >= 2
        assert fs.active_temp_dirs == set()

    def test_exhausted_timeout_and_unexpected_error_cleanup_in_finally(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)
        env = FakeEnvironmentPort(fs_port=fs)

        def always_timeout(_cycle: int, _cell: CodeCell) -> CodeCell:
            raise TimeoutError("cell timed out")

        kernel_timeout = FakeKernelPort(
            cell_handler=always_timeout,
            shutdown_error=OSError(),
        )
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel_timeout,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(max_retries=1),
            safety_confirmed=True,
            output_dir="/out",
        )
        assert report.final_status is ExecutionStatus.TIMEOUT
        assert len(report.cycles) == 2
        assert fs.active_temp_dirs == set()
        assert len(fs.written_reports) == 1
        shutdown_notes = [note for note in report.notes if "Kernel shutdown failed:" in note]
        assert shutdown_notes == [
            "Kernel shutdown failed: OSError (empty error message) "
            "(same message repeated 2 additional time(s))"
        ]

        # Unexpected non-controlled exception still runs finally cleanup
        fs2 = FakeFileSystemPort(doc)
        env2 = FakeEnvironmentPort(fs_port=fs2)

        def unexpected_boom(_cycle: int, _cell: CodeCell) -> CodeCell:
            raise OSError("unhandled system error")

        kernel_boom = FakeKernelPort(
            cell_handler=unexpected_boom,
            shutdown_error=OSError("secondary shutdown failure"),
        )
        orchestrator2 = ReproducibilityOrchestrator(
            fs_port=fs2,
            env_port=env2,
            kernel_port=kernel_boom,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        with pytest.raises(OSError, match="unhandled system error"):
            orchestrator2.verify_notebook(
                notebook_path="/repo/demo.ipynb",
                config=RuntimeConfig(),
                safety_confirmed=True,
            )
        assert fs2.active_temp_dirs == set()
        assert kernel_boom.shutdown_calls >= 1

    def test_detects_original_directory_integrity_violation(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc, dir_sha256="before_hash")
        env = FakeEnvironmentPort(fs_port=fs)

        def tamper_handler(_cycle: int, cell: CodeCell) -> CodeCell:
            fs.dir_sha256 = "after_tampered_hash"
            return cell

        kernel = FakeKernelPort(cell_handler=tamper_handler)
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.ABORTED
        assert report.exact_match is False
        assert report.initial_sha256 == "before_hash"
        assert report.final_sha256 == "after_tampered_hash"

    def test_batch_continues_after_corrupt_or_failing_document_and_records_config(self) -> None:
        valid_doc = _sample_valid_doc()
        fs = FakeFileSystemPort(
            valid_doc,
            docs_by_path={
                "/repo/01_corrupt.ipynb": NotebookReadError("bad json"),
                "/repo/02_valid.ipynb": valid_doc,
            },
        )
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()
        cfg = RuntimeConfig(max_retries=2, cell_timeout=45.0)
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        batch = orchestrator.verify_target(
            target_path="/repo",
            config=cfg,
            safety_confirmed=True,
            output_dir="/out",
        )

        assert batch.total_documents == 2
        assert batch.skipped_documents == 1
        assert batch.matched_documents == 1
        assert batch.exact_match is False
        assert batch.effective_config == cfg
        assert batch.document_reports[0].skip_reason is SkipReason.CORRUPT_NOTEBOOK
        assert batch.document_reports[1].final_status is ExecutionStatus.MATCHED
        assert batch.document_reports[1].effective_config == cfg
        assert len(fs.written_reports) == 2
        assert len(fs.written_batch_reports) == 1

    def test_orchestrator_selects_non_host_local_interpreter_when_needed(self) -> None:
        doc_313 = NotebookDoc(
            path="/repo/py313.ipynb",
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="print(1)",
                    outputs=(CellOutput(output_type="stream", name="stdout", text="1\n"),),
                ),
            ),
            metadata={"language_info": {"name": "python", "version": "3.13.0"}},
        )
        fs = FakeFileSystemPort(doc_313)
        env = FakeEnvironmentPort(
            host_version=(3, 12, 0),
            fs_port=fs,
            candidates=(
                ("/usr/bin/python3.12", (3, 12, 0)),
                ("/usr/bin/python3.13", (3, 13, 1)),
            ),
        )
        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(fs_port=fs, env_port=env, kernel_port=kernel, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())

        report = orchestrator.verify_notebook(
            notebook_path="/repo/py313.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert env.selected_executables == ["/usr/bin/python3.13"]
 
    def test_environment_provisioning_failure_generates_report_and_cleans_up(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)
        env = FakeEnvironmentPort(fs_port=fs)

        def fail_venv(
            venv_dir: str,
            python_executable: str | None = None,
            network_timeout: float = 15.0,
        ) -> str:
            env.created_venvs.append(venv_dir)
            env.selected_executables.append(python_executable)
            fs.active_temp_dirs.add(venv_dir)
            raise KernelExecutionError("ipykernel_install_network_error")

        env.create_isolated_venv = fail_venv  # type: ignore[method-assign]

        kernel = FakeKernelPort()
        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert report.notebook_sha256 == doc.sha256
        assert report.failed_cells == len(doc.cells)
        assert report.cycles == ()
        assert len(report.inconsistencies) == 1
        assert report.inconsistencies[0].manifestation == "EnvironmentProvisioningError"
        assert report.inconsistencies[0].resolution_status.value == "unresolved"
        assert report.inconsistencies[0].detail is not None
        assert "ipykernel_install_network_error" in report.inconsistencies[0].detail
        assert any(
            "Isolated environment provisioning failed" in note
            and "ipykernel_install_network_error" in note
            for note in report.notes
        )
        assert len(fs.written_reports) == 1
        assert fs.active_temp_dirs == set()
        assert kernel.start_calls == []


class TestEnvAndKernelConsolidation:
    """Verify clean env whitelist and iopub consolidation/truncation rules."""

    def test_kernel_adapter_redirects_all_kernel_standard_streams(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeClient:
            async def start_channels(self) -> None:
                pass

            async def wait_for_ready(self, timeout: float) -> None:
                pass

            def stop_channels(self) -> None:
                pass

        class _FakeManager:
            def __init__(self) -> None:
                self.start_kwargs: dict[str, Any] | None = None

            async def start_kernel(self, **kwargs: Any) -> None:
                self.start_kwargs = kwargs

            def client(self) -> _FakeClient:
                return _FakeClient()

            async def is_alive(self) -> bool:
                return False

            async def cleanup_resources(self) -> None:
                pass

        manager = _FakeManager()
        monkeypatch.setattr(kernel_adapter, "AsyncKernelManager", lambda: manager)
        adapter = JupyterKernelAdapter()

        try:
            adapter.start("python", ".", {"PATH": "path"})
            assert manager.start_kwargs is not None
            assert manager.start_kwargs["cwd"] == "."
            assert manager.start_kwargs["env"] == {"PATH": "path"}
            assert manager.start_kwargs["stdin"] == subprocess.DEVNULL
            assert manager.start_kwargs["stdout"] == subprocess.DEVNULL
            assert manager.start_kwargs["stderr"] == subprocess.DEVNULL
        finally:
            adapter.shutdown()

    def test_build_clean_env_whitelist(self, tmp_path: Any) -> None:
        adapter = LocalEnvironmentAdapter()
        venv_dir = str(tmp_path / "my_venv")
        workdir = str(tmp_path / "my_work")
        clean = adapter.build_clean_env(venv_dir, workdir)

        expected_bin = "Scripts" if os.name == "nt" else "bin"
        assert clean["PATH"].startswith(os.path.join(venv_dir, expected_bin))
        assert clean["VIRTUAL_ENV"] == venv_dir
        assert clean["PIP_REQUIRE_VIRTUALENV"] == "1"
        assert clean["HOME"] == workdir
        assert clean["TEMP"] == workdir
        if os.name == "nt":
            assert "SYSTEMROOT" in clean
            assert clean["USERPROFILE"] == workdir
        assert clean["PYTHONNOUSERSITE"] == "1"

    def test_kernel_adapter_consolidates_iopub_and_truncates_outputs(self) -> None:
        class _FakeClient:
            def __init__(self, msgs: list[dict[str, Any]]) -> None:
                self._msgs = list(msgs)

            def execute(self, source: str, allow_stdin: bool = True) -> str:
                assert allow_stdin is False
                return "msg-1"

            def get_iopub_msg(self, timeout: float = 0.5) -> dict[str, Any]:
                return self._msgs.pop(0)

            def stop_channels(self) -> None:
                pass

        class _FakeManager:
            def is_alive(self) -> bool:
                return True

            def shutdown_kernel(self, now: bool = True) -> None:
                pass

        messages = [
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": "temporary\n"},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "clear_output",
                "content": {"wait": False},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": "part1-"},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": "part2\n"},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "display_data",
                "content": {"data": {"text/plain": "v1"}, "transient": {"display_id": "d1"}},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "update_display_data",
                "content": {"data": {"text/plain": "v2"}, "transient": {"display_id": "d1"}},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "status",
                "content": {"execution_state": "idle"},
            },
        ]

        adapter = JupyterKernelAdapter()
        adapter._km = _FakeManager()  # type: ignore[assignment]
        adapter._kc = _FakeClient(messages)

        res = adapter.execute_cell(
            CodeCell(id="c1", index=0, source="print('hi')"),
            cell_timeout=5.0,
            max_output_bytes=4096,
        )
        assert len(res.outputs) == 2
        assert res.outputs[0] == CellOutput(output_type="stream", name="stdout", text="part1-part2\n")
        assert res.outputs[1] == CellOutput(output_type="display_data", data={"text/plain": "v2"})

        # Verify max_output_bytes truncation
        long_msgs = [
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "stream",
                "content": {"name": "stdout", "text": "A" * 200},
            },
            {
                "parent_header": {"msg_id": "msg-1"},
                "msg_type": "status",
                "content": {"execution_state": "idle"},
            },
        ]
        adapter._kc = _FakeClient(long_msgs)
        truncated_cell = adapter.execute_cell(
            CodeCell(id="c2", index=1, source="print('A'*200)"),
            cell_timeout=5.0,
            max_output_bytes=50,
        )
        assert len(truncated_cell.outputs) == 1
        text_val = truncated_cell.outputs[0].text or ""
        assert len(text_val.encode("utf-8")) <= 50
        assert "truncated" in text_val

    def test_kernel_adapter_requires_both_iopub_idle_and_shell_execute_reply(self) -> None:
        from queue import Empty

        class _SyncChannelClient:
            def __init__(self, iopub_msgs: list[dict[str, Any]], shell_msgs: list[dict[str, Any]]) -> None:
                self._iopub = list(iopub_msgs)
                self._shell = list(shell_msgs)

            def execute(self, source: str, allow_stdin: bool = True) -> str:
                assert allow_stdin is False
                return "req-cur"

            def get_iopub_msg(self, timeout: float = 0.5) -> dict[str, Any]:
                if not self._iopub:
                    raise Empty()
                return self._iopub.pop(0)

            def get_shell_msg(self, timeout: float = 0.5) -> dict[str, Any]:
                if not self._shell:
                    raise Empty()
                return self._shell.pop(0)

            def stop_channels(self) -> None:
                pass

        class _FakeManager:
            def is_alive(self) -> bool:
                return True

            def shutdown_kernel(self, now: bool = True) -> None:
                pass

            def cleanup_resources(self) -> None:
                pass

        # Case 1: stale messages ignored, idle arrives before execute_reply
        adapter = JupyterKernelAdapter()
        adapter._km = _FakeManager()
        adapter._kc = _SyncChannelClient(
            iopub_msgs=[
                {
                    "parent_header": {"msg_id": "req-old"},
                    "msg_type": "stream",
                    "content": {"name": "stdout", "text": "stale\n"},
                },
                {
                    "parent_header": {"msg_id": "req-cur"},
                    "msg_type": "stream",
                    "content": {"name": "stdout", "text": "fresh\n"},
                },
                {
                    "parent_header": {"msg_id": "req-cur"},
                    "msg_type": "status",
                    "content": {"execution_state": "idle"},
                },
            ],
            shell_msgs=[
                {
                    "parent_header": {"msg_id": "req-old"},
                    "msg_type": "execute_reply",
                    "content": {"status": "ok", "execution_count": 99},
                },
                {
                    "parent_header": {"msg_id": "req-cur"},
                    "msg_type": "execute_reply",
                    "content": {"status": "ok", "execution_count": 4},
                },
            ],
        )
        cell = adapter.execute_cell(
            CodeCell(id="c1", index=0, source="print('fresh')"),
            cell_timeout=2.0,
            max_output_bytes=4096,
        )
        assert cell.execution_count == 4
        assert cell.outputs == (CellOutput(output_type="stream", name="stdout", text="fresh\n"),)

        # Case 2: idle arrives without execute_reply -> must time out rather than completing early
        adapter._km = _FakeManager()
        adapter._kc = _SyncChannelClient(
            iopub_msgs=[
                {
                    "parent_header": {"msg_id": "req-cur"},
                    "msg_type": "status",
                    "content": {"execution_state": "idle"},
                },
            ],
            shell_msgs=[],
        )
        with pytest.raises(TimeoutError):
            adapter.execute_cell(
                CodeCell(id="c2", index=1, source="1"),
                cell_timeout=0.15,
                max_output_bytes=4096,
            )

    def test_cleanup_failure_is_reported_without_losing_execution_report(self) -> None:
        doc = _sample_valid_doc()
        fs = FakeFileSystemPort(doc)
        env = FakeEnvironmentPort(fs_port=fs)
        kernel = FakeKernelPort()

        cleanup_calls: list[str] = []

        def fail_cleanup(path: str, delete_retries: int = 3) -> bool:
            cleanup_calls.append(path)
            return False

        fs.cleanup_temp_dir = fail_cleanup  # type: ignore[method-assign]

        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=env,
            kernel_port=kernel,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path="/repo/demo.ipynb",
            config=RuntimeConfig(),
            safety_confirmed=True,
            output_dir="/out",
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert len(fs.written_reports) == 1
        assert len(cleanup_calls) >= 2
        assert any("cleanup" in note.lower() for note in report.notes)
