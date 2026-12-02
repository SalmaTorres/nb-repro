"""Application orchestrator implementing the Increment 1 reproducibility state machine."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from nb_repro.domain.comparator import ComparisonResult, compare_notebooks
from nb_repro.domain.interpreter_selector import validate_notebook
from nb_repro.domain.models import (
    CodeCell,
    CycleRecord,
    DocumentReport,
    ExecutionStatus,
    KernelExecutionError,
    NotebookDoc,
    RuntimeConfig,
)
from nb_repro.domain.ports import (
    EnvironmentPort,
    FileSystemPort,
    KernelPort,
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ReproducibilityOrchestrator:
    """Coordinates metadata validation, isolated execution, restart cycle, comparison, and cleanup."""

    def __init__(
        self,
        fs_port: FileSystemPort,
        env_port: EnvironmentPort,
        kernel_port: KernelPort,
    ) -> None:
        self._fs_port = fs_port
        self._env_port = env_port
        self._kernel_port = kernel_port

    def _emit_report(self, report: DocumentReport, output_dir: str | None) -> None:
        if output_dir is not None:
            self._fs_port.write_report(report, output_dir)

    def verify_notebook(
        self,
        notebook_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
    ) -> DocumentReport:
        """Execute the Increment 1 reproducibility verification state machine."""
        doc_started_at = _utc_now_iso()
        source_dir = str(Path(notebook_path).parent)
        doc = self._fs_port.read_notebook(notebook_path)
        host_version = self._env_port.get_host_python_version()
        validation = validate_notebook(doc, host_version=host_version)
        initial_sha256 = self._fs_port.compute_directory_sha256(source_dir)

        if not validation.is_valid:
            final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=safety_confirmed,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=ExecutionStatus.SKIPPED,
                skip_reason=validation.skip_reason,
                total_cells=len(doc.cells),
                matched_cells=0,
                mismatched_cells=0,
                failed_cells=0,
                match_rate=0.0,
                exact_match=False,
                cycles=(),
                notes=(validation.detail,) if validation.detail else (),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
            )
            self._emit_report(report, output_dir)
            return report

        if not safety_confirmed:
            final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=False,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=ExecutionStatus.ABORTED,
                total_cells=len(doc.cells),
                notes=("Execution aborted: explicit safety confirmation is required.",),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
            )
            self._emit_report(report, output_dir)
            return report

        self._fs_port.validate_workdir_size(source_dir, config.max_workdir_bytes)
        interpreters = self._env_port.discover_python_interpreters(
            validation.detected_python_version
        )
        selected_python = interpreters[0] if interpreters else None

        cycles: list[CycleRecord] = []
        last_comparison: ComparisonResult | None = None
        temp_dirs: list[str] = []
        cleaned_dirs: set[str] = set()
        venv_dir: str | None = None
        venv_python: str | None = None
        max_cycles = 1 + config.max_retries

        try:
            for attempt in range(1, max_cycles + 1):
                workdir = self._fs_port.create_isolated_copy(source_dir)
                temp_dirs.append(workdir)

                if venv_dir is None or venv_python is None:
                    venv_dir = f"{workdir}_venv"
                    temp_dirs.append(venv_dir)
                    venv_python = self._env_port.create_isolated_venv(
                        venv_dir,
                        python_executable=selected_python,
                    )

                clean_env = self._env_port.build_clean_env(venv_dir, workdir)
                cycle_started_at = _utc_now_iso()
                started = time.monotonic()
                should_retry_after_cleanup = False

                try:
                    self._kernel_port.start(
                        python_executable=venv_python,
                        cwd=workdir,
                        env=clean_env,
                        startup_timeout=min(config.cell_timeout, config.doc_timeout),
                    )
                    doc_deadline = time.monotonic() + config.doc_timeout
                    executed_cells: list[CodeCell] = []

                    for cell in doc.cells:
                        remaining_doc = doc_deadline - time.monotonic()
                        if remaining_doc <= 0:
                            raise TimeoutError("Document execution exceeded doc_timeout.")
                        cell_timeout = min(config.cell_timeout, remaining_doc)
                        executed_cell = self._kernel_port.execute_cell(
                            cell,
                            cell_timeout=cell_timeout,
                            max_output_bytes=config.max_output_bytes,
                        )
                        executed_cells.append(executed_cell)

                    executed_doc = NotebookDoc(
                        path=doc.path,
                        cells=tuple(executed_cells),
                        metadata=doc.metadata,
                        nbformat=doc.nbformat,
                        nbformat_minor=doc.nbformat_minor,
                        sha256=doc.sha256,
                    )
                    comparison = compare_notebooks(doc, executed_doc)
                    last_comparison = comparison
                    duration = time.monotonic() - started
                    cycle_finished_at = _utc_now_iso()

                    if comparison.exact_match:
                        cycle_status = ExecutionStatus.MATCHED
                        cycle_err = None
                    elif comparison.failed_cells > 0:
                        cycle_status = ExecutionStatus.FAILED
                        failed_msgs = [
                            r.error_message
                            for r in comparison.cell_results
                            if r.status is ExecutionStatus.FAILED and r.error_message
                        ]
                        cycle_err = "; ".join(failed_msgs) if failed_msgs else None
                        should_retry_after_cleanup = attempt < max_cycles
                    else:
                        cycle_status = ExecutionStatus.MISMATCHED
                        cycle_err = None

                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=cycle_status,
                            cell_results=comparison.cell_results,
                            matched_cells=comparison.matched_cells,
                            total_cells=comparison.total_cells,
                            duration_seconds=duration,
                            error_message=cycle_err,
                            started_at=cycle_started_at,
                            finished_at=cycle_finished_at,
                        )
                    )
                    if not should_retry_after_cleanup:
                        break

                except TimeoutError as exc:
                    duration = time.monotonic() - started
                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=ExecutionStatus.TIMEOUT,
                            total_cells=len(doc.cells),
                            duration_seconds=duration,
                            error_message=str(exc),
                            started_at=cycle_started_at,
                            finished_at=_utc_now_iso(),
                        )
                    )
                except KernelExecutionError as exc:
                    duration = time.monotonic() - started
                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=ExecutionStatus.FAILED,
                            total_cells=len(doc.cells),
                            duration_seconds=duration,
                            error_message=str(exc),
                            started_at=cycle_started_at,
                            finished_at=_utc_now_iso(),
                        )
                    )
                finally:
                    try:
                        self._kernel_port.shutdown()
                    except Exception:  # noqa: BLE001
                        pass

                # Clean dirty copy before attempting minimal kernel restart cycle
                if workdir not in cleaned_dirs:
                    self._fs_port.cleanup_temp_dir(workdir, delete_retries=config.delete_retries)
                    cleaned_dirs.add(workdir)
        finally:
            try:
                self._kernel_port.shutdown()
            except Exception:  # noqa: BLE001
                pass
            for temp_dir in reversed(temp_dirs):
                if temp_dir not in cleaned_dirs:
                    try:
                        self._fs_port.cleanup_temp_dir(
                            temp_dir,
                            delete_retries=config.delete_retries,
                        )
                        cleaned_dirs.add(temp_dir)
                    except Exception:  # noqa: BLE001
                        pass

        final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
        notes: list[str] = []
        integrity_ok = final_sha256 == initial_sha256
        if not integrity_ok:
            notes.append(
                "Integrity check failed: original directory SHA-256 changed during execution."
            )

        if last_comparison is None:
            last_status = cycles[-1].status if cycles else ExecutionStatus.FAILED
            if not integrity_ok:
                last_status = ExecutionStatus.ABORTED
            notes.append("Execution failed or timed out across all cycles.")
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=safety_confirmed,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=last_status,
                total_cells=len(doc.cells),
                failed_cells=len(doc.cells),
                match_rate=0.0,
                exact_match=False,
                cycles=tuple(cycles),
                notes=tuple(notes),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
            )
            self._emit_report(report, output_dir)
            return report

        if not integrity_ok:
            final_status = ExecutionStatus.ABORTED
            exact_match = False
        elif last_comparison.exact_match:
            final_status = ExecutionStatus.MATCHED
            exact_match = True
        elif last_comparison.failed_cells > 0:
            final_status = ExecutionStatus.FAILED
            exact_match = False
        else:
            final_status = ExecutionStatus.MISMATCHED
            exact_match = False

        report = DocumentReport(
            document_path=notebook_path,
            safety_confirmed=safety_confirmed,
            initial_sha256=initial_sha256,
            final_sha256=final_sha256,
            final_status=final_status,
            total_cells=last_comparison.total_cells,
            matched_cells=last_comparison.matched_cells,
            mismatched_cells=last_comparison.mismatched_cells,
            failed_cells=last_comparison.failed_cells,
            match_rate=last_comparison.match_rate,
            exact_match=exact_match,
            cycles=tuple(cycles),
            notes=tuple(notes),
            started_at=doc_started_at,
            finished_at=_utc_now_iso(),
        )
        self._emit_report(report, output_dir)
        return report
