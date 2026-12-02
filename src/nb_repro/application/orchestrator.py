"""Application orchestrator implementing the primary reproducibility port."""

from __future__ import annotations

import time

from nb_repro.domain.comparator import compare_notebooks
from nb_repro.domain.interpreter_selector import validate_notebook
from nb_repro.domain.models import (
    CycleRecord,
    DocumentReport,
    ExecutionStatus,
    RuntimeConfig,
)
from nb_repro.domain.ports import (
    EnvironmentPort,
    FileSystemPort,
    KernelExecutorPort,
)


class ReproducibilityOrchestrator:
    """Coordinates notebook pre-validation, execution cycles, and comparison."""

    def __init__(
        self,
        fs_port: FileSystemPort,
        env_port: EnvironmentPort,
        kernel_executor: KernelExecutorPort,
    ) -> None:
        self._fs_port = fs_port
        self._env_port = env_port
        self._kernel_executor = kernel_executor

    def _persist_if_requested(self, report: DocumentReport, output_dir: str | None) -> None:
        if output_dir is not None:
            self._fs_port.write_report(report, output_dir)

    def verify_notebook(
        self,
        notebook_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
    ) -> DocumentReport:
        """Execute pre-validation and reproducibility verification for a notebook."""
        initial_sha256 = self._fs_port.compute_file_sha256(notebook_path)
        doc = self._fs_port.read_notebook(notebook_path)
        host_version = self._env_port.get_host_python_version()
        validation = validate_notebook(doc, host_version=host_version)

        if not validation.is_valid:
            final_sha256 = self._fs_port.compute_file_sha256(notebook_path)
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
            )
            self._persist_if_requested(report, output_dir)
            return report

        if not safety_confirmed:
            final_sha256 = self._fs_port.compute_file_sha256(notebook_path)
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=False,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=ExecutionStatus.ABORTED,
                total_cells=len(doc.cells),
                notes=("Execution aborted: explicit safety confirmation is required.",),
            )
            self._persist_if_requested(report, output_dir)
            return report

        cycles: list[CycleRecord] = []
        last_comparison = None

        for attempt in range(1, config.max_retries + 2):
            started = time.monotonic()
            try:
                executed_doc = self._kernel_executor.execute_notebook(doc, config)
            except TimeoutError as exc:
                duration = time.monotonic() - started
                cycles.append(
                    CycleRecord(
                        cycle_number=attempt,
                        status=ExecutionStatus.TIMEOUT,
                        total_cells=len(doc.cells),
                        duration_seconds=duration,
                        error_message=str(exc),
                    )
                )
                continue
            except Exception as exc:  # noqa: BLE001
                duration = time.monotonic() - started
                cycles.append(
                    CycleRecord(
                        cycle_number=attempt,
                        status=ExecutionStatus.FAILED,
                        total_cells=len(doc.cells),
                        duration_seconds=duration,
                        error_message=str(exc),
                    )
                )
                continue

            comparison = compare_notebooks(doc, executed_doc)
            last_comparison = comparison
            duration = time.monotonic() - started

            if comparison.exact_match:
                cycle_status = ExecutionStatus.MATCHED
            elif comparison.failed_cells > 0:
                cycle_status = ExecutionStatus.FAILED
            else:
                cycle_status = ExecutionStatus.MISMATCHED

            cycles.append(
                CycleRecord(
                    cycle_number=attempt,
                    status=cycle_status,
                    cell_results=comparison.cell_results,
                    matched_cells=comparison.matched_cells,
                    total_cells=comparison.total_cells,
                    duration_seconds=duration,
                )
            )

            if comparison.exact_match:
                break

        final_sha256 = self._fs_port.compute_file_sha256(notebook_path)

        if last_comparison is None:
            last_status = cycles[-1].status if cycles else ExecutionStatus.FAILED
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
                notes=("All execution cycles failed or timed out.",),
            )
            self._persist_if_requested(report, output_dir)
            return report

        final_status = (
            ExecutionStatus.MATCHED
            if last_comparison.exact_match
            else (
                ExecutionStatus.FAILED
                if last_comparison.failed_cells > 0
                else ExecutionStatus.MISMATCHED
            )
        )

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
            exact_match=last_comparison.exact_match,
            cycles=tuple(cycles),
        )
        self._persist_if_requested(report, output_dir)
        return report
