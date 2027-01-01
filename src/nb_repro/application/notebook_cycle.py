"""Execute and compare one notebook cycle using the kernel port."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace

from nb_repro.domain.comparator import ComparisonResult, compare_notebooks
from nb_repro.domain.models import CodeCell, NotebookDoc, RuntimeConfig
from nb_repro.domain.ports import KernelPort


class NotebookCycleExecutor:
    """Run one cycle. The caller owns kernel shutdown and retry decisions."""

    def __init__(self, kernel: KernelPort) -> None:
        self._kernel = kernel

    def execute(
        self,
        doc: NotebookDoc,
        venv_python: str,
        workdir: str,
        env: Mapping[str, str],
        config: RuntimeConfig,
        doc_deadline: float,
        reference_doc: NotebookDoc | None = None,
    ) -> ComparisonResult:
        """Start the kernel, execute cells in order and compare with the reference."""
        remaining_before_start = max(0.1, doc_deadline - time.monotonic())
        self._kernel.start(
            python_executable=venv_python,
            cwd=workdir,
            env=env,
            startup_timeout=min(config.cell_timeout, remaining_before_start),
        )
        executed_cells: list[CodeCell] = []
        cell_durations: dict[tuple[str | None, int], float] = {}

        for cell in doc.cells:
            remaining_doc = doc_deadline - time.monotonic()
            if remaining_doc <= 0:
                raise TimeoutError("Document execution exceeded doc_timeout.")
            cell_timeout = min(config.cell_timeout, remaining_doc)
            cell_started = time.monotonic()
            executed_cell = self._kernel.execute_cell(
                cell,
                cell_timeout=cell_timeout,
                max_output_bytes=config.max_output_bytes,
            )
            if (
                executed_cell.id != cell.id
                or executed_cell.index != cell.index
                or executed_cell.tracking_id != cell.tracking_id
            ):
                executed_cell = replace(
                    executed_cell,
                    id=cell.id,
                    index=cell.index,
                    tracking_id=cell.tracking_id,
                )
            cell_durations[(executed_cell.id, executed_cell.index)] = (
                time.monotonic() - cell_started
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
        comparison_baseline = reference_doc if reference_doc is not None else doc
        comparison = compare_notebooks(
            comparison_baseline, executed_doc, rtol=config.rtol, atol=config.atol
        )
        timed_results = tuple(
            replace(
                result,
                duration_seconds=cell_durations.get(
                    (result.cell_id, result.index), result.duration_seconds
                ),
            )
            for result in comparison.cell_results
        )
        return replace(comparison, cell_results=timed_results)
