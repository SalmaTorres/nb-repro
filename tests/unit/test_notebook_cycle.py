"""Tests for a single notebook execution and comparison."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from nb_repro.application import notebook_cycle
from nb_repro.application.notebook_cycle import NotebookCycleExecutor
from nb_repro.domain.models import (
    CellOutput,
    CodeCell,
    ExecutionStatus,
    KernelExecutionError,
    NotebookDoc,
    RuntimeConfig,
)


class RecordingKernel:
    def __init__(self, error: Exception | None = None) -> None:
        self.starts: list[dict[str, object]] = []
        self.calls: list[tuple[CodeCell, float, int]] = []
        self.error = error
        self.shutdown_calls = 0

    def start(self, **kwargs: object) -> None:
        self.starts.append(kwargs)

    def execute_cell(self, cell: CodeCell, cell_timeout: float, max_output_bytes: int) -> CodeCell:
        self.calls.append((cell, cell_timeout, max_output_bytes))
        if self.error is not None:
            raise self.error
        return replace(cell, execution_count=len(self.calls))

    def shutdown(self) -> None:
        self.shutdown_calls += 1


def test_executes_in_order_and_preserves_comparison_parameters_and_durations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter([10.0, 11.0, 11.1, 11.4, 12.0, 12.2, 12.7])
    monkeypatch.setattr(notebook_cycle, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    original_compare = notebook_cycle.compare_notebooks
    comparisons: list[tuple[NotebookDoc, NotebookDoc, float, float]] = []

    def compare(original: NotebookDoc, executed: NotebookDoc, *, rtol: float, atol: float):
        comparisons.append((original, executed, rtol, atol))
        return original_compare(original, executed, rtol=rtol, atol=atol)

    monkeypatch.setattr(notebook_cycle, "compare_notebooks", compare)
    cells = (
        CodeCell(id="b", index=3, source="x = 1"),
        CodeCell(id="a", index=7, source="print(x)"),
    )
    doc = NotebookDoc(path="example.ipynb", cells=cells, metadata={"name": "test"}, sha256="abc")
    config = RuntimeConfig(cell_timeout=5, max_output_bytes=123, rtol=0.02, atol=0.03)
    kernel = RecordingKernel()
    result = NotebookCycleExecutor(kernel).execute(doc, "target", "work", {"X": "1"}, config, 20)

    assert kernel.starts == [{"python_executable": "target", "cwd": "work", "env": {"X": "1"}, "startup_timeout": 5}]
    assert [call[0] for call in kernel.calls] == list(cells)
    assert [(call[1], call[2]) for call in kernel.calls] == [(5, 123), (5, 123)]
    assert comparisons[0][0] is doc
    assert comparisons[0][1].path == doc.path
    assert comparisons[0][1].metadata == doc.metadata
    assert comparisons[0][1].sha256 == doc.sha256
    assert [cell.execution_count for cell in comparisons[0][1].cells] == [1, 2]
    assert comparisons[0][2:] == (0.02, 0.03)
    assert result.exact_match
    assert [item.duration_seconds for item in result.cell_results] == pytest.approx([0.3, 0.5])
    assert kernel.shutdown_calls == 0


def test_empty_notebook_starts_kernel_and_returns_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(notebook_cycle, "time", SimpleNamespace(monotonic=lambda: 1.0))
    kernel = RecordingKernel()
    result = NotebookCycleExecutor(kernel).execute(
        NotebookDoc(), "target", "work", {}, RuntimeConfig(cell_timeout=5), 3.0
    )
    assert kernel.starts[0]["startup_timeout"] == 2.0
    assert kernel.calls == []
    assert result.exact_match and result.total_cells == 0


def test_document_deadline_exhaustion_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter([10.0, 11.0])
    monkeypatch.setattr(notebook_cycle, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    kernel = RecordingKernel()
    doc = NotebookDoc(cells=(CodeCell(id="a", index=0, source="pass"),))
    with pytest.raises(TimeoutError, match="Document execution exceeded doc_timeout"):
        NotebookCycleExecutor(kernel).execute(doc, "target", "work", {}, RuntimeConfig(), 9.0)
    assert kernel.starts[0]["startup_timeout"] == 0.1
    assert kernel.calls == []
    assert kernel.shutdown_calls == 0


@pytest.mark.parametrize("error", [TimeoutError("cell timeout"), KernelExecutionError("kernel failed")])
def test_kernel_errors_propagate_unchanged(error: Exception) -> None:
    kernel = RecordingKernel(error)
    doc = NotebookDoc(cells=(CodeCell(id="a", index=0, source="pass"),))
    import time

    with pytest.raises(type(error)) as raised:
        NotebookCycleExecutor(kernel).execute(
            doc, "target", "work", {}, RuntimeConfig(), time.monotonic() + 30
        )
    assert raised.value is error
    assert kernel.shutdown_calls == 0
