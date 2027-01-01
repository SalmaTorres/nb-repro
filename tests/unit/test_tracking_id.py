"""Unit tests for internal CodeCell.tracking_id assignment, preservation, and serialization."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import nbformat
import pytest

from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.application import notebook_cycle
from nb_repro.application.notebook_cycle import NotebookCycleExecutor
from nb_repro.domain.models import CodeCell, NotebookDoc, RuntimeConfig, new_tracking_id


class _IncompleteIdentityKernel:
    """Kernel double that drops/alters identity fields on execute_cell."""

    def start(self, **kwargs: object) -> None:
        return None

    def execute_cell(self, cell: CodeCell, cell_timeout: float, max_output_bytes: int) -> CodeCell:
        return CodeCell(
            id=None,
            index=999,
            source=cell.source,
            execution_count=1,
            tracking_id=None,
        )

    def shutdown(self) -> None:
        return None


class _FakeAsyncKernelClient:
    """Minimal AsyncKernelClient double emitting idle + execute_reply immediately."""

    def __init__(self) -> None:
        self._msg_id = "msg-1"
        self._sent_idle = False

    def execute(self, code: str, **kwargs: Any) -> str:
        return self._msg_id

    async def get_iopub_msg(self, timeout: float = 0.25) -> dict[str, Any]:
        self._sent_idle = True
        return {
            "parent_header": {"msg_id": self._msg_id},
            "msg_type": "status",
            "content": {"execution_state": "idle"},
        }

    async def get_shell_msg(self, timeout: float = 0.01) -> dict[str, Any]:
        return {
            "parent_header": {"msg_id": self._msg_id},
            "msg_type": "execute_reply",
            "content": {"status": "ok", "execution_count": 3},
        }


class _AliveLifecycle:
    def is_alive(self) -> bool:
        return True

    def start(self, **kwargs: Any) -> str:
        return "conn.json"

    def shutdown(self) -> None:
        return None


def _write_nb(path: Path, cells: list[Any], *, nbformat_minor: int = 5) -> None:
    nb = nbformat.v4.new_notebook()
    nb.nbformat_minor = nbformat_minor
    nb.cells = cells
    path.write_text(nbformat.writes(nb), encoding="utf-8")


def test_read_notebook_assigns_distinct_tracking_ids_independent_of_cell_id(
    tmp_path: Path,
) -> None:
    c1 = nbformat.v4.new_code_cell("x = 1", id="explicit-id-1")
    c2 = nbformat.v4.new_code_cell("x = 1", id="explicit-id-2")
    nb_path = tmp_path / "with_ids.ipynb"
    _write_nb(nb_path, [c1, c2])

    doc = FsAdapter().read_notebook(str(nb_path))
    t1, t2 = doc.cells[0].tracking_id, doc.cells[1].tracking_id

    assert t1 is not None and t2 is not None
    assert t1 != t2
    assert t1 != doc.cells[0].id
    assert t2 != doc.cells[1].id


def test_read_notebook_assigns_tracking_ids_without_cell_id(tmp_path: Path) -> None:
    nb = nbformat.v4.new_notebook()
    nb.nbformat_minor = 2
    nb.cells = [
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "a = 1"},
        {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": "a = 1"},
    ]
    nb_path = tmp_path / "no_ids.ipynb"
    nb_path.write_text(json.dumps(nb), encoding="utf-8")

    doc = FsAdapter().read_notebook(str(nb_path))

    assert doc.cells[0].id is None
    assert doc.cells[1].id is None
    assert doc.cells[0].tracking_id is not None
    assert doc.cells[1].tracking_id is not None
    assert doc.cells[0].tracking_id != doc.cells[1].tracking_id


def test_replace_preserves_tracking_id() -> None:
    tid = new_tracking_id()
    cell = CodeCell(id=None, index=0, source="open('old.csv')", tracking_id=tid)
    updated = replace(cell, source="open('data/old.csv')")

    assert updated.tracking_id == tid
    assert updated.source == "open('data/old.csv')"


def test_kernel_adapter_execute_cell_preserves_tracking_id() -> None:
    adapter = JupyterKernelAdapter(lifecycle=_AliveLifecycle())
    adapter._kc = _FakeAsyncKernelClient()
    tid = new_tracking_id()
    cell = CodeCell(id="c0", index=0, source="1 + 1", tracking_id=tid)

    try:
        executed = adapter.execute_cell(cell, cell_timeout=5.0, max_output_bytes=1024)
    finally:
        adapter.shutdown()

    assert executed.tracking_id == tid
    assert executed.id == "c0"
    assert executed.index == 0
    assert executed.execution_count == 3


def test_notebook_cycle_restores_original_identity_when_kernel_drops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[NotebookDoc] = []
    original_compare = notebook_cycle.compare_notebooks

    def spy_compare(original: NotebookDoc, executed: NotebookDoc, *, rtol: float, atol: float):
        captured.append(executed)
        return original_compare(original, executed, rtol=rtol, atol=atol)

    monkeypatch.setattr(notebook_cycle, "compare_notebooks", spy_compare)
    tid = new_tracking_id()
    cell = CodeCell(id="orig-id", index=2, source="pass", tracking_id=tid)
    doc = NotebookDoc(path="nb.ipynb", cells=(cell,))

    result = NotebookCycleExecutor(_IncompleteIdentityKernel()).execute(
        doc, "py", "work", {}, RuntimeConfig(cell_timeout=5.0), time.monotonic() + 30.0
    )

    assert len(captured) == 1
    exec_cell = captured[0].cells[0]
    assert exec_cell.id == "orig-id"
    assert exec_cell.index == 2
    assert exec_cell.tracking_id == tid
    assert result.exact_match


def test_serialization_excludes_tracking_id() -> None:
    tid = new_tracking_id()
    cell = CodeCell(id="c0", index=0, source="x = 1", tracking_id=tid)
    doc = NotebookDoc(path="nb.ipynb", cells=(cell,))

    assert "tracking_id" not in cell.to_dict()
    assert "tracking_id" not in json.loads(cell.to_json())
    doc_dict = doc.to_dict()
    assert "tracking_id" not in doc_dict["cells"][0]
    assert "tracking_id" not in doc_dict["all_cells"][0]
    assert "tracking_id" not in doc.to_json()


def test_backward_compatibility_for_constructors_and_validation() -> None:
    cell = CodeCell(id="c0", index=0, source="pass")
    assert cell.tracking_id is None

    from_dict = CodeCell.from_dict({"id": "c0", "index": 0, "source": "pass"})
    assert from_dict.tracking_id is None

    with pytest.raises(ValueError, match="tracking_id"):
        CodeCell(id="c0", index=0, source="pass", tracking_id="   ")
