"""Jupyter kernel execution secondary adapter using jupyter_client."""

from __future__ import annotations

import time
from queue import Empty
from typing import Any

from jupyter_client import KernelManager

from nb_repro.domain.models import CellOutput, CodeCell, NotebookDoc, RuntimeConfig


def _iopub_msg_to_output(msg_type: str, content: dict[str, Any]) -> CellOutput | None:
    if msg_type == "stream":
        return CellOutput(
            output_type="stream",
            name=content.get("name"),
            text=content.get("text", ""),
        )
    if msg_type == "execute_result":
        return CellOutput(
            output_type="execute_result",
            data=dict(content.get("data", {})),
        )
    if msg_type == "display_data":
        return CellOutput(
            output_type="display_data",
            data=dict(content.get("data", {})),
        )
    if msg_type == "error":
        return CellOutput(
            output_type="error",
            ename=content.get("ename"),
            evalue=content.get("evalue"),
            traceback=tuple(content.get("traceback", ())),
        )
    return None


class JupyterKernelAdapter:
    """Executes notebook code cells in a fresh isolated Jupyter kernel."""

    def execute_notebook(self, notebook: NotebookDoc, config: RuntimeConfig) -> NotebookDoc:
        """Run every code cell sequentially and return an executed NotebookDoc."""
        kernel_name = str(notebook.kernelspec.get("name", "python3"))
        km = KernelManager(kernel_name=kernel_name)
        km.start_kernel()
        kc = km.client()
        kc.start_channels()

        executed_cells: list[CodeCell] = []
        doc_deadline = time.monotonic() + config.doc_timeout
        total_output_bytes = 0

        try:
            kc.wait_for_ready(timeout=config.cell_timeout)
            for cell in notebook.cells:
                remaining_doc = doc_deadline - time.monotonic()
                if remaining_doc <= 0:
                    raise TimeoutError("Document execution exceeded doc_timeout.")

                cell_timeout = min(config.cell_timeout, remaining_doc)
                msg_id = kc.execute(cell.source)
                outputs: list[CellOutput] = []
                execution_count: int | None = cell.execution_count
                cell_deadline = time.monotonic() + cell_timeout

                while True:
                    remaining_cell = cell_deadline - time.monotonic()
                    if remaining_cell <= 0:
                        raise TimeoutError(f"Cell index {cell.index} exceeded cell_timeout.")

                    try:
                        msg = kc.get_iopub_msg(timeout=min(remaining_cell, 1.0))
                    except Empty:
                        continue

                    if msg.get("parent_header", {}).get("msg_id") != msg_id:
                        continue

                    msg_type = msg.get("msg_type", "")
                    content = msg.get("content", {})

                    if msg_type == "execute_input":
                        execution_count = content.get("execution_count", execution_count)
                    elif msg_type == "status" and content.get("execution_state") == "idle":
                        break
                    else:
                        mapped = _iopub_msg_to_output(msg_type, content)
                        if mapped is not None:
                            total_output_bytes += len(str(mapped).encode("utf-8"))
                            if total_output_bytes > config.max_output_bytes:
                                raise RuntimeError("Executed notebook exceeded max_output_bytes.")
                            outputs.append(mapped)

                executed_cells.append(
                    CodeCell(
                        id=cell.id,
                        index=cell.index,
                        source=cell.source,
                        execution_count=execution_count,
                        outputs=tuple(outputs),
                    )
                )
        finally:
            kc.stop_channels()
            km.shutdown_kernel(now=True)

        return NotebookDoc(
            path=notebook.path,
            cells=tuple(executed_cells),
            metadata=notebook.metadata,
            nbformat=notebook.nbformat,
            nbformat_minor=notebook.nbformat_minor,
            sha256=notebook.sha256,
        )
