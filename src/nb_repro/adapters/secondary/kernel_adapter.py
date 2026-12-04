"""Jupyter kernel execution adapter using AsyncKernelManager and psutil."""

from __future__ import annotations

import asyncio
import gc
import inspect
import subprocess
import sys
import time
from collections.abc import Mapping
from queue import Empty
from typing import Any

import psutil
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpec

from nb_repro.domain.models import (
    CellOutput,
    CodeCell,
    KernelExecutionError,
)

_TRUNCATION_MARKER = "\n...[output truncated]"


def _new_controlled_event_loop() -> asyncio.AbstractEventLoop:
    """Create a dedicated event loop that avoids unclosed ProactorEventLoop handles on Windows."""
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy().new_event_loop()
    return asyncio.new_event_loop()


def _truncate_utf8(text: str, budget_bytes: int) -> str:
    if budget_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= budget_bytes:
        return text
    marker_bytes = _TRUNCATION_MARKER.encode("utf-8")
    if budget_bytes <= len(marker_bytes):
        return encoded[:budget_bytes].decode("utf-8", errors="ignore")
    sliced = encoded[: budget_bytes - len(marker_bytes)].decode("utf-8", errors="ignore")
    return sliced + _TRUNCATION_MARKER


def _estimate_output_bytes(output: CellOutput) -> int:
    total = 0
    if output.text is not None:
        total += len(output.text.encode("utf-8"))
    for key, val in output.data.items():
        total += len(str(key).encode("utf-8")) + len(str(val).encode("utf-8"))
    if output.ename:
        total += len(output.ename.encode("utf-8"))
    if output.evalue:
        total += len(output.evalue.encode("utf-8"))
    for line in output.traceback:
        total += len(line.encode("utf-8"))
    return total


def _truncate_output(output: CellOutput, remaining_bytes: int) -> CellOutput:
    if output.output_type == "stream":
        return CellOutput(
            output_type="stream",
            name=output.name,
            text=_truncate_utf8(output.text or "", remaining_bytes),
        )
    if output.output_type in ("execute_result", "display_data"):
        truncated_data: dict[str, Any] = {}
        budget = remaining_bytes
        for mime, val in output.data.items():
            if budget <= 0:
                break
            val_str = str(val)
            if len(val_str.encode("utf-8")) <= budget:
                truncated_data[mime] = val
                budget -= len(val_str.encode("utf-8"))
            else:
                truncated_data[mime] = _truncate_utf8(val_str, budget)
                budget = 0
        return CellOutput(
            output_type=output.output_type,
            data=truncated_data,
            metadata=output.metadata,
            execution_count=output.execution_count,
        )
    if output.output_type == "error":
        return CellOutput(
            output_type="error",
            ename=output.ename,
            evalue=_truncate_utf8(output.evalue or "", remaining_bytes),
            traceback=(),
        )
    return output


def _collect_process_tree(pid: int) -> list[psutil.Process]:
    """Snapshot a process and its recursive descendants before termination."""
    try:
        parent = psutil.Process(pid)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return []

    try:
        children = parent.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []

    return [*children, parent]


def _kill_process_tree(pid: int, extra_targets: list[psutil.Process] | None = None) -> None:
    """Recursively terminate and kill a kernel process and all of its descendants."""
    targets: list[psutil.Process] = []
    seen_pids: set[int] = set()
    for proc in _collect_process_tree(pid) + (extra_targets or []):
        if proc.pid not in seen_pids:
            seen_pids.add(proc.pid)
            targets.append(proc)

    if not targets:
        return

    for proc in targets:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(targets, timeout=1.0)
    for proc in alive:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if alive:
        psutil.wait_procs(alive, timeout=1.0)


class JupyterKernelAdapter:
    """Manages an isolated jupyter_client AsyncKernelManager over a venv Python interpreter."""

    def __init__(self) -> None:
        self._km: Any = None
        self._kc: Any = None
        self._kernel_pid: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _run_coro(self, maybe_coro: Any) -> Any:
        if not inspect.isawaitable(maybe_coro):
            return maybe_coro
        if self._loop is None or self._loop.is_closed():
            self._loop = _new_controlled_event_loop()
        return self._loop.run_until_complete(maybe_coro)

    def _is_kernel_alive(self) -> bool:
        if self._km is None:
            return False
        return bool(self._run_coro(self._km.is_alive()))

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> None:
        """Start an isolated kernel with null stdin, sanitized env, and controlled event loop."""
        self.shutdown()

        self._loop = _new_controlled_event_loop()
        km = AsyncKernelManager()
        km._kernel_spec = KernelSpec(  # noqa: SLF001
            argv=[python_executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="nb-repro-isolated",
            language="python",
        )

        try:
            self._run_coro(
                km.start_kernel(
                    cwd=cwd,
                    env=dict(env),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
            self._km = km
            self._kernel_pid = self._extract_pid(km)

            kc = km.client()
            self._kc = kc
            self._run_coro(kc.start_channels())
            self._run_coro(kc.wait_for_ready(timeout=startup_timeout))
        except TimeoutError:
            self.shutdown()
            raise
        except RuntimeError as exc:
            self.shutdown()
            if "didn't respond" in str(exc).lower():
                raise TimeoutError(f"Kernel startup timed out: {exc}") from exc
            raise KernelExecutionError(f"Kernel failed to start: {exc}") from exc
        except Exception as exc:
            self.shutdown()
            raise KernelExecutionError(f"Kernel startup error: {exc}") from exc

    def _poll_channel_msg(self, getter: Any, timeout: float) -> dict[str, Any]:
        return self._run_coro(getter(timeout=timeout))

    def execute_cell(
        self,
        cell: CodeCell,
        cell_timeout: float,
        max_output_bytes: int,
    ) -> CodeCell:
        """Execute a single cell requiring both shell execute_reply and iopub status: idle."""
        if self._km is None or self._kc is None:
            raise KernelExecutionError("Kernel is not started.")

        msg_id = self._kc.execute(cell.source, allow_stdin=False)
        outputs: list[CellOutput] = []
        display_positions: dict[str, int] = {}
        pending_clear = False
        execution_count = cell.execution_count
        total_bytes = 0
        truncated = False
        deadline = time.monotonic() + cell_timeout

        has_shell_channel = hasattr(self._kc, "get_shell_msg")
        iopub_idle = False
        shell_reply_received = not has_shell_channel

        def _apply_pending_clear() -> None:
            nonlocal pending_clear, total_bytes
            if pending_clear:
                outputs.clear()
                display_positions.clear()
                total_bytes = 0
                pending_clear = False

        def _append_bounded(new_out: CellOutput, display_id: str | None = None) -> None:
            nonlocal total_bytes, truncated
            if truncated:
                return
            _apply_pending_clear()

            if new_out.output_type == "stream" and outputs:
                last = outputs[-1]
                if last.output_type == "stream" and last.name == new_out.name:
                    merged_text = (last.text or "") + (new_out.text or "")
                    added_bytes = len((new_out.text or "").encode("utf-8"))
                    if total_bytes + added_bytes > max_output_bytes:
                        prev_bytes = len((last.text or "").encode("utf-8"))
                        budget = max(0, max_output_bytes - (total_bytes - prev_bytes))
                        outputs[-1] = CellOutput(
                            output_type="stream",
                            name=last.name,
                            text=_truncate_utf8(merged_text, budget),
                        )
                        total_bytes = max_output_bytes
                        truncated = True
                    else:
                        outputs[-1] = CellOutput(
                            output_type="stream",
                            name=last.name,
                            text=merged_text,
                        )
                        total_bytes += added_bytes
                    return

            out_bytes = _estimate_output_bytes(new_out)
            if total_bytes + out_bytes > max_output_bytes:
                remaining = max(0, max_output_bytes - total_bytes)
                outputs.append(_truncate_output(new_out, remaining))
                total_bytes = max_output_bytes
                truncated = True
            else:
                outputs.append(new_out)
                total_bytes += out_bytes

            if display_id:
                display_positions[display_id] = len(outputs) - 1

        def _try_drain_shell(poll_timeout: float) -> None:
            nonlocal shell_reply_received, execution_count
            if shell_reply_received or not has_shell_channel:
                return
            try:
                shell_msg = self._poll_channel_msg(self._kc.get_shell_msg, poll_timeout)
            except (Empty, asyncio.TimeoutError, TimeoutError):
                return
            if shell_msg.get("parent_header", {}).get("msg_id") != msg_id:
                return
            if shell_msg.get("msg_type") != "execute_reply":
                return

            shell_content = shell_msg.get("content", {})
            if shell_content.get("execution_count") is not None:
                execution_count = shell_content.get("execution_count")
            if shell_content.get("status") == "error" and not any(
                o.output_type == "error" for o in outputs
            ):
                _append_bounded(
                    CellOutput(
                        output_type="error",
                        ename=shell_content.get("ename"),
                        evalue=shell_content.get("evalue"),
                        traceback=tuple(shell_content.get("traceback", ())),
                    )
                )
            shell_reply_received = True

        while not (iopub_idle and shell_reply_received):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.shutdown()
                raise TimeoutError(
                    f"Cell index {cell.index} exceeded cell_timeout ({cell_timeout}s)."
                )

            if not iopub_idle:
                try:
                    msg = self._poll_channel_msg(
                        self._kc.get_iopub_msg,
                        min(remaining, 0.25),
                    )
                except (Empty, asyncio.TimeoutError, TimeoutError):
                    if not self._is_kernel_alive():
                        self.shutdown()
                        raise KernelExecutionError(
                            f"Kernel died unexpectedly while executing cell index {cell.index}."
                        )
                    _try_drain_shell(0.01)
                    continue

                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue

                msg_type = msg.get("msg_type", "")
                content = msg.get("content", {})

                if msg_type == "status" and content.get("execution_state") == "idle":
                    iopub_idle = True
                    _try_drain_shell(0.01)
                    continue
                if msg_type == "execute_input":
                    execution_count = content.get("execution_count", execution_count)
                    continue
                if msg_type == "clear_output":
                    if content.get("wait", False):
                        pending_clear = True
                    else:
                        outputs.clear()
                        display_positions.clear()
                        total_bytes = 0
                        pending_clear = False
                        truncated = False
                    continue
                if msg_type == "stream":
                    _append_bounded(
                        CellOutput(
                            output_type="stream",
                            name=content.get("name"),
                            text=content.get("text", ""),
                        )
                    )
                elif msg_type == "execute_result":
                    execution_count = content.get("execution_count", execution_count)
                    display_id = content.get("transient", {}).get("display_id")
                    _append_bounded(
                        CellOutput(
                            output_type="execute_result",
                            data=dict(content.get("data", {})),
                            metadata=dict(content.get("metadata", {})),
                            execution_count=content.get("execution_count"),
                        ),
                        display_id=display_id,
                    )
                elif msg_type == "display_data":
                    display_id = content.get("transient", {}).get("display_id")
                    _append_bounded(
                        CellOutput(
                            output_type="display_data",
                            data=dict(content.get("data", {})),
                            metadata=dict(content.get("metadata", {})),
                        ),
                        display_id=display_id,
                    )
                elif msg_type == "update_display_data":
                    display_id = content.get("transient", {}).get("display_id")
                    if display_id and display_id in display_positions and not truncated:
                        pos = display_positions[display_id]
                        existing = outputs[pos]
                        old_bytes = _estimate_output_bytes(existing)
                        updated = CellOutput(
                            output_type=existing.output_type,
                            data=dict(content.get("data", {})),
                            metadata=dict(content.get("metadata", {})),
                            execution_count=existing.execution_count,
                        )
                        new_bytes = _estimate_output_bytes(updated)
                        if total_bytes - old_bytes + new_bytes > max_output_bytes:
                            budget = max(0, max_output_bytes - (total_bytes - old_bytes))
                            outputs[pos] = _truncate_output(updated, budget)
                            total_bytes = max_output_bytes
                            truncated = True
                        else:
                            outputs[pos] = updated
                            total_bytes = total_bytes - old_bytes + new_bytes
                elif msg_type == "error":
                    _append_bounded(
                        CellOutput(
                            output_type="error",
                            ename=content.get("ename"),
                            evalue=content.get("evalue"),
                            traceback=tuple(content.get("traceback", ())),
                        )
                    )
            else:
                _try_drain_shell(min(remaining, 0.25))
                if not shell_reply_received and not self._is_kernel_alive():
                    self.shutdown()
                    raise KernelExecutionError(
                        f"Kernel died before shell execute_reply for cell index {cell.index}."
                    )

        return CodeCell(
            id=cell.id,
            index=cell.index,
            source=cell.source,
            execution_count=execution_count,
            outputs=tuple(outputs),
            cell_type=cell.cell_type,
            metadata=cell.metadata,
        )

    def shutdown(self) -> None:
        """Stop channels, shut down kernel, kill process tree, destroy ZMQ contexts, and close loop."""
        kc = self._kc
        km = self._km
        pid = self._kernel_pid
        loop = self._loop

        self._kc = None
        self._km = None
        self._kernel_pid = None
        self._loop = None

        snapshot_targets = _collect_process_tree(pid) if pid is not None else []

        def _run_with_loop(maybe_coro: Any) -> Any:
            if not inspect.isawaitable(maybe_coro):
                return maybe_coro
            if loop is not None and not loop.is_closed():
                return loop.run_until_complete(maybe_coro)
            temp_loop = _new_controlled_event_loop()
            try:
                return temp_loop.run_until_complete(maybe_coro)
            finally:
                temp_loop.close()

        if kc is not None:
            try:
                _run_with_loop(kc.stop_channels())
            except Exception:  # noqa: BLE001
                pass
            try:
                if getattr(kc, "_created_context", False):
                    kc_ctx = getattr(kc, "context", None)
                    if kc_ctx is not None and not kc_ctx.closed:
                        kc_ctx.destroy(linger=0)
            except Exception:  # noqa: BLE001
                pass

        if km is not None:
            try:
                is_alive = bool(_run_with_loop(km.is_alive()))
                if is_alive:
                    _run_with_loop(km.shutdown_kernel(now=True))
                else:
                    _run_with_loop(km.cleanup_resources())
            except Exception:  # noqa: BLE001
                pass
            try:
                km_ctx = getattr(km, "context", None)
                if km_ctx is not None and not km_ctx.closed:
                    km_ctx.destroy(linger=0)
            except Exception:  # noqa: BLE001
                pass

        if pid is not None:
            _kill_process_tree(pid, extra_targets=snapshot_targets)

        if kc is not None or km is not None:
            del kc
            del km
            gc.collect()

        if loop is not None and not loop.is_closed():
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:  # noqa: BLE001
                pass
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _extract_pid(km: Any) -> int | None:
        provisioner = getattr(km, "provisioner", None)
        process = getattr(provisioner, "process", None) if provisioner is not None else None
        pid = getattr(process, "pid", None) if process is not None else None
        return int(pid) if isinstance(pid, int) else None
