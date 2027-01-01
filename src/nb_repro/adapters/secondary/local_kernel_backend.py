"""Local Jupyter kernel process lifecycle backend using AsyncKernelManager and psutil."""

from __future__ import annotations

import asyncio
import gc
import inspect
import subprocess
import sys
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

import psutil
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpec

from nb_repro.domain.models import KernelExecutionError


class _ProcessTreeInspectionStatus(StrEnum):
    COMPLETE = "complete"
    ROOT_MISSING = "root_missing"
    ACCESS_DENIED = "access_denied"


def _new_controlled_event_loop() -> asyncio.AbstractEventLoop:
    """Create a dedicated event loop that avoids unclosed ProactorEventLoop handles on Windows."""
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy().new_event_loop()
    return asyncio.new_event_loop()


def _collect_process_tree(
    pid: int,
) -> tuple[list[psutil.Process], _ProcessTreeInspectionStatus]:
    """Snapshot a process tree and preserve why inspection may be incomplete."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        # The kernel PID may have exited while descendants remain alive.
        return [], _ProcessTreeInspectionStatus.ROOT_MISSING
    except psutil.AccessDenied:
        return [], _ProcessTreeInspectionStatus.ACCESS_DENIED

    try:
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        # A disappearing parent does not prove its previously spawned children are gone.
        return [parent], _ProcessTreeInspectionStatus.ROOT_MISSING
    except psutil.AccessDenied:
        return [parent], _ProcessTreeInspectionStatus.ACCESS_DENIED

    return [*children, parent], _ProcessTreeInspectionStatus.COMPLETE


def _is_process_gone(pid: int) -> bool:
    """Return True only when psutil confirms the process no longer exists."""
    try:
        proc = psutil.Process(pid)
        return not proc.is_running()
    except psutil.NoSuchProcess:
        return True
    except psutil.AccessDenied:
        return False


def _kill_process_tree(
    pid: int,
    extra_targets: list[psutil.Process] | None = None,
    *,
    initial_inspection_complete: bool = False,
) -> tuple[list[int], bool]:
    """Recursively terminate/kill a kernel process tree, returning (unconfirmed_pids, inspection_complete)."""
    current_targets, inspection_status = _collect_process_tree(pid)
    targets: list[psutil.Process] = []
    seen_pids: set[int] = set()
    for proc in current_targets + (extra_targets or []):
        if proc.pid not in seen_pids:
            seen_pids.add(proc.pid)
            targets.append(proc)

    if not targets:
        if inspection_status is not _ProcessTreeInspectionStatus.COMPLETE:
            return [pid], False
        return [], True

    access_denied_pids: set[int] = set()
    for proc in targets:
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            access_denied_pids.add(proc.pid)

    _, alive = psutil.wait_procs(targets, timeout=1.0)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            access_denied_pids.add(proc.pid)

    if alive:
        _, still_alive = psutil.wait_procs(alive, timeout=1.0)
    else:
        still_alive = []

    unconfirmed_pids: set[int] = {proc.pid for proc in still_alive}
    for denied_pid in access_denied_pids:
        if denied_pid not in unconfirmed_pids and not _is_process_gone(denied_pid):
            unconfirmed_pids.add(denied_pid)

    if inspection_status is _ProcessTreeInspectionStatus.ACCESS_DENIED:
        unconfirmed_pids.add(pid)
        return sorted(unconfirmed_pids), False

    if inspection_status is _ProcessTreeInspectionStatus.ROOT_MISSING:
        captured_root = any(proc.pid == pid for proc in (extra_targets or []))
        if not initial_inspection_complete or not captured_root:
            unconfirmed_pids.add(pid)
            return sorted(unconfirmed_pids), False
        # The current tree cannot be enumerated after its root exits. The complete
        # pre-shutdown snapshot above is therefore the authority for confirming every
        # process we could have observed before Jupyter stopped the kernel.
        if unconfirmed_pids:
            return sorted(unconfirmed_pids), False
        return [], True

    return sorted(unconfirmed_pids), True


class LocalKernelBackend:
    """Manages a local kernel process lifecycle via AsyncKernelManager and psutil."""

    def __init__(self) -> None:
        self._km: Any = None
        self._kernel_pid: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _run_coro(self, maybe_coro: Any) -> Any:
        if not inspect.isawaitable(maybe_coro):
            return maybe_coro
        if self._loop is None or self._loop.is_closed():
            self._loop = _new_controlled_event_loop()
        return self._loop.run_until_complete(maybe_coro)

    def create_client(self) -> Any:
        """Create a kernel client using the active manager's connection configuration."""
        if self._km is None:
            raise KernelExecutionError(
                "Cannot create a kernel client before the kernel manager has started."
            )
        return self._km.client()

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> str:
        """Start an isolated local kernel process and return its connection file path."""
        self.shutdown()

        self._loop = _new_controlled_event_loop()
        km = AsyncKernelManager()
        km._kernel_spec = KernelSpec(  # noqa: SLF001
            argv=[python_executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="nb-repro-isolated",
            language="python",
        )
        # Retain manager reference before start_kernel so partial failures can still be cleaned up.
        self._km = km

        try:
            start_call = km.start_kernel(
                cwd=cwd,
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if inspect.isawaitable(start_call):
                self._run_coro(asyncio.wait_for(start_call, timeout=startup_timeout))
            self._kernel_pid = self._extract_pid(km)
            connection_file = getattr(km, "connection_file", "")
            if not isinstance(connection_file, str) or not connection_file.strip():
                raise KernelExecutionError(
                    "Kernel manager started without a valid connection_file."
                )
            return connection_file
        except Exception as exc:
            if self._kernel_pid is None:
                self._kernel_pid = self._extract_pid(km)
            cleanup_error: Exception | None = None
            try:
                self.shutdown()
            except Exception as cleanup_exc:  # noqa: BLE001
                cleanup_error = cleanup_exc

            if isinstance(exc, TimeoutError):
                if cleanup_error is not None:
                    raise TimeoutError(
                        f"Kernel startup timed out after {startup_timeout}s "
                        f"(cleanup also failed: {cleanup_error})"
                    ) from exc
                raise
            if isinstance(exc, RuntimeError) and "didn't respond" in str(exc).lower():
                suffix = (
                    f" (cleanup also failed: {cleanup_error})"
                    if cleanup_error is not None
                    else ""
                )
                raise TimeoutError(f"Kernel startup timed out: {exc}{suffix}") from exc
            if isinstance(exc, KernelExecutionError):
                if cleanup_error is not None:
                    raise KernelExecutionError(
                        f"{exc} (cleanup also failed: {cleanup_error})"
                    ) from exc
                raise
            suffix = (
                f" (cleanup also failed: {cleanup_error})"
                if cleanup_error is not None
                else ""
            )
            raise KernelExecutionError(f"Kernel startup error: {exc}{suffix}") from exc

    def is_alive(self) -> bool:
        """Return True if the managed kernel process is alive."""
        if self._km is None:
            return False
        return bool(self._run_coro(self._km.is_alive()))

    def shutdown(self) -> None:
        """Shut down the kernel, kill its process tree, confirm termination, and release resources."""
        km = self._km
        pid = self._kernel_pid
        loop = self._loop

        if km is None and pid is None and (loop is None or loop.is_closed()):
            return

        critical_error: Exception | None = None
        snapshot_error: Exception | None = None
        jupyter_error: Exception | None = None
        snapshot_targets: list[psutil.Process] = []
        snapshot_status: _ProcessTreeInspectionStatus | None = None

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

        try:
            if pid is not None:
                try:
                    snapshot_targets, snapshot_status = _collect_process_tree(pid)
                except Exception as exc:  # noqa: BLE001
                    snapshot_error = KernelExecutionError(
                        f"Kernel process tree inspection failed: {exc}"
                    )

            if km is not None:
                try:
                    is_alive = bool(_run_with_loop(km.is_alive()))
                    if is_alive:
                        _run_with_loop(km.shutdown_kernel(now=True))
                    else:
                        try:
                            _run_with_loop(km.cleanup_resources())
                        except Exception:  # noqa: BLE001
                            pass
                except Exception as exc:  # noqa: BLE001
                    jupyter_error = exc

            if pid is not None:
                try:
                    unconfirmed_pids, kill_complete = _kill_process_tree(
                        pid,
                        extra_targets=snapshot_targets,
                        initial_inspection_complete=(
                            snapshot_status is _ProcessTreeInspectionStatus.COMPLETE
                        ),
                    )
                except Exception as exc:  # noqa: BLE001
                    critical_error = snapshot_error or KernelExecutionError(
                        f"Kernel process tree termination failed: {exc}"
                    )
                else:
                    if unconfirmed_pids or not kill_complete:
                        detail_parts: list[str] = []
                        if unconfirmed_pids:
                            detail_parts.append(f"unconfirmed PIDs: {unconfirmed_pids}")
                        if not kill_complete:
                            detail_parts.append("process tree inspection incomplete")
                        if snapshot_error is not None:
                            detail_parts.append(str(snapshot_error))
                        critical_error = KernelExecutionError(
                            "Kernel process tree termination could not be confirmed ("
                            + "; ".join(detail_parts)
                            + ")."
                        )
                    else:
                        # Tree termination and complete inspection succeeded; supersede any
                        # transient initial snapshot error or prior manager shutdown error.
                        critical_error = None
            elif km is not None:
                if jupyter_error is not None:
                    critical_error = (
                        jupyter_error
                        if isinstance(jupyter_error, KernelExecutionError)
                        else KernelExecutionError(
                            f"Kernel termination status could not be confirmed: {jupyter_error}"
                        )
                    )
                else:
                    try:
                        if bool(_run_with_loop(km.is_alive())):
                            critical_error = KernelExecutionError(
                                "Kernel termination could not be confirmed: manager still reports alive."
                            )
                    except Exception as exc:  # noqa: BLE001
                        critical_error = KernelExecutionError(
                            f"Kernel termination status could not be confirmed: {exc}"
                        )

            if critical_error is None and km is not None:
                try:
                    km_ctx = getattr(km, "context", None)
                    if km_ctx is not None and not km_ctx.closed:
                        km_ctx.destroy(linger=0)
                except Exception:  # noqa: BLE001
                    pass
                del km
                gc.collect()
        finally:
            if critical_error is None:
                self._km = None
                self._kernel_pid = None
                if loop is None or loop.is_closed():
                    self._loop = None
                else:
                    try:
                        loop.run_until_complete(loop.shutdown_asyncgens())
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        loop.close()
                    except Exception:  # noqa: BLE001
                        pass
                    if loop.is_closed():
                        self._loop = None

        if critical_error is not None:
            if isinstance(critical_error, KernelExecutionError):
                raise critical_error
            raise KernelExecutionError(
                f"Failed to shut down kernel process: {critical_error}"
            ) from critical_error

    @staticmethod
    def _extract_pid(km: Any) -> int | None:
        provisioner = getattr(km, "provisioner", None)
        process = getattr(provisioner, "process", None) if provisioner is not None else None
        pid = getattr(process, "pid", None) if process is not None else None
        return int(pid) if isinstance(pid, int) else None
