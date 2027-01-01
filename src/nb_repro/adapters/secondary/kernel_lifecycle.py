"""Lifecycle protocol for managing the external Jupyter kernel process."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol


class KernelLifecycle(Protocol):
    """Port-like internal protocol for starting, probing, and stopping a kernel process."""

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> str:
        """Start the kernel process and return the path to its Jupyter connection file."""
        ...

    def create_client(self) -> Any:
        """Create a kernel client configured by the started manager."""
        ...

    def is_alive(self) -> bool:
        """Return True if the managed kernel process is still active."""
        ...

    def shutdown(self) -> None:
        """Stop the kernel process, confirm termination, and release backend resources."""
        ...
