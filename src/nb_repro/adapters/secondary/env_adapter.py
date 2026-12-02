"""Host environment and filesystem safety secondary adapter."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import psutil


class LocalEnvironmentAdapter:
    """Inspects host Python version and manages temporary execution workdirs."""

    def get_host_python_version(self) -> tuple[int, int, int]:
        """Return (major, minor, micro) of the running Python interpreter."""
        return (
            sys.version_info.major,
            sys.version_info.minor,
            sys.version_info.micro,
        )

    def get_workdir_size_bytes(self, workdir: str) -> int:
        """Return cumulative file size in bytes under workdir."""
        root = Path(workdir)
        if not root.exists():
            return 0
        total = 0
        for item in root.rglob("*"):
            if item.is_file():
                total += item.stat().st_size
        return total

    def cleanup_workdir(self, workdir: str, retries: int) -> bool:
        """Attempt to delete workdir with bounded retries."""
        root = Path(workdir)
        if not root.exists():
            return True

        for attempt in range(retries + 1):
            try:
                shutil.rmtree(root)
                return True
            except OSError:
                if attempt >= retries:
                    return False
                time.sleep(0.1)
        return False

    def get_available_memory_bytes(self) -> int:
        """Return currently available system memory in bytes via psutil."""
        return int(psutil.virtual_memory().available)
