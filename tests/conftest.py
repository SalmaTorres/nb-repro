from __future__ import annotations

from pathlib import Path

import platform
import pytest


@pytest.fixture(scope="session")
def ipykernel_wheelhouse() -> Path:
    """Local binary wheels used by real-venv tests."""
    wheelhouse = "linux_x86_64_py312" if platform.system() == "Linux" else "win_amd64_py312"
    path = Path(__file__).parent / "wheelhouse" / wheelhouse
    if not path.is_dir() or not any(path.glob("ipykernel-*.whl")):
        raise RuntimeError(f"Test ipykernel wheelhouse is missing: {path}")
    return path
