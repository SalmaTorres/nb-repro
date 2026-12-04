from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def ipykernel_wheelhouse() -> Path:
    """Local Windows CPython 3.12 binary wheels used by real-venv tests."""
    path = Path(__file__).parent / "wheelhouse" / "win_amd64_py312"
    if not path.is_dir() or not any(path.glob("ipykernel-*.whl")):
        raise RuntimeError(f"Test ipykernel wheelhouse is missing: {path}")
    return path
