from __future__ import annotations

import platform
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def ipykernel_wheelhouse() -> Path:
    """Return native Python 3.12 wheels for isolated test kernels, without crossing platforms."""
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            "The integration-test ipykernel wheelhouses target Python 3.12; "
            f"current interpreter is {sys.version_info.major}.{sys.version_info.minor}."
        )

    if sys.platform == "win32":
        wheelhouse_name = "win_amd64_py312"
    elif sys.platform.startswith("linux") and platform.machine().lower() in {"x86_64", "amd64"}:
        wheelhouse_name = "linux_x86_64_py312"
    else:
        raise RuntimeError(
            "No ipykernel test wheelhouse is configured for "
            f"{sys.platform}/{platform.machine()}."
        )

    path = Path(__file__).parent / "wheelhouse" / wheelhouse_name
    if not path.is_dir() or not any(path.glob("ipykernel-*.whl")):
        hint = (
            " Create it from Ubuntu with: python3.12 -m pip download "
            "--only-binary=:all: --dest tests/wheelhouse/linux_x86_64_py312 "
            "ipykernel==7.4.0."
            if wheelhouse_name == "linux_x86_64_py312"
            else ""
        )
        raise RuntimeError(f"Integration-test ipykernel wheelhouse is missing: {path}.{hint}")
    return path
