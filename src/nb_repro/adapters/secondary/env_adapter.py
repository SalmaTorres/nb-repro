"""Host environment adapter: Python discovery, isolated venvs, and clean env whitelist."""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys
import venv
from pathlib import Path

from nb_repro.domain.models import KernelExecutionError

_MIN_PYTHON = (3, 12)


def _probe_python_version(executable: str) -> tuple[int, int, int] | None:
    try:
        proc = subprocess.run(
            [
                executable,
                "-c",
                "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    parts = proc.stdout.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _venv_python_path(venv_path: Path) -> Path:
    if os.name == "nt":
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def _venv_site_packages(venv_path: Path, py_version: tuple[int, int, int]) -> Path:
    if os.name == "nt":
        return venv_path / "Lib" / "site-packages"
    return venv_path / "lib" / f"python{py_version[0]}.{py_version[1]}" / "site-packages"


class LocalEnvironmentAdapter:
    """Discovers local Python interpreters, creates isolated venvs, and exports clean envs."""

    def get_host_python_version(self) -> tuple[int, int, int]:
        """Return (major, minor, micro) of the running Python interpreter."""
        return (
            sys.version_info.major,
            sys.version_info.minor,
            sys.version_info.micro,
        )

    def discover_python_interpreters(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[str, ...]:
        """Discover local Python 3.12+ executables compatible with target_version."""
        raw_candidates: list[str] = [sys.executable]
        base_exe = getattr(sys, "_base_executable", None)
        if isinstance(base_exe, str) and base_exe:
            raw_candidates.append(base_exe)

        for cmd_name in ("python3.12", "python3.13", "python3", "python"):
            found = shutil.which(cmd_name)
            if found:
                raw_candidates.append(found)

        if os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA")
            if local_app:
                py_root = Path(local_app) / "Programs" / "Python"
                if py_root.is_dir():
                    for candidate in sorted(py_root.glob("Python3*/python.exe")):
                        raw_candidates.append(str(candidate))

        seen_resolved: set[Path] = set()
        compatible: list[tuple[int, tuple[int, int, int], str]] = []

        for raw in raw_candidates:
            path_obj = Path(raw)
            if not path_obj.is_file():
                continue
            resolved = path_obj.resolve()
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)

            version = _probe_python_version(str(path_obj))
            if version is None or version[:2] < _MIN_PYTHON:
                continue

            if target_version is not None:
                if version[0] != target_version[0] or version[1] < target_version[1]:
                    continue
                exact_minor_rank = 0 if version[1] == target_version[1] else 1
            else:
                exact_minor_rank = 0

            compatible.append((exact_minor_rank, version, str(path_obj)))

        compatible.sort(key=lambda item: (item[0], item[1]))
        return tuple(item[2] for item in compatible)

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
    ) -> str:
        """Create an isolated venv with ipykernel available and return its Python path."""
        venv_path = Path(venv_dir)
        base_exe = python_executable or getattr(sys, "_base_executable", None) or sys.executable
        if Path(base_exe).resolve() == Path(sys.executable).resolve():
            base_exe = getattr(sys, "_base_executable", None) or sys.executable

        if Path(base_exe).resolve() == Path(sys.executable).resolve():
            try:
                venv.create(venv_path, with_pip=True, system_site_packages=False)
            except subprocess.CalledProcessError:
                venv.create(venv_path, with_pip=False, system_site_packages=False)
        else:
            subprocess.run(
                [base_exe, "-m", "venv", str(venv_path)],
                capture_output=True,
                text=True,
                check=True,
            )

        venv_python = _venv_python_path(venv_path)
        if not venv_python.is_file():
            raise KernelExecutionError(f"Isolated venv Python not found at {venv_python}")

        if self._has_ipykernel(str(venv_python)):
            return str(venv_python)

        # If base interpreter already has ipykernel, bridge its site-packages first (fast offline path)
        if self._has_ipykernel(base_exe):
            base_paths = self._get_base_site_paths(base_exe)
            if base_paths:
                py_ver = _probe_python_version(str(venv_python)) or self.get_host_python_version()
                sp_dir = _venv_site_packages(venv_path, py_ver)
                sp_dir.mkdir(parents=True, exist_ok=True)
                (sp_dir / "_nb_repro_kernel.pth").write_text(
                    "\n".join(base_paths) + "\n",
                    encoding="utf-8",
                )
                if self._has_ipykernel(str(venv_python)):
                    return str(venv_python)

        # Try offline cached wheel installation, then online pip
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--no-index", "--quiet", "ipykernel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if self._has_ipykernel(str(venv_python)):
            return str(venv_python)

        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--quiet", "ipykernel"],
            capture_output=True,
            text=True,
            check=False,
        )
        if not self._has_ipykernel(str(venv_python)):
            raise KernelExecutionError(
                "Unable to provision ipykernel inside isolated venv."
            )
        return str(venv_python)

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        """Export sanitized environment whitelist for the isolated kernel process."""
        venv_path = Path(venv_dir)
        work_path = Path(workdir)
        bin_dir = venv_path / ("Scripts" if os.name == "nt" else "bin")

        host_path = os.environ.get("PATH", "")
        combined_path = f"{bin_dir}{os.pathsep}{host_path}" if host_path else str(bin_dir)

        clean_env: dict[str, str] = {
            "PATH": combined_path,
            "VIRTUAL_ENV": str(venv_path),
            "PIP_REQUIRE_VIRTUALENV": "1",
            "HOME": str(work_path),
            "TEMP": str(work_path),
            "TMP": str(work_path),
            "PYTHONIOENCODING": "utf-8",
        }
        if os.name == "nt":
            clean_env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
            clean_env["USERPROFILE"] = str(work_path)

        return clean_env

    @staticmethod
    def _has_ipykernel(python_exe: str) -> bool:
        proc = subprocess.run(
            [python_exe, "-c", "import ipykernel"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0

    @staticmethod
    def _get_base_site_paths(base_exe: str) -> list[str]:
        if Path(base_exe).resolve() == Path(sys.executable).resolve():
            candidates = list(site.getsitepackages()) + [site.getusersitepackages()]
            return [p for p in candidates if Path(p).is_dir()]

        proc = subprocess.run(
            [
                base_exe,
                "-c",
                (
                    "import json, site; "
                    "print(json.dumps(list(site.getsitepackages()) + [site.getusersitepackages()]))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return []
        import json

        try:
            parsed = json.loads(proc.stdout)
        except ValueError:
            return []
        return [str(p) for p in parsed if isinstance(p, str) and Path(p).is_dir()]
