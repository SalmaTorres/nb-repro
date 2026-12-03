"""Host environment adapter: Python discovery, isolated venvs, and clean env whitelist."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from packaging.requirements import InvalidRequirement, Requirement

from nb_repro.domain.models import KernelExecutionError

_MIN_PYTHON = (3, 12)


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _isolated_probe_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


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

    def discover_python_candidates(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        """Discover local Python 3.12+ executables and their probed versions."""
        raw_candidates: list[str] = [sys.executable]
        base_exe = getattr(sys, "_base_executable", None)
        if isinstance(base_exe, str) and base_exe:
            raw_candidates.append(base_exe)

        for cmd_name in ("python3.12", "python3.13", "python3.14", "python3", "python"):
            found = shutil.which(cmd_name)
            if found:
                raw_candidates.append(found)

        if os.name == "nt":
            search_roots: list[Path] = []
            for env_var in ("LOCALAPPDATA", "ProgramFiles"):
                base_dir = os.environ.get(env_var)
                if base_dir:
                    search_roots.append(Path(base_dir) / "Programs" / "Python")
                    search_roots.append(Path(base_dir))
            for py_root in search_roots:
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
        return tuple((item[2], item[1]) for item in compatible)

    def discover_python_interpreters(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[str, ...]:
        """Discover local Python 3.12+ executables compatible with target_version."""
        return tuple(exe for exe, _ver in self.discover_python_candidates(target_version))

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
        network_timeout: float = 15.0,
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

        pip_env = _isolated_probe_env()
        pip_env["VIRTUAL_ENV"] = str(venv_path)
        pip_env["PIP_REQUIRE_VIRTUALENV"] = "1"

        # 1. Try offline cached binary wheels first
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--only-binary=:all:",
                "--quiet",
                "ipykernel",
            ],
            env=pip_env,
            capture_output=True,
            text=True,
            timeout=max(10.0, network_timeout),
            check=False,
        )
        if self._has_ipykernel(str(venv_python)):
            return str(venv_python)

        # 2. Try online binary-only pip install bounded by network_timeout
        if network_timeout > 0:
            pip_timeout = str(max(1, int(round(network_timeout))))
            try:
                subprocess.run(
                    [
                        str(venv_python),
                        "-m",
                        "pip",
                        "install",
                        "--only-binary=:all:",
                        "--timeout",
                        pip_timeout,
                        "--retries",
                        "0",
                        "--quiet",
                        "ipykernel",
                    ],
                    env=pip_env,
                    capture_output=True,
                    text=True,
                    timeout=network_timeout + 5.0,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                pass
            if self._has_ipykernel(str(venv_python)):
                return str(venv_python)

        # 3. Offline fallback without host site-packages leakage:
        # copy ONLY ipykernel's own runtime closure into venv's site-packages (no .pth files).
        venv_ver = _probe_python_version(str(venv_python))
        host_ver = self.get_host_python_version()
        if venv_ver is not None and venv_ver[:2] == host_ver[:2]:
            sp_dir = _venv_site_packages(venv_path, venv_ver)
            if self._provision_ipykernel_closure_from_host(sp_dir):
                if self._has_ipykernel(str(venv_python)):
                    return str(venv_python)

        raise KernelExecutionError(
            "Unable to provision ipykernel inside isolated venv."
        )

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
            "PYTHONNOUSERSITE": "1",
            "HOME": str(work_path),
            "TEMP": str(work_path),
            "TMP": str(work_path),
            "PYTHONIOENCODING": "utf-8",
        }
        if os.name == "nt":
            clean_env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
            clean_env["USERPROFILE"] = str(work_path)

        return clean_env

    def get_python_version(self, python_executable: str) -> tuple[int, int, int]:
        """Probe (major, minor, micro) version of python_executable."""
        version = _probe_python_version(python_executable)
        if version is None:
            return self.get_host_python_version()
        return version

    def get_stdlib_modules(self, python_executable: str) -> frozenset[str]:
        """Query sys.stdlib_module_names from the target Python interpreter."""
        proc = subprocess.run(
            [
                python_executable,
                "-c",
                "import json, sys; print(json.dumps(sorted(sys.stdlib_module_names)))",
            ],
            env=_isolated_probe_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, list):
                    return frozenset(str(m) for m in parsed)
            except ValueError:
                pass
        return frozenset(sys.stdlib_module_names)

    def get_wheel_tags(self, python_executable: str) -> tuple[str, ...]:
        """Query ordered PEP 425/600 wheel tags supported by python_executable."""
        proc = subprocess.run(
            [
                python_executable,
                "-c",
                "import json; from packaging.tags import sys_tags; print(json.dumps([str(t) for t in sys_tags()]))",
            ],
            env=_isolated_probe_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, list) and parsed:
                    return tuple(str(t) for t in parsed)
            except ValueError:
                pass
        from packaging.tags import sys_tags

        return tuple(str(t) for t in sys_tags())

    def get_installed_packages(self, python_executable: str) -> dict[str, str]:
        """Return normalized installed package names and versions in the target venv."""
        proc = subprocess.run(
            [
                python_executable,
                "-c",
                (
                    "import importlib.metadata as m, json; "
                    "print(json.dumps({(d.metadata.get('Name') or ''): d.version "
                    "for d in m.distributions() if d.metadata.get('Name')}))"
                ),
            ],
            env=_isolated_probe_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, dict):
                    return {
                        _normalize_dist_name(str(k)): str(v)
                        for k, v in parsed.items()
                        if k
                    }
            except ValueError:
                pass
        return {}

    def install_wheel_package(
        self,
        python_executable: str,
        wheel_path: str,
        network_timeout: float = 15.0,
    ) -> tuple[bool, str]:
        """Install a verified wheel exclusively into the isolated venv, letting pip resolve transitives."""
        exe_path = Path(python_executable)
        venv_dir = exe_path.parent.parent
        pip_env = _isolated_probe_env()
        pip_env["VIRTUAL_ENV"] = str(venv_dir)
        pip_env["PIP_REQUIRE_VIRTUALENV"] = "1"
        pip_timeout = str(max(1, int(round(network_timeout))))

        cmd = [
            python_executable,
            "-m",
            "pip",
            "install",
            "--only-binary=:all:",
            "--timeout",
            pip_timeout,
            "--retries",
            "0",
            "--no-input",
            "--quiet",
            wheel_path,
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=pip_env,
                capture_output=True,
                text=True,
                timeout=max(15.0, network_timeout * 4.0),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return (False, f"pip install timed out after {exc.timeout}s")
        except OSError as exc:
            return (False, f"pip install OS error: {exc}")

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"pip exited with code {proc.returncode}").strip()
            return (False, detail)
        return (True, "")

    @staticmethod
    def _has_ipykernel(python_exe: str) -> bool:
        proc = subprocess.run(
            [python_exe, "-c", "import ipykernel"],
            env=_isolated_probe_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0

    @staticmethod
    def _iter_dist_requirements(
        dist: importlib_metadata.Distribution,
    ) -> list[Requirement]:
        requirements = []

        for raw_req in dist.requires or []:
            try:
                req = Requirement(raw_req)
            except InvalidRequirement:
                continue

            if req.marker is not None and not req.marker.evaluate():
                continue

            requirements.append(req)

        return requirements

    def _provision_ipykernel_closure_from_host(
        self, target_site_packages: Path
    ) -> bool:
        """Copy ipykernel and its validated transitive runtime dependencies."""

        dist_by_name: dict[str, importlib_metadata.Distribution] = {}

        for dist in importlib_metadata.distributions():
            name = dist.metadata.get("Name")
            if name:
                dist_by_name.setdefault(_normalize_dist_name(name), dist)

        if "ipykernel" not in dist_by_name:
            return False

        queue = ["ipykernel"]
        visited: set[str] = set()
        distributions_to_copy = []

        # Phase 1: validate the complete dependency closure.
        while queue:
            current = queue.pop(0)

            if current in visited:
                continue

            dist = dist_by_name.get(current)
            if dist is None:
                return False

            visited.add(current)
            distributions_to_copy.append(dist)

            for requirement in self._iter_dist_requirements(dist):
                dep_name = _normalize_dist_name(requirement.name)
                dep_dist = dist_by_name.get(dep_name)

                if dep_dist is None:
                    return False

                if not requirement.specifier.contains(
                    dep_dist.version,
                    prereleases=True,
                ):
                    return False

                if dep_name not in visited:
                    queue.append(dep_name)

        # Phase 2: copy only after successful validation.
        target_site_packages.mkdir(parents=True, exist_ok=True)
        resolved_target = target_site_packages.resolve()

        for dist in distributions_to_copy:
            for rel_file in dist.files or ():
                rel_parts = rel_file.parts

                if (
                    not rel_parts
                    or rel_parts[0] == ".."
                    or rel_parts[0] == "__pycache__"
                ):
                    continue

                if "__pycache__" in rel_parts or rel_file.suffix == ".pyc":
                    continue

                src_path = Path(dist.locate_file(rel_file))

                if not src_path.is_file():
                    continue

                dst_path = (target_site_packages / rel_file).resolve()

                if not dst_path.is_relative_to(resolved_target):
                    continue

                dst_path.parent.mkdir(parents=True, exist_ok=True)

                if not dst_path.exists():
                    shutil.copy2(src_path, dst_path)

        return True
