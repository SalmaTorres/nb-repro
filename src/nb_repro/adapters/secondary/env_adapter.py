"""Host environment adapter: Python discovery, isolated venvs, and clean env whitelist."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import venv
from enum import StrEnum
from pathlib import Path
from typing import NoReturn

from nb_repro.domain.models import KernelExecutionError

_MIN_KERNEL_PYTHON = (3, 6)
_IPYKERNEL_PROBE_TIMEOUT_SECONDS = 10


class IpykernelProbeStatus(StrEnum):
    """Tri-state result of probing whether ipykernel is importable in a venv."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"


def _coerce_ipykernel_status(result: IpykernelProbeStatus | bool) -> IpykernelProbeStatus:
    """Normalize explicit probe enum or legacy boolean test stubs into IpykernelProbeStatus."""
    if isinstance(result, IpykernelProbeStatus):
        return result
    if isinstance(result, bool):
        return (
            IpykernelProbeStatus.AVAILABLE
            if result
            else IpykernelProbeStatus.UNAVAILABLE
        )
    raise TypeError(f"Unexpected _has_ipykernel result: {result!r}")


def _raise_ipykernel_verification_timeout(
    stage: str,
    install_attempts: list[tuple[str, str]],
) -> NoReturn:
    """Raise KernelExecutionError when ipykernel verification times out."""
    attempts_detail = " | ".join(
        f"{attempt}: {message}" for attempt, message in install_attempts
    )
    suffix = f" Installation attempt details: {attempts_detail}" if attempts_detail else ""
    raise KernelExecutionError(
        f"ipykernel_verification_timeout: timed out after {_IPYKERNEL_PROBE_TIMEOUT_SECONDS}s "
        f"while verifying ipykernel import during {stage}.{suffix}"
    )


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


def _run_json_query(
    python_executable: str, code: str, *, timeout: float = 10.0
) -> object | None:
    """Run a query in the target interpreter; None means its result is unavailable."""
    try:
        proc = subprocess.run(
            [python_executable, "-c", code],
            env=_isolated_probe_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except (TypeError, ValueError):
        return None


def _venv_python_path(venv_path: Path) -> Path:
    if os.name == "nt":
        return venv_path / "Scripts" / "python.exe"
    return venv_path / "bin" / "python"


def _windows_launcher_interpreters(launcher: str) -> tuple[str, ...]:
    """Return executable paths listed by the Windows py launcher."""
    try:
        proc = subprocess.run(
            [launcher, "-0p"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    if proc.returncode != 0:
        return ()
    paths: list[str] = []
    for line in proc.stdout.splitlines():
        match = re.search(r'(?i)(?:[A-Z]:\\|\\\\).+?\\pythonw?\.exe', line)
        if match:
            paths.append(match.group(0).strip('"'))
    return tuple(paths)


def _classify_ipykernel_install_failure(errors: list[tuple[str, str]]) -> str:
    """Classify only clear pip diagnostics; ambiguous failures stay generic."""
    combined = "\n".join(message.lower() for _attempt, message in errors)
    online_messages = "\n".join(
        message.lower() for attempt, message in errors if attempt == "online"
    )
    if "timed out" in combined or "timeout" in combined or any(
        marker in online_messages
        for marker in (
            "temporary failure in name resolution",
            "name or service not known",
            "network is unreachable",
            "connection refused",
            "connection reset",
            "connectionerror",
            "connecttimeout",
            "readtimeout",
            "max retries exceeded",
            "could not fetch url",
            "certificate_verify_failed",
        )
    ):
        return "ipykernel_install_network_error"
    if any(
        marker in combined
        for marker in (
            "permission denied",
            "access is denied",
            "access denied",
            "no module named pip",
            "externally-managed-environment",
            "could not install packages due to an oserror",
            "could not start pip",
            "no such file or directory",
        )
    ):
        return "ipykernel_install_environment_error"
    if any(
        marker in online_messages
        for marker in (
            "requires a different python",
            "requires-python",
            "requires python",
            "require a different python",
        )
    ):
        return "ipykernel_requires_python_incompatible"
    if any(
        marker in online_messages
        for marker in (
            "no matching distribution found",
            "could not find a version that satisfies the requirement",
            "no matching versions",
        )
    ):
        return "ipykernel_no_compatible_binary"
    return "ipykernel_installation_failed"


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
        """Discover Python 3.6+ interpreters available for notebook kernels."""
        raw_candidates: list[str] = [sys.executable]
        base_exe = getattr(sys, "_base_executable", None)
        if isinstance(base_exe, str) and base_exe:
            raw_candidates.append(base_exe)

        for cmd_name in ("python3", "python"):
            found = shutil.which(cmd_name)
            if found:
                raw_candidates.append(found)

        # Include versioned executables from PATH without baking in a maximum
        # minor version, so future Python releases remain discoverable.
        for path_entry in os.environ.get("PATH", "").split(os.pathsep):
            if path_entry:
                try:
                    raw_candidates.extend(
                        str(candidate)
                        for candidate in Path(path_entry).glob("python3.*")
                        if candidate.is_file()
                        and re.fullmatch(r"python3\.\d+(?:\.exe)?", candidate.name, re.IGNORECASE)
                    )
                except OSError:
                    continue

        if os.name == "nt":
            launcher = shutil.which("py")
            if launcher:
                raw_candidates.extend(_windows_launcher_interpreters(launcher))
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
            if version is None or version[0] != 3 or version[1] < _MIN_KERNEL_PYTHON[1]:
                continue

            if target_version is not None:
                if version[:2] != target_version[:2]:
                    continue
                exact_minor_rank = 0
            else:
                exact_minor_rank = 0

            compatible.append((exact_minor_rank, version, str(path_obj)))

        compatible.sort(key=lambda item: (item[0], item[1]))
        return tuple((item[2], item[1]) for item in compatible)

    def discover_python_interpreters(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[str, ...]:
        """Discover Python 3.6+ interpreters, optionally requiring an exact minor."""
        return tuple(exe for exe, _ver in self.discover_python_candidates(target_version))

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
        network_timeout: float = 15.0,
    ) -> str:
        """Create an isolated venv with ipykernel available and return its Python path."""
        venv_path = Path(venv_dir)
        if python_executable is None:
            base_exe = getattr(sys, "_base_executable", None) or sys.executable
            try:
                venv.create(venv_path, with_pip=True, system_site_packages=False)
            except subprocess.CalledProcessError:
                venv.create(venv_path, with_pip=False, system_site_packages=False)
        else:
            subprocess.run(
                [python_executable, "-m", "venv", str(venv_path)],
                capture_output=True,
                text=True,
                check=True,
            )

        venv_python = _venv_python_path(venv_path)
        if not venv_python.is_file():
            raise KernelExecutionError(f"Isolated venv Python not found at {venv_python}")

        initial_status = _coerce_ipykernel_status(self._has_ipykernel(str(venv_python)))
        if initial_status is IpykernelProbeStatus.AVAILABLE:
            return str(venv_python)
        if initial_status is IpykernelProbeStatus.TIMEOUT:
            _raise_ipykernel_verification_timeout("initial_check", [])

        pip_env = _isolated_probe_env()
        pip_env["VIRTUAL_ENV"] = str(venv_path)
        pip_env["PIP_REQUIRE_VIRTUALENV"] = "1"

        # Let pip's resolver for the selected interpreter choose an ipykernel
        # release and dependency set whose Requires-Python constraints fit it.
        # Binary-only mode preserves the existing no-source-build policy.
        install_errors: list[tuple[str, str]] = []
        install_attempts: list[tuple[str, str]] = []

        # 1. Try offline cached binary wheels first.
        try:
            offline_result = subprocess.run(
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
            if offline_result.returncode == 0:
                install_attempts.append(("offline", "pip install exited with code 0"))
            else:
                msg = (offline_result.stderr or offline_result.stdout or "offline pip install failed").strip()
                install_errors.append(("offline", msg))
                install_attempts.append(("offline", msg))
        except subprocess.TimeoutExpired:
            install_errors.append(("offline", "offline pip install timed out"))
            install_attempts.append(("offline", "offline pip install timed out"))
        except OSError as exc:
            msg = f"could not start pip: {exc}"
            install_errors.append(("offline", msg))
            install_attempts.append(("offline", msg))

        offline_status = _coerce_ipykernel_status(self._has_ipykernel(str(venv_python)))
        if offline_status is IpykernelProbeStatus.AVAILABLE:
            return str(venv_python)
        if offline_status is IpykernelProbeStatus.TIMEOUT:
            _raise_ipykernel_verification_timeout("post_offline_install", install_attempts)

        # 2. Try online binary-only pip install bounded by network_timeout
        if network_timeout > 0:
            pip_timeout = str(max(1, int(round(network_timeout))))
            try:
                online_result = subprocess.run(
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
                    timeout=max(60.0, network_timeout * 6.0),
                    check=False,
                )
                if online_result.returncode == 0:
                    install_attempts.append(("online", "pip install exited with code 0"))
                else:
                    msg = (online_result.stderr or online_result.stdout or "online pip install failed").strip()
                    install_errors.append(("online", msg))
                    install_attempts.append(("online", msg))
            except subprocess.TimeoutExpired:
                install_errors.append(("online", "online pip install timed out"))
                install_attempts.append(("online", "online pip install timed out"))
            except OSError as exc:
                msg = f"could not start pip: {exc}"
                install_errors.append(("online", msg))
                install_attempts.append(("online", msg))

            online_status = _coerce_ipykernel_status(self._has_ipykernel(str(venv_python)))
            if online_status is IpykernelProbeStatus.AVAILABLE:
                return str(venv_python)
            if online_status is IpykernelProbeStatus.TIMEOUT:
                _raise_ipykernel_verification_timeout("post_online_install", install_attempts)

        error_code = _classify_ipykernel_install_failure(install_errors)
        details = " | ".join(f"{attempt}: {message}" for attempt, message in install_errors)
        raise KernelExecutionError(
            f"{error_code}: pip could not install ipykernel in the selected interpreter. "
            "Requires-Python and dependencies are evaluated by that interpreter's pip "
            "resolver; source distributions are disabled. Original pip output: "
            + (details or "no pip diagnostic was captured")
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

    def get_python_version(
        self, python_executable: str
    ) -> tuple[int, int, int] | None:
        """Probe the target version; return None if that interpreter cannot be queried."""
        return _probe_python_version(python_executable)

    def get_stdlib_modules(
        self, python_executable: str
    ) -> frozenset[str] | None:
        """Query the target stdlib, enumerating its own stdlib paths before Python 3.10."""
        code = """
import json, sys
if hasattr(sys, 'stdlib_module_names'):
    names = set(sys.stdlib_module_names)
else:
    import os, pkgutil, sysconfig
    names = set(sys.builtin_module_names)
    paths = sysconfig.get_paths()
    roots = {paths.get('stdlib'), paths.get('platstdlib'), sysconfig.get_config_var('DESTSHARED')}
    if os.name == 'nt':
        roots.add(os.path.join(sys.prefix, 'DLLs'))
    for root in roots:
        if root and os.path.isdir(root):
            names.update(module.name for module in pkgutil.iter_modules([root]))
print(json.dumps(sorted(names)))
"""
        parsed = _run_json_query(python_executable, code)
        if isinstance(parsed, list) and all(isinstance(name, str) for name in parsed):
            return frozenset(parsed)
        return None

    def get_wheel_tags(self, python_executable: str) -> tuple[str, ...] | None:
        """Query ordered wheel tags from the target; never substitute host tags."""
        parsed = _run_json_query(
            python_executable,
            "import json; from packaging.tags import sys_tags; print(json.dumps([str(t) for t in sys_tags()]))",
        )
        if isinstance(parsed, list) and all(isinstance(tag, str) for tag in parsed):
            return tuple(parsed)
        return None

    def get_marker_environment(self, python_executable: str) -> dict[str, str] | None:
        """Query PEP 508 marker values only from the requested interpreter."""
        parsed = _run_json_query(
            python_executable,
            "import json; from packaging.markers import default_environment; "
            "env = default_environment(); env['extra'] = ''; print(json.dumps(env))",
        )
        if isinstance(parsed, dict) and all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parsed.items()
        ):
            return parsed
        return None

    def get_installed_packages(
        self, python_executable: str
    ) -> dict[str, str] | None:
        """Return target distributions; scan installed metadata on Python 3.6–3.7."""
        code = r"""
import json
try:
    import importlib.metadata as metadata
except ImportError:
    import glob, os, sys
    from email.parser import Parser
    packages = {}
    for root in dict.fromkeys(p for p in sys.path if p and os.path.isdir(p)):
        patterns = (os.path.join(root, '*.dist-info', 'METADATA'),
                    os.path.join(root, '*.egg-info', 'PKG-INFO'),
                    os.path.join(root, '*.egg-info'))
        for pattern in patterns:
            for filename in glob.glob(pattern):
                if os.path.isdir(filename):
                    filename = os.path.join(filename, 'PKG-INFO')
                if not os.path.isfile(filename):
                    continue
                try:
                    with open(filename, encoding='utf-8', errors='replace') as stream:
                        headers = Parser().parsestr(stream.read())
                except (IOError, OSError):
                    continue
                name, version = headers.get('Name'), headers.get('Version')
                if name and version:
                    packages[name] = version
else:
    packages = {(d.metadata.get('Name') or ''): d.version
                for d in metadata.distributions() if d.metadata.get('Name')}
print(json.dumps(packages))
"""
        parsed = _run_json_query(python_executable, code)
        if isinstance(parsed, dict) and all(
            isinstance(name, str) and isinstance(version, str)
            for name, version in parsed.items()
        ):
            return {
                _normalize_dist_name(name): version
                for name, version in parsed.items()
                if name
            }
        return None

    def install_wheel_package(
        self,
        python_executable: str,
        wheel_path: str,
        network_timeout: float = 15.0,
        constraint_file: str | None = None,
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
        ]
        if constraint_file is not None:
            cmd.extend(["--constraint", constraint_file])
        cmd.append(wheel_path)
        try:
            proc = subprocess.run(
                cmd,
                env=pip_env,
                capture_output=True,
                text=True,
                timeout=max(180.0, network_timeout * 12.0),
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
    def _has_ipykernel(python_exe: str) -> IpykernelProbeStatus:
        """Probe whether ipykernel can be imported, distinguishing timeout from absence."""
        try:
            proc = subprocess.run(
                [python_exe, "-c", "import ipykernel"],
                env=_isolated_probe_env(),
                capture_output=True,
                text=True,
                timeout=_IPYKERNEL_PROBE_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return IpykernelProbeStatus.TIMEOUT
        return (
            IpykernelProbeStatus.AVAILABLE
            if proc.returncode == 0
            else IpykernelProbeStatus.UNAVAILABLE
        )
