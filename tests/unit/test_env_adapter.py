from types import SimpleNamespace

import pytest

from nb_repro.adapters.secondary import env_adapter
from nb_repro.adapters.secondary.env_adapter import (
    IpykernelProbeStatus,
    LocalEnvironmentAdapter,
)
from nb_repro.domain.models import KernelExecutionError


def isolate_discovery_sources(monkeypatch, tmp_path, *, which, launcher_paths=()):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "program-files"))
    monkeypatch.setattr(env_adapter.shutil, "which", which)
    monkeypatch.setattr(
        env_adapter, "_windows_launcher_interpreters", lambda _launcher: tuple(launcher_paths)
    )


def test_discovery_includes_historical_and_newer_python(monkeypatch, tmp_path):
    paths = {f"python3.{minor}": tmp_path / f"python3.{minor}" for minor in (6, 9, 11, 12, 14)}
    for path in paths.values():
        path.touch()
    isolate_discovery_sources(monkeypatch, tmp_path, which=lambda _name: None)
    monkeypatch.setattr(env_adapter.sys, "executable", str(paths["python3.12"]))
    monkeypatch.setattr(env_adapter.sys, "_base_executable", str(paths["python3.12"]), raising=False)
    versions = {str(path): (3, int(name.split(".")[-1]), 1) for name, path in paths.items()}
    monkeypatch.setattr(env_adapter, "_probe_python_version", lambda exe: versions[exe])

    found = LocalEnvironmentAdapter().discover_python_candidates()

    assert {version[:2] for _exe, version in found} == {(3, 6), (3, 9), (3, 11), (3, 12), (3, 14)}


def test_discovery_deduplicates_resolved_executables(monkeypatch, tmp_path):
    executable = tmp_path / "python3.9.exe"
    executable.touch()
    isolate_discovery_sources(
        monkeypatch,
        tmp_path,
        which=lambda _name: str(executable),
    )
    monkeypatch.setattr(env_adapter.sys, "executable", str(executable))
    monkeypatch.setattr(env_adapter.sys, "_base_executable", str(executable), raising=False)
    monkeypatch.setattr(env_adapter, "_probe_python_version", lambda _exe: (3, 9, 18))

    found = LocalEnvironmentAdapter().discover_python_candidates()

    assert found == ((str(executable), (3, 9, 18)),)


def test_windows_launcher_returns_paths_with_spaces(monkeypatch):
    monkeypatch.setattr(
        env_adapter.subprocess, "run",
        lambda *_a, **_k: SimpleNamespace(
            returncode=0,
            stdout=' -V:3.9 C:\\Users\\A User\\Python39\\python.exe\n -V:3.12 * C:\\Python312\\python.exe\n',
        ),
    )

    paths = env_adapter._windows_launcher_interpreters("py")

    assert paths == (r"C:\Users\A User\Python39\python.exe", r"C:\Python312\python.exe")


def test_discovery_uses_windows_launcher(monkeypatch):
    monkeypatch.setattr(env_adapter, "os", SimpleNamespace(name="nt", environ={}, pathsep=";"))
    monkeypatch.setattr(env_adapter.shutil, "which", lambda name: "py.exe" if name == "py" else None)
    monkeypatch.setattr(env_adapter, "_windows_launcher_interpreters", lambda _exe: (r"C:\Custom Python\python39\python.exe",))
    monkeypatch.setattr(env_adapter.Path, "is_file", lambda _path: True)
    monkeypatch.setattr(env_adapter.Path, "resolve", lambda path: path)
    monkeypatch.setattr(env_adapter, "_probe_python_version", lambda exe: (3, 9, 18) if "python39" in exe else None)
    monkeypatch.setattr(env_adapter.sys, "executable", "host-python")
    monkeypatch.setattr(env_adapter.sys, "_base_executable", "host-python", raising=False)

    found = LocalEnvironmentAdapter().discover_python_candidates()

    assert found == ((r"C:\Custom Python\python39\python.exe", (3, 9, 18)),)


def test_create_venv_uses_selected_executable(monkeypatch, tmp_path):
    selected = tmp_path / "python3.9"
    selected.touch()
    calls = []
    monkeypatch.setattr(env_adapter.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    monkeypatch.setattr(
        LocalEnvironmentAdapter,
        "_has_ipykernel",
        staticmethod(lambda _exe: IpykernelProbeStatus.AVAILABLE),
    )
    venv_dir = tmp_path / "kernel-venv"
    venv_python = env_adapter._venv_python_path(venv_dir)
    venv_python.parent.mkdir(parents=True)
    venv_python.touch()

    result = LocalEnvironmentAdapter().create_isolated_venv(str(venv_dir), str(selected))

    assert calls[0][:3] == [str(selected), "-m", "venv"]
    assert result == str(venv_python)


def test_target_python_query_failure_is_not_replaced_by_host(monkeypatch):
    adapter = LocalEnvironmentAdapter()
    monkeypatch.setattr(env_adapter, "_probe_python_version", lambda _exe: None)
    monkeypatch.setattr(
        adapter, "get_host_python_version",
        lambda: (_ for _ in ()).throw(AssertionError("host version must not be queried")),
    )

    assert adapter.get_python_version("broken-python") is None


def test_target_wheel_tag_query_failure_is_not_replaced_by_host(monkeypatch):
    monkeypatch.setattr(env_adapter, "_run_json_query", lambda *_a, **_k: None)

    assert LocalEnvironmentAdapter().get_wheel_tags("python3.8") is None


def test_target_marker_environment_is_queried_from_target_and_not_host(monkeypatch):
    calls = []
    expected = {
        "implementation_name": "cpython",
        "implementation_version": "3.12.0",
        "os_name": "nt",
        "platform_machine": "AMD64",
        "platform_release": "target-release",
        "platform_system": "Windows",
        "platform_version": "target-version",
        "python_full_version": "3.12.0",
        "platform_python_implementation": "CPython",
        "python_version": "3.12",
        "sys_platform": "win32",
        "extra": "",
    }
    monkeypatch.setattr(
        env_adapter,
        "_run_json_query",
        lambda executable, code: calls.append((executable, code)) or expected,
    )

    assert LocalEnvironmentAdapter().get_marker_environment("isolated-python") == expected
    assert calls[0][0] == "isolated-python"
    assert "default_environment" in calls[0][1]


def test_failed_target_package_query_is_distinct_from_valid_empty_result(monkeypatch):
    adapter = LocalEnvironmentAdapter()
    monkeypatch.setattr(env_adapter, "_run_json_query", lambda *_a, **_k: None)
    assert adapter.get_installed_packages("python3.7") is None

    monkeypatch.setattr(env_adapter, "_run_json_query", lambda *_a, **_k: {})
    assert adapter.get_installed_packages("python3.7") == {}


def test_failed_target_stdlib_query_is_distinct_from_valid_empty_result(monkeypatch):
    adapter = LocalEnvironmentAdapter()
    monkeypatch.setattr(env_adapter, "_run_json_query", lambda *_a, **_k: None)
    assert adapter.get_stdlib_modules("python3.9") is None

    monkeypatch.setattr(env_adapter, "_run_json_query", lambda *_a, **_k: [])
    assert adapter.get_stdlib_modules("python3.9") == frozenset()


def _prepare_venv_test(
    tmp_path,
    monkeypatch,
    has_kernel_results,
    *,
    pip_results=((1, "no cached wheel"), (0, "")),
):
    selected = tmp_path / "python3.6"
    venv_dir = tmp_path / "kernel-venv"
    venv_python = env_adapter._venv_python_path(venv_dir)
    venv_python.parent.mkdir(parents=True)
    venv_python.touch()
    calls = []
    install_results = iter(pip_results)

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if "install" in command:
            code, error = next(install_results)
            if code == "timeout":
                raise env_adapter.subprocess.TimeoutExpired(command, kwargs["timeout"])
            return SimpleNamespace(returncode=code, stdout="", stderr=error)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(env_adapter.subprocess, "run", run)
    monkeypatch.setattr(
        LocalEnvironmentAdapter,
        "_has_ipykernel",
        staticmethod(lambda _exe: next(has_kernel_results)),
    )
    monkeypatch.setattr(env_adapter.shutil, "copy2", lambda *_a, **_k: pytest.fail("host package copy attempted"))
    return selected, venv_dir, venv_python, calls


@pytest.mark.parametrize(
    ("network_timeout", "expected_process_timeout"),
    [(2.0, 60.0), (20.0, 120.0)],
)
def test_ipykernel_install_uses_selected_interpreters_pip_resolver(
    tmp_path, monkeypatch, network_timeout, expected_process_timeout
):
    has_results = iter([
        IpykernelProbeStatus.UNAVAILABLE,
        IpykernelProbeStatus.UNAVAILABLE,
        IpykernelProbeStatus.AVAILABLE,
    ])
    selected, venv_dir, venv_python, calls = _prepare_venv_test(
        tmp_path, monkeypatch, has_results,
        pip_results=((1, "no cached wheel"), (0, "installed compatible release")),
    )
    adapter = LocalEnvironmentAdapter()

    result = adapter.create_isolated_venv(str(venv_dir), str(selected), network_timeout)

    assert result == str(venv_python)
    assert calls[0][0][:3] == [str(selected), "-m", "venv"]
    assert "--system-site-packages" not in calls[0][0]
    pip_calls = [command for command, _kwargs in calls if "install" in command]
    assert len(pip_calls) == 2
    assert all(command[0] == str(venv_python) for command in pip_calls)
    assert all(command[-1] == "ipykernel" for command in pip_calls)
    assert all("--only-binary=:all:" in command for command in pip_calls)
    assert all("--no-deps" not in command for command in pip_calls)

    pip_call_kwargs = [
        kwargs for command, kwargs in calls if "install" in command
    ]
    assert len(pip_call_kwargs) == 2
    assert pip_call_kwargs[1]["timeout"] == expected_process_timeout

@pytest.mark.parametrize(
    ("offline_error", "online_error", "expected_code", "expected_detail"),
    [
        (
            "no cached wheel",
            "ERROR: No matching distribution found for ipykernel",
            "ipykernel_no_compatible_binary",
            "No matching distribution found",
        ),
        (
            "no cached wheel",
            "Ignored releases require a different Python version (Requires-Python >=3.8)",
            "ipykernel_requires_python_incompatible",
            "Requires-Python",
        ),
        (
            "no cached wheel",
            "Could not fetch URL: Connection timed out",
            "ipykernel_install_network_error",
            "Could not fetch URL",
        ),
        (
            "no cached wheel",
            "Permission denied while writing site-packages",
            "ipykernel_install_environment_error",
            "Permission denied",
        ),
        (
            "no cached wheel",
            "subprocess-exited-with-error; details unavailable",
            "ipykernel_installation_failed",
            "subprocess-exited-with-error",
        ),
    ],
)
def test_ipykernel_install_classifies_pip_failure(
    tmp_path, monkeypatch, offline_error, online_error, expected_code, expected_detail
):
    has_results = iter([
        IpykernelProbeStatus.UNAVAILABLE,
        IpykernelProbeStatus.UNAVAILABLE,
        IpykernelProbeStatus.UNAVAILABLE,
    ])
    selected, venv_dir, _venv_python, calls = _prepare_venv_test(
        tmp_path, monkeypatch, has_results,
        pip_results=(
            (1, offline_error),
            (1, online_error),
        ),
    )
    adapter = LocalEnvironmentAdapter()

    with pytest.raises(KernelExecutionError) as exc_info:
        adapter.create_isolated_venv(str(venv_dir), str(selected), network_timeout=2)

    assert expected_code in str(exc_info.value)
    assert expected_detail in str(exc_info.value)
    pip_calls = [command for command, _kwargs in calls if "install" in command]
    assert len(pip_calls) == 2
    assert all(command[0] == str(env_adapter._venv_python_path(venv_dir)) for command in pip_calls)


def test_ipykernel_install_timeout_is_classified_as_network_error(tmp_path, monkeypatch):
    selected, venv_dir, _venv_python, _calls = _prepare_venv_test(
        tmp_path,
        monkeypatch,
        iter([
            IpykernelProbeStatus.UNAVAILABLE,
            IpykernelProbeStatus.UNAVAILABLE,
            IpykernelProbeStatus.UNAVAILABLE,
        ]),
        pip_results=((1, "no cached wheel"), ("timeout", "")),
    )

    with pytest.raises(KernelExecutionError) as exc_info:
        LocalEnvironmentAdapter().create_isolated_venv(
            str(venv_dir), str(selected), network_timeout=2
        )

    assert "ipykernel_install_network_error" in str(exc_info.value)
    assert "online pip install timed out" in str(exc_info.value)


def test_ipykernel_install_does_not_copy_host_packages(tmp_path, monkeypatch):
    selected, venv_dir, _venv_python, calls = _prepare_venv_test(
        tmp_path,
        monkeypatch,
        iter([
            IpykernelProbeStatus.UNAVAILABLE,
            IpykernelProbeStatus.UNAVAILABLE,
            IpykernelProbeStatus.UNAVAILABLE,
        ]),
        pip_results=(
            (1, "no cached wheel"),
            (1, "No matching distribution found for ipykernel"),
        ),
    )
    adapter = LocalEnvironmentAdapter()
    monkeypatch.setattr(
        adapter,
        "get_host_python_version",
        lambda: pytest.fail("host Python must not participate in kernel setup"),
    )

    with pytest.raises(KernelExecutionError, match="ipykernel_no_compatible_binary"):
        adapter.create_isolated_venv(str(venv_dir), str(selected), network_timeout=2)

    assert len([command for command, _kwargs in calls if "install" in command]) == 2

@pytest.mark.parametrize(
    ("network_timeout", "expected_pip_timeout", "expected_process_timeout"),
    [
        (2.0, "2", 180.0),
        (15.0, "15", 180.0),
        (20.0, "20", 240.0),
    ],
)
def test_install_wheel_package_uses_separate_network_and_process_timeouts(
    monkeypatch,
    network_timeout,
    expected_pip_timeout,
    expected_process_timeout,
):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(env_adapter.subprocess, "run", fake_run)

    result = LocalEnvironmentAdapter().install_wheel_package(
        "/tmp/venv/bin/python",
        "/tmp/example_package.whl",
        network_timeout=network_timeout,
    )

    assert result == (True, "")
    assert len(calls) == 1

    command, kwargs = calls[0]
    assert command[command.index("--timeout") + 1] == expected_pip_timeout
    assert command[command.index("--retries") + 1] == "0"
    assert kwargs["timeout"] == expected_process_timeout
    assert kwargs["check"] is False
    assert kwargs["env"]["PIP_REQUIRE_VIRTUALENV"] == "1"


def test_install_wheel_package_classifies_process_timeout(monkeypatch):
    def fake_run(command, **kwargs):
        raise env_adapter.subprocess.TimeoutExpired(
            command, kwargs["timeout"]
        )

    monkeypatch.setattr(env_adapter.subprocess, "run", fake_run)

    result = LocalEnvironmentAdapter().install_wheel_package(
        "/tmp/venv/bin/python",
        "/tmp/example_package.whl",
        network_timeout=15.0,
    )

    assert result == (False, "pip install timed out after 180.0s")


def test_has_ipykernel_distinguishes_available_unavailable_and_timeout(monkeypatch):
    seen_timeouts = []

    def fake_run_ok(command, **kwargs):
        seen_timeouts.append(kwargs["timeout"])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(env_adapter.subprocess, "run", fake_run_ok)
    assert LocalEnvironmentAdapter._has_ipykernel("python") is IpykernelProbeStatus.AVAILABLE

    def fake_run_missing(command, **kwargs):
        seen_timeouts.append(kwargs["timeout"])
        return SimpleNamespace(returncode=1, stdout="", stderr="No module named ipykernel")

    monkeypatch.setattr(env_adapter.subprocess, "run", fake_run_missing)
    assert LocalEnvironmentAdapter._has_ipykernel("python") is IpykernelProbeStatus.UNAVAILABLE

    def fake_run_timeout(command, **kwargs):
        seen_timeouts.append(kwargs["timeout"])
        raise env_adapter.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(env_adapter.subprocess, "run", fake_run_timeout)
    status = LocalEnvironmentAdapter._has_ipykernel("python")
    assert status is IpykernelProbeStatus.TIMEOUT
    assert status is not False
    assert seen_timeouts == [10, 10, 10]


def test_create_venv_initial_ipykernel_check_timeout_avoids_redundant_install(
    tmp_path, monkeypatch
):
    selected, venv_dir, _venv_python, calls = _prepare_venv_test(
        tmp_path,
        monkeypatch,
        iter([IpykernelProbeStatus.TIMEOUT]),
    )

    with pytest.raises(KernelExecutionError) as exc_info:
        LocalEnvironmentAdapter().create_isolated_venv(
            str(venv_dir), str(selected), network_timeout=5.0
        )

    assert "ipykernel_verification_timeout" in str(exc_info.value)
    assert "initial_check" in str(exc_info.value)
    pip_calls = [command for command, _kwargs in calls if "install" in command]
    assert pip_calls == []


@pytest.mark.parametrize(
    ("offline_rc", "offline_msg"),
    [
        (0, ""),
        (1, "no cached wheel"),
    ],
)
def test_create_venv_post_offline_ipykernel_timeout_avoids_online_install(
    tmp_path, monkeypatch, offline_rc, offline_msg
):
    selected, venv_dir, _venv_python, calls = _prepare_venv_test(
        tmp_path,
        monkeypatch,
        iter([IpykernelProbeStatus.UNAVAILABLE, IpykernelProbeStatus.TIMEOUT]),
        pip_results=((offline_rc, offline_msg),),
    )

    with pytest.raises(KernelExecutionError) as exc_info:
        LocalEnvironmentAdapter().create_isolated_venv(
            str(venv_dir), str(selected), network_timeout=5.0
        )

    msg = str(exc_info.value)
    assert "ipykernel_verification_timeout" in msg
    assert "post_offline_install" in msg
    assert "offline:" in msg
    if offline_msg:
        assert offline_msg in msg
    else:
        assert "exited with code 0" in msg
    pip_calls = [command for command, _kwargs in calls if "install" in command]
    assert len(pip_calls) == 1
    assert "--no-index" in pip_calls[0]


@pytest.mark.parametrize(
    ("online_rc", "online_msg"),
    [
        (0, ""),
        (1, "No matching distribution found for ipykernel"),
    ],
)
def test_create_venv_post_online_ipykernel_timeout_reports_specific_diagnostic(
    tmp_path, monkeypatch, online_rc, online_msg
):
    selected, venv_dir, _venv_python, calls = _prepare_venv_test(
        tmp_path,
        monkeypatch,
        iter(
            [
                IpykernelProbeStatus.UNAVAILABLE,
                IpykernelProbeStatus.UNAVAILABLE,
                IpykernelProbeStatus.TIMEOUT,
            ]
        ),
        pip_results=((1, "no cached wheel"), (online_rc, online_msg)),
    )

    with pytest.raises(KernelExecutionError) as exc_info:
        LocalEnvironmentAdapter().create_isolated_venv(
            str(venv_dir), str(selected), network_timeout=5.0
        )

    msg = str(exc_info.value)
    assert "ipykernel_verification_timeout" in msg
    assert "post_online_install" in msg
    assert "offline: no cached wheel" in msg
    assert "online:" in msg
    assert "ipykernel_no_compatible_binary" not in msg
    assert "ipykernel_installation_failed" not in msg
    pip_calls = [command for command, _kwargs in calls if "install" in command]
    assert len(pip_calls) == 2


def test_create_venv_handles_explicit_available_and_unavailable_enum_states(
    tmp_path, monkeypatch
):
    selected1, venv_dir1, venv_python1, calls1 = _prepare_venv_test(
        tmp_path / "case_avail",
        monkeypatch,
        iter([IpykernelProbeStatus.AVAILABLE]),
    )
    res1 = LocalEnvironmentAdapter().create_isolated_venv(
        str(venv_dir1), str(selected1), network_timeout=5.0
    )
    assert res1 == str(venv_python1)
    assert [cmd for cmd, _kw in calls1 if "install" in cmd] == []

    selected2, venv_dir2, venv_python2, calls2 = _prepare_venv_test(
        tmp_path / "case_unavail_then_ok",
        monkeypatch,
        iter([IpykernelProbeStatus.UNAVAILABLE, IpykernelProbeStatus.AVAILABLE]),
        pip_results=((0, ""),),
    )
    res2 = LocalEnvironmentAdapter().create_isolated_venv(
        str(venv_dir2), str(selected2), network_timeout=5.0
    )
    assert res2 == str(venv_python2)
    assert len([cmd for cmd, _kw in calls2 if "install" in cmd]) == 1
