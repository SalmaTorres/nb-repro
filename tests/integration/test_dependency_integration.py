"""Integration tests for Increment 2 dependency resolution, local PyPI registry, and pip isolation."""

from __future__ import annotations

import base64
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import threading
import venv
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import nbformat
import pytest

from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter
from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.adapters.secondary.manifest_text_reader import UTF8ManifestTextReader
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.adapters.secondary.pypi_adapter import PyPIRegistryAdapter
from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.application.dependency_resolution import DependencyResolutionService
from nb_repro.application.manifest_constraint_resolver import ManifestConstraintResolver
from nb_repro.domain.models import (
    ExecutionStatus,
    RegistryLookupError,
    ResolutionStatus,
    RuntimeConfig,
)


@pytest.fixture(scope="module")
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

    wheelhouse = Path(__file__).resolve().parents[1] / "wheelhouse" / wheelhouse_name
    if not wheelhouse.is_dir() or not any(wheelhouse.glob("ipykernel-*.whl")):
        hint = (
            " Create it from Ubuntu with: python3.12 -m pip download "
            "--only-binary=:all: --dest tests/wheelhouse/linux_x86_64_py312 "
            "ipykernel==7.4.0."
            if wheelhouse_name == "linux_x86_64_py312"
            else ""
        )
        raise RuntimeError(f"Integration-test ipykernel wheelhouse is missing: {wheelhouse}.{hint}")
    return wheelhouse


def _b64_sha256(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _build_pure_python_wheel(
    dest_dir: Path,
    *,
    dist_name: str,
    version: str,
    module_files: dict[str, str],
    requires_dist: tuple[str, ...] = (),
    requires_python: str = ">=3.8",
) -> tuple[Path, str]:
    """Build a valid PEP 427 pure-Python .whl file and return (path, hex_sha256)."""
    norm_dist = dist_name.replace("-", "_")
    filename = f"{norm_dist}-{version}-py3-none-any.whl"
    wheel_path = dest_dir / filename
    dist_info = f"{norm_dist}-{version}.dist-info"

    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {dist_name}",
        f"Version: {version}",
        f"Requires-Python: {requires_python}",
    ]
    for req in requires_dist:
        metadata_lines.append(f"Requires-Dist: {req}")
    metadata_bytes = ("\n".join(metadata_lines) + "\n").encode("utf-8")

    wheel_bytes = (
        "Wheel-Version: 1.0\n"
        "Generator: nb-repro-test\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")

    top_levels = sorted({rel.split("/")[0].removesuffix(".py") for rel in module_files})
    top_level_bytes = ("\n".join(top_levels) + "\n").encode("utf-8")

    entries: list[tuple[str, bytes]] = [
        (rel, code.encode("utf-8")) for rel, code in module_files.items()
    ]
    entries.extend(
        [
            (f"{dist_info}/METADATA", metadata_bytes),
            (f"{dist_info}/WHEEL", wheel_bytes),
            (f"{dist_info}/top_level.txt", top_level_bytes),
        ]
    )

    record_lines = [f"{rel},sha256={_b64_sha256(content)},{len(content)}" for rel, content in entries]
    record_lines.append(f"{dist_info}/RECORD,,")
    record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in entries:
            zf.writestr(rel, content)
        zf.writestr(f"{dist_info}/RECORD", record_bytes)

    hex_sha = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    return wheel_path, hex_sha


class _MockPyPIHandler(SimpleHTTPRequestHandler):
    metadata_map: dict[str, dict] = {}
    packages_dir: Path = Path(".")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/pypi/broken-500/json":
            self.send_response(500)
            self.end_headers()
            return
        if self.path.startswith("/pypi/") and self.path.endswith("/json"):
            pkg = self.path[len("/pypi/") : -len("/json")]
            payload = self.metadata_map.get(pkg)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/packages/"):
            fname = self.path[len("/packages/") :]
            fpath = self.packages_dir / fname
            if not fpath.is_file():
                self.send_response(404)
                self.end_headers()
                return
            raw = fpath.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()


@pytest.fixture
def local_pypi_server(tmp_path: Path, ipykernel_wheelhouse: Path):
    """Serve local wheels and PyPI JSON API over HTTP on 127.0.0.1."""
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    for wheel in ipykernel_wheelhouse.glob("*.whl"):
        shutil.copy2(wheel, wheelhouse / wheel.name)

    helper_whl, helper_sha = _build_pure_python_wheel(
        wheelhouse,
        dist_name="dep-helper",
        version="1.0.0",
        module_files={
            "dep_helper/__init__.py": "def token():\n    return 'transitive-ok'\n",
        },
    )
    pyyaml_whl, pyyaml_sha = _build_pure_python_wheel(
        wheelhouse,
        dist_name="PyYAML",
        version="6.0.2",
        module_files={
            "yaml/__init__.py": (
                "import dep_helper\n"
                "def safe_load(val):\n"
                "    return f'{val}:{dep_helper.token()}'\n"
            ),
        },
        requires_dist=("dep-helper>=1.0.0",),
    )
    broken_whl, broken_sha = _build_pure_python_wheel(
        wheelhouse,
        dist_name="broken-pkg",
        version="1.0.0",
        module_files={"broken_pkg/__init__.py": "VALUE = 1\n"},
        requires_dist=("nonexistent-transitive-pkg>=99.0",),
    )
    incompat_whl, incompat_sha = _build_pure_python_wheel(
        wheelhouse,
        dist_name="future-only",
        version="2.0.0",
        module_files={"future_only/__init__.py": "X = 1\n"},
        requires_python=">=3.99",
    )

    class _BoundHandler(_MockPyPIHandler):
        pass

    port_holder: dict[str, int] = {}

    def _make_metadata(base_url: str) -> dict[str, dict]:
        return {
            "PyYAML": {
                "info": {"name": "PyYAML", "requires_python": ">=3.8"},
                "releases": {
                    "6.0.2": [
                        {
                            "filename": pyyaml_whl.name,
                            "packagetype": "bdist_wheel",
                            "url": f"{base_url}/packages/{pyyaml_whl.name}",
                            "digests": {"sha256": pyyaml_sha},
                            "requires_python": ">=3.8",
                            "yanked": False,
                        }
                    ]
                },
            },
            "broken-pkg": {
                "info": {"name": "broken-pkg", "requires_python": ">=3.8"},
                "releases": {
                    "1.0.0": [
                        {
                            "filename": broken_whl.name,
                            "packagetype": "bdist_wheel",
                            "url": f"{base_url}/packages/{broken_whl.name}",
                            "digests": {"sha256": broken_sha},
                            "requires_python": ">=3.8",
                            "yanked": False,
                        }
                    ]
                },
            },
            "future-only": {
                "info": {"name": "future-only", "requires_python": ">=3.99"},
                "releases": {
                    "2.0.0": [
                        {
                            "filename": incompat_whl.name,
                            "packagetype": "bdist_wheel",
                            "url": f"{base_url}/packages/{incompat_whl.name}",
                            "digests": {"sha256": incompat_sha},
                            "requires_python": ">=3.99",
                            "yanked": False,
                        }
                    ]
                },
            },
        }

    _BoundHandler.packages_dir = wheelhouse
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BoundHandler)
    port = server.server_address[1]
    port_holder["port"] = port
    base_url = f"http://127.0.0.1:{port}"
    _BoundHandler.metadata_map = _make_metadata(base_url)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {
            "base_url": base_url,
            "wheelhouse": wheelhouse,
            "pyyaml_whl": pyyaml_whl,
            "pyyaml_sha": pyyaml_sha,
            "helper_whl": helper_whl,
            "metadata_map": _BoundHandler.metadata_map,
        }
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def repeated_attempt_pypi_server(tmp_path: Path):
    """Serve an installable wheel whose import repeats the same missing-module failure."""
    package_name = "repeated-import-probe"
    module_name = "repeated_import_probe"
    wheelhouse = tmp_path / "repeated_attempt_wheelhouse"
    wheelhouse.mkdir()
    wheel, wheel_sha = _build_pure_python_wheel(
        wheelhouse,
        dist_name=package_name,
        version="1.0.0",
        module_files={
            f"{module_name}/__init__.py": (
                f'raise ModuleNotFoundError("No module named \'{module_name}\'")\n'
            ),
        },
        requires_python=">=3.12",
    )

    class _RepeatedAttemptHandler(_MockPyPIHandler):
        pass

    _RepeatedAttemptHandler.packages_dir = wheelhouse
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RepeatedAttemptHandler)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    _RepeatedAttemptHandler.metadata_map = {
        package_name: {
            "info": {
                "name": package_name,
                "version": "1.0.0",
                "requires_python": ">=3.12",
            },
            "releases": {
                "1.0.0": [
                    {
                        "filename": wheel.name,
                        "packagetype": "bdist_wheel",
                        "url": f"{base_url}/packages/{wheel.name}",
                        "digests": {"sha256": wheel_sha},
                        "requires_python": ">=3.12",
                        "yanked": False,
                    }
                ]
            },
        }
    }

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {"base_url": base_url, "package_name": package_name, "module_name": module_name}
    finally:
        server.shutdown()
        server.server_close()


class TestDependencyIntegration:
    """Real adapter integration tests for PyPI lookup, isolated pip install, and kernel re-run."""

    @pytest.fixture(autouse=True)
    def _offline_ipykernel_installation(self, monkeypatch, ipykernel_wheelhouse):
        monkeypatch.setenv("PIP_NO_INDEX", "1")
        monkeypatch.setenv("PIP_FIND_LINKS", str(ipykernel_wheelhouse))

    def test_repeated_missing_module_is_skipped_after_successful_wheel_install(
        self,
        tmp_path: Path,
        repeated_attempt_pypi_server: dict,
    ) -> None:
        project = tmp_path / "repeated_import_project"
        project.mkdir()
        notebook_path = project / "repeated_import.ipynb"
        module_name = repeated_attempt_pypi_server["module_name"]
        notebook = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    source=f"import {module_name}\nprint('loaded')",
                    id="repeated-import-cell",
                    execution_count=1,
                    outputs=[nbformat.v4.new_output("stream", name="stdout", text="loaded\n")],
                )
            ],
            metadata={
                "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
                "language_info": {
                    "name": "python",
                    "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
                },
            },
        )
        nbformat.write(notebook, notebook_path)

        orchestrator = ReproducibilityOrchestrator(
            fs_port=FsAdapter(),
            env_port=LocalEnvironmentAdapter(),
            kernel_port=JupyterKernelAdapter(),
            registry_port=PyPIRegistryAdapter(
                base_url=f"{repeated_attempt_pypi_server['base_url']}/pypi"
            ),
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        report = orchestrator.verify_notebook(
            notebook_path=str(notebook_path),
            project_root=str(project),
            config=RuntimeConfig(
                max_retries=1,
                network_timeout=120.0,
                cell_timeout=30.0,
                doc_timeout=300.0,
            ),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 2
        assert all(cycle.status is ExecutionStatus.FAILED for cycle in report.cycles)
        assert all(
            f"No module named '{module_name}'" in cycle.cell_results[0].error_message
            for cycle in report.cycles
        )
        assert report.installed_dependencies == (
            f"{repeated_attempt_pypi_server['package_name']}==1.0.0",
        )

        first_cycle_decisions = [
            inconsistency.evidence.get("decision")
            for inconsistency in report.cycles[0].inconsistencies
        ]
        second_cycle_findings = report.cycles[1].inconsistencies
        assert "installed_verified_wheel" in first_cycle_decisions
        assert len(second_cycle_findings) == 1
        assert second_cycle_findings[0].evidence["decision"] == "skipped_repeated_attempt"
        assert second_cycle_findings[0].cycle_number == 2

        report_decisions = [
            inconsistency.evidence.get("decision") for inconsistency in report.inconsistencies
        ]
        assert "installed_verified_wheel" in report_decisions
        assert "skipped_repeated_attempt" in report_decisions

    def test_integration_resolves_divergent_package_and_transitive_dep_in_isolated_venv(
        self,
        tmp_path: Path,
        local_pypi_server: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Point pip transitive resolution to local wheelhouse without network
        monkeypatch.setenv("PIP_NO_INDEX", "1")
        monkeypatch.setenv("PIP_FIND_LINKS", str(local_pypi_server["wheelhouse"]))

        project = tmp_path / "yaml_proj"
        project.mkdir()
        out_dir = tmp_path / "out"
        host_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        nb = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    source="import yaml\nyaml.safe_load('ok')",
                    id="c1",
                    execution_count=1,
                    outputs=[
                        nbformat.v4.new_output(
                            "execute_result",
                            execution_count=1,
                            data={"text/plain": "'ok:transitive-ok'"},
                        )
                    ],
                )
            ],
            metadata={
                "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
                "language_info": {"name": "python", "version": host_ver},
            },
        )
        nb_path = project / "demo_yaml.ipynb"
        nbformat.write(nb, nb_path)

        fs = FsAdapter()
        before_sha = fs.compute_directory_sha256(str(project))

        orchestrator = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=LocalEnvironmentAdapter(),
            kernel_port=JupyterKernelAdapter(),
            registry_port=PyPIRegistryAdapter(base_url=f"{local_pypi_server['base_url']}/pypi"),
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        report = orchestrator.verify_notebook(
            notebook_path=str(nb_path),
            project_root=str(project),
            config=RuntimeConfig(max_retries=2, network_timeout=120.0),
            safety_confirmed=True,
            output_dir=str(out_dir),
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert report.initial_sha256 == before_sha
        assert report.final_sha256 == before_sha
        assert len(report.cycles) == 2
        assert report.cycles[0].status is ExecutionStatus.FAILED
        assert report.cycles[1].status is ExecutionStatus.MATCHED
        assert report.installed_dependencies == ("PyYAML==6.0.2",)
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[0].evidence["package_name"] == "PyYAML"

        # Confirm transitive dep was NOT installed into host Python environment
        with pytest.raises(ModuleNotFoundError):
            __import__("dep_helper")

    def test_manifest_constraints_select_and_install_matching_wheel(
        self,
        tmp_path: Path,
        local_pypi_server: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        wheelhouse = local_pypi_server["wheelhouse"]
        releases = local_pypi_server["metadata_map"]["PyYAML"]["releases"]
        for version in ("6.0.1", "6.0.3"):
            wheel, digest = _build_pure_python_wheel(
                wheelhouse,
                dist_name="PyYAML",
                version=version,
                module_files={"yaml/__init__.py": f"__version__ = {version!r}\n"},
            )
            releases[version] = [{
                "filename": wheel.name,
                "packagetype": "bdist_wheel",
                "url": f"{local_pypi_server['base_url']}/packages/{wheel.name}",
                "digests": {"sha256": digest},
                "requires_python": ">=3.8",
                "yanked": False,
            }]

        monkeypatch.setenv("PIP_NO_INDEX", "1")
        monkeypatch.setenv("PIP_FIND_LINKS", str(wheelhouse))
        project = tmp_path / "constrained_project"
        project.mkdir()
        requirements = project / "requirements.txt"
        pyproject = project / "pyproject.toml"
        requirements.write_text("PyYAML>=6.0.2\n", encoding="utf-8")
        pyproject.write_text('[project]\ndependencies = ["PyYAML<6.0.3"]\n', encoding="utf-8")
        notebook_path = project / "versions.ipynb"
        notebook = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    source="import yaml\nfrom importlib.metadata import version\nprint(version('PyYAML'))",
                    id="version-cell",
                    execution_count=1,
                    outputs=[nbformat.v4.new_output("stream", name="stdout", text="6.0.2\n")],
                )
            ],
            metadata={
                "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
                "language_info": {"name": "python", "version": ".".join(map(str, sys.version_info[:3]))},
            },
        )
        nbformat.write(notebook, notebook_path)

        orchestrator = ReproducibilityOrchestrator(
            fs_port=FsAdapter(),
            env_port=LocalEnvironmentAdapter(),
            kernel_port=JupyterKernelAdapter(),
            registry_port=PyPIRegistryAdapter(base_url=f"{local_pypi_server['base_url']}/pypi"),
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        report = orchestrator.verify_notebook(
            notebook_path=str(notebook_path),
            project_root=str(project),
            config=RuntimeConfig(max_retries=2, network_timeout=120.0),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert len(report.cycles) == 2
        assert report.cycles[0].status is ExecutionStatus.FAILED
        assert report.cycles[1].status is ExecutionStatus.MATCHED
        assert report.installed_dependencies == ("PyYAML==6.0.2",)
        finding = report.inconsistencies[0]
        assert finding.resolution_status is ResolutionStatus.RESOLVED
        evidence = finding.evidence
        assert evidence["selected_version"] == "6.0.2"
        assert set(evidence["effective_specifier"].split(",")) == {">=6.0.2", "<6.0.3"}
        assert set(evidence["manifest_files"]) == {str(requirements.resolve()), str(pyproject.resolve())}
        assert {
            (item["source_file"], item["specifier"], item["active_for_target"])
            for item in evidence["declared_constraints"]
        } == {(str(requirements.resolve()), ">=6.0.2", True), (str(pyproject.resolve()), "<6.0.3", True)}

        # With only the two excluded releases advertised, omitting either bound
        # would allow an installation. Keep the manifests unchanged.
        assert set(releases) == {"6.0.1", "6.0.2", "6.0.3"}
        releases.pop("6.0.2")
        unavailable = orchestrator.verify_notebook(
            notebook_path=str(notebook_path),
            project_root=str(project),
            config=RuntimeConfig(max_retries=2, network_timeout=120.0),
            safety_confirmed=True,
        )
        assert unavailable.final_status is ExecutionStatus.FAILED
        assert unavailable.installed_dependencies == ()
        assert len(unavailable.cycles) == 1
        assert unavailable.inconsistencies[0].evidence["decision"] == "no_version_satisfies_constraint"

    def test_integration_registry_http_404_500_sha256_mismatch_and_record_inspection(
        self,
        tmp_path: Path,
        local_pypi_server: dict,
    ) -> None:
        adapter = PyPIRegistryAdapter(base_url=f"{local_pypi_server['base_url']}/pypi")

        # 404 -> empty dict
        assert adapter.get_package_metadata("does-not-exist", network_timeout=5.0) == {}

        # HTTP 500 -> RegistryLookupError
        with pytest.raises(RegistryLookupError):
            adapter.get_package_metadata("broken-500", network_timeout=5.0)

        # Unreachable port -> RegistryLookupError
        bad_adapter = PyPIRegistryAdapter(base_url="http://127.0.0.1:9/pypi")
        with pytest.raises(RegistryLookupError):
            bad_adapter.get_package_metadata("PyYAML", network_timeout=1.0)

        # SHA-256 mismatch -> deletes file and raises RegistryLookupError
        bad_dest = tmp_path / "tampered.whl"
        with pytest.raises(RegistryLookupError, match="SHA-256 mismatch"):
            adapter.download_wheel(
                f"{local_pypi_server['base_url']}/packages/{local_pypi_server['pyyaml_whl'].name}",
                str(bad_dest),
                expected_sha256="0" * 64,
                network_timeout=5.0,
            )
        assert not bad_dest.exists()

        # Valid download + RECORD inspection
        good_dest = tmp_path / "valid.whl"
        adapter.download_wheel(
            f"{local_pypi_server['base_url']}/packages/{local_pypi_server['pyyaml_whl'].name}",
            str(good_dest),
            expected_sha256=local_pypi_server["pyyaml_sha"],
            network_timeout=5.0,
        )
        assert adapter.inspect_wheel_modules(str(good_dest)) == frozenset({"yaml"})

    def test_integration_rejects_local_module_non_installable_import_error_and_pip_failure(
        self,
        tmp_path: Path,
        local_pypi_server: dict,
        ipykernel_wheelhouse: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fs = FsAdapter()
        host_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

        # Verify local module detection across flat, package, and src/ layouts
        ws = tmp_path / "local_ws"
        ws.mkdir()
        (ws / "local_helper.py").write_text("X = 1\n", encoding="utf-8")
        (ws / "src" / "my_pkg").mkdir(parents=True)
        (ws / "src" / "my_pkg" / "__init__.py").write_text("", encoding="utf-8")
        assert fs.has_local_module(str(ws), "local_helper") is True
        assert fs.has_local_module(str(ws), "my_pkg.sub") is True
        assert fs.has_local_module(str(ws), "external_only") is False

        # Non-installable ImportError ('cannot import name') must fail in 1 cycle without PyPI/pip
        proj_imp = tmp_path / "proj_importerror"
        proj_imp.mkdir()
        nb_imp = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    "from json import nonexistent_symbol_xyz",
                    id="imp1",
                    execution_count=1,
                    outputs=[nbformat.v4.new_output("stream", name="stdout", text="ok")],
                )
            ],
            metadata={"language_info": {"name": "python", "version": host_ver}},
        )
        nbformat.write(nb_imp, proj_imp / "imp.ipynb")

        orch = ReproducibilityOrchestrator(
            fs_port=fs,
            env_port=LocalEnvironmentAdapter(),
            kernel_port=JupyterKernelAdapter(),
            registry_port=PyPIRegistryAdapter(base_url=f"{local_pypi_server['base_url']}/pypi"),
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        hashed_directories: list[Path] = []
        original_directory_hash = fs.compute_directory_sha256

        def record_directory_hash(directory: str) -> str:
            hashed_directories.append(Path(directory).resolve())
            return original_directory_hash(directory)

        monkeypatch.setattr(fs, "compute_directory_sha256", record_directory_hash)
        rep_imp = orch.verify_notebook(
            str(proj_imp / "imp.ipynb"),
            RuntimeConfig(max_retries=3, network_timeout=120.0),
            safety_confirmed=True,
            project_root=str(proj_imp),
        )
        assert rep_imp.final_status is ExecutionStatus.FAILED
        assert len(rep_imp.cycles) == 1
        assert rep_imp.installed_dependencies == ()
        assert rep_imp.inconsistencies[0].evidence["reason"] == "non_installable_import_error"

        # pip install failure when transitive dependency is unavailable offline
        monkeypatch.setenv("PIP_NO_INDEX", "1")
        monkeypatch.setenv("PIP_FIND_LINKS", str(tmp_path / "empty_links"))
        (tmp_path / "empty_links").mkdir()
        for wheel in ipykernel_wheelhouse.glob("*.whl"):
            shutil.copy2(wheel, tmp_path / "empty_links" / wheel.name)

        proj_pip = tmp_path / "proj_pip_fail"
        proj_pip.mkdir()
        nb_pip = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    "import broken_pkg",
                    id="bp1",
                    execution_count=1,
                    outputs=[],
                )
            ],
            metadata={"language_info": {"name": "python", "version": host_ver}},
        )
        nbformat.write(nb_pip, proj_pip / "broken.ipynb")

        rep_pip = orch.verify_notebook(
            str(proj_pip / "broken.ipynb"),
            RuntimeConfig(max_retries=3, network_timeout=120.0),
            safety_confirmed=True,
            project_root=str(proj_pip),
        )
        assert hashed_directories == [
            proj_imp.resolve(), proj_imp.resolve(), proj_pip.resolve(), proj_pip.resolve()
        ]
        assert rep_pip.final_status is ExecutionStatus.FAILED
        assert len(rep_pip.cycles) == 1
        assert rep_pip.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED
        assert rep_pip.inconsistencies[0].evidence["decision"] == "pip_install_failed"

    def test_integration_rejects_wheel_incompatible_with_python_version(
        self,
        tmp_path: Path,
        local_pypi_server: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The fixture publishes future-only==2.0.0 with Requires-Python >=3.99.
        # Skip only if the test interpreter eventually satisfies that constraint.
        if sys.version_info >= (3, 99):
            pytest.skip("The future-only fixture is compatible with this Python version.")

        monkeypatch.setenv("PIP_NO_INDEX", "1")

        project = tmp_path / "future_project"
        project.mkdir()

        host_ver = (
            f"{sys.version_info.major}."
            f"{sys.version_info.minor}."
            f"{sys.version_info.micro}"
        )

        nb = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    source="import future_only",
                    id="future1",
                    execution_count=1,
                    outputs=[],
                )
            ],
            metadata={
                "kernelspec": {
                    "name": "python3",
                    "language": "python",
                    "display_name": "Python 3",
                },
                "language_info": {
                    "name": "python",
                    "version": host_ver,
                },
            },
        )

        nb_path = project / "future_only.ipynb"
        nbformat.write(nb, nb_path)

        orchestrator = ReproducibilityOrchestrator(
            fs_port=FsAdapter(),
            env_port=LocalEnvironmentAdapter(),
            kernel_port=JupyterKernelAdapter(),
            registry_port=PyPIRegistryAdapter(
                base_url=f"{local_pypi_server['base_url']}/pypi"
            ),
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            notebook_path=str(nb_path),
            project_root=str(project),
            config=RuntimeConfig(max_retries=3, network_timeout=120.0),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert report.installed_dependencies == ()

        inconsistency = report.inconsistencies[0]
        assert inconsistency.resolution_status is ResolutionStatus.UNRESOLVED
        assert inconsistency.evidence["decision"] == "incompatible_python_version"
        assert inconsistency.evidence["package_name"] == "future-only"


@pytest.mark.parametrize(
    "scenario", ["fresh", "preinstalled", "conflict", "inactive_marker", "selected_environment"]
)
def test_transitive_manifest_constraints(
    tmp_path: Path, local_pypi_server: dict, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    """Exercise pip's real transitive resolution against local wheels only."""
    wheels = local_pypi_server["wheelhouse"]
    alpha, digest = _build_pure_python_wheel(
        wheels, dist_name="demoalpha", version="1.0.0",
        module_files={"demoalpha/__init__.py": "VALUE = 1\n"},
        requires_dist=("demobeta>=2" if scenario == "conflict" else "demobeta>=1",),
    )
    betas = {}
    for version in ("1.5.0", "2.0.0"):
        betas[version], _ = _build_pure_python_wheel(
            wheels, dist_name="demobeta", version=version,
            module_files={"demobeta/__init__.py": f"VERSION = {version!r}\n"},
        )
    local_pypi_server["metadata_map"]["demoalpha"] = {
        "info": {"name": "demoalpha"},
        "releases": {"1.0.0": [{
            "filename": alpha.name, "packagetype": "bdist_wheel",
            "url": f"{local_pypi_server['base_url']}/packages/{alpha.name}",
            "digests": {"sha256": digest}, "requires_python": ">=3.8", "yanked": False,
        }]},
    }
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(wheels))
    project = tmp_path / "project"
    project.mkdir()
    declaration = (
        'demobeta<2; python_version < "3.0"'
        if scenario == "inactive_marker"
        else "demobeta<3" if scenario == "selected_environment" else "demobeta<2"
    )
    (project / "requirements.txt").write_text(declaration + "\n", encoding="utf-8")
    if scenario == "selected_environment":
        (project / "environment.yml").write_text(
            "dependencies: [demobeta=99]\n", encoding="utf-8"
        )
        (project / "environment_py3.yml").write_text(
            "dependencies:\n  - pip:\n      - demobeta<2\n", encoding="utf-8"
        )
    envdir = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True).create(envdir)
    python = envdir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    setup = [str(python), "-m", "pip", "install", "--no-index", "--no-deps", str(next(wheels.glob("packaging-*.whl")))]
    if scenario == "preinstalled":
        setup.append(str(betas["2.0.0"]))
    subprocess.run(setup, check=True, capture_output=True, text=True)
    adapter = LocalEnvironmentAdapter()
    resolver = ManifestConstraintResolver(adapter, UTF8ManifestTextReader())
    search_result = resolver.find_project_manifest_root(
        str(project / "example.ipynb"),
        str(project),
        "environment_py3.yml" if scenario == "selected_environment" else None,
    )
    service = DependencyResolutionService(
        FsAdapter(), adapter, PyPIRegistryAdapter(local_pypi_server["base_url"] + "/pypi"),
        resolver,
    )
    temp_dirs: list[str] = []
    try:
        result = service.resolve_and_install(
            top_module="demoalpha", missing_module="demoalpha", optional_package_hint=None,
            workdir=str(project), notebook_path=str(project / "example.ipynb"),
            project_root=str(project), venv_python=str(python), network_timeout=15,
            temp_dirs=temp_dirs,
            manifest_search_result=search_result,
        )
        installed = adapter.get_installed_packages(str(python))
        assert installed is not None
        if scenario == "conflict":
            assert not result.installed
            assert result.decision == "pip_install_failed"
            assert "demoalpha" not in installed
            assert "demobeta" not in installed
        else:
            assert result.installed
            assert result.resolution_status is ResolutionStatus.DETECTED
            assert installed["demobeta"] == ("2.0.0" if scenario == "inactive_marker" else "1.5.0")
            if scenario == "inactive_marker":
                assert result.evidence["pip_constraints"] == []
            elif scenario == "selected_environment":
                assert result.evidence["pip_constraints"] == ["demobeta<3", "demobeta<2"]
                assert result.evidence["selected_environment_file"] == str(
                    (project / "environment_py3.yml").resolve()
                )
                assert "demobeta=99" not in str(result.evidence)
            else:
                assert result.evidence["pip_constraints"] == ["demobeta<2"]
    finally:
        for directory in temp_dirs:
            FsAdapter().cleanup_temp_dir(directory)
