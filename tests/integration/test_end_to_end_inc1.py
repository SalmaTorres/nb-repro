"""End-to-end integration tests for Increment 1 (CLI -> Orchestrator -> real FS/venv/Jupyter)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat
import psutil
import pytest
from typer.testing import CliRunner

from nb_repro.adapters.primary import cli
from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter
from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.domain.models import CodeCell, ExecutionStatus, RuntimeConfig, SkipReason


@pytest.fixture
def valid_project(tmp_path: Path) -> Path:
    """Create a real project directory with a valid notebook, auxiliary file, and .git folder."""
    project_dir = tmp_path / "valid_project"
    project_dir.mkdir()

    (project_dir / "data.txt").write_text("hello-repro\n", encoding="utf-8")
    git_dir = project_dir / ".git"
    git_dir.mkdir()
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    host_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("# Demo Notebook", id="cell-md"),
            nbformat.v4.new_code_cell(
                source=(
                    "from pathlib import Path\n"
                    "assert not Path('.git').exists(), '.git must be excluded from isolated copy'\n"
                    "val = Path('data.txt').read_text(encoding='utf-8').strip()\n"
                    "print(f'value={val}')"
                ),
                id="cell-stream",
                execution_count=1,
                outputs=[
                    nbformat.v4.new_output(
                        "stream",
                        name="stdout",
                        text="value=hello-repro\n",
                    )
                ],
            ),
            nbformat.v4.new_code_cell(
                source="21 * 2",
                id="cell-result",
                execution_count=2,
                outputs=[
                    nbformat.v4.new_output(
                        "execute_result",
                        execution_count=2,
                        data={"text/plain": "42"},
                    )
                ],
            ),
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
    nbformat.write(nb, project_dir / "repro.ipynb")
    return project_dir


@pytest.fixture
def nested_project(tmp_path: Path) -> Path:
    project = tmp_path / "nested_project"
    notebooks = project / "notebooks"
    assets = project / "content" / "assets"
    notebooks.mkdir(parents=True)
    assets.mkdir(parents=True)
    (project / ".git").mkdir()
    (assets / "datos.txt").write_text("datos\n", encoding="utf-8")
    (notebooks / "junto.txt").write_text("junto\n", encoding="utf-8")
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(
            source=(
                "from pathlib import Path\n"
                "print(Path('../content/assets/datos.txt').read_text(encoding='utf-8').strip(), "
                "Path('junto.txt').read_text(encoding='utf-8').strip())"
            ),
            id="read-data", execution_count=1,
            outputs=[nbformat.v4.new_output("stream", name="stdout", text="datos junto\n")],
        )],
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
            "language_info": {"name": "python", "version": ".".join(map(str, sys.version_info[:3]))},
        },
    )
    nbformat.write(notebook, notebooks / "repro.ipynb")
    return project


@pytest.fixture
def failing_project(tmp_path: Path) -> Path:
    """Create a real project directory with a notebook whose cell raises an exception."""
    project_dir = tmp_path / "failing_project"
    project_dir.mkdir()

    host_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                source="1 / 0",
                id="cell-boom",
                execution_count=1,
                outputs=[
                    nbformat.v4.new_output(
                        "execute_result",
                        execution_count=1,
                        data={"text/plain": "1"},
                    )
                ],
            ),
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
    nbformat.write(nb, project_dir / "boom.ipynb")
    return project_dir


def _track_created_temp_dirs(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    tracked: list[Path] = []
    original_copy = FsAdapter.create_isolated_copy

    def spy_copy(self: FsAdapter, source_dir: str, dest_dir: str | None = None) -> str:
        created = original_copy(self, source_dir, dest_dir)
        tracked.append(Path(created))
        tracked.append(Path(f"{created}_venv"))
        return created

    monkeypatch.setattr(FsAdapter, "create_isolated_copy", spy_copy)
    return tracked


class TestEndToEndIncrement1:
    """Full CLI-to-kernel integration tests."""

    @pytest.fixture(autouse=True)
    def _offline_ipykernel_installation(self, monkeypatch, ipykernel_wheelhouse):
        monkeypatch.setenv("PIP_NO_INDEX", "1")
        monkeypatch.setenv("PIP_FIND_LINKS", str(ipykernel_wheelhouse))

    def test_nested_notebook_uses_project_copy(
        self, nested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tracked = _track_created_temp_dirs(monkeypatch)
        fs = FsAdapter()
        before = fs.compute_directory_sha256(str(nested_project))
        report = cli.build_use_case().verify_notebook(
            str(nested_project / "notebooks" / "repro.ipynb"),
            config=RuntimeConfig(network_timeout=120), safety_confirmed=True,
        )
        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match
        assert report.initial_sha256 == report.final_sha256 == before
        assert fs.compute_directory_sha256(str(nested_project)) == before
        assert len(tracked) == 2
        assert all(not path.exists() for path in tracked)

    def test_nested_notebook_size_limit_covers_project_root(
        self, nested_project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def unexpected_copy(*_args, **_kwargs):
            pytest.fail("Copy must not start when the project exceeds the limit")

        monkeypatch.setattr(FsAdapter, "create_isolated_copy", unexpected_copy)
        report = cli.build_use_case().verify_notebook(
            str(nested_project / "notebooks" / "repro.ipynb"),
            config=RuntimeConfig(max_workdir_bytes=1), safety_confirmed=True,
        )
        assert report.final_status is ExecutionStatus.SKIPPED
        assert report.skip_reason is SkipReason.WORKDIR_LIMIT_EXCEEDED

    def test_e2e_valid_notebook_returns_0_and_cleans_ephemeral_dirs(
        self,
        valid_project: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tracked_temps = _track_created_temp_dirs(monkeypatch)
        fs = FsAdapter()
        before_sha = fs.compute_directory_sha256(str(valid_project))

        out_dir = tmp_path / "reports_ok"
        nb_path = valid_project / "repro.ipynb"
        nb_sha = fs.compute_file_sha256(str(nb_path))

        runner = CliRunner()
        result = runner.invoke(
            cli.app,
            [str(nb_path), "--output-dir", str(out_dir), "--network-timeout", "120", "--yes"],
        )

        assert result.exit_code == 0, result.output
        assert fs.compute_directory_sha256(str(valid_project)) == before_sha

        assert len(tracked_temps) == 2
        for temp_path in tracked_temps:
            assert not temp_path.exists(), f"Ephemeral path was not deleted: {temp_path}"

        report_file = out_dir / "report.json"
        assert report_file.is_file()
        report = json.loads(report_file.read_text(encoding="utf-8"))

        assert report["safety_confirmed"] is True
        assert report["initial_sha256"] == before_sha
        assert report["final_sha256"] == before_sha
        assert report["notebook_sha256"] == nb_sha
        assert report["notebook_sha256"] != before_sha
        assert report["final_status"] == "matched"
        assert report["exact_match"] is True
        assert report["match_rate"] == 1.0
        assert report["matched_cells"] == 2
        assert report["total_cells"] == 2
        assert report["effective_config"]["doc_timeout"] == 300.0
        assert report["effective_config"]["max_retries"] == 5

        doc_start = datetime.fromisoformat(report["started_at"])
        doc_end = datetime.fromisoformat(report["finished_at"])
        assert doc_start <= doc_end

        assert len(report["cycles"]) == 1
        cycle = report["cycles"][0]
        assert cycle["status"] == "matched"
        c_start = datetime.fromisoformat(cycle["started_at"])
        c_end = datetime.fromisoformat(cycle["finished_at"])
        assert doc_start <= c_start <= c_end <= doc_end
        assert cycle["duration_seconds"] > 0
        assert all(cr["duration_seconds"] > 0 for cr in cycle["cell_results"])

    def test_e2e_cell_exception_restarts_kernel_records_error_and_returns_1(
        self,
        failing_project: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        tracked_temps = _track_created_temp_dirs(monkeypatch)
        fs = FsAdapter()
        before_sha = fs.compute_directory_sha256(str(failing_project))

        out_dir = tmp_path / "reports_fail"
        nb_path = failing_project / "boom.ipynb"
        nb_sha = fs.compute_file_sha256(str(nb_path))

        runner = CliRunner()
        result = runner.invoke(
            cli.app,
            [
                str(nb_path),
                "--output-dir",
                str(out_dir),
                "--project-root",
                str(failing_project),
                "--max-retries",
                "1",
                "--network-timeout",
                "120",
                "--yes",
            ],
        )

        assert result.exit_code == 1, result.output
        assert fs.compute_directory_sha256(str(failing_project)) == before_sha

        assert len(tracked_temps) >= 2
        for temp_path in tracked_temps:
            assert not temp_path.exists(), f"Ephemeral path was not deleted: {temp_path}"

        report_file = out_dir / "report.json"
        assert report_file.is_file()
        report = json.loads(report_file.read_text(encoding="utf-8"))

        assert report["final_status"] == "failed"
        assert report["exact_match"] is False
        assert report["failed_cells"] == 1
        assert report["initial_sha256"] == before_sha
        assert report["final_sha256"] == before_sha
        assert report["notebook_sha256"] == nb_sha

        assert len(report["cycles"]) == 2
        assert report["cycles"][0]["status"] == "failed"
        assert report["cycles"][1]["status"] == "failed"

        cell_res = report["cycles"][1]["cell_results"][0]
        assert cell_res["status"] == "failed"
        err_outputs = [
            out for out in cell_res["executed_outputs"] if out["output_type"] == "error"
        ]
        assert len(err_outputs) == 1
        assert err_outputs[0]["ename"] == "ZeroDivisionError"
        assert "division by zero" in err_outputs[0]["evalue"]
        assert len(err_outputs[0]["traceback"]) > 0

    def test_e2e_cli_subprocess_exits_zero_and_records_effective_defaults(
        self,
        valid_project: Path,
        tmp_path: Path,
    ) -> None:
        """Execute the CLI in a real OS subprocess to verify clean exit code 0 (no 0xC0000008)."""
        fs = FsAdapter()
        before_sha = fs.compute_directory_sha256(str(valid_project))
        out_dir = tmp_path / "subproc_out"
        nb_path = valid_project / "repro.ipynb"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "nb_repro.adapters.primary.cli",
                str(nb_path),
                "--output-dir",
                str(out_dir),
                "--network-timeout",
                "120",
                "--yes",
            ],
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )

        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert fs.compute_directory_sha256(str(valid_project)) == before_sha

        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        assert report["final_status"] == "matched"
        assert report["effective_config"]["cell_timeout"] == 60.0
        assert report["effective_config"]["doc_timeout"] == 300.0
        assert report["effective_config"]["max_retries"] == 5
        assert report["effective_config"]["rtol"] == 1e-5
        assert report["effective_config"]["atol"] == 1e-8

    def test_e2e_isolated_venv_prevents_host_package_leakage(
        self, tmp_path: Path
    ) -> None:
        """Verify isolated venv uses its own interpreter and does not expose host packages."""

        env_adapter = LocalEnvironmentAdapter()
        venv_dir = tmp_path / "isolated_venv"
        workdir = tmp_path / "work"
        workdir.mkdir()

        venv_python = env_adapter.create_isolated_venv(str(venv_dir), network_timeout=120.0)
        clean_env = env_adapter.build_clean_env(str(venv_dir), str(workdir))

        probe_code = (
            "import json, sys\n"
            "info = {\n"
            "  'executable': sys.executable,\n"
            "  'prefix': sys.prefix,\n"
            "  'base_prefix': sys.base_prefix,\n"
            "  'isolated': sys.prefix != sys.base_prefix,\n"
            "  'sys_path': sys.path,\n"
            "}\n"
            "for mod in ('ipykernel', 'numpy', 'typer', 'nbformat', 'pytest'):\n"
            "  try:\n"
            "    __import__(mod)\n"
            "    info[mod] = 'imported'\n"
            "  except ModuleNotFoundError:\n"
            "    info[mod] = 'missing'\n"
            "print(json.dumps(info))\n"
        )
        proc = subprocess.run(
            [venv_python, "-c", probe_code],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        data = json.loads(proc.stdout)
        assert data["isolated"] is True
        assert Path(data["executable"]).resolve() == Path(venv_python).resolve()
        assert data["ipykernel"] == "imported"
        assert data["numpy"] == "missing"
        assert data["typer"] == "missing"
        assert data["nbformat"] == "missing"
        assert data["pytest"] == "missing"
        assert not (venv_dir / "Lib" / "site-packages" / "_nb_repro_kernel.pth").exists()

    def test_e2e_directory_batch_processes_sequentially_and_continues_after_failures(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify CLI directory mode runs sequentially, skips/handles errors, and avoids output_dir."""
        batch_dir = tmp_path / "batch_repo"
        batch_dir.mkdir()
        (batch_dir / "data.txt").write_text("ok", encoding="utf-8")

        (batch_dir / "01_corrupt.ipynb").write_text("{corrupt", encoding="utf-8")

        host_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        nb_fail = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    "1 / 0",
                    id="f1",
                    execution_count=1,
                    outputs=[nbformat.v4.new_output("execute_result", execution_count=1, data={"text/plain": "0"})],
                )
            ],
            metadata={"language_info": {"name": "python", "version": host_ver}},
        )
        nbformat.write(nb_fail, batch_dir / "02_fail.ipynb")

        nb_ok = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_code_cell(
                    "print(open('data.txt').read().strip())",
                    id="ok1",
                    execution_count=1,
                    outputs=[nbformat.v4.new_output("stream", name="stdout", text="ok\n")],
                )
            ],
            metadata={"language_info": {"name": "python", "version": host_ver}},
        )
        nbformat.write(nb_ok, batch_dir / "03_ok.ipynb")

        out_dir = batch_dir / "nb_repro_output"
        out_dir.mkdir()
        (out_dir / "ignored_output_artifact.ipynb").write_text("{}", encoding="utf-8")

        fs = FsAdapter()
        before_ok_sha = fs.compute_file_sha256(str(batch_dir / "03_ok.ipynb"))

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "nb_repro.adapters.primary.cli",
                str(batch_dir),
                "--output-dir",
                str(out_dir),
                "--project-root",
                str(batch_dir),
                "--max-retries",
                "0",
                "--network-timeout",
                "120",
                "--yes",
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )

        assert proc.returncode == 1, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert fs.compute_file_sha256(str(batch_dir / "03_ok.ipynb")) == before_ok_sha

        batch_report = json.loads((out_dir / "batch_report.json").read_text(encoding="utf-8"))
        assert batch_report["total_documents"] == 3
        assert batch_report["skipped_documents"] == 1
        assert batch_report["failed_documents"] == 1
        assert batch_report["matched_documents"] == 1

    def test_e2e_kernel_timeout_kills_kernel_and_child_process_tree(
        self,
        tmp_path: Path,
    ) -> None:
        """Verify cell_timeout raises TimeoutError and terminates kernel plus spawned child processes."""
        pid_file = tmp_path / "child_pid.txt"
        adapter = JupyterKernelAdapter()
        adapter.start(
            python_executable=sys.executable,
            cwd=str(tmp_path),
            env=os.environ.copy(),
            startup_timeout=30.0,
        )
        code = (
            "import subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(60)\n"
        )
        try:
            with pytest.raises(TimeoutError):
                adapter.execute_cell(
                    CodeCell(id="hang", index=0, source=code),
                    cell_timeout=2.0,
                    max_output_bytes=4096,
                )
        finally:
            adapter.shutdown()

        assert pid_file.is_file()
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and psutil.pid_exists(child_pid):
            time.sleep(0.05)
        assert not psutil.pid_exists(child_pid)

    def test_e2e_corrupt_readable_notebook_writes_file_sha256_in_report(
        self,
        tmp_path: Path,
    ) -> None:
        project_dir = tmp_path / "corrupt_project"
        project_dir.mkdir()
        corrupt_nb = project_dir / "corrupt.ipynb"
        corrupt_nb.write_text("{not valid json", encoding="utf-8")

        fs = FsAdapter()
        expected_nb_sha = fs.compute_file_sha256(str(corrupt_nb))
        expected_dir_sha = fs.compute_directory_sha256(str(project_dir))
        out_dir = tmp_path / "reports_corrupt"

        runner = CliRunner()
        result = runner.invoke(
            cli.app,
            [
                str(corrupt_nb),
                "--output-dir",
                str(out_dir),
                "--project-root",
                str(project_dir),
                "--yes",
            ],
        )

        assert result.exit_code == 1, result.output
        report_file = out_dir / "report.json"
        assert report_file.is_file()
        report = json.loads(report_file.read_text(encoding="utf-8"))
        assert report["final_status"] == "skipped"
        assert report["skip_reason"] == "corrupt_notebook"
        assert report["initial_sha256"] == expected_dir_sha
        assert report["final_sha256"] == expected_dir_sha
        assert report["notebook_sha256"] == expected_nb_sha
