"""End-to-end integration tests for Increment 1 (CLI -> Orchestrator -> real FS/venv/Jupyter)."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import nbformat
import pytest
from typer.testing import CliRunner

from nb_repro.adapters.primary import cli
from nb_repro.adapters.secondary.fs_adapter import FsAdapter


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

        runner = CliRunner()
        result = runner.invoke(
            cli.app,
            [str(nb_path), "--output-dir", str(out_dir), "--yes"],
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
        assert report["final_status"] == "matched"
        assert report["exact_match"] is True
        assert report["match_rate"] == 1.0
        assert report["matched_cells"] == 2
        assert report["total_cells"] == 2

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

        runner = CliRunner()
        result = runner.invoke(
            cli.app,
            [str(nb_path), "--output-dir", str(out_dir), "--yes"],
        )

        assert result.exit_code == 1, result.output
        assert fs.compute_directory_sha256(str(failing_project)) == before_sha

        # Two isolated workdirs + venv created across initial + minimal restart cycle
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
