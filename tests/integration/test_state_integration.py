"""Integration test for Increment 4 execution-state reordering in a real Jupyter kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
import pytest

from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter
from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.adapters.secondary.manifest_text_reader import UTF8ManifestTextReader
from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.domain.models import (
    ExecutionStatus,
    InconsistencyCategory,
    MatchMethod,
    ResolutionStatus,
    RuntimeConfig,
)


def test_real_kernel_reordering_resolves_out_of_order_raw_dependency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ipykernel_wheelhouse: Path,
) -> None:
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(ipykernel_wheelhouse))
    monkeypatch.setenv("NB_REPRO_PIP_OFFLINE_ONLY", "1")

    project = tmp_path / "state_project"
    project.mkdir(parents=True)
    notebook_path = project / "out_of_order.ipynb"
    output_dir = tmp_path / "report_out"

    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(source="y = x + 1", id="cell-use-x"),
            nbformat.v4.new_code_cell(source="x = 10", id="cell-def-x"),
            nbformat.v4.new_code_cell(
                source="print(y)",
                id="cell-print-y",
                outputs=[nbformat.v4.new_output("stream", name="stdout", text="11\n")],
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
                "version": ".".join(map(str, sys.version_info[:3])),
            },
        },
    )
    nbformat.write(notebook, notebook_path)
    original_bytes = notebook_path.read_bytes()

    orchestrator = ReproducibilityOrchestrator(
        fs_port=FsAdapter(),
        env_port=LocalEnvironmentAdapter(),
        kernel_port=JupyterKernelAdapter(),
        cell_transformer=IPythonCellTransformer(),
        manifest_text_reader=UTF8ManifestTextReader(),
    )
    report = orchestrator.verify_notebook(
        notebook_path=str(notebook_path),
        config=RuntimeConfig(cell_timeout=30.0, doc_timeout=120.0, max_retries=2),
        safety_confirmed=True,
        output_dir=str(output_dir),
    )

    assert len(report.cycles) == 2
    assert report.cycles[0].status is ExecutionStatus.FAILED
    assert report.cycles[1].status is ExecutionStatus.MATCHED

    state_incs = [
        inc
        for inc in report.inconsistencies
        if inc.category is InconsistencyCategory.EXECUTION_STATE
    ]
    assert len(state_incs) == 2
    state_incs_by_cell = {inc.cell_id: inc for inc in state_incs}
    assert set(state_incs_by_cell) == {"cell-use-x", "cell-print-y"}
    for cell_id, cell_index in (("cell-use-x", 0), ("cell-print-y", 2)):
        state_inc = state_incs_by_cell[cell_id]
        assert state_inc.resolution_status is ResolutionStatus.RESOLVED
        assert state_inc.cell_index == cell_index
        assert state_inc.cycle_number == 1
        assert state_inc.evidence["candidate_order"] == (1, 0, 2)
        assert state_inc.evidence["cell_outcome"] == "matched"

    cycle_one_state_incs = {
        inc.cell_id: inc
        for inc in report.cycles[0].inconsistencies
        if inc.category is InconsistencyCategory.EXECUTION_STATE
    }
    assert set(cycle_one_state_incs) == set(state_incs_by_cell)
    for cell_id, state_inc in state_incs_by_cell.items():
        assert cycle_one_state_incs[cell_id] is state_inc

    # Comparison used tracking_id against the original notebook baseline.
    assert all(
        res.match_method is MatchMethod.BY_TRACKING_ID
        for res in report.cycles[1].cell_results
    )
    print_y_result = next(
        res for res in report.cycles[1].cell_results if res.cell_id == "cell-print-y"
    )
    assert print_y_result.status is ExecutionStatus.MATCHED
    assert print_y_result.matched is True
    assert print_y_result.original_outputs == print_y_result.executed_outputs
    # Clean kernel restarted execution counters on cycle 2.
    assert sorted(
        res.execution_count
        for res in report.cycles[1].cell_results
        if res.execution_count is not None
    ) == [1, 2, 3]

    # Original notebook file remained untouched and final reproducibility status is MATCHED.
    assert notebook_path.read_bytes() == original_bytes
    assert report.initial_sha256 == report.final_sha256
    assert report.final_status is ExecutionStatus.MATCHED
    assert report.exact_match is True

    # Kernel shut down cleanly without failure notes.
    assert not any("Kernel shutdown failed" in note for note in report.notes)
