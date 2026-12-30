"""Integration coverage for corrected resource execution in a real notebook kernel."""

from __future__ import annotations

import os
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
from nb_repro.domain.models import InconsistencyCategory, ResolutionStatus, RuntimeConfig


@pytest.mark.skipif(
    os.name == "nt",
    reason="The resource correction requires a case-sensitive filesystem.",
)
def test_corrected_resource_then_new_error_in_same_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ipykernel_wheelhouse: Path,
) -> None:
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(ipykernel_wheelhouse))

    project = tmp_path / "resource_project"
    (project / "data").mkdir(parents=True)
    (project / "data" / "value.txt").write_text("resource-ok\n", encoding="utf-8")
    notebook_path = project / "resource.ipynb"
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                source=(
                    "with open('Data/value.txt', encoding='utf-8') as resource:\n"
                    "    assert resource.read() == 'resource-ok\\n'\n"
                    "raise NameError(\"controlled failure after resource access\")"
                ),
                id="resource-cell",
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
                "version": ".".join(map(str, sys.version_info[:3])),
            },
        },
    )
    nbformat.write(notebook, notebook_path)

    orchestrator = ReproducibilityOrchestrator(
        fs_port=FsAdapter(),
        env_port=LocalEnvironmentAdapter(),
        kernel_port=JupyterKernelAdapter(),
        cell_transformer=IPythonCellTransformer(),
        manifest_text_reader=UTF8ManifestTextReader(),
    )
    report = orchestrator.verify_notebook(
        notebook_path=str(notebook_path),
        config=RuntimeConfig(max_retries=0),
        safety_confirmed=True,
    )

    resource = next(
        item for item in report.inconsistencies
        if item.category is InconsistencyCategory.RESOURCE
    )
    new_failure = next(
        item for item in report.inconsistencies
        if item is not resource
    )
    assert resource.resolution_status is ResolutionStatus.RESOLVED
    assert resource.cell_id == "resource-cell"
    assert new_failure.cell_id == "resource-cell"
    assert new_failure.category is InconsistencyCategory.EXECUTION_STATE
    assert "NameError" in new_failure.manifestation
    assert new_failure.resolution_status is ResolutionStatus.UNRESOLVED
    assert len(report.cycles) == 2
