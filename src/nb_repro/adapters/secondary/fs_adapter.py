"""Filesystem and nbformat secondary adapter."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path
from typing import Any

import nbformat

from nb_repro.domain.models import (
    CellOutput,
    CodeCell,
    DocumentReport,
    NotebookDoc,
)


def _to_json_compatible(value: Any) -> Any:
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(item) for item in value]
    return value


def _map_output(raw_output: Mapping[str, Any]) -> CellOutput:
    raw_text = raw_output.get("text")
    if isinstance(raw_text, list):
        text: str | None = "".join(str(part) for part in raw_text)
    elif raw_text is None:
        text = None
    else:
        text = str(raw_text)

    raw_data = raw_output.get("data")
    data: dict[str, Any] = dict(raw_data) if isinstance(raw_data, Mapping) else {}

    raw_tb = raw_output.get("traceback")
    traceback = tuple(str(line) for line in raw_tb) if isinstance(raw_tb, (list, tuple)) else ()

    return CellOutput(
        output_type=str(raw_output.get("output_type", "unknown")),
        name=raw_output.get("name"),
        text=text,
        data=data,
        ename=raw_output.get("ename"),
        evalue=raw_output.get("evalue"),
        traceback=traceback,
    )


class FsNotebookAdapter:
    """Loads .ipynb files via nbformat, hashes files, and writes JSON reports."""

    def compute_sha256(self, path: str) -> str:
        """Compute SHA-256 hex digest of a file using chunked reads."""
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            while chunk := handle.read(65536):
                digest.update(chunk)
        return digest.hexdigest()

    def load(self, path: str) -> NotebookDoc:
        """Read a Jupyter notebook into an immutable domain NotebookDoc."""
        file_path = Path(path)
        sha256 = self.compute_sha256(path)
        nb = nbformat.read(file_path, as_version=nbformat.NO_CONVERT)

        code_cells: list[CodeCell] = []
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            outputs = tuple(_map_output(out) for out in cell.get("outputs", []))
            raw_source = cell.get("source", "")
            source = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
            code_cells.append(
                CodeCell(
                    id=cell.get("id"),
                    index=idx,
                    source=source,
                    execution_count=cell.get("execution_count"),
                    outputs=outputs,
                )
            )

        return NotebookDoc(
            path=str(file_path),
            cells=tuple(code_cells),
            metadata=dict(nb.get("metadata", {})),
            nbformat=int(nb.get("nbformat", 4)),
            nbformat_minor=int(nb.get("nbformat_minor", 5)),
            sha256=sha256,
        )

    def save_report(self, report: DocumentReport, destination: str) -> None:
        """Serialize a DocumentReport as formatted JSON."""
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _to_json_compatible(asdict(report))
        dest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
