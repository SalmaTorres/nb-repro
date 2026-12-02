"""Filesystem and nbformat secondary adapter implementing FileSystemPort."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import nbformat
from nbformat import NBFormatError
from nbformat.reader import NotJSONError
from nbformat.validator import NotebookValidationError, ValidationError

from nb_repro.domain.models import (
    CellOutput,
    CodeCell,
    DocumentReport,
    NotebookDoc,
    NotebookReadError,
    WorkdirLimitError,
)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}
)


def _to_json_compatible(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field_info.name: _to_json_compatible(getattr(value, field_info.name))
            for field_info in fields(value)
        }
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(item) for item in value]
    return value


def _to_plain_python(value: Any) -> Any:
    """Convert nbformat NotebookNode or nested mappings/lists into plain Python containers."""
    if isinstance(value, Mapping):
        return {str(k): _to_plain_python(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain_python(item) for item in value]
    if isinstance(value, tuple):
        return [_to_plain_python(item) for item in value]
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
    data: dict[str, Any] = _to_plain_python(raw_data) if isinstance(raw_data, Mapping) else {}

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


def _output_to_dict(output: CellOutput) -> dict[str, Any]:
    payload: dict[str, Any] = {"output_type": output.output_type}
    if output.output_type == "stream":
        payload["name"] = output.name or "stdout"
        payload["text"] = output.text or ""
    elif output.output_type in ("execute_result", "display_data"):
        payload["data"] = _to_plain_python(output.data)
        payload["metadata"] = {}
        if output.output_type == "execute_result":
            payload["execution_count"] = None
    elif output.output_type == "error":
        payload["ename"] = output.ename or ""
        payload["evalue"] = output.evalue or ""
        payload["traceback"] = list(output.traceback)
    else:
        if output.name is not None:
            payload["name"] = output.name
        if output.text is not None:
            payload["text"] = output.text
        if output.data:
            payload["data"] = _to_plain_python(output.data)
    return payload


def _ignore_excluded(_directory: str, names: list[str]) -> set[str]:
    return {name for name in names if name in EXCLUDED_DIRS}


def _handle_remove_readonly(func: Any, path: str, exc: BaseException) -> None:
    if isinstance(exc, PermissionError):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    else:
        raise exc


class FsAdapter:
    """Secondary adapter for filesystem manifests, isolated copies, nbformat I/O, and cleanup."""

    def compute_file_sha256(self, path: str) -> str:
        """Compute SHA-256 hex digest of a single file using chunked reads."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            while chunk := handle.read(65536):
                digest.update(chunk)
        return digest.hexdigest()

    def compute_directory_manifest(self, directory: str) -> dict[str, str]:
        """Compute a sorted mapping of relative POSIX paths to file SHA-256 digests."""
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        if not root.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {directory}")

        entries: list[tuple[str, Path]] = []
        for current_root, dir_names, file_names in os.walk(root, followlinks=False):
            dir_names.sort()
            file_names.sort()
            base = Path(current_root)
            for file_name in file_names:
                file_path = base / file_name
                if file_path.is_file() and not file_path.is_symlink():
                    rel_posix = file_path.relative_to(root).as_posix()
                    entries.append((rel_posix, file_path))

        entries.sort(key=lambda item: item[0])
        return {rel: self.compute_file_sha256(str(fp)) for rel, fp in entries}

    def compute_directory_sha256(self, directory: str) -> str:
        """Compute a deterministic SHA-256 digest over relative file paths and contents."""
        manifest = self.compute_directory_manifest(directory)
        digest = hashlib.sha256()
        for rel_path, file_hash in manifest.items():
            digest.update(rel_path.encode("utf-8"))
            digest.update(b"\0")
            digest.update(file_hash.encode("ascii"))
            digest.update(b"\n")
        return digest.hexdigest()

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        """Return non-excluded directory size in bytes or raise WorkdirLimitError."""
        if max_workdir_bytes <= 0:
            raise ValueError("max_workdir_bytes must be > 0.")
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        if not root.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {directory}")

        total_bytes = 0
        for current_root, dir_names, file_names in os.walk(root, followlinks=False):
            dir_names[:] = [d for d in dir_names if d not in EXCLUDED_DIRS]
            base = Path(current_root)
            for file_name in file_names:
                if file_name in EXCLUDED_DIRS:
                    continue
                file_path = base / file_name
                if file_path.is_file() and not file_path.is_symlink():
                    total_bytes += file_path.stat().st_size
                    if total_bytes > max_workdir_bytes:
                        raise WorkdirLimitError(
                            f"Working directory exceeds max_workdir_bytes ({max_workdir_bytes} bytes)."
                        )
        return total_bytes

    def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
        """Copy source_dir excluding VCS/env/cache dirs and return isolated directory path."""
        src = Path(source_dir)
        if not src.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")
        if not src.is_dir():
            raise NotADirectoryError(f"Source path is not a directory: {source_dir}")

        if dest_dir is None:
            dst = Path(tempfile.mkdtemp(prefix="nb_repro_"))
        else:
            dst = Path(dest_dir)
            dst.mkdir(parents=True, exist_ok=True)

        shutil.copytree(
            src,
            dst,
            ignore=_ignore_excluded,
            dirs_exist_ok=True,
            symlinks=False,
        )
        return str(dst)

    def read_notebook(self, path: str) -> NotebookDoc:
        """Read an .ipynb file via nbformat and convert it into domain NotebookDoc."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Notebook file not found: {path}")

        sha256 = self.compute_file_sha256(path)
        try:
            nb = nbformat.read(file_path, as_version=nbformat.NO_CONVERT)
            if not isinstance(nb, Mapping) or "cells" not in nb or "nbformat" not in nb:
                raise NotebookReadError(f"Invalid notebook structure in {path}")
            nbformat.validate(nb)
        except NotebookReadError:
            raise
        except (
            NotJSONError,
            NBFormatError,
            NotebookValidationError,
            ValidationError,
            json.JSONDecodeError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
        ) as exc:
            raise NotebookReadError(f"Corrupt or invalid notebook {path}: {exc}") from exc

        plain_nb = _to_plain_python(nb)
        code_cells: list[CodeCell] = []
        for idx, cell in enumerate(plain_nb.get("cells", [])):
            if not isinstance(cell, Mapping):
                raise NotebookReadError(f"Invalid cell entry at index {idx} in {path}")
            if cell.get("cell_type") != "code":
                continue
            outputs = tuple(_map_output(out) for out in cell.get("outputs", []))
            raw_source = cell.get("source", "")
            source = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
            raw_id = cell.get("id")
            cell_id = str(raw_id) if raw_id is not None else None
            code_cells.append(
                CodeCell(
                    id=cell_id,
                    index=idx,
                    source=source,
                    execution_count=cell.get("execution_count"),
                    outputs=outputs,
                )
            )

        raw_metadata = plain_nb.get("metadata", {})
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}

        return NotebookDoc(
            path=str(file_path),
            cells=tuple(code_cells),
            metadata=metadata,
            nbformat=int(plain_nb.get("nbformat", 4)),
            nbformat_minor=int(plain_nb.get("nbformat_minor", 5)),
            sha256=sha256,
        )

    def write_notebook(self, notebook: NotebookDoc, path: str) -> None:
        """Convert domain NotebookDoc to nbformat structure and write an .ipynb file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        cells_payload: list[dict[str, Any]] = []
        for cell in notebook.cells:
            cell_dict: dict[str, Any] = {
                "cell_type": "code",
                "metadata": {},
                "execution_count": cell.execution_count,
                "source": cell.source,
                "outputs": [_output_to_dict(out) for out in cell.outputs],
            }
            if cell.id is not None:
                cell_dict["id"] = cell.id
            cells_payload.append(cell_dict)

        nb_dict: dict[str, Any] = {
            "cells": cells_payload,
            "metadata": _to_plain_python(notebook.metadata),
            "nbformat": notebook.nbformat,
            "nbformat_minor": notebook.nbformat_minor,
        }
        nb_node = nbformat.from_dict(nb_dict)
        nbformat.write(nb_node, target)

    def write_report(
        self,
        report: DocumentReport,
        output_dir: str,
        filename: str = "report.json",
    ) -> str:
        """Write a DocumentReport as formatted UTF-8 JSON inside output_dir."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest_path = out_dir / filename
        payload = _to_json_compatible(report)
        dest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(dest_path)

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        """Remove a temporary directory with bounded retries."""
        if delete_retries < 0:
            raise ValueError("delete_retries must be >= 0.")
        root = Path(path)
        if not root.exists():
            return True

        for attempt in range(delete_retries + 1):
            try:
                shutil.rmtree(root, onexc=_handle_remove_readonly)
                return True
            except OSError:
                if attempt >= delete_retries:
                    return False
                time.sleep(0.05 * (attempt + 1))
        return False


FsNotebookAdapter = FsAdapter
