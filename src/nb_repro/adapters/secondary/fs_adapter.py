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
    BatchReport,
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
    if isinstance(value, (list, tuple, frozenset, set)):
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

    raw_meta = raw_output.get("metadata")
    metadata: dict[str, Any] = _to_plain_python(raw_meta) if isinstance(raw_meta, Mapping) else {}

    raw_tb = raw_output.get("traceback")
    traceback = tuple(str(line) for line in raw_tb) if isinstance(raw_tb, (list, tuple)) else ()

    raw_exec_count = raw_output.get("execution_count")
    execution_count = int(raw_exec_count) if isinstance(raw_exec_count, int) else None

    return CellOutput(
        output_type=str(raw_output.get("output_type", "unknown")),
        name=raw_output.get("name"),
        text=text,
        data=data,
        ename=raw_output.get("ename"),
        evalue=raw_output.get("evalue"),
        traceback=traceback,
        metadata=metadata,
        execution_count=execution_count,
    )


def _output_to_dict(output: CellOutput) -> dict[str, Any]:
    payload: dict[str, Any] = {"output_type": output.output_type}
    if output.output_type == "stream":
        payload["name"] = output.name or "stdout"
        payload["text"] = output.text or ""
    elif output.output_type in ("execute_result", "display_data"):
        payload["data"] = _to_plain_python(output.data)
        payload["metadata"] = _to_plain_python(output.metadata)
        if output.output_type == "execute_result":
            payload["execution_count"] = output.execution_count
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
        if output.metadata:
            payload["metadata"] = _to_plain_python(output.metadata)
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

    def is_directory(self, path: str) -> bool:
        """Return True if path exists and is a directory."""
        return Path(path).is_dir()

    def has_local_module(self, directory: str, module_name: str) -> bool:
        """Return True if module_name maps to a .py file or package inside directory or directory/src."""
        root = Path(directory)
        if not root.is_dir():
            return False
        parts = [p for p in module_name.strip().split(".") if p]
        if not parts:
            return False

        top = parts[0]
        for base in (root, root / "src"):
            if not base.is_dir():
                continue
            if (base / f"{top}.py").is_file() or (base / top / "__init__.py").is_file():
                return True
            if (base / top).is_dir() and any((base / top).rglob("*.py")):
                return True
            if len(parts) > 1:
                sub_file = base.joinpath(*parts[:-1], f"{parts[-1]}.py")
                sub_pkg = base.joinpath(*parts, "__init__.py")
                if sub_file.is_file() or sub_pkg.is_file():
                    return True
        return False

    def discover_notebooks(
        self,
        directory: str,
        exclude_dir: str | None = None,
    ) -> tuple[str, ...]:
        """Recursively discover .ipynb files sorted by relative path, excluding output/VCS dirs."""
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        if not root.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {directory}")

        resolved_exclude = Path(exclude_dir).resolve() if exclude_dir is not None else None
        discovered: list[tuple[str, str]] = []

        for current_root, dir_names, file_names in os.walk(root, followlinks=False):
            current_path = Path(current_root)
            filtered_dirs: list[str] = []
            for d in sorted(dir_names):
                if d in EXCLUDED_DIRS:
                    continue
                candidate_dir = current_path / d
                if candidate_dir.is_symlink():
                    continue
                if resolved_exclude is not None:
                    resolved_candidate = candidate_dir.resolve()
                    if (
                        resolved_candidate == resolved_exclude
                        or resolved_exclude in resolved_candidate.parents
                    ):
                        continue
                filtered_dirs.append(d)
            dir_names[:] = filtered_dirs

            for file_name in sorted(file_names):
                if not file_name.lower().endswith(".ipynb"):
                    continue
                file_path = current_path / file_name
                if file_path.is_file() and not file_path.is_symlink():
                    if resolved_exclude is not None:
                        resolved_file = file_path.resolve()
                        if resolved_exclude in resolved_file.parents:
                            continue
                    rel_posix = file_path.relative_to(root).as_posix()
                    discovered.append((rel_posix, str(file_path)))

        discovered.sort(key=lambda item: item[0])
        return tuple(item[1] for item in discovered)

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

    def _reject_symlinks(self, root: Path) -> None:
        """Reject symbolic links inside the non-excluded source tree."""
        if root.is_symlink():
            raise OSError("Symbolic links are not supported in the working directory.")

        for current_root, dir_names, file_names in os.walk(root, followlinks=False):
            base = Path(current_root)

            included_dirs = []
            for dir_name in dir_names:
                if dir_name in EXCLUDED_DIRS:
                    continue

                candidate = base / dir_name
                if candidate.is_symlink():
                    relative_path = candidate.relative_to(root).as_posix()
                    raise OSError(
                        f"Symbolic link is not supported: {relative_path}"
                    )

                included_dirs.append(dir_name)

            dir_names[:] = included_dirs

            for file_name in file_names:
                if file_name in EXCLUDED_DIRS:
                    continue

                candidate = base / file_name
                if candidate.is_symlink():
                    relative_path = candidate.relative_to(root).as_posix()
                    raise OSError(
                        f"Symbolic link is not supported: {relative_path}"
                    )

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        """Return non-excluded directory size in bytes or raise WorkdirLimitError."""
        if max_workdir_bytes <= 0:
            raise ValueError("max_workdir_bytes must be > 0.")
        root = Path(directory)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        if not root.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {directory}")

        self._reject_symlinks(root)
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

        self._reject_symlinks(src)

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
        """Read an .ipynb file once, hash raw bytes, and convert to NotebookDoc losslessly."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Notebook file not found: {path}")

        raw_bytes = file_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        try:
            nb = nbformat.reads(raw_bytes.decode("utf-8"), as_version=nbformat.NO_CONVERT)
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
        all_cells: list[CodeCell] = []
        code_cells: list[CodeCell] = []

        for idx, cell in enumerate(plain_nb.get("cells", [])):
            if not isinstance(cell, Mapping):
                raise NotebookReadError(f"Invalid cell entry at index {idx} in {path}")
            cell_type = str(cell.get("cell_type", ""))
            if cell_type not in ("code", "markdown", "raw"):
                raise NotebookReadError(f"Unsupported cell_type {cell_type!r} at index {idx} in {path}")

            raw_source = cell.get("source", "")
            source = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
            raw_id = cell.get("id")
            cell_id = str(raw_id) if raw_id is not None else None
            raw_cell_meta = cell.get("metadata")
            cell_metadata = raw_cell_meta if isinstance(raw_cell_meta, dict) else {}

            if cell_type == "code":
                outputs = tuple(_map_output(out) for out in cell.get("outputs", []))
                exec_count = cell.get("execution_count")
            else:
                outputs = ()
                exec_count = None

            domain_cell = CodeCell(
                id=cell_id,
                index=idx,
                source=source,
                execution_count=exec_count,
                outputs=outputs,
                cell_type=cell_type,
                metadata=cell_metadata,
            )
            all_cells.append(domain_cell)
            if cell_type == "code":
                code_cells.append(domain_cell)

        raw_metadata = plain_nb.get("metadata", {})
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}

        return NotebookDoc(
            path=str(file_path),
            cells=tuple(code_cells),
            all_cells=tuple(all_cells),
            metadata=metadata,
            nbformat=int(plain_nb.get("nbformat", 4)),
            nbformat_minor=int(plain_nb.get("nbformat_minor", 5)),
            sha256=sha256,
        )

    def write_notebook(self, notebook: NotebookDoc, path: str) -> None:
        """Convert domain NotebookDoc to nbformat structure preserving all cell types and metadata."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        source_cells = notebook.all_cells if notebook.all_cells else notebook.cells
        cells_payload: list[dict[str, Any]] = []
        for cell in source_cells:
            cell_dict: dict[str, Any] = {
                "cell_type": cell.cell_type,
                "metadata": _to_plain_python(cell.metadata),
                "source": cell.source,
            }
            if cell.cell_type == "code":
                cell_dict["execution_count"] = cell.execution_count
                cell_dict["outputs"] = [_output_to_dict(out) for out in cell.outputs]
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
        nbformat.validate(nb_node)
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
        return self._write_json_atomically(payload, dest_path)

    def write_batch_report(
        self,
        report: BatchReport,
        output_dir: str,
        filename: str = "batch_report.json",
    ) -> str:
        """Write a BatchReport as formatted UTF-8 JSON inside output_dir."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dest_path = out_dir / filename
        payload = _to_json_compatible(report)
        return self._write_json_atomically(payload, dest_path)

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

    def _write_json_atomically(self, payload: Any, dest_path: Path) -> str:
        """Write JSON atomically, preserving any existing destination on failure."""
        temp_path: str | None = None

        try:
            fd, temp_path = tempfile.mkstemp(
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
            )

            with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
                json.dump(payload, temp_file, indent=2, ensure_ascii=False)
                temp_file.write("\n")

            os.replace(temp_path, dest_path)
            temp_path = None
            return str(dest_path)

        except BaseException as write_error:
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    write_error.add_note(
                        f"Could not remove temporary report file "
                        f"{temp_path}: {cleanup_error}"
                    )
            raise


FsNotebookAdapter = FsAdapter
