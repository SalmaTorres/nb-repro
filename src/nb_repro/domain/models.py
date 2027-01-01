"""Pure immutable domain models for notebook reproducibility verification.

This module has zero I/O, network, subprocess, or third-party dependencies.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

_VALID_CELL_TYPES = frozenset({"code", "markdown", "raw"})


def _freeze_value(value: Any) -> Any:
    """Recursively convert mutable containers into immutable equivalents."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_value(item) for item in value)
    return value


def new_tracking_id() -> str:
    """Return a unique internal cell tracking identifier independent of id, index, and source."""
    return uuid.uuid4().hex


def _to_json_value(value: Any) -> Any:
    """Recursively convert immutable domain objects into plain JSON-serializable structures."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _to_json_value(getattr(value, f.name))
            for f in fields(value)
            if not f.metadata.get("internal")
        }
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, frozenset, set)):
        return [_to_json_value(item) for item in value]
    return value


class ExecutionStatus(StrEnum):
    """Lifecycle and verification status for cells, cycles, and documents."""

    PENDING = "pending"
    MATCHED = "matched"
    MISMATCHED = "mismatched"
    EXECUTED = "executed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"
    ABORTED = "aborted"


class SkipReason(StrEnum):
    """Closed set of pre-validation skip reasons for notebooks."""

    NON_PYTHON_LANGUAGE = "non_python_language"
    MISSING_LANGUAGE_METADATA = "missing_language_metadata"
    INVALID_VERSION_METADATA = "invalid_version_metadata"
    INCOMPATIBLE_PYTHON_VERSION = "incompatible_python_version"
    INCOMPATIBLE_KERNELSPEC = "incompatible_kernelspec"
    SYNTAX_INCOMPATIBLE = "syntax_incompatible"
    CORRUPT_NOTEBOOK = "corrupt_notebook"
    WORKDIR_LIMIT_EXCEEDED = "workdir_limit_exceeded"


class MatchMethod(StrEnum):
    """Strategy used to pair an original cell with an executed cell."""

    BY_TRACKING_ID = "tracking_id"
    BY_ID = "id"
    BY_INDEX_SOURCE = "index_source"
    UNMATCHED = "unmatched"


class InconsistencyCategory(StrEnum):
    """Taxonomy of reproducibility inconsistencies from Chapter 1/4."""

    DEPENDENCY = "dependency"
    RESOURCE = "resource"
    EXECUTION_STATE = "execution_state"
    UNKNOWN = "unknown"


class ResolutionStatus(StrEnum):
    """Lifecycle state of a detected reproducibility inconsistency."""

    DETECTED = "detected"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    AMBIGUOUS = "ambiguous"
    SKIPPED = "skipped"


class NotebookReadError(ValueError):
    """Raised when a notebook file cannot be read or fails schema validation."""


class WorkdirLimitError(ValueError):
    """Raised when a directory exceeds the configured max_workdir_bytes limit."""


class KernelExecutionError(RuntimeError):
    """Controlled domain exception for kernel startup, crash, or execution errors."""


class RegistryLookupError(RuntimeError):
    """Controlled domain exception for PyPI lookup, network, or wheel integrity errors."""


class InvalidRegistryMetadataError(RegistryLookupError):
    """A successful registry response did not contain usable project metadata."""


@dataclass(frozen=True, slots=True)
class CellOutput:
    """Immutable representation of a Jupyter code cell output."""

    output_type: str
    name: str | None = None
    text: str | None = None
    data: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    ename: str | None = None
    evalue: str | None = None
    traceback: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    execution_count: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.output_type, str) or not self.output_type.strip():
            raise ValueError("CellOutput.output_type must be a non-empty string.")
        if not isinstance(self.data, Mapping):
            raise TypeError("CellOutput.data must be a mapping.")
        object.__setattr__(self, "data", _freeze_value(self.data))
        if not isinstance(self.metadata, Mapping):
            raise TypeError("CellOutput.metadata must be a mapping.")
        object.__setattr__(self, "metadata", _freeze_value(self.metadata))
        if isinstance(self.traceback, str):
            raise TypeError("CellOutput.traceback must be a sequence of strings, not str.")
        object.__setattr__(self, "traceback", tuple(self.traceback))

    def to_dict(self) -> dict[str, Any]:
        """Serialize CellOutput into a plain dictionary."""
        return _to_json_value(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CellOutput:
        """Reconstruct a CellOutput from a dictionary."""
        return cls(
            output_type=str(raw["output_type"]),
            name=raw.get("name"),
            text=raw.get("text"),
            data=raw.get("data") or {},
            ename=raw.get("ename"),
            evalue=raw.get("evalue"),
            traceback=tuple(raw.get("traceback") or ()),
            metadata=raw.get("metadata") or {},
            execution_count=raw.get("execution_count"),
        )


@dataclass(frozen=True, slots=True)
class CodeCell:
    """Immutable representation of a notebook cell (code, markdown, or raw)."""

    id: str | None
    index: int
    source: str
    execution_count: int | None = None
    outputs: tuple[CellOutput, ...] = ()
    cell_type: str = "code"
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    tracking_id: str | None = field(default=None, metadata={"internal": True})

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("CodeCell.index must be non-negative.")
        if not isinstance(self.source, str):
            raise TypeError("CodeCell.source must be a string.")
        if self.cell_type not in _VALID_CELL_TYPES:
            raise ValueError(f"CodeCell.cell_type must be one of {sorted(_VALID_CELL_TYPES)}.")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("CodeCell.metadata must be a mapping.")
        object.__setattr__(self, "metadata", _freeze_value(self.metadata))
        if isinstance(self.outputs, Sequence) and not isinstance(self.outputs, (str, bytes)):
            object.__setattr__(self, "outputs", tuple(self.outputs))
        else:
            raise TypeError("CodeCell.outputs must be a sequence of CellOutput.")
        if self.tracking_id is not None and (
            not isinstance(self.tracking_id, str) or not self.tracking_id.strip()
        ):
            raise ValueError("CodeCell.tracking_id must be a non-empty string when provided.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize cell into a plain dictionary."""
        return _to_json_value(self)

    def to_json(self) -> str:
        """Serialize cell to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CodeCell:
        """Reconstruct a CodeCell from a dictionary."""
        return cls(
            id=raw.get("id"),
            index=int(raw["index"]),
            source=str(raw.get("source", "")),
            execution_count=raw.get("execution_count"),
            outputs=tuple(CellOutput.from_dict(o) for o in raw.get("outputs", ())),
            cell_type=str(raw.get("cell_type", "code")),
            metadata=raw.get("metadata") or {},
        )


@dataclass(frozen=True, slots=True)
class NotebookDoc:
    """Immutable domain representation of a Jupyter notebook document."""

    path: str = ""
    cells: tuple[CodeCell, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    nbformat: int = 4
    nbformat_minor: int = 5
    sha256: str = ""
    all_cells: tuple[CodeCell, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, Mapping):
            raise TypeError("NotebookDoc.metadata must be a mapping.")
        object.__setattr__(self, "metadata", _freeze_value(self.metadata))
        if isinstance(self.cells, Sequence) and not isinstance(self.cells, (str, bytes)):
            code_tuple = tuple(self.cells)
        else:
            raise TypeError("NotebookDoc.cells must be a sequence of CodeCell.")

        if isinstance(self.all_cells, Sequence) and not isinstance(self.all_cells, (str, bytes)):
            all_tuple = tuple(self.all_cells)
        else:
            raise TypeError("NotebookDoc.all_cells must be a sequence of CodeCell.")

        if not all_tuple and code_tuple:
            all_tuple = code_tuple
        elif all_tuple and not code_tuple:
            code_tuple = tuple(c for c in all_tuple if c.cell_type == "code")

        object.__setattr__(self, "cells", code_tuple)
        object.__setattr__(self, "all_cells", all_tuple)

    @property
    def language_info(self) -> Mapping[str, Any]:
        """Return immutable language_info metadata mapping if present."""
        raw = self.metadata.get("language_info")
        if isinstance(raw, Mapping):
            return raw
        return MappingProxyType({})

    @property
    def kernelspec(self) -> Mapping[str, Any]:
        """Return immutable kernelspec metadata mapping if present."""
        raw = self.metadata.get("kernelspec")
        if isinstance(raw, Mapping):
            return raw
        return MappingProxyType({})

    def to_dict(self) -> dict[str, Any]:
        """Serialize NotebookDoc into a plain dictionary."""
        return _to_json_value(self)

    def to_json(self) -> str:
        """Serialize NotebookDoc to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> NotebookDoc:
        """Reconstruct a NotebookDoc from a dictionary."""
        cells = tuple(CodeCell.from_dict(c) for c in raw.get("cells", ()))
        all_cells_raw = raw.get("all_cells")
        all_cells = (
            tuple(CodeCell.from_dict(c) for c in all_cells_raw)
            if all_cells_raw is not None
            else ()
        )
        return cls(
            path=str(raw.get("path", "")),
            cells=cells,
            metadata=raw.get("metadata") or {},
            nbformat=int(raw.get("nbformat", 4)),
            nbformat_minor=int(raw.get("nbformat_minor", 5)),
            sha256=str(raw.get("sha256", "")),
            all_cells=all_cells,
        )


@dataclass(frozen=True, slots=True)
class Inconsistency:
    """Immutable representation of a reproducibility inconsistency detected during analysis."""

    category: InconsistencyCategory
    manifestation: str
    evidence: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    resolution_status: ResolutionStatus = ResolutionStatus.DETECTED
    cell_id: str | None = None
    cell_index: int | None = None
    cycle_number: int | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.manifestation, str) or not self.manifestation.strip():
            raise ValueError("Inconsistency.manifestation must be a non-empty string.")
        if not isinstance(self.evidence, Mapping):
            raise TypeError("Inconsistency.evidence must be a mapping.")
        object.__setattr__(self, "evidence", _freeze_value(self.evidence))
        if self.cell_index is not None and self.cell_index < 0:
            raise ValueError("Inconsistency.cell_index must be >= 0 when provided.")
        if self.cycle_number is not None and self.cycle_number < 1:
            raise ValueError("Inconsistency.cycle_number must be >= 1 when provided.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize Inconsistency into a plain dictionary."""
        return _to_json_value(self)

    def to_json(self) -> str:
        """Serialize Inconsistency to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Inconsistency:
        """Reconstruct an Inconsistency from a dictionary."""
        return cls(
            category=InconsistencyCategory(raw["category"]),
            manifestation=str(raw["manifestation"]),
            evidence=raw.get("evidence") or {},
            resolution_status=ResolutionStatus(
                raw.get("resolution_status", ResolutionStatus.DETECTED.value)
            ),
            cell_id=raw.get("cell_id"),
            cell_index=raw.get("cell_index"),
            cycle_number=raw.get("cycle_number"),
            detail=str(raw.get("detail", "")),
        )


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Immutable runtime and safety configuration aligned with Chapter 4 defaults."""

    cell_timeout: float = 60.0
    doc_timeout: float = 300.0
    max_retries: int = 5
    network_timeout: float = 15.0
    max_workdir_bytes: int = 500 * 1024 * 1024
    max_output_bytes: int = 10 * 1024 * 1024
    delete_retries: int = 3
    rtol: float = 1e-5
    atol: float = 1e-8

    def __post_init__(self) -> None:
        if not math.isfinite(self.cell_timeout):
            raise ValueError("cell_timeout must be finite.")
        if self.cell_timeout <= 0:
            raise ValueError("cell_timeout must be > 0.")
        if not math.isfinite(self.doc_timeout):
            raise ValueError("doc_timeout must be finite.")
        if self.doc_timeout <= 0:
            raise ValueError("doc_timeout must be > 0.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if not math.isfinite(self.network_timeout):
            raise ValueError("network_timeout must be finite.")
        if self.network_timeout <= 0:
            raise ValueError("network_timeout must be > 0.")
        if self.max_workdir_bytes <= 0:
            raise ValueError("max_workdir_bytes must be > 0.")
        if self.max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be > 0.")
        if self.delete_retries < 0:
            raise ValueError("delete_retries must be >= 0.")
        if not math.isfinite(self.rtol):
            raise ValueError("rtol must be finite.")
        if self.rtol < 0:
            raise ValueError("rtol must be >= 0.")
        if not math.isfinite(self.atol):
            raise ValueError("atol must be finite.")
        if self.atol < 0:
            raise ValueError("atol must be >= 0.")

    @property
    def document_timeout(self) -> float:
        """Alias matching document terminology."""
        return self.doc_timeout

    @property
    def max_workspace_mb(self) -> float:
        """Workspace size limit expressed in mebibytes (MiB; 1 MiB = 1024² bytes)."""
        return self.max_workdir_bytes / (1024 * 1024)

    def to_dict(self) -> dict[str, Any]:
        """Serialize RuntimeConfig into a plain dictionary."""
        return _to_json_value(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RuntimeConfig:
        """Reconstruct a RuntimeConfig from a dictionary."""
        return cls(
            cell_timeout=float(raw.get("cell_timeout", 60.0)),
            doc_timeout=float(raw.get("doc_timeout", 300.0)),
            max_retries=int(raw.get("max_retries", 5)),
            network_timeout=float(raw.get("network_timeout", 15.0)),
            max_workdir_bytes=int(raw.get("max_workdir_bytes", 500 * 1024 * 1024)),
            max_output_bytes=int(raw.get("max_output_bytes", 10 * 1024 * 1024)),
            delete_retries=int(raw.get("delete_retries", 3)),
            rtol=float(raw.get("rtol", 1e-5)),
            atol=float(raw.get("atol", 1e-8)),
        )


@dataclass(frozen=True, slots=True)
class CellResult:
    """Immutable verification outcome for a single code cell."""

    cell_id: str | None
    index: int
    status: ExecutionStatus
    matched: bool
    match_method: MatchMethod = MatchMethod.BY_ID
    original_outputs: tuple[CellOutput, ...] = ()
    executed_outputs: tuple[CellOutput, ...] = ()
    execution_count: int | None = None
    duration_seconds: float = 0.0
    error_message: str | None = None
    diff_summary: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "original_outputs", tuple(self.original_outputs))
        object.__setattr__(self, "executed_outputs", tuple(self.executed_outputs))

    def to_dict(self) -> dict[str, Any]:
        """Serialize CellResult into a plain dictionary."""
        return _to_json_value(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CellResult:
        """Reconstruct a CellResult from a dictionary."""
        return cls(
            cell_id=raw.get("cell_id"),
            index=int(raw["index"]),
            status=ExecutionStatus(raw["status"]),
            matched=bool(raw["matched"]),
            match_method=MatchMethod(raw.get("match_method", MatchMethod.BY_ID.value)),
            original_outputs=tuple(
                CellOutput.from_dict(o) for o in raw.get("original_outputs", ())
            ),
            executed_outputs=tuple(
                CellOutput.from_dict(o) for o in raw.get("executed_outputs", ())
            ),
            execution_count=raw.get("execution_count"),
            duration_seconds=float(raw.get("duration_seconds", 0.0)),
            error_message=raw.get("error_message"),
            diff_summary=raw.get("diff_summary"),
        )


@dataclass(frozen=True, slots=True)
class CycleRecord:
    """Immutable execution and comparison record for one verification cycle."""

    cycle_number: int
    status: ExecutionStatus
    cell_results: tuple[CellResult, ...] = ()
    matched_cells: int = 0
    total_cells: int = 0
    duration_seconds: float = 0.0
    error_message: str | None = None
    started_at: str = ""
    finished_at: str = ""
    inconsistencies: tuple[Inconsistency, ...] = ()

    def __post_init__(self) -> None:
        if self.cycle_number < 1:
            raise ValueError("cycle_number must be >= 1.")
        object.__setattr__(self, "cell_results", tuple(self.cell_results))
        object.__setattr__(self, "inconsistencies", tuple(self.inconsistencies))

    @property
    def match_ratio(self) -> float:
        """Return ratio of matched cells in [0.0, 1.0]."""
        if self.total_cells <= 0:
            return 1.0
        return self.matched_cells / self.total_cells

    def to_dict(self) -> dict[str, Any]:
        """Serialize CycleRecord into a plain dictionary."""
        return _to_json_value(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CycleRecord:
        """Reconstruct a CycleRecord from a dictionary."""
        return cls(
            cycle_number=int(raw["cycle_number"]),
            status=ExecutionStatus(raw["status"]),
            cell_results=tuple(CellResult.from_dict(c) for c in raw.get("cell_results", ())),
            matched_cells=int(raw.get("matched_cells", 0)),
            total_cells=int(raw.get("total_cells", 0)),
            duration_seconds=float(raw.get("duration_seconds", 0.0)),
            error_message=raw.get("error_message"),
            started_at=str(raw.get("started_at", "")),
            finished_at=str(raw.get("finished_at", "")),
            inconsistencies=tuple(
                Inconsistency.from_dict(i) for i in raw.get("inconsistencies", ())
            ),
        )


@dataclass(frozen=True, slots=True)
class DocumentReport:
    """Immutable final reproducibility report for a notebook document."""

    document_path: str
    safety_confirmed: bool
    initial_sha256: str
    final_sha256: str
    final_status: ExecutionStatus
    skip_reason: SkipReason | None = None
    total_cells: int = 0
    matched_cells: int = 0
    mismatched_cells: int = 0
    failed_cells: int = 0
    match_rate: float = 0.0
    exact_match: bool = False
    cycles: tuple[CycleRecord, ...] = ()
    notes: tuple[str, ...] = ()
    started_at: str = ""
    finished_at: str = ""
    inconsistencies: tuple[Inconsistency, ...] = ()
    effective_config: RuntimeConfig | None = None
    installed_dependencies: tuple[str, ...] = ()
    notebook_sha256: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.match_rate <= 1.0:
            raise ValueError("match_rate must be between 0.0 and 1.0.")
        object.__setattr__(self, "cycles", tuple(self.cycles))
        object.__setattr__(self, "notes", tuple(self.notes))
        object.__setattr__(self, "inconsistencies", tuple(self.inconsistencies))
        object.__setattr__(self, "installed_dependencies", tuple(self.installed_dependencies))

    def to_dict(self) -> dict[str, Any]:
        """Serialize DocumentReport into a plain dictionary."""
        return _to_json_value(self)

    def to_json(self) -> str:
        """Serialize DocumentReport to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DocumentReport:
        """Reconstruct a DocumentReport from a dictionary."""
        raw_skip = raw.get("skip_reason")
        raw_cfg = raw.get("effective_config")
        return cls(
            document_path=str(raw["document_path"]),
            safety_confirmed=bool(raw["safety_confirmed"]),
            initial_sha256=str(raw.get("initial_sha256", "")),
            final_sha256=str(raw.get("final_sha256", "")),
            final_status=ExecutionStatus(raw["final_status"]),
            skip_reason=SkipReason(raw_skip) if raw_skip is not None else None,
            total_cells=int(raw.get("total_cells", 0)),
            matched_cells=int(raw.get("matched_cells", 0)),
            mismatched_cells=int(raw.get("mismatched_cells", 0)),
            failed_cells=int(raw.get("failed_cells", 0)),
            match_rate=float(raw.get("match_rate", 0.0)),
            exact_match=bool(raw.get("exact_match", False)),
            cycles=tuple(CycleRecord.from_dict(c) for c in raw.get("cycles", ())),
            notes=tuple(str(n) for n in raw.get("notes", ())),
            started_at=str(raw.get("started_at", "")),
            finished_at=str(raw.get("finished_at", "")),
            inconsistencies=tuple(
                Inconsistency.from_dict(i) for i in raw.get("inconsistencies", ())
            ),
            effective_config=RuntimeConfig.from_dict(raw_cfg) if raw_cfg is not None else None,
            installed_dependencies=tuple(str(d) for d in raw.get("installed_dependencies", ())),
            notebook_sha256=str(raw.get("notebook_sha256") or ""),
        )


@dataclass(frozen=True, slots=True)
class BatchReport:
    """Immutable consolidated report for sequential single-file or directory batch execution."""

    target_path: str
    safety_confirmed: bool
    total_documents: int
    matched_documents: int
    mismatched_documents: int
    failed_documents: int
    skipped_documents: int
    aborted_documents: int = 0
    document_reports: tuple[DocumentReport, ...] = ()
    effective_config: RuntimeConfig | None = None
    notes: tuple[str, ...] = ()
    started_at: str = ""
    finished_at: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_reports", tuple(self.document_reports))
        object.__setattr__(self, "notes", tuple(self.notes))

    @property
    def exact_match(self) -> bool:
        """True only if at least one document was processed and all matched exactly."""
        return (
            self.total_documents > 0
            and self.matched_documents == self.total_documents
            and all(r.final_status is ExecutionStatus.MATCHED and r.exact_match for r in self.document_reports)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize BatchReport into a plain dictionary."""
        return _to_json_value(self)

    def to_json(self) -> str:
        """Serialize BatchReport to formatted JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


# Domain aliases aligning Spanish academic specification with codebase types
Notebook = NotebookDoc
Celda = CodeCell
Inconsistencia = Inconsistency
Reporte = DocumentReport
