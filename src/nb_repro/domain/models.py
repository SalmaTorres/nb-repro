"""Pure immutable domain models for notebook reproducibility verification.

This module has zero I/O, network, subprocess, or third-party dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any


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


class MatchMethod(StrEnum):
    """Strategy used to pair an original cell with an executed cell."""

    BY_ID = "id"
    BY_INDEX_SOURCE = "index_source"
    UNMATCHED = "unmatched"


class NotebookReadError(ValueError):
    """Raised when a notebook file cannot be read or fails schema validation."""


class WorkdirLimitError(ValueError):
    """Raised when a directory exceeds the configured max_workdir_bytes limit."""


class KernelExecutionError(RuntimeError):
    """Controlled domain exception for kernel startup, crash, or execution errors."""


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

    def __post_init__(self) -> None:
        if not isinstance(self.output_type, str) or not self.output_type.strip():
            raise ValueError("CellOutput.output_type must be a non-empty string.")
        if not isinstance(self.data, Mapping):
            raise TypeError("CellOutput.data must be a mapping.")
        object.__setattr__(self, "data", _freeze_value(self.data))
        if isinstance(self.traceback, str):
            raise TypeError("CellOutput.traceback must be a sequence of strings, not str.")
        object.__setattr__(self, "traceback", tuple(self.traceback))


@dataclass(frozen=True, slots=True)
class CodeCell:
    """Immutable representation of a notebook code cell."""

    id: str | None
    index: int
    source: str
    execution_count: int | None = None
    outputs: tuple[CellOutput, ...] = ()

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("CodeCell.index must be non-negative.")
        if not isinstance(self.source, str):
            raise TypeError("CodeCell.source must be a string.")
        if isinstance(self.outputs, Sequence) and not isinstance(self.outputs, (str, bytes)):
            object.__setattr__(self, "outputs", tuple(self.outputs))
        else:
            raise TypeError("CodeCell.outputs must be a sequence of CellOutput.")


@dataclass(frozen=True, slots=True)
class NotebookDoc:
    """Immutable domain representation of a Jupyter notebook document."""

    path: str = ""
    cells: tuple[CodeCell, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    nbformat: int = 4
    nbformat_minor: int = 5
    sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, Mapping):
            raise TypeError("NotebookDoc.metadata must be a mapping.")
        object.__setattr__(self, "metadata", _freeze_value(self.metadata))
        if isinstance(self.cells, Sequence) and not isinstance(self.cells, (str, bytes)):
            object.__setattr__(self, "cells", tuple(self.cells))
        else:
            raise TypeError("NotebookDoc.cells must be a sequence of CodeCell.")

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


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Immutable runtime and safety configuration for notebook execution."""

    cell_timeout: float = 60.0
    doc_timeout: float = 600.0
    max_retries: int = 1
    network_timeout: float = 30.0
    max_workdir_bytes: int = 100 * 1024 * 1024
    max_output_bytes: int = 10 * 1024 * 1024
    delete_retries: int = 3
    num_tol: float = 1e-6

    def __post_init__(self) -> None:
        if self.cell_timeout <= 0:
            raise ValueError("cell_timeout must be > 0.")
        if self.doc_timeout <= 0:
            raise ValueError("doc_timeout must be > 0.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.network_timeout <= 0:
            raise ValueError("network_timeout must be > 0.")
        if self.max_workdir_bytes <= 0:
            raise ValueError("max_workdir_bytes must be > 0.")
        if self.max_output_bytes <= 0:
            raise ValueError("max_output_bytes must be > 0.")
        if self.delete_retries < 0:
            raise ValueError("delete_retries must be >= 0.")
        if self.num_tol < 0:
            raise ValueError("num_tol must be >= 0.")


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

    def __post_init__(self) -> None:
        if self.cycle_number < 1:
            raise ValueError("cycle_number must be >= 1.")
        object.__setattr__(self, "cell_results", tuple(self.cell_results))

    @property
    def match_ratio(self) -> float:
        """Return ratio of matched cells in [0.0, 1.0]."""
        if self.total_cells <= 0:
            return 1.0
        return self.matched_cells / self.total_cells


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

    def __post_init__(self) -> None:
        if not 0.0 <= self.match_rate <= 1.0:
            raise ValueError("match_rate must be between 0.0 and 1.0.")
        object.__setattr__(self, "cycles", tuple(self.cycles))
        object.__setattr__(self, "notes", tuple(self.notes))
