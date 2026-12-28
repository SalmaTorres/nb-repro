"""Pure domain exception classifier for failed notebook cell executions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from nb_repro.domain.models import (
    CellOutput,
    CellResult,
    ExecutionStatus,
    Inconsistency,
    InconsistencyCategory,
    ResolutionStatus,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_NO_MODULE_RE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")
_NOT_A_PACKAGE_RE = re.compile(r";\s*['\"][^'\"]+['\"] is not a package")
_OPTIONAL_DEP_RE = re.compile(r"Missing optional dependency ['\"]([^'\"]+)['\"]")
_NON_INSTALLABLE_IMPORT_PATTERNS = (
    "cannot import name",
    "circular import",
    "partially initialized module",
    "attempted relative import",
    "dll load failed",
    "undefined symbol",
    "cannot open shared object file",
    "dynamic module does not define",
)
_NON_TREATABLE_RESOURCE_ERROR_NAMES = frozenset(
    {
        "OSError",
        "IOError",
        "IsADirectoryError",
        "NotADirectoryError",
        "PermissionError",
    }
)
_FILE_NOT_FOUND_SUFFIX_RE = re.compile(r":\s*['\"]([^'\"]+)['\"]\s*$")
_FILE_DOES_NOT_EXIST_RE = re.compile(
    r"^File\s+(?:b)?['\"]([^'\"]+)['\"]\s+does not exist\.?$"
)
_EXECUTION_STATE_ERROR_NAMES = frozenset({"NameError", "UnboundLocalError"})


@dataclass(frozen=True, slots=True)
class ClassifiedFailure:
    """Structured classification of a single cell execution failure."""

    category: InconsistencyCategory
    ename: str
    evalue: str
    cell_id: str | None
    cell_index: int
    treatable_dependency: bool = False
    missing_module: str | None = None
    top_module: str | None = None
    optional_package_hint: str | None = None
    treatable_resource: bool = False
    missing_resource: str | None = None
    reason: str = ""

    def to_inconsistency(
        self,
        *,
        cycle_number: int,
        resolution_status: ResolutionStatus = ResolutionStatus.DETECTED,
        detail: str = "",
        extra_evidence: dict[str, object] | None = None,
    ) -> Inconsistency:
        """Convert this failure classification into an immutable domain Inconsistency."""
        evidence: dict[str, object] = {
            "ename": self.ename,
            "evalue": self.evalue,
            "reason": self.reason,
        }
        if self.missing_module is not None:
            evidence["missing_module"] = self.missing_module
        if self.top_module is not None:
            evidence["top_module"] = self.top_module
        if self.optional_package_hint is not None:
            evidence["optional_package_hint"] = self.optional_package_hint
        if self.missing_resource is not None:
            evidence["missing_resource"] = self.missing_resource
        if extra_evidence:
            evidence.update(extra_evidence)

        return Inconsistency(
            category=self.category,
            manifestation=f"{self.ename}: {self.evalue}" if self.evalue else self.ename,
            evidence=evidence,
            resolution_status=resolution_status,
            cell_id=self.cell_id,
            cell_index=self.cell_index,
            cycle_number=cycle_number,
            detail=detail or self.reason or self.evalue,
        )


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    return _ANSI_RE.sub("", raw).strip()


def _extract_missing_resource_path(clean_val: str) -> str | None:
    """Extract a quoted resource path from standard FileNotFoundError messages."""
    if not clean_val:
        return None
    for pattern in (_FILE_NOT_FOUND_SUFFIX_RE, _FILE_DOES_NOT_EXIST_RE):
        match = pattern.search(clean_val)
        if match:
            candidate = match.group(1)
            if candidate and "\x00" not in candidate:
                return candidate
    return None


def classify_error_output(
    ename: str | None,
    evalue: str | None,
    *,
    cell_id: str | None = None,
    cell_index: int = 0,
) -> ClassifiedFailure:
    """Classify a single execution error into dependency, resource, state, or unknown."""
    clean_name = _clean_text(ename) or "Error"
    clean_val = _clean_text(evalue)
    val_lower = clean_val.lower()

    if clean_name == "ModuleNotFoundError":
        if _NOT_A_PACKAGE_RE.search(clean_val):
            return ClassifiedFailure(
                category=InconsistencyCategory.DEPENDENCY,
                ename=clean_name,
                evalue=clean_val,
                cell_id=cell_id,
                cell_index=cell_index,
                treatable_dependency=False,
                reason="module_not_a_package",
            )
        match = _NO_MODULE_RE.search(clean_val)
        if match:
            mod = match.group(1).strip()
            top = mod.split(".")[0] if mod else ""
            if top:
                return ClassifiedFailure(
                    category=InconsistencyCategory.DEPENDENCY,
                    ename=clean_name,
                    evalue=clean_val,
                    cell_id=cell_id,
                    cell_index=cell_index,
                    treatable_dependency=True,
                    missing_module=mod,
                    top_module=top,
                    reason="missing_module",
                )
        return ClassifiedFailure(
            category=InconsistencyCategory.DEPENDENCY,
            ename=clean_name,
            evalue=clean_val,
            cell_id=cell_id,
            cell_index=cell_index,
            treatable_dependency=False,
            reason="unparseable_module_not_found",
        )

    if clean_name == "ImportError":
        if any(pattern in val_lower for pattern in _NON_INSTALLABLE_IMPORT_PATTERNS):
            return ClassifiedFailure(
                category=InconsistencyCategory.DEPENDENCY,
                ename=clean_name,
                evalue=clean_val,
                cell_id=cell_id,
                cell_index=cell_index,
                treatable_dependency=False,
                reason="non_installable_import_error",
            )
        if _NOT_A_PACKAGE_RE.search(clean_val):
            return ClassifiedFailure(
                category=InconsistencyCategory.DEPENDENCY,
                ename=clean_name,
                evalue=clean_val,
                cell_id=cell_id,
                cell_index=cell_index,
                treatable_dependency=False,
                reason="module_not_a_package",
            )
        match = _NO_MODULE_RE.search(clean_val)
        if match:
            mod = match.group(1).strip()
            top = mod.split(".")[0] if mod else ""
            if top:
                return ClassifiedFailure(
                    category=InconsistencyCategory.DEPENDENCY,
                    ename=clean_name,
                    evalue=clean_val,
                    cell_id=cell_id,
                    cell_index=cell_index,
                    treatable_dependency=True,
                    missing_module=mod,
                    top_module=top,
                    reason="import_error_missing_module",
                )
        opt_match = _OPTIONAL_DEP_RE.search(clean_val)
        if opt_match:
            pkg = opt_match.group(1).strip()
            if pkg:
                return ClassifiedFailure(
                    category=InconsistencyCategory.DEPENDENCY,
                    ename=clean_name,
                    evalue=clean_val,
                    cell_id=cell_id,
                    cell_index=cell_index,
                    treatable_dependency=True,
                    missing_module=pkg,
                    top_module=pkg.split(".")[0],
                    optional_package_hint=pkg,
                    reason="import_error_optional_dependency",
                )
        return ClassifiedFailure(
            category=InconsistencyCategory.DEPENDENCY,
            ename=clean_name,
            evalue=clean_val,
            cell_id=cell_id,
            cell_index=cell_index,
            treatable_dependency=False,
            reason="non_installable_import_error",
        )

    if clean_name == "FileNotFoundError":
        missing_resource = _extract_missing_resource_path(clean_val)
        if missing_resource is not None:
            return ClassifiedFailure(
                category=InconsistencyCategory.RESOURCE,
                ename=clean_name,
                evalue=clean_val,
                cell_id=cell_id,
                cell_index=cell_index,
                treatable_dependency=False,
                treatable_resource=True,
                missing_resource=missing_resource,
                reason="missing_resource_path",
            )
        return ClassifiedFailure(
            category=InconsistencyCategory.RESOURCE,
            ename=clean_name,
            evalue=clean_val,
            cell_id=cell_id,
            cell_index=cell_index,
            treatable_dependency=False,
            treatable_resource=False,
            reason="unparseable_resource_error",
        )

    if clean_name in _NON_TREATABLE_RESOURCE_ERROR_NAMES:
        return ClassifiedFailure(
            category=InconsistencyCategory.RESOURCE,
            ename=clean_name,
            evalue=clean_val,
            cell_id=cell_id,
            cell_index=cell_index,
            treatable_dependency=False,
            treatable_resource=False,
            reason="non_treatable_resource_error",
        )

    if clean_name in _EXECUTION_STATE_ERROR_NAMES:
        return ClassifiedFailure(
            category=InconsistencyCategory.EXECUTION_STATE,
            ename=clean_name,
            evalue=clean_val,
            cell_id=cell_id,
            cell_index=cell_index,
            treatable_dependency=False,
            reason="deferred_to_execution_state_manager",
        )

    return ClassifiedFailure(
        category=InconsistencyCategory.UNKNOWN,
        ename=clean_name,
        evalue=clean_val,
        cell_id=cell_id,
        cell_index=cell_index,
        treatable_dependency=False,
        reason="non_treatable_exception",
    )


def classify_first_failed_cell(
    cell_results: tuple[CellResult, ...],
) -> ClassifiedFailure | None:
    """Return classification of the first cell with ExecutionStatus.FAILED (filters matching errors)."""
    for res in cell_results:
        if res.status is not ExecutionStatus.FAILED:
            continue
        err_out: CellOutput | None = next(
            (out for out in res.executed_outputs if out.output_type == "error"),
            None,
        )
        if err_out is None:
            return ClassifiedFailure(
                category=InconsistencyCategory.UNKNOWN,
                ename="ExecutionFailure",
                evalue=res.error_message or "",
                cell_id=res.cell_id,
                cell_index=res.index,
                treatable_dependency=False,
                reason="missing_error_output",
            )
        return classify_error_output(
            err_out.ename,
            err_out.evalue,
            cell_id=res.cell_id,
            cell_index=res.index,
        )
    return None
