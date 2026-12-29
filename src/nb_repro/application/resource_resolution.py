"""Application service for preparing safe candidate fixes for missing resource references."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from nb_repro.domain.models import CodeCell
from nb_repro.domain.ports import FileSystemPort
from nb_repro.domain.resource_manager import (
    ResourceMatchStatus,
    prepare_resource_correction,
)


@dataclass(frozen=True, slots=True)
class ResourceResolutionResult:
    """Outcome of preparing a candidate fix for one missing resource failure."""

    status: ResourceMatchStatus
    decision: str
    detail: str
    original_reference: str | None = None
    replacement_reference: str | None = None
    matched_project_path: str | None = None
    updated_cell: CodeCell | None = None
    evidence: dict[str, object] = field(default_factory=dict)

    @property
    def prepared(self) -> bool:
        """Return True only when a candidate cell rewrite was safely prepared."""
        return (
            self.status is ResourceMatchStatus.RELOCATED
            and self.updated_cell is not None
        )


class ResourceResolutionService:
    """Locate unambiguous project resources and prepare a candidate CodeCell rewrite."""

    def __init__(self, fs_port: FileSystemPort) -> None:
        self._fs_port = fs_port

    def prepare_fix(
        self,
        *,
        cell: CodeCell,
        missing_resource: str,
        workdir: str,
        copy_root: str,
    ) -> ResourceResolutionResult:
        """Inspect copy_root via FileSystemPort and prepare a candidate CodeCell fix."""
        try:
            project_files = self._fs_port.list_project_files(copy_root)
        except OSError as exc:
            return ResourceResolutionResult(
                status=ResourceMatchStatus.INCONCLUSIVE,
                decision="project_scan_failed",
                detail=f"Could not inspect isolated project copy {copy_root!r}: {exc}",
                evidence={
                    "resource_status": ResourceMatchStatus.INCONCLUSIVE.value,
                    "decision": "project_scan_failed",
                    "missing_resource": missing_resource,
                    "error": str(exc),
                },
            )

        match = prepare_resource_correction(
            cell_source=cell.source,
            missing_resource=missing_resource,
            workdir=workdir,
            copy_root=copy_root,
            project_files=project_files,
        )

        evidence: dict[str, object] = {
            "resource_status": match.status.value,
            "decision": match.decision,
            "missing_resource": missing_resource,
        }
        if match.original_reference is not None:
            evidence["original_reference"] = match.original_reference
        if match.replacement_reference is not None:
            evidence["replacement_reference"] = match.replacement_reference
        if match.matched_project_path is not None:
            evidence["matched_project_path"] = match.matched_project_path
        if match.candidates:
            evidence["candidates"] = list(match.candidates)

        updated_cell = (
            replace(cell, source=match.updated_source)
            if match.status is ResourceMatchStatus.RELOCATED and match.updated_source is not None
            else None
        )

        return ResourceResolutionResult(
            status=match.status,
            decision=match.decision,
            detail=match.detail,
            original_reference=match.original_reference,
            replacement_reference=match.replacement_reference,
            matched_project_path=match.matched_project_path,
            updated_cell=updated_cell,
            evidence=evidence,
        )
