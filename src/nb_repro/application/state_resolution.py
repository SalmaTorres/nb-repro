"""Application service coordinating static state analysis and cell reorder planning."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from nb_repro.domain.exception_classifier import ClassifiedFailure
from nb_repro.domain.interpreter_selector import CellTransformer
from nb_repro.domain.models import InconsistencyCategory, NotebookDoc
from nb_repro.domain.state_analyzer import analyze_notebook_state
from nb_repro.domain.state_reorderer import ReorderDecision, plan_cell_reordering

_NAME_ERROR_RE = re.compile(r"name ['\"]([^'\"]+)['\"] is not defined")
_UNBOUND_LOCAL_RE = re.compile(
    r"(?:cannot access local variable|local variable) ['\"]([^'\"]+)['\"]"
)


def cell_order_signature(doc: NotebookDoc) -> tuple[str, ...]:
    """Return an absolute cell-order signature using tracking_id when available."""
    return tuple(
        cell.tracking_id
        if cell.tracking_id is not None
        else f"__idx_{cell.index}_{cell.id or ''}"
        for cell in doc.cells
    )


def extract_execution_state_symbol(failure: ClassifiedFailure) -> str | None:
    """Extract the missing/unbound symbol name from a NameError or UnboundLocalError."""
    if failure.category is not InconsistencyCategory.EXECUTION_STATE:
        return None
    msg = failure.evalue or ""
    for pattern in (_NAME_ERROR_RE, _UNBOUND_LOCAL_RE):
        match = pattern.search(msg)
        if match:
            symbol = match.group(1).strip()
            if symbol:
                return symbol
    return None


@dataclass(frozen=True, slots=True)
class StateResolutionResult:
    """Outcome of preparing a candidate cell reordering for an EXECUTION_STATE failure."""

    decision: str
    detail: str
    target_symbol: str | None = None
    candidate_order: tuple[int, ...] = ()
    candidate_signature: tuple[str, ...] = ()
    candidate_doc: NotebookDoc | None = None
    evidence: dict[str, object] = field(default_factory=dict)

    @property
    def prepared(self) -> bool:
        """True only when a distinct candidate document was safely prepared."""
        return self.candidate_doc is not None and bool(self.candidate_order)


class StateResolutionService:
    """Coordinate analyze_notebook_state and plan_cell_reordering without mutating source docs."""

    def __init__(self, cell_transformer: CellTransformer) -> None:
        self._cell_transformer = cell_transformer

    def prepare_reorder(
        self,
        *,
        doc: NotebookDoc,
        failure: ClassifiedFailure,
        attempted_orders: set[tuple[str, ...]],
    ) -> StateResolutionResult:
        """Analyze ``doc`` and propose a deterministic candidate order if safe and untried."""
        target_symbol = extract_execution_state_symbol(failure)
        if target_symbol is None:
            return StateResolutionResult(
                decision="unparseable_execution_state_symbol",
                detail="Could not extract symbol name from EXECUTION_STATE error.",
                evidence={
                    "state_decision": "unparseable_execution_state_symbol",
                    "ename": failure.ename,
                    "evalue": failure.evalue,
                },
            )

        analysis = analyze_notebook_state(doc, cell_transformer=self._cell_transformer)
        plan = plan_cell_reordering(
            doc,
            analysis,
            target_symbol=target_symbol,
            target_cell_index=failure.cell_index,
        )

        evidence: dict[str, object] = {
            "state_decision": plan.decision.value,
            "analysis_status": analysis.status.value,
            "target_symbol": target_symbol,
        }
        if analysis.graph.raw_cycles:
            evidence["raw_cycles"] = [list(c) for c in analysis.graph.raw_cycles]
        if analysis.graph.combined_conflict_cycles:
            evidence["combined_conflict_cycles"] = [
                list(c) for c in analysis.graph.combined_conflict_cycles
            ]
        if plan.candidate_order:
            evidence["candidate_order"] = list(plan.candidate_order)
        if analysis.execution_count_anomalies:
            evidence["execution_count_anomalies"] = list(analysis.execution_count_anomalies)

        if not plan.should_reorder or plan.candidate_doc is None:
            return StateResolutionResult(
                decision=plan.decision.value,
                detail=plan.detail,
                target_symbol=target_symbol,
                candidate_order=plan.candidate_order,
                evidence=evidence,
            )

        candidate_signature = cell_order_signature(plan.candidate_doc)
        evidence["candidate_signature"] = list(candidate_signature)
        if candidate_signature in attempted_orders:
            evidence["state_decision"] = "duplicate_candidate_order"
            return StateResolutionResult(
                decision="duplicate_candidate_order",
                detail=(
                    f"Candidate order {list(plan.candidate_order)} was already attempted; "
                    "skipping duplicate retry."
                ),
                target_symbol=target_symbol,
                candidate_order=plan.candidate_order,
                candidate_signature=candidate_signature,
                evidence=evidence,
            )

        return StateResolutionResult(
            decision=ReorderDecision.REORDER_PROPOSED.value,
            detail=plan.detail,
            target_symbol=target_symbol,
            candidate_order=plan.candidate_order,
            candidate_signature=candidate_signature,
            candidate_doc=replace(plan.candidate_doc),
            evidence=evidence,
        )
