"""Pure domain planner for deterministic, conservative notebook cell reordering.

Consumes a ``StateAnalysisResult`` produced by ``analyze_notebook_state`` and
computes an alternative execution order using Kahn's topological sort with a
min-heap keyed by original cell position. Never modifies the input document.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, replace
from enum import StrEnum

from nb_repro.domain.models import NotebookDoc
from nb_repro.domain.state_analyzer import (
    CellAnalyzability,
    CellSymbolProfile,
    DependencyEdge,
    DependencyGraph,
    OpaqueKind,
    ReferenceStatus,
    StateAnalysisResult,
    StateDiagnosticStatus,
)


class ReorderDecision(StrEnum):
    """Outcome of evaluating whether a notebook may be safely reordered."""

    REORDER_PROPOSED = "reorder_proposed"
    NO_CHANGE_NEEDED = "no_change_needed"
    REJECTED_NO_ORDER_CONTRADICTION = "rejected_no_order_contradiction"
    REJECTED_RAW_CYCLE = "rejected_raw_cycle"
    REJECTED_COMBINED_CONFLICT = "rejected_combined_conflict"
    REJECTED_AMBIGUOUS = "rejected_ambiguous"
    REJECTED_INCONCLUSIVE = "rejected_inconclusive"
    REJECTED_CONDITIONAL_PRODUCER = "rejected_conditional_producer"
    REJECTED_NON_UNIQUE_OR_NON_MUST_DEF = "rejected_non_unique_or_non_must_def"
    REJECTED_TARGET_SYMBOL_NOT_ELIGIBLE = "rejected_target_symbol_not_eligible"
    REJECTED_IDENTICAL_ORDER = "rejected_identical_order"


@dataclass(frozen=True, slots=True)
class ReorderPlan:
    """Immutable result of attempting to plan a safe cell reordering."""

    decision: ReorderDecision
    detail: str
    candidate_order: tuple[int, ...] = ()
    candidate_doc: NotebookDoc | None = None
    affected_symbols: tuple[str, ...] = ()

    @property
    def should_reorder(self) -> bool:
        """True only when a distinct, valid candidate document was produced."""
        return (
            self.decision is ReorderDecision.REORDER_PROPOSED
            and self.candidate_doc is not None
        )


def _compute_kahn_heap_order(
    node_count: int,
    edges: tuple[DependencyEdge, ...],
) -> tuple[int, ...] | None:
    """Return a deterministic topological order favoring lower original positions.

    Returns ``None`` if the combined edge set contains a cycle.
    """
    successors: dict[int, set[int]] = {i: set() for i in range(node_count)}
    in_degree: dict[int, int] = {i: 0 for i in range(node_count)}

    for edge in edges:
        src, dst = edge.source, edge.target
        if src == dst or not (0 <= src < node_count and 0 <= dst < node_count):
            continue
        if dst not in successors[src]:
            successors[src].add(dst)
            in_degree[dst] += 1

    heap: list[int] = [node for node in range(node_count) if in_degree[node] == 0]
    heapq.heapify(heap)

    order: list[int] = []
    while heap:
        current = heapq.heappop(heap)
        order.append(current)
        for nxt in sorted(successors[current]):
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(order) != node_count:
        return None
    return tuple(order)


def _combined_edges(graph: DependencyGraph) -> tuple[DependencyEdge, ...]:
    return (
        *graph.raw_edges,
        *graph.waw_edges,
        *graph.war_edges,
        *graph.opaque_barrier_edges,
        *graph.config_barrier_edges,
    )


def _barrier_positions(profiles: tuple[CellSymbolProfile, ...]) -> tuple[int, ...]:
    """Return sorted positions of cells acting as opaque or session-config barriers."""
    return tuple(
        p.position for p in profiles if p.is_opaque_barrier or p.is_config_barrier
    )


def _region_bounds_for_pos(
    pos: int,
    node_count: int,
    barriers: tuple[int, ...],
) -> tuple[int, int] | None:
    """Return inclusive ``(start, end)`` bounds of the barrier-free region containing ``pos``.

    Returns ``None`` if ``pos`` is itself a barrier cell.
    """
    start = 0
    end = node_count - 1
    for b_pos in barriers:
        if b_pos == pos:
            return None
        if b_pos < pos:
            start = b_pos + 1
        elif b_pos > pos:
            end = b_pos - 1
            break
    return start, end


def plan_cell_reordering(
    doc: NotebookDoc,
    analysis: StateAnalysisResult,
    *,
    target_symbol: str | None = None,
    target_cell_index: int | None = None,
) -> ReorderPlan:
    """Evaluate eligibility within barrier-delimited regions and build a candidate document.

    When ``target_symbol`` is provided, requires that symbol to have a RAW
    ``ORDER_CONTRADICTION`` with a unique ``MUST_DEF`` producer (and matching
    ``target_cell_index`` if specified).
    """
    node_count = len(doc.cells)
    if analysis.graph.node_count != node_count:
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_INCONCLUSIVE,
            detail="Analysis node count does not match notebook cell count.",
        )

    if analysis.graph.raw_cycles or analysis.status is StateDiagnosticStatus.CYCLIC:
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_RAW_CYCLE,
            detail=f"Pure RAW dependency cycle detected: {analysis.graph.raw_cycles}.",
        )

    if analysis.graph.combined_conflict_cycles:
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_COMBINED_CONFLICT,
            detail=(
                "Combined scheduling conflict cycle detected involving WAW/WAR or barriers: "
                f"{analysis.graph.combined_conflict_cycles}."
            ),
        )

    contradictions = tuple(
        f for f in analysis.findings if f.status is ReferenceStatus.ORDER_CONTRADICTION
    )
    if not contradictions:
        if analysis.status is StateDiagnosticStatus.AMBIGUOUS:
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_AMBIGUOUS,
                detail="Ambiguous symbol producer detected; reordering rejected.",
            )
        if analysis.status is StateDiagnosticStatus.INCONCLUSIVE:
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_INCONCLUSIVE,
                detail="Inconclusive or non-analyzable state detected; reordering rejected.",
            )
        if analysis.status is StateDiagnosticStatus.CLEAN:
            return ReorderPlan(
                decision=ReorderDecision.NO_CHANGE_NEEDED,
                detail="No RAW order contradictions detected; original order preserved.",
            )
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_NO_ORDER_CONTRADICTION,
            detail="No eligible RAW order contradiction found.",
        )

    if target_symbol is not None:
        matching = tuple(
            f
            for f in contradictions
            if f.symbol == target_symbol
            and (
                target_cell_index is None
                or analysis.profiles[f.consumer].cell_index == target_cell_index
            )
        )
        if not matching:
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_TARGET_SYMBOL_NOT_ELIGIBLE,
                detail=(
                    f"Target symbol {target_symbol!r} has no eligible RAW order "
                    "contradiction with a unique MUST_DEF producer."
                ),
            )
        contradictions_to_check = matching
    else:
        contradictions_to_check = contradictions

    barriers = _barrier_positions(analysis.profiles)
    affected_positions: set[int] = set()

    # Verify every target contradiction has a unique MUST_DEF producer in the same region.
    for finding in contradictions_to_check:
        if len(finding.producers) != 1:
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_NON_UNIQUE_OR_NON_MUST_DEF,
                detail=f"Symbol {finding.symbol!r} does not have a unique producer.",
            )
        prod_pos = finding.producers[0]
        if not (0 <= prod_pos < node_count):
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_INCONCLUSIVE,
                detail=f"Producer position {prod_pos} is out of bounds.",
            )
        prod_profile = analysis.profiles[prod_pos]
        if finding.symbol not in prod_profile.must_defs:
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_NON_UNIQUE_OR_NON_MUST_DEF,
                detail=(
                    f"Producer at pos {prod_pos} for symbol {finding.symbol!r} "
                    "is not an unconditional MUST_DEF."
                ),
            )

        consumer_region = _region_bounds_for_pos(finding.consumer, node_count, barriers)
        producer_region = _region_bounds_for_pos(prod_pos, node_count, barriers)
        if (
            consumer_region is None
            or producer_region is None
            or consumer_region != producer_region
        ):
            return ReorderPlan(
                decision=ReorderDecision.REJECTED_COMBINED_CONFLICT,
                detail=(
                    f"Dependency on {finding.symbol!r} ({prod_pos} -> {finding.consumer}) "
                    "cannot cross a barrier cell."
                ),
            )
        start, end = consumer_region
        affected_positions.update(range(start, end + 1))

    # Reject if a Python-state opaque or non-analyzable cell inside an affected region
    # (or findings touching an affected region) invalidate safety.
    region_findings = tuple(
        f
        for f in analysis.findings
        if f.consumer in affected_positions
        or any(p in affected_positions for p in f.producers)
    )
    if any(f.status is ReferenceStatus.AMBIGUOUS for f in region_findings):
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_AMBIGUOUS,
            detail="Ambiguous symbol producer detected in affected region; reordering rejected.",
        )

    if any(f.status is ReferenceStatus.INCONCLUSIVE for f in region_findings):
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_INCONCLUSIVE,
            detail="Inconclusive reference detected in affected region; reordering rejected.",
        )

    if any(f.status is ReferenceStatus.CONDITIONAL_PRODUCER for f in region_findings):
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_CONDITIONAL_PRODUCER,
            detail="Conditional producer (MAY_DEF) detected in affected region; reordering rejected.",
        )

    # Reject if any non-analyzable or Python-state opaque cell precedes the target region,
    # because prior state cannot be proven independent of that cell.
    min_affected = min(affected_positions)
    has_prior_python_opaque = any(
        p.position < min_affected
        and (
            p.analyzability is CellAnalyzability.NON_ANALYZABLE
            or OpaqueKind.PYTHON_STATE_OPAQUE in p.opaque_kinds
        )
        for p in analysis.profiles
    )
    if has_prior_python_opaque:
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_INCONCLUSIVE,
            detail=(
                "Earlier Python-state opaque or non-analyzable cell leaves "
                "prior state unknown for the target region."
            ),
        )

    candidate_order = _compute_kahn_heap_order(node_count, _combined_edges(analysis.graph))
    if candidate_order is None:
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_COMBINED_CONFLICT,
            detail="Combined scheduling graph contains a cycle; reordering rejected.",
        )

    original_order = tuple(range(node_count))
    if candidate_order == original_order:
        return ReorderPlan(
            decision=ReorderDecision.REJECTED_IDENTICAL_ORDER,
            detail="Calculated topological order matches the original order.",
            candidate_order=candidate_order,
        )

    candidate_doc = replace(
        doc,
        cells=tuple(doc.cells[pos] for pos in candidate_order),
    )
    affected_symbols = tuple(sorted({f.symbol for f in contradictions_to_check}))
    return ReorderPlan(
        decision=ReorderDecision.REORDER_PROPOSED,
        detail=(
            f"Proposed deterministic reorder {list(candidate_order)} "
            f"for symbols {list(affected_symbols)}."
        ),
        candidate_order=candidate_order,
        candidate_doc=candidate_doc,
        affected_symbols=affected_symbols,
    )
