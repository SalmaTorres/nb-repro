"""Unit tests for deterministic, conservative cell reordering planner."""

from __future__ import annotations

from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.domain.models import CodeCell, NotebookDoc
from nb_repro.domain.state_analyzer import analyze_notebook_state
from nb_repro.domain.state_reorderer import ReorderDecision, plan_cell_reordering


def _doc(*sources: str, with_tracking: bool = True) -> NotebookDoc:
    cells = tuple(
        CodeCell(
            id=f"c{idx}",
            index=idx,
            source=src,
            execution_count=idx + 1,
            tracking_id=f"tid-{idx}" if with_tracking else None,
        )
        for idx, src in enumerate(sources)
    )
    return NotebookDoc(path="demo.ipynb", cells=cells)


def test_valid_raw_reordering_preserves_tracking_id_and_original_doc() -> None:
    doc = _doc("y = x + 1", "x = 10")
    snapshot = tuple((c.id, c.index, c.source, c.tracking_id) for c in doc.cells)
    analysis = analyze_notebook_state(doc)

    plan = plan_cell_reordering(doc, analysis)

    assert plan.should_reorder
    assert plan.decision is ReorderDecision.REORDER_PROPOSED
    assert plan.candidate_order == (1, 0)
    assert plan.affected_symbols == ("x",)
    assert plan.candidate_doc is not None
    assert [(c.id, c.index, c.tracking_id) for c in plan.candidate_doc.cells] == [
        ("c1", 1, "tid-1"),
        ("c0", 0, "tid-0"),
    ]
    assert "tracking_id" not in plan.candidate_doc.to_json()
    assert tuple((c.id, c.index, c.source, c.tracking_id) for c in doc.cells) == snapshot


def test_original_valid_order_is_preserved() -> None:
    doc = _doc("x = 1", "y = x + 1", "z = y * 2")
    analysis = analyze_notebook_state(doc)

    plan = plan_cell_reordering(doc, analysis)

    assert not plan.should_reorder
    assert plan.decision is ReorderDecision.NO_CHANGE_NEEDED
    assert plan.candidate_doc is None


def test_deterministic_tie_breaking_with_heapq_by_original_position() -> None:
    doc = _doc("a = 1", "y = x + 1", "b = 2", "x = 10")
    analysis = analyze_notebook_state(doc)

    plan1 = plan_cell_reordering(doc, analysis)
    plan2 = plan_cell_reordering(doc, analysis)

    assert plan1 == plan2
    assert plan1.should_reorder
    assert plan1.candidate_order == (0, 2, 3, 1)


def test_waw_and_war_constraints_respected_when_reordering() -> None:
    # 0: x = 1; 1: y = z + x; 2: x = 2; 3: z = 10
    # Valid reorder puts 3 before 1 while keeping 1 before 2 (WAR x) and 0 before 2 (WAW x).
    doc = _doc("x = 1", "y = z + x", "x = 2", "z = 10")
    analysis = analyze_notebook_state(doc)

    plan = plan_cell_reordering(doc, analysis)

    assert plan.should_reorder
    order = plan.candidate_order
    assert order.index(0) < order.index(1) < order.index(2)
    assert order.index(3) < order.index(1)


def test_combined_raw_and_war_conflict_is_rejected() -> None:
    # 0: x = 1; 1: y = x + z; 2: x = 2; 3: z = x -> conflict cycle (1->2->3->1)
    doc = _doc("x = 1", "y = x + z", "x = 2", "z = x")
    analysis = analyze_notebook_state(doc)

    plan = plan_cell_reordering(doc, analysis)

    assert not plan.should_reorder
    assert plan.decision is ReorderDecision.REJECTED_COMBINED_CONFLICT


def test_opaque_and_config_barriers_block_cross_barrier_reordering() -> None:
    transformer = IPythonCellTransformer()

    doc_opaque = _doc("y = x + 1", "!echo hi", "x = 10")
    plan_opaque = plan_cell_reordering(
        doc_opaque, analyze_notebook_state(doc_opaque, cell_transformer=transformer)
    )
    assert not plan_opaque.should_reorder
    assert plan_opaque.decision is ReorderDecision.REJECTED_COMBINED_CONFLICT

    doc_config = _doc("y = x + 1", "%precision 2", "x = 10")
    plan_config = plan_cell_reordering(
        doc_config, analyze_notebook_state(doc_config, cell_transformer=transformer)
    )
    assert not plan_config.should_reorder
    assert plan_config.decision is ReorderDecision.REJECTED_COMBINED_CONFLICT


def test_raw_cycle_is_rejected() -> None:
    doc = _doc("a = b + 1\nc = 1", "b = c + 1")
    analysis = analyze_notebook_state(doc)

    plan = plan_cell_reordering(doc, analysis)

    assert not plan.should_reorder
    assert plan.decision is ReorderDecision.REJECTED_RAW_CYCLE


def test_ambiguous_and_inconclusive_cases_are_rejected() -> None:
    doc_amb = _doc("y = x + 1", "x = 1", "x = 2")
    plan_amb = plan_cell_reordering(doc_amb, analyze_notebook_state(doc_amb))
    assert not plan_amb.should_reorder
    assert plan_amb.decision is ReorderDecision.REJECTED_AMBIGUOUS

    doc_inc = _doc("exec('x = 1')", "y = x + 1", "z = w", "w = 2")
    plan_inc = plan_cell_reordering(doc_inc, analyze_notebook_state(doc_inc))
    assert not plan_inc.should_reorder
    assert plan_inc.decision is ReorderDecision.REJECTED_INCONCLUSIVE


def test_may_def_conditional_producer_is_not_eligible() -> None:
    doc = _doc("y = x + 1", "if flag:\n    x = 10")
    analysis = analyze_notebook_state(doc)

    plan = plan_cell_reordering(doc, analysis)

    assert not plan.should_reorder
    assert plan.decision in (
        ReorderDecision.REJECTED_INCONCLUSIVE,
        ReorderDecision.REJECTED_CONDITIONAL_PRODUCER,
    )


def test_target_symbol_filter_rejects_non_contradicting_symbol() -> None:
    doc = _doc("y = x + 1", "x = 10")
    analysis = analyze_notebook_state(doc)

    plan_wrong = plan_cell_reordering(doc, analysis, target_symbol="other")
    assert not plan_wrong.should_reorder
    assert plan_wrong.decision is ReorderDecision.REJECTED_TARGET_SYMBOL_NOT_ELIGIBLE

    plan_right = plan_cell_reordering(doc, analysis, target_symbol="x", target_cell_index=0)
    assert plan_right.should_reorder
    assert plan_right.candidate_order == (1, 0)


def test_valid_raw_before_barrier_with_independent_problem_after_barrier() -> None:
    transformer = IPythonCellTransformer()
    # Region 0..1 has a clean RAW contradiction (z: 1 -> 0).
    # Cell 2 is an opaque barrier; region 3..5 has an independent AMBIGUOUS symbol (x).
    doc = _doc(
        "y = z + 1",
        "z = 10",
        "!echo boundary",
        "a = x + 1",
        "x = 1",
        "x = 2",
    )
    analysis = analyze_notebook_state(doc, cell_transformer=transformer)
    plan = plan_cell_reordering(doc, analysis, target_symbol="z", target_cell_index=0)

    assert plan.should_reorder
    assert plan.candidate_order == (1, 0, 2, 3, 4, 5)


def test_valid_raw_after_barrier_with_config_magic() -> None:
    transformer = IPythonCellTransformer()
    doc = _doc(
        "%precision 2",
        "y = x + 1",
        "x = 10",
    )
    analysis = analyze_notebook_state(doc, cell_transformer=transformer)
    plan = plan_cell_reordering(doc, analysis, target_symbol="x", target_cell_index=1)

    assert plan.should_reorder
    assert plan.candidate_order == (0, 2, 1)


def test_ambiguity_inside_affected_region_rejects_reordering() -> None:
    doc = _doc(
        "y = z + 1",
        "z = 10",
        "a = x + 1",
        "x = 1",
        "x = 2",
    )
    analysis = analyze_notebook_state(doc)
    plan = plan_cell_reordering(doc, analysis, target_symbol="z", target_cell_index=0)

    assert not plan.should_reorder
    assert plan.decision is ReorderDecision.REJECTED_AMBIGUOUS


def test_conditional_producer_inside_affected_region_rejects_reordering() -> None:
    doc = _doc(
        "y = z + 1",
        "z = 10",
        "if flag:\n    w = 1",
        "b = w + 1",
    )
    analysis = analyze_notebook_state(doc)
    plan = plan_cell_reordering(doc, analysis, target_symbol="z", target_cell_index=0)

    assert not plan.should_reorder
    assert plan.decision is ReorderDecision.REJECTED_CONDITIONAL_PRODUCER


def test_prior_python_state_opaque_rejects_reordering_even_with_static_must_def() -> None:
    doc = _doc(
        "exec('x = 1')",
        "y = x + 1",
        "x = 10",
    )
    analysis = analyze_notebook_state(doc)
    plan = plan_cell_reordering(doc, analysis, target_symbol="x", target_cell_index=1)

    assert not plan.should_reorder
    assert plan.decision is ReorderDecision.REJECTED_INCONCLUSIVE
