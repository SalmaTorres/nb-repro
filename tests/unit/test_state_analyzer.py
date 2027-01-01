"""Unit tests for static notebook state preprocessing and dependency graph construction."""

from __future__ import annotations

from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.domain.models import CodeCell, NotebookDoc
from nb_repro.domain.state_analyzer import (
    CellAnalyzability,
    EdgeKind,
    OpaqueKind,
    ReferenceStatus,
    StateDiagnosticStatus,
    analyze_notebook_state,
)


def _doc(*sources: str, execution_counts: tuple[int | None, ...] | None = None) -> NotebookDoc:
    cells = []
    for idx, src in enumerate(sources):
        ec = execution_counts[idx] if execution_counts is not None else idx + 1
        cells.append(
            CodeCell(
                id=f"c{idx}",
                index=idx,
                source=src,
                execution_count=ec,
            )
        )
    return NotebookDoc(path="test.ipynb", cells=tuple(cells))


class TestRawDependenciesAndOrder:
    def test_simple_raw_dependency(self) -> None:
        doc = _doc("x = 1", "y = x + 1")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert len(result.graph.raw_edges) == 1
        edge = result.graph.raw_edges[0]
        assert (edge.source, edge.target, edge.kind, edge.symbol, edge.status) == (
            0,
            1,
            EdgeKind.RAW,
            "x",
            ReferenceStatus.SATISFIED,
        )
        assert not result.graph.raw_cycles

    def test_prior_definition_and_discontinuous_execution_count_remain_clean(self) -> None:
        doc = _doc("a = 10", "b = a * 2", execution_counts=(5, 2))
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert len(result.execution_count_anomalies) == 1
        assert len(result.graph.raw_edges) == 1
        assert result.graph.raw_edges[0].status is ReferenceStatus.SATISFIED

    def test_missing_execution_count_does_not_create_edges(self) -> None:
        doc = _doc("a = 1", "b = 2", execution_counts=(None, None))
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert result.graph.raw_edges == ()
        assert len(result.execution_count_anomalies) == 2

    def test_use_before_producer_detects_order_contradiction(self) -> None:
        doc = _doc("y = x + 1", "x = 10")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.ORDER_ISSUE_DETECTED
        assert len(result.graph.raw_edges) == 1
        edge = result.graph.raw_edges[0]
        assert (edge.source, edge.target, edge.symbol, edge.status) == (
            1,
            0,
            "x",
            ReferenceStatus.ORDER_CONTRADICTION,
        )
        assert not result.graph.raw_cycles

    def test_undefined_variable_reports_undefined_symbol(self) -> None:
        doc = _doc("x = 1", "y = z + x")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.UNDEFINED_SYMBOL
        undef = [f for f in result.findings if f.status is ReferenceStatus.UNDEFINED_REFERENCE]
        assert len(undef) == 1
        assert undef[0].consumer == 1
        assert undef[0].symbol == "z"


class TestMultipleDefinitionsAndCycles:
    def test_two_later_producers_and_prior_consumer_is_ambiguous(self) -> None:
        doc = _doc("y = x + 1", "x = 1", "x = 2")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.AMBIGUOUS
        amb = [f for f in result.findings if f.status is ReferenceStatus.AMBIGUOUS]
        assert len(amb) == 1
        assert amb[0].producers == (1, 2)
        assert any(e.kind is EdgeKind.WAW and (e.source, e.target) == (1, 2) for e in result.graph.waw_edges)

    def test_redefinition_generates_waw_and_war_without_false_raw_cycle(self) -> None:
        doc = _doc("x = 1", "a = x", "x = 2", "b = x")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert not result.graph.raw_cycles
        assert not result.graph.combined_conflict_cycles

        raw_pairs = {(e.source, e.target, e.symbol) for e in result.graph.raw_edges}
        waw_pairs = {(e.source, e.target, e.symbol) for e in result.graph.waw_edges}
        war_pairs = {(e.source, e.target, e.symbol) for e in result.graph.war_edges}

        assert raw_pairs == {(0, 1, "x"), (2, 3, "x")}
        assert waw_pairs == {(0, 2, "x")}
        assert war_pairs == {(1, 2, "x")}

    def test_combined_raw_and_war_conflict_is_distinguished_from_raw_cycle(self) -> None:
        # 0: x = 1; 1: y = x + z; 2: x = 2; 3: z = x  (3 reads x=2, 1 reads z from 3 and x=1 before 2)
        # Wait: 2->3 (RAW x), 3->1 (RAW z), 1->2 (WAR x) creates a cycle only when combined!
        doc = _doc("x = 1", "y = x + z", "x = 2", "z = x")
        result = analyze_notebook_state(doc)

        assert not result.graph.raw_cycles
        assert result.graph.combined_conflict_cycles

    def test_pure_raw_cycle_is_detected(self) -> None:
        doc = _doc("a = b + 1\nc = 1", "b = c + 1")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CYCLIC
        assert len(result.graph.raw_cycles) == 1
        assert set(result.graph.raw_cycles[0]) == {0, 1}


class TestConditionalDefinitionsAndFunctions:
    def test_conditional_definition_is_may_def_and_not_guaranteed_producer(self) -> None:
        doc = _doc("y = x + 1", "if True:\n    x = 10")
        result = analyze_notebook_state(doc)

        assert result.profiles[1].may_defs == frozenset({"x"})
        assert result.profiles[1].must_defs == frozenset()
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        cond = [f for f in result.findings if f.status is ReferenceStatus.CONDITIONAL_PRODUCER]
        assert len(cond) == 1

    def test_must_def_followed_by_may_def_and_read_is_ambiguous(self) -> None:
        doc = _doc("x = 1", "if flag:\n    x = 2", "y = x")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.AMBIGUOUS
        assert any(
            f.consumer == 2 and f.symbol == "x" and f.status is ReferenceStatus.AMBIGUOUS
            for f in result.findings
        )

    def test_function_free_variable_used_at_direct_call_site_not_definition_site(self) -> None:
        doc = _doc("def f(x):\n    return x + k", "k = 5", "r = f(1)")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        raw_pairs = {(e.source, e.target, e.symbol) for e in result.graph.raw_edges}
        assert (0, 2, "f") in raw_pairs
        assert (1, 2, "k") in raw_pairs
        assert (1, 0, "k") not in raw_pairs

    def test_function_default_argument_is_definition_time_use(self) -> None:
        doc = _doc("def f(x=k):\n    return x", "k = 5")
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.ORDER_ISSUE_DETECTED
        assert any(
            (e.source, e.target, e.symbol, e.status)
            == (1, 0, "k", ReferenceStatus.ORDER_CONTRADICTION)
            for e in result.graph.raw_edges
        )

    def test_callback_or_indirect_reference_with_deferred_uses_is_inconclusive(self) -> None:
        doc = _doc(
            "def apply(fn):\n    return fn(1)",
            "def f(x):\n    return x + k",
            "k = 5",
            "r = apply(f)",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        assert any(
            f.consumer == 3 and f.symbol == "f" and f.status is ReferenceStatus.INCONCLUSIVE
            for f in result.findings
        )

    def test_transitive_call_with_deferred_references_is_inconclusive(self) -> None:
        doc = _doc(
            "def f(x):\n    return g(x)",
            "def g(y):\n    return y + k",
            "k = 5",
            "r = f(1)",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        assert any(
            f.consumer == 3 and f.symbol == "g" and f.status is ReferenceStatus.INCONCLUSIVE
            for f in result.findings
        )

    def test_transitive_call_to_pure_function_without_deferred_refs_is_clean(self) -> None:
        doc = _doc(
            "def f(x):\n    return g(x)",
            "def g(y):\n    return y + 1",
            "r = f(1)",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        raw_pairs = {(e.source, e.target, e.symbol) for e in result.graph.raw_edges}
        assert (0, 2, "f") in raw_pairs
        assert (1, 2, "g") in raw_pairs

    def test_function_annotations_evaluated_at_definition_time_without_future(self) -> None:
        doc = _doc(
            "def f(x: MyType) -> RetType:\n    return x",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.ORDER_ISSUE_DETECTED
        raw_pairs = {(e.source, e.target, e.symbol, e.status) for e in result.graph.raw_edges}
        assert (1, 0, "MyType", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs
        assert (2, 0, "RetType", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs

    def test_function_annotations_deferred_with_future_annotations(self) -> None:
        doc = _doc(
            "from __future__ import annotations\ndef f(x: MyType) -> RetType:\n    return x",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert result.graph.raw_edges == ()
        assert OpaqueKind.FUTURE_DIRECTIVE in result.profiles[0].opaque_kinds
        assert result.profiles[0].is_opaque_barrier
        assert not result.profiles[0].is_config_barrier

    def test_invalid_future_annotations_after_statement_is_non_analyzable(self) -> None:
        doc = _doc(
            "x = 1\nfrom __future__ import annotations\ndef f(a: T) -> R:\n    return a",
            "def g(b: U) -> V:\n    return b",
            "U = int",
            "V = int",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].analyzability is CellAnalyzability.NON_ANALYZABLE
        assert OpaqueKind.NON_ANALYZABLE in result.profiles[0].opaque_kinds
        assert OpaqueKind.FUTURE_DIRECTIVE not in result.profiles[0].opaque_kinds
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        # Invalid directive must NOT defer annotations in subsequent cells.
        raw_pairs = {(e.source, e.target, e.symbol, e.status) for e in result.graph.raw_edges}
        assert (2, 1, "U", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs
        assert (3, 1, "V", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs

    def test_future_annotations_persists_to_subsequent_cells_only(self) -> None:
        doc = _doc(
            "def before(a: PreType) -> int:\n    return a",
            "from __future__ import annotations",
            "def after(b: PostType) -> RetType:\n    return b",
            "PreType = int",
            "PostType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert OpaqueKind.FUTURE_DIRECTIVE in result.profiles[1].opaque_kinds
        assert result.profiles[1].is_opaque_barrier
        assert not result.profiles[1].is_config_barrier
        # Function before directive still evaluates PreType at definition time.
        assert "PreType" in result.profiles[0].uses
        # Function after directive has deferred annotations.
        assert result.profiles[2].uses == frozenset()
        # Barrier prevents reordering across the directive cell (pos 1).
        barrier_pairs = {(e.source, e.target) for e in result.graph.opaque_barrier_edges}
        assert (0, 1) in barrier_pairs
        assert (1, 2) in barrier_pairs
        assert result.graph.combined_conflict_cycles

    def test_future_directive_does_not_mask_unrelated_undefined_symbol(self) -> None:
        doc = _doc(
            "from __future__ import annotations",
            "y = unknown_var + 1",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.UNDEFINED_SYMBOL
        assert any(
            f.consumer == 1
            and f.symbol == "unknown_var"
            and f.status is ReferenceStatus.UNDEFINED_REFERENCE
            for f in result.findings
        )

    def test_nested_function_annotations_without_future_are_deferred_to_outer(self) -> None:
        doc = _doc(
            "def outer():\n    def inner(x: MyType) -> RetType:\n        return x",
            "result = outer()",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].uses == frozenset()
        assert result.profiles[0].deferred_uses_by_symbol.get("outer") == frozenset(
            {"MyType", "RetType"}
        )
        assert result.status is StateDiagnosticStatus.ORDER_ISSUE_DETECTED
        raw_pairs = {(e.source, e.target, e.symbol, e.status) for e in result.graph.raw_edges}
        assert (0, 1, "outer", ReferenceStatus.SATISFIED) in raw_pairs
        assert (2, 1, "MyType", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs
        assert (3, 1, "RetType", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs

    def test_nested_function_annotations_with_future_are_ignored(self) -> None:
        doc = _doc(
            "from __future__ import annotations\n"
            "def outer():\n    def inner(x: MyType) -> RetType:\n        return x",
            "result = outer()",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert result.profiles[0].deferred_uses_by_symbol == {}
        assert {(e.source, e.target, e.symbol) for e in result.graph.raw_edges} == {
            (0, 1, "outer")
        }

    def test_nested_function_annotations_inside_method_not_propagated_on_class_instantiation(
        self,
    ) -> None:
        doc = _doc(
            "class C:\n    def m(self):\n        def inner(x: MyType) -> RetType:\n            return x",
            "result = C()",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].uses == frozenset()
        assert "C" not in result.profiles[0].deferred_uses_by_symbol
        assert result.profiles[0].deferred_uses_by_symbol.get("C.m") == frozenset(
            {"MyType", "RetType"}
        )
        assert result.status is StateDiagnosticStatus.CLEAN
        assert {(e.source, e.target, e.symbol) for e in result.graph.raw_edges} == {
            (0, 1, "C")
        }

    def test_nested_function_annotations_inside_method_when_class_not_instantiated(
        self,
    ) -> None:
        doc = _doc(
            "class C:\n    def m(self):\n        def inner(x: MyType) -> RetType:\n            return x",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].uses == frozenset()
        assert "C" not in result.profiles[0].deferred_uses_by_symbol
        assert result.profiles[0].deferred_uses_by_symbol.get("C.m") == frozenset(
            {"MyType", "RetType"}
        )
        assert result.status is StateDiagnosticStatus.CLEAN
        assert result.graph.raw_edges == ()

    def test_class_body_definition_time_references_are_preserved(self) -> None:
        doc = _doc(
            "class C(Base):\n    value = init_val\n    def m(self):\n        def inner(x: InnerT) -> InnerR:\n            return x",
            "Base = object",
            "init_val = 42",
            "InnerT = int",
            "InnerR = int",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].uses == frozenset({"Base", "init_val"})
        assert "C" not in result.profiles[0].deferred_uses_by_symbol
        assert result.status is StateDiagnosticStatus.ORDER_ISSUE_DETECTED
        raw_pairs = {(e.source, e.target, e.symbol, e.status) for e in result.graph.raw_edges}
        assert (1, 0, "Base", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs
        assert (2, 0, "init_val", ReferenceStatus.ORDER_CONTRADICTION) in raw_pairs
        assert not any(e.symbol in {"InnerT", "InnerR"} for e in result.graph.raw_edges)

    def test_nested_function_annotations_when_outer_is_not_called(self) -> None:
        doc = _doc(
            "def outer():\n    def inner(x: MyType) -> RetType:\n        return x",
            "MyType = int",
            "RetType = int",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].uses == frozenset()
        assert result.profiles[0].deferred_uses_by_symbol.get("outer") == frozenset(
            {"MyType", "RetType"}
        )
        assert result.status is StateDiagnosticStatus.CLEAN
        assert result.graph.raw_edges == ()

    def test_global_write_in_function_is_may_def_and_inconclusive_for_consumer(self) -> None:
        doc = _doc(
            "def f():\n    global x\n    x = 1",
            "y = x + 1",
        )
        result = analyze_notebook_state(doc)

        assert "x" in result.profiles[0].may_defs
        assert "x" not in result.profiles[0].must_defs
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        assert any(
            f.consumer == 1 and f.symbol == "x" and f.status is ReferenceStatus.CONDITIONAL_PRODUCER
            for f in result.findings
        )

    def test_nonlocal_in_function_is_not_treated_as_module_global_write(self) -> None:
        doc = _doc(
            "def f():\n    nonlocal x\n    x = 2",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].must_defs == frozenset({"f"})
        assert result.profiles[0].may_defs == frozenset()
        assert result.status is StateDiagnosticStatus.CLEAN

    def test_class_method_exec_and_eval_propagate_opacity(self) -> None:
        doc = _doc(
            "class C:\n    def m(self):\n        exec('x = 1')",
            "y = x + 1",
        )
        result = analyze_notebook_state(doc)

        assert OpaqueKind.PYTHON_STATE_OPAQUE in result.profiles[0].opaque_kinds
        assert result.profiles[0].has_dynamic_state
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE

    def test_importlib_import_module_inside_function_is_opaque(self) -> None:
        doc = _doc(
            "import importlib\ndef load():\n    return importlib.import_module('math')",
            "r = load()",
        )
        result = analyze_notebook_state(doc)

        assert OpaqueKind.PYTHON_STATE_OPAQUE in result.profiles[0].opaque_kinds
        assert result.profiles[0].has_dynamic_state

    def test_class_body_annassign_and_augassign_with_attribute_access(self) -> None:
        doc = _doc(
            "class C:\n    count: int = 0\n    count += 1\n    def get(self):\n        return self.count + C.count",
        )
        result = analyze_notebook_state(doc)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert result.profiles[0].uses == frozenset()
        assert result.profiles[0].deferred_uses_by_symbol == {}

    def test_class_method_bare_name_reads_module_global_not_class_attr(self) -> None:
        doc = _doc(
            "count = 10",
            "class C:\n    count: int = 0\n    def get(self):\n        return count",
            "r = C()",
        )
        result = analyze_notebook_state(doc)

        assert "C" not in result.profiles[1].deferred_uses_by_symbol
        assert "count" in result.profiles[1].deferred_uses_by_symbol.get("C.get", frozenset())
        raw_pairs = {(e.source, e.target, e.symbol) for e in result.graph.raw_edges}
        assert (1, 2, "C") in raw_pairs
        assert (0, 2, "count") not in raw_pairs

    def test_class_body_global_assign_is_may_def(self) -> None:
        doc = _doc(
            "class C:\n    global x\n    x = 1",
            "y = x + 1",
        )
        result = analyze_notebook_state(doc)

        assert "x" in result.profiles[0].may_defs
        assert "x" not in result.profiles[0].must_defs
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        assert any(
            f.consumer == 1 and f.symbol == "x" and f.status is ReferenceStatus.CONDITIONAL_PRODUCER
            for f in result.findings
        )

    def test_class_body_global_without_assign_creates_no_def(self) -> None:
        doc = _doc(
            "class C:\n    global x\n    y = 1",
        )
        result = analyze_notebook_state(doc)

        assert result.profiles[0].must_defs == frozenset({"C"})
        assert result.profiles[0].may_defs == frozenset()
        assert result.status is StateDiagnosticStatus.CLEAN

    def test_class_body_global_augassign_records_use_and_may_def(self) -> None:
        doc = _doc(
            "x = 1",
            "class C:\n    global x\n    x += 2",
            "y = x",
        )
        result = analyze_notebook_state(doc)

        assert "x" in result.profiles[1].uses
        assert "x" in result.profiles[1].may_defs
        assert "x" not in result.profiles[1].must_defs
        assert result.status is StateDiagnosticStatus.AMBIGUOUS


class TestBuiltinsAndOpaqueCells:
    def test_builtins_ignored_unless_redefined(self) -> None:
        doc_std = _doc("n = len([1, 2, 3])")
        res_std = analyze_notebook_state(doc_std)
        assert res_std.status is StateDiagnosticStatus.CLEAN
        assert res_std.redefined_builtins == frozenset()
        assert res_std.findings == ()

        doc_redef = _doc("y = sum + 1", "sum = 10")
        res_redef = analyze_notebook_state(doc_redef)
        assert "sum" in res_redef.redefined_builtins
        assert res_redef.status is StateDiagnosticStatus.ORDER_ISSUE_DETECTED

    def test_exec_and_eval_are_python_state_opaque(self) -> None:
        doc = _doc("exec('x = 1')", "y = x + 1", "eval('y')")
        result = analyze_notebook_state(doc)

        assert OpaqueKind.PYTHON_STATE_OPAQUE in result.profiles[0].opaque_kinds
        assert OpaqueKind.PYTHON_STATE_OPAQUE in result.profiles[2].opaque_kinds
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE
        assert any(e.kind is EdgeKind.OPAQUE_BARRIER for e in result.graph.opaque_barrier_edges)

    def test_compile_alone_is_not_opaque_but_exec_is(self) -> None:
        doc_compile = _doc("c = compile('x = 1', '<nb>', 'exec')", "y = 2")
        res_compile = analyze_notebook_state(doc_compile)
        assert res_compile.status is StateDiagnosticStatus.CLEAN
        assert res_compile.profiles[0].opaque_kinds == ()

        doc_exec = _doc("c = compile('x = 1', '<nb>', 'exec')", "exec(c)", "y = x + 1")
        res_exec = analyze_notebook_state(doc_exec)
        assert res_exec.profiles[0].opaque_kinds == ()
        assert OpaqueKind.PYTHON_STATE_OPAQUE in res_exec.profiles[1].opaque_kinds
        assert res_exec.status is StateDiagnosticStatus.INCONCLUSIVE

    def test_session_config_magics_create_config_barrier_without_hiding_raw(self) -> None:
        transformer = IPythonCellTransformer()
        doc = _doc("%precision 2", "x = 1 / 3", "y = x + 1")
        result = analyze_notebook_state(doc, cell_transformer=transformer)

        assert result.status is StateDiagnosticStatus.CLEAN
        assert OpaqueKind.SESSION_CONFIG_MAGIC in result.profiles[0].opaque_kinds
        assert result.profiles[0].is_config_barrier
        assert not result.profiles[0].is_opaque_barrier
        assert {(e.source, e.target) for e in result.graph.config_barrier_edges} == {(0, 1), (0, 2)}
        assert any((e.source, e.target, e.symbol) == (1, 2, "x") for e in result.graph.raw_edges)

    def test_external_shell_commands_create_opaque_barrier(self) -> None:
        transformer = IPythonCellTransformer()
        doc = _doc("x = 1", "!echo hello", "y = x + 1")
        result = analyze_notebook_state(doc, cell_transformer=transformer)

        assert OpaqueKind.EXTERNAL_OPAQUE in result.profiles[1].opaque_kinds
        assert result.profiles[1].is_opaque_barrier
        assert {(e.source, e.target) for e in result.graph.opaque_barrier_edges} == {(0, 1), (1, 2)}

    def test_non_analyzable_cell_syntax_error(self) -> None:
        doc = _doc("x = 1", "def broken(:", "y = x + 1")
        result = analyze_notebook_state(doc)

        assert result.profiles[1].analyzability is CellAnalyzability.NON_ANALYZABLE
        assert OpaqueKind.NON_ANALYZABLE in result.profiles[1].opaque_kinds
        assert result.status is StateDiagnosticStatus.INCONCLUSIVE


class TestDeterminismAndImmutability:
    def test_analysis_is_deterministic_and_does_not_mutate_notebook(self) -> None:
        doc = _doc("y = x + 1", "x = 10", "z = x + y")
        snapshot_cells = tuple((c.id, c.index, c.source, c.execution_count) for c in doc.cells)

        res1 = analyze_notebook_state(doc)
        res2 = analyze_notebook_state(doc)

        assert res1 == res2
        assert tuple((c.id, c.index, c.source, c.execution_count) for c in doc.cells) == snapshot_cells
