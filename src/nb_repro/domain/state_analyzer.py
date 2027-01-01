"""Pure domain static preprocessing and cell dependency graph construction.

Analyzes notebook code cells conservatively using Python's ``ast`` and
``graphlib.TopologicalSorter`` without executing code or modifying the notebook.
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

from nb_repro.domain.interpreter_selector import CellTransformer
from nb_repro.domain.models import CodeCell, NotebookDoc

_STANDARD_BUILTINS = frozenset(dir(builtins))
_SESSION_CONFIG_MAGICS = frozenset({"matplotlib", "config", "pprint", "precision", "colors"})
_PYTHON_STATE_MAGICS = frozenset({"run", "load", "store", "reset", "xdel"})
_DYNAMIC_CALL_NAMES = frozenset(
    {"exec", "eval", "globals", "locals", "vars", "__import__"}
)


class DefinitionKind(StrEnum):
    """Strength of a symbol definition in a cell."""

    MUST_DEF = "must_def"
    MAY_DEF = "may_def"


class CellAnalyzability(StrEnum):
    """Static analyzability level of a single code cell."""

    ANALYZABLE = "analyzable"
    PARTIAL = "partial"
    NON_ANALYZABLE = "non_analyzable"


class OpaqueKind(StrEnum):
    """Classification of opaque or order-constraining cell effects."""

    SESSION_CONFIG_MAGIC = "session_config_magic"
    FUTURE_DIRECTIVE = "future_directive"
    PYTHON_STATE_OPAQUE = "python_state_opaque"
    EXTERNAL_OPAQUE = "external_opaque"
    NON_ANALYZABLE = "non_analyzable"


class EdgeKind(StrEnum):
    """Directed edge / precedence constraint kind in the dependency graph."""

    RAW = "raw"
    WAW = "waw"
    WAR = "war"
    OPAQUE_BARRIER = "opaque_barrier"
    CONFIG_BARRIER = "config_barrier"


class ReferenceStatus(StrEnum):
    """Diagnostic classification of a symbol reference in a consumer cell."""

    SATISFIED = "satisfied"
    ORDER_CONTRADICTION = "order_contradiction"
    CONDITIONAL_PRODUCER = "conditional_producer"
    UNDEFINED_REFERENCE = "undefined_reference"
    AMBIGUOUS = "ambiguous"
    INCONCLUSIVE = "inconclusive"


class StateDiagnosticStatus(StrEnum):
    """Global static state/order diagnosis for a notebook."""

    CLEAN = "clean"
    ORDER_ISSUE_DETECTED = "order_issue_detected"
    CYCLIC = "cyclic"
    UNDEFINED_SYMBOL = "undefined_symbol"
    AMBIGUOUS = "ambiguous"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class CellSymbolProfile:
    """Immutable static symbol and opacity profile for one notebook code cell."""

    position: int
    cell_index: int
    cell_id: str | None
    execution_count: int | None
    analyzability: CellAnalyzability
    opaque_kinds: tuple[OpaqueKind, ...] = ()
    must_defs: frozenset[str] = frozenset()
    may_defs: frozenset[str] = frozenset()
    uses: frozenset[str] = frozenset()
    deletes: frozenset[str] = frozenset()
    deferred_uses_by_symbol: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    direct_calls: frozenset[str] = frozenset()
    indirect_deferred_refs: frozenset[str] = frozenset()
    has_wildcard_import: bool = False
    has_dynamic_state: bool = False
    parse_error: str | None = None

    @property
    def all_defs(self) -> frozenset[str]:
        """Return all symbols defined unconditionally or conditionally in this cell."""
        return self.must_defs | self.may_defs

    @property
    def is_opaque_barrier(self) -> bool:
        """True when the cell introduces Python-state, compiler-flag, external, or parse opacity."""
        return any(
            kind
            in (
                OpaqueKind.FUTURE_DIRECTIVE,
                OpaqueKind.PYTHON_STATE_OPAQUE,
                OpaqueKind.EXTERNAL_OPAQUE,
                OpaqueKind.NON_ANALYZABLE,
            )
            for kind in self.opaque_kinds
        )

    @property
    def is_config_barrier(self) -> bool:
        """True when the cell modifies IPython session/display configuration."""
        return OpaqueKind.SESSION_CONFIG_MAGIC in self.opaque_kinds


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    """Directed dependency or ordering constraint between two cell positions."""

    source: int
    target: int
    kind: EdgeKind
    symbol: str | None = None
    status: ReferenceStatus | None = None


@dataclass(frozen=True, slots=True)
class SymbolReferenceFinding:
    """Diagnostic finding for a symbol reference in a consumer cell."""

    consumer: int
    symbol: str
    status: ReferenceStatus
    producers: tuple[int, ...] = ()
    detail: str = ""


@dataclass(frozen=True, slots=True)
class DependencyGraph:
    """Immutable graph separating RAW data dependencies from preservation and barrier edges."""

    node_count: int
    raw_edges: tuple[DependencyEdge, ...] = ()
    waw_edges: tuple[DependencyEdge, ...] = ()
    war_edges: tuple[DependencyEdge, ...] = ()
    opaque_barrier_edges: tuple[DependencyEdge, ...] = ()
    config_barrier_edges: tuple[DependencyEdge, ...] = ()
    raw_cycles: tuple[tuple[int, ...], ...] = ()
    combined_conflict_cycles: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True, slots=True)
class StateAnalysisResult:
    """Complete static preprocessing and dependency graph result for a notebook."""

    status: StateDiagnosticStatus
    profiles: tuple[CellSymbolProfile, ...]
    graph: DependencyGraph
    findings: tuple[SymbolReferenceFinding, ...] = ()
    execution_count_anomalies: tuple[str, ...] = ()
    redefined_builtins: frozenset[str] = frozenset()


def _extract_target_names(target: ast.AST) -> list[str]:
    """Extract simple variable names bound by an assignment or loop target."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_extract_target_names(elt))
        return names
    if isinstance(target, ast.Starred):
        return _extract_target_names(target.value)
    return []


def _extract_string_const(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_get_ipython_call(node: ast.Call) -> str | None:
    """Return IPython helper method name when node is ``get_ipython().<method>(...)``."""
    func = node.func
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Call)
        and isinstance(func.value.func, ast.Name)
        and func.value.func.id == "get_ipython"
    ):
        return func.attr
    return None


class _LocalScopeCollector(ast.NodeVisitor):
    """Collect local bindings and free name references inside a function or lambda."""

    def __init__(
        self,
        initial_locals: set[str],
        *,
        future_annotations: bool = False,
    ) -> None:
        self.locals: set[str] = set(initial_locals)
        self.globals_declared: set[str] = set()
        self.nonlocals_declared: set[str] = set()
        self.global_writes: set[str] = set()
        self.free_uses: set[str] = set()
        self.has_dynamic_state = False
        self.future_annotations = future_annotations

    def visit_Global(self, node: ast.Global) -> None:  # noqa: N802
        self.globals_declared.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:  # noqa: N802
        self.nonlocals_declared.update(node.names)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if isinstance(node.ctx, ast.Store):
            if node.id in self.globals_declared:
                self.global_writes.add(node.id)
            elif node.id not in self.nonlocals_declared:
                self.locals.add(node.id)
        elif isinstance(node.ctx, ast.Load):
            if node.id not in self.locals and node.id not in self.nonlocals_declared:
                self.free_uses.add(node.id)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:  # noqa: N802
        for name in _extract_target_names(node.target):
            if name in self.globals_declared:
                self.free_uses.add(name)
                self.global_writes.add(name)
            elif name not in self.locals and name not in self.nonlocals_declared:
                self.free_uses.add(name)
                self.locals.add(name)
        self.visit(node.value)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self.locals.add(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        if not self.future_annotations:
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                node.args.vararg,
                node.args.kwarg,
            ):
                if arg is not None and arg.annotation is not None:
                    self.visit(arg.annotation)
            if node.returns is not None:
                self.visit(node.returns)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        self.locals.add(node.name)
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        params = {arg.arg for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if node.args.vararg:
            params.add(node.args.vararg.arg)
        if node.args.kwarg:
            params.add(node.args.kwarg.arg)
        sub = _LocalScopeCollector(self.locals | params)
        sub.visit(node.body)
        self.free_uses.update(sub.free_uses - self.locals)
        if sub.has_dynamic_state:
            self.has_dynamic_state = True

    def _visit_comprehension(
        self, generators: list[ast.comprehension], exprs: list[ast.AST]
    ) -> None:
        comp_locals = set(self.locals)
        for gen in generators:
            iter_collector = _LocalScopeCollector(comp_locals)
            iter_collector.visit(gen.iter)
            self.free_uses.update(iter_collector.free_uses - self.locals)
            comp_locals.update(_extract_target_names(gen.target))
            for if_clause in gen.ifs:
                if_collector = _LocalScopeCollector(comp_locals)
                if_collector.visit(if_clause)
                self.free_uses.update(if_collector.free_uses - self.locals)
        for expr in exprs:
            expr_collector = _LocalScopeCollector(comp_locals)
            expr_collector.visit(expr)
            self.free_uses.update(expr_collector.free_uses - self.locals)

    def visit_ListComp(self, node: ast.ListComp) -> None:  # noqa: N802
        self._visit_comprehension(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:  # noqa: N802
        self._visit_comprehension(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:  # noqa: N802
        self._visit_comprehension(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:  # noqa: N802
        self._visit_comprehension(node.generators, [node.key, node.value])

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        if isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC_CALL_NAMES:
            self.has_dynamic_state = True
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "importlib"
        ):
            self.has_dynamic_state = True
        self.generic_visit(node)


def _inspect_future_annotations(stmts: list[ast.stmt]) -> tuple[bool, bool]:
    """Inspect ``from __future__ import annotations`` placement at module level.

    Returns ``(has_valid_future_annotations, has_invalid_future_import)``.
    In Python, ``from __future__ import ...`` is only valid at the beginning of a
    module, optionally preceded by a module docstring and other ``__future__`` imports.
    """
    idx = 0
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        idx = 1

    has_valid_annotations = False
    while idx < len(stmts):
        stmt = stmts[idx]
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            if any(alias.name == "annotations" for alias in stmt.names):
                has_valid_annotations = True
            idx += 1
        else:
            break

    # Any __future__ import appearing after the header (top-level or nested) is invalid.
    for stmt in stmts[idx:]:
        for node in ast.walk(stmt):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                return False, True

    return has_valid_annotations, False


class _CellASTAnalyzer:
    """Sequential, conservative AST extractor for a single code cell."""

    def __init__(self, *, future_annotations: bool = False) -> None:
        self.must_defs: set[str] = set()
        self.may_defs: set[str] = set()
        self.uses: set[str] = set()
        self.deletes: set[str] = set()
        self.deferred_uses: dict[str, set[str]] = defaultdict(set)
        self.direct_calls: set[str] = set()
        self.indirect_refs: set[str] = set()
        self.opaque_kinds: list[OpaqueKind] = []
        self.has_wildcard_import = False
        self.has_dynamic_state = False
        self.future_annotations = future_annotations

    def _add_opaque(self, kind: OpaqueKind) -> None:
        if kind not in self.opaque_kinds:
            self.opaque_kinds.append(kind)

    def _record_def(self, name: str, *, conditional: bool) -> None:
        if conditional:
            if name not in self.must_defs:
                self.may_defs.add(name)
        else:
            self.must_defs.add(name)
            self.may_defs.discard(name)

    def _record_use(self, name: str) -> None:
        if name not in self.must_defs:
            self.uses.add(name)

    def _visit_expr(self, node: ast.AST, *, in_direct_call_func: bool = False) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                if node.id == "get_ipython":
                    return
                self._record_use(node.id)
                if not in_direct_call_func:
                    self.indirect_refs.add(node.id)
            return

        if isinstance(node, ast.Call):
            helper = _is_get_ipython_call(node)
            if helper is not None:
                self._handle_ipython_helper(helper, node)
                return

            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in _DYNAMIC_CALL_NAMES:
                    self.has_dynamic_state = True
                    self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
                elif fname != "compile":
                    self.direct_calls.add(fname)
                self._visit_expr(node.func, in_direct_call_func=True)
            else:
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "importlib"
                ):
                    self.has_dynamic_state = True
                    self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
                self._visit_expr(node.func)

            for arg in node.args:
                self._visit_expr(arg)
            for kw in node.keywords:
                self._visit_expr(kw.value)
            return

        if isinstance(node, ast.Lambda):
            params = {
                arg.arg
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            }
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if node.args.kwarg:
                params.add(node.args.kwarg.arg)
            for default in node.args.defaults:
                self._visit_expr(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self._visit_expr(kw_default)
            sub = _LocalScopeCollector(params)
            sub.visit(node.body)
            for free_name in sub.free_uses:
                self._record_use(free_name)
                self.indirect_refs.add(free_name)
            if sub.has_dynamic_state:
                self.has_dynamic_state = True
                self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            self._visit_comprehension(node.generators, [node.elt])
            return

        if isinstance(node, ast.DictComp):
            self._visit_comprehension(node.generators, [node.key, node.value])
            return

        if isinstance(node, ast.NamedExpr):
            self._visit_expr(node.value)
            self._record_def(node.target.id, conditional=False)
            return

        for child in ast.iter_child_nodes(node):
            self._visit_expr(child)

    def _visit_comprehension(
        self, generators: list[ast.comprehension], exprs: list[ast.AST]
    ) -> None:
        comp_locals: set[str] = set()
        for gen in generators:
            sub_iter = _LocalScopeCollector(comp_locals)
            sub_iter.visit(gen.iter)
            for free_name in sub_iter.free_uses:
                self._record_use(free_name)
            comp_locals.update(_extract_target_names(gen.target))
            for if_clause in gen.ifs:
                sub_if = _LocalScopeCollector(comp_locals)
                sub_if.visit(if_clause)
                for free_name in sub_if.free_uses:
                    self._record_use(free_name)
        for expr in exprs:
            sub_expr = _LocalScopeCollector(comp_locals)
            sub_expr.visit(expr)
            for free_name in sub_expr.free_uses:
                self._record_use(free_name)

    def _handle_ipython_helper(self, helper: str, node: ast.Call) -> None:
        if helper in {"run_line_magic", "run_cell_magic"}:
            magic_name = _extract_string_const(node.args[0]) if node.args else None
            clean_magic = (magic_name or "").strip().lstrip("%")
            if clean_magic in _SESSION_CONFIG_MAGICS:
                self._add_opaque(OpaqueKind.SESSION_CONFIG_MAGIC)
            elif clean_magic in _PYTHON_STATE_MAGICS:
                self.has_dynamic_state = True
                self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
            else:
                self._add_opaque(OpaqueKind.EXTERNAL_OPAQUE)
        elif helper in {"system", "getoutput", "set_next_input"}:
            self._add_opaque(OpaqueKind.EXTERNAL_OPAQUE)
        else:
            self._add_opaque(OpaqueKind.EXTERNAL_OPAQUE)

    def visit_block(self, stmts: list[ast.stmt], *, conditional: bool) -> None:
        for stmt in stmts:
            self._visit_stmt(stmt, conditional=conditional)

    def _visit_stmt(self, stmt: ast.stmt, *, conditional: bool) -> None:
        if isinstance(stmt, ast.Assign):
            self._visit_expr(stmt.value)
            for target in stmt.targets:
                for name in _extract_target_names(target):
                    self._record_def(name, conditional=conditional)
                if not isinstance(target, ast.Name):
                    self._visit_target_reads(target)
            return

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self._visit_expr(stmt.value)
            self._visit_expr(stmt.annotation)
            if stmt.value is not None:
                for name in _extract_target_names(stmt.target):
                    self._record_def(name, conditional=conditional)
            return

        if isinstance(stmt, ast.AugAssign):
            for name in _extract_target_names(stmt.target):
                self._record_use(name)
                self._record_def(name, conditional=conditional)
            self._visit_expr(stmt.value)
            return

        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                for name in _extract_target_names(target):
                    if name not in self.must_defs:
                        self._record_use(name)
                    self.deletes.add(name)
            return

        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                self._record_def(bound, conditional=conditional)
            return

        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name == "*":
                    self.has_wildcard_import = True
                    self.has_dynamic_state = True
                    self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
                else:
                    bound = alias.asname or alias.name
                    self._record_def(bound, conditional=conditional)
            return

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._visit_expr(dec)
            for default in stmt.args.defaults:
                self._visit_expr(default)
            for kw_default in stmt.args.kw_defaults:
                if kw_default is not None:
                    self._visit_expr(kw_default)
            if not self.future_annotations:
                for arg in (
                    *stmt.args.posonlyargs,
                    *stmt.args.args,
                    *stmt.args.kwonlyargs,
                    stmt.args.vararg,
                    stmt.args.kwarg,
                ):
                    if arg is not None and arg.annotation is not None:
                        self._visit_expr(arg.annotation)
                if stmt.returns is not None:
                    self._visit_expr(stmt.returns)

            params = {
                arg.arg
                for arg in (*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)
            }
            if stmt.args.vararg:
                params.add(stmt.args.vararg.arg)
            if stmt.args.kwarg:
                params.add(stmt.args.kwarg.arg)
            collector = _LocalScopeCollector(
                params, future_annotations=self.future_annotations
            )
            for body_stmt in stmt.body:
                collector.visit(body_stmt)
            self.deferred_uses[stmt.name].update(collector.free_uses - {stmt.name})
            for gname in collector.global_writes:
                self._record_def(gname, conditional=True)
            if collector.has_dynamic_state:
                self.has_dynamic_state = True
                self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
            self._record_def(stmt.name, conditional=conditional)
            return

        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                self._visit_expr(dec)
            for base in stmt.bases:
                self._visit_expr(base)
            for kw in stmt.keywords:
                self._visit_expr(kw.value)

            class_locals: set[str] = set()
            class_globals: set[str] = set()
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for dec in item.decorator_list:
                        self._visit_expr(dec)
                    for default in item.args.defaults:
                        self._visit_expr(default)
                    for kw_default in item.args.kw_defaults:
                        if kw_default is not None:
                            self._visit_expr(kw_default)
                    if not self.future_annotations:
                        for arg in (
                            *item.args.posonlyargs,
                            *item.args.args,
                            *item.args.kwonlyargs,
                            item.args.vararg,
                            item.args.kwarg,
                        ):
                            if arg is not None and arg.annotation is not None:
                                self._visit_expr(arg.annotation)
                        if item.returns is not None:
                            self._visit_expr(item.returns)

                    params = {
                        arg.arg
                        for arg in (
                            *item.args.posonlyargs,
                            *item.args.args,
                            *item.args.kwonlyargs,
                        )
                    }
                    if item.args.vararg:
                        params.add(item.args.vararg.arg)
                    if item.args.kwarg:
                        params.add(item.args.kwarg.arg)
                    # Methods do not lexically enclose the class namespace in Python.
                    collector = _LocalScopeCollector(
                        params, future_annotations=self.future_annotations
                    )
                    for body_stmt in item.body:
                        collector.visit(body_stmt)
                    # Attribute method deferred uses to the method itself, not the class symbol,
                    # so instantiating C() does not falsely propagate uncalled method references.
                    method_deferred = collector.free_uses - {stmt.name}
                    if method_deferred:
                        self.deferred_uses[f"{stmt.name}.{item.name}"].update(method_deferred)
                    for gname in collector.global_writes:
                        self._record_def(gname, conditional=True)
                    if collector.has_dynamic_state:
                        self.has_dynamic_state = True
                        self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
                    class_locals.add(item.name)
                else:
                    if isinstance(item, ast.Global):
                        class_globals.update(item.names)
                    sub = _LocalScopeCollector(
                        class_locals, future_annotations=self.future_annotations
                    )
                    sub.globals_declared.update(class_globals)
                    sub.visit(item)
                    class_globals.update(sub.globals_declared)
                    for free_name in sub.free_uses:
                        self._record_use(free_name)
                    for gname in sub.global_writes:
                        self._record_def(gname, conditional=True)
                    if sub.has_dynamic_state:
                        self.has_dynamic_state = True
                        self._add_opaque(OpaqueKind.PYTHON_STATE_OPAQUE)
                    if isinstance(item, ast.Assign):
                        for t in item.targets:
                            for name in _extract_target_names(t):
                                if name not in class_globals:
                                    class_locals.add(name)
                    elif isinstance(item, ast.AnnAssign) and item.value is not None:
                        for name in _extract_target_names(item.target):
                            if name not in class_globals:
                                class_locals.add(name)
                    elif isinstance(item, ast.AugAssign):
                        for name in _extract_target_names(item.target):
                            if name not in class_globals:
                                class_locals.add(name)
            self._record_def(stmt.name, conditional=conditional)
            return

        if isinstance(stmt, ast.If):
            self._visit_expr(stmt.test)
            self.visit_block(stmt.body, conditional=True)
            self.visit_block(stmt.orelse, conditional=True)
            return

        if isinstance(stmt, ast.While):
            self._visit_expr(stmt.test)
            self.visit_block(stmt.body, conditional=True)
            self.visit_block(stmt.orelse, conditional=True)
            return

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._visit_expr(stmt.iter)
            for name in _extract_target_names(stmt.target):
                self._record_def(name, conditional=True)
            self.visit_block(stmt.body, conditional=True)
            self.visit_block(stmt.orelse, conditional=True)
            return

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._visit_expr(item.context_expr)
                if item.optional_vars is not None:
                    for name in _extract_target_names(item.optional_vars):
                        self._record_def(name, conditional=conditional)
            self.visit_block(stmt.body, conditional=conditional)
            return

        if isinstance(stmt, ast.Try):
            self.visit_block(stmt.body, conditional=True)
            for handler in stmt.handlers:
                if handler.type is not None:
                    self._visit_expr(handler.type)
                if handler.name:
                    self._record_def(handler.name, conditional=True)
                self.visit_block(handler.body, conditional=True)
            self.visit_block(stmt.orelse, conditional=True)
            self.visit_block(stmt.finalbody, conditional=True)
            return

        if isinstance(stmt, ast.Match):
            self._visit_expr(stmt.subject)
            for case in stmt.cases:
                if case.guard is not None:
                    self._visit_expr(case.guard)
                self.visit_block(case.body, conditional=True)
            return

        for child in ast.iter_child_nodes(stmt):
            self._visit_expr(child)

    def _visit_target_reads(self, target: ast.AST) -> None:
        if isinstance(target, (ast.Attribute, ast.Subscript)):
            self._visit_expr(target.value)
            if isinstance(target, ast.Subscript):
                self._visit_expr(target.slice)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._visit_target_reads(elt)


def _preprocess_cell(
    cell: CodeCell,
    position: int,
    cell_transformer: CellTransformer | None,
    *,
    inherited_future_annotations: bool = False,
) -> tuple[CellSymbolProfile, bool]:
    source = cell.source
    if cell_transformer is not None:
        try:
            source = cell_transformer(source)
        except Exception as exc:  # noqa: BLE001
            return (
                CellSymbolProfile(
                    position=position,
                    cell_index=cell.index,
                    cell_id=cell.id,
                    execution_count=cell.execution_count,
                    analyzability=CellAnalyzability.NON_ANALYZABLE,
                    opaque_kinds=(OpaqueKind.NON_ANALYZABLE,),
                    parse_error=f"{type(exc).__name__}: {exc}",
                ),
                False,
            )

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return (
            CellSymbolProfile(
                position=position,
                cell_index=cell.index,
                cell_id=cell.id,
                execution_count=cell.execution_count,
                analyzability=CellAnalyzability.NON_ANALYZABLE,
                opaque_kinds=(OpaqueKind.NON_ANALYZABLE,),
                parse_error=f"SyntaxError: {exc.msg}",
            ),
            False,
        )

    has_valid_future, has_invalid_future = _inspect_future_annotations(tree.body)
    if has_invalid_future:
        return (
            CellSymbolProfile(
                position=position,
                cell_index=cell.index,
                cell_id=cell.id,
                execution_count=cell.execution_count,
                analyzability=CellAnalyzability.NON_ANALYZABLE,
                opaque_kinds=(OpaqueKind.NON_ANALYZABLE,),
                parse_error="SyntaxError: from __future__ imports must occur at the beginning of the file",
            ),
            False,
        )

    extractor = _CellASTAnalyzer(
        future_annotations=inherited_future_annotations or has_valid_future
    )
    if has_valid_future:
        extractor._add_opaque(OpaqueKind.FUTURE_DIRECTIVE)
    extractor.visit_block(tree.body, conditional=False)

    analyzability = CellAnalyzability.ANALYZABLE
    if any(
        kind in (OpaqueKind.PYTHON_STATE_OPAQUE, OpaqueKind.EXTERNAL_OPAQUE)
        for kind in extractor.opaque_kinds
    ):
        analyzability = CellAnalyzability.PARTIAL

    frozen_deferred = MappingProxyType(
        {sym: frozenset(refs) for sym, refs in extractor.deferred_uses.items() if refs}
    )

    return (
        CellSymbolProfile(
            position=position,
            cell_index=cell.index,
            cell_id=cell.id,
            execution_count=cell.execution_count,
            analyzability=analyzability,
            opaque_kinds=tuple(extractor.opaque_kinds),
            must_defs=frozenset(extractor.must_defs),
            may_defs=frozenset(extractor.may_defs),
            uses=frozenset(extractor.uses),
            deletes=frozenset(extractor.deletes),
            deferred_uses_by_symbol=frozen_deferred,
            direct_calls=frozenset(extractor.direct_calls),
            indirect_deferred_refs=frozenset(extractor.indirect_refs),
            has_wildcard_import=extractor.has_wildcard_import,
            has_dynamic_state=extractor.has_dynamic_state,
        ),
        has_valid_future,
    )


def _filter_builtins(
    profiles: tuple[CellSymbolProfile, ...],
) -> tuple[tuple[CellSymbolProfile, ...], frozenset[str]]:
    all_defs: set[str] = set()
    for profile in profiles:
        all_defs.update(profile.all_defs)

    redefined_builtins = frozenset(_STANDARD_BUILTINS & all_defs)
    ignored_builtins = _STANDARD_BUILTINS - redefined_builtins

    filtered: list[CellSymbolProfile] = []
    for profile in profiles:
        filtered_deferred = MappingProxyType(
            {
                sym: frozenset(refs - ignored_builtins)
                for sym, refs in profile.deferred_uses_by_symbol.items()
                if refs - ignored_builtins
            }
        )
        filtered.append(
            CellSymbolProfile(
                position=profile.position,
                cell_index=profile.cell_index,
                cell_id=profile.cell_id,
                execution_count=profile.execution_count,
                analyzability=profile.analyzability,
                opaque_kinds=profile.opaque_kinds,
                must_defs=profile.must_defs,
                may_defs=profile.may_defs,
                uses=profile.uses - ignored_builtins,
                deletes=profile.deletes - ignored_builtins,
                deferred_uses_by_symbol=filtered_deferred,
                direct_calls=profile.direct_calls - ignored_builtins,
                indirect_deferred_refs=profile.indirect_deferred_refs - ignored_builtins,
                has_wildcard_import=profile.has_wildcard_import,
                has_dynamic_state=profile.has_dynamic_state,
                parse_error=profile.parse_error,
            )
        )
    return tuple(filtered), redefined_builtins


def _detect_execution_count_anomalies(profiles: tuple[CellSymbolProfile, ...]) -> tuple[str, ...]:
    anomalies: list[str] = []
    seen_counts: dict[int, int] = {}
    last_count: int | None = None

    for p in profiles:
        ec = p.execution_count
        if ec is None:
            anomalies.append(f"cell_pos_{p.position}: missing_execution_count")
            continue
        if ec in seen_counts:
            anomalies.append(
                f"cell_pos_{p.position}: duplicate_execution_count_{ec}_with_pos_{seen_counts[ec]}"
            )
        else:
            seen_counts[ec] = p.position
        if last_count is not None and ec <= last_count:
            anomalies.append(
                f"cell_pos_{p.position}: non_monotonic_execution_count_{ec}_after_{last_count}"
            )
        last_count = ec
    return tuple(anomalies)


def _find_cycles(node_count: int, edges: list[DependencyEdge]) -> tuple[tuple[int, ...], ...]:
    adj: dict[int, set[int]] = {i: set() for i in range(node_count)}
    for edge in edges:
        if edge.source != edge.target:
            adj[edge.target].add(edge.source)

    sorter = TopologicalSorter(adj)
    try:
        sorter.prepare()
    except CycleError as exc:
        cycle_nodes = tuple(exc.args[1]) if len(exc.args) > 1 else ()
        return (cycle_nodes,) if cycle_nodes else ()
    return ()


def analyze_notebook_state(
    doc: NotebookDoc,
    cell_transformer: CellTransformer | None = None,
) -> StateAnalysisResult:
    """Perform static preprocessing and build the cell dependency and constraint graph."""
    raw_profiles_list: list[CellSymbolProfile] = []
    future_annotations_active = False
    for pos, cell in enumerate(doc.cells):
        profile, introduces_future_annotations = _preprocess_cell(
            cell,
            position=pos,
            cell_transformer=cell_transformer,
            inherited_future_annotations=future_annotations_active,
        )
        raw_profiles_list.append(profile)
        if introduces_future_annotations:
            future_annotations_active = True
    raw_profiles = tuple(raw_profiles_list)
    profiles, redefined_builtins = _filter_builtins(raw_profiles)
    node_count = len(profiles)

    # Index symbol definitions across cells in original order.
    producers_by_symbol: dict[str, list[tuple[int, DefinitionKind]]] = defaultdict(list)
    deferred_by_unique_func: dict[str, tuple[int, frozenset[str]]] = {}

    for p in profiles:
        for sym in sorted(p.must_defs):
            producers_by_symbol[sym].append((p.position, DefinitionKind.MUST_DEF))
        for sym in sorted(p.may_defs):
            producers_by_symbol[sym].append((p.position, DefinitionKind.MAY_DEF))

    for sym, defs in producers_by_symbol.items():
        if len(defs) == 1 and defs[0][1] is DefinitionKind.MUST_DEF:
            def_pos = defs[0][0]
            deferred = profiles[def_pos].deferred_uses_by_symbol.get(sym)
            if deferred:
                deferred_by_unique_func[sym] = (def_pos, deferred)

    raw_edges: list[DependencyEdge] = []
    waw_edges: list[DependencyEdge] = []
    war_edges: list[DependencyEdge] = []
    opaque_barrier_edges: list[DependencyEdge] = []
    config_barrier_edges: list[DependencyEdge] = []
    findings: list[SymbolReferenceFinding] = []

    # Track WAW chains for symbols with multiple definitions.
    for sym, defs in sorted(producers_by_symbol.items()):
        if len(defs) >= 2:
            for idx in range(len(defs) - 1):
                waw_edges.append(
                    DependencyEdge(
                        source=defs[idx][0],
                        target=defs[idx + 1][0],
                        kind=EdgeKind.WAW,
                        symbol=sym,
                    )
                )

    # Track Python-state / non-analyzable opacity prefixes.
    first_python_opaque_pos = next(
        (
            p.position
            for p in profiles
            if p.analyzability is CellAnalyzability.NON_ANALYZABLE
            or OpaqueKind.PYTHON_STATE_OPAQUE in p.opaque_kinds
        ),
        None,
    )

    # Resolve symbol uses and direct/indirect deferred calls per consumer cell.
    for p in profiles:
        pos = p.position
        effective_uses: set[str] = set(p.uses)

        # Propagate call-time deferred uses only for direct simple calls to unique local functions.
        for call_sym in sorted(p.direct_calls):
            if call_sym in deferred_by_unique_func:
                _, deferred_syms = deferred_by_unique_func[call_sym]
                for deferred_sym in sorted(deferred_syms):
                    if deferred_sym in deferred_by_unique_func:
                        findings.append(
                            SymbolReferenceFinding(
                                consumer=pos,
                                symbol=deferred_sym,
                                status=ReferenceStatus.INCONCLUSIVE,
                                producers=(deferred_by_unique_func[deferred_sym][0],),
                                detail=(
                                    f"Transitive call from {call_sym!r} to {deferred_sym!r} "
                                    "with deferred references cannot be resolved statically."
                                ),
                            )
                        )
                    else:
                        effective_uses.add(deferred_sym)

        # Flag indirect references to functions that have unresolved call-time dependencies.
        for ref_sym in sorted(p.indirect_deferred_refs):
            if ref_sym in deferred_by_unique_func:
                findings.append(
                    SymbolReferenceFinding(
                        consumer=pos,
                        symbol=ref_sym,
                        status=ReferenceStatus.INCONCLUSIVE,
                        producers=(deferred_by_unique_func[ref_sym][0],),
                        detail=(
                            f"Deferred references of {ref_sym!r} cannot be tied to a "
                            "statically determinable call site."
                        ),
                    )
                )

        for sym in sorted(effective_uses):
            defs = producers_by_symbol.get(sym, [])
            if not defs:
                if first_python_opaque_pos is not None and first_python_opaque_pos < pos:
                    findings.append(
                        SymbolReferenceFinding(
                            consumer=pos,
                            symbol=sym,
                            status=ReferenceStatus.INCONCLUSIVE,
                            detail=(
                                f"Symbol {sym!r} has no static producer, but an earlier "
                                f"opaque cell at pos {first_python_opaque_pos} may define it."
                            ),
                        )
                    )
                else:
                    findings.append(
                        SymbolReferenceFinding(
                            consumer=pos,
                            symbol=sym,
                            status=ReferenceStatus.UNDEFINED_REFERENCE,
                            detail=f"Symbol {sym!r} has no static producer in the notebook.",
                        )
                    )
                continue

            if len(defs) == 1:
                prod_pos, prod_kind = defs[0]
                if prod_pos == pos:
                    continue
                if prod_kind is DefinitionKind.MAY_DEF:
                    findings.append(
                        SymbolReferenceFinding(
                            consumer=pos,
                            symbol=sym,
                            status=ReferenceStatus.CONDITIONAL_PRODUCER,
                            producers=(prod_pos,),
                            detail=(
                                f"Only producer of {sym!r} at pos {prod_pos} is conditional "
                                "(MAY_DEF)."
                            ),
                        )
                    )
                    if prod_pos < pos:
                        raw_edges.append(
                            DependencyEdge(
                                source=prod_pos,
                                target=pos,
                                kind=EdgeKind.RAW,
                                symbol=sym,
                                status=ReferenceStatus.CONDITIONAL_PRODUCER,
                            )
                        )
                    continue

                ref_status = (
                    ReferenceStatus.SATISFIED
                    if prod_pos < pos
                    else ReferenceStatus.ORDER_CONTRADICTION
                )
                raw_edges.append(
                    DependencyEdge(
                        source=prod_pos,
                        target=pos,
                        kind=EdgeKind.RAW,
                        symbol=sym,
                        status=ref_status,
                    )
                )
                findings.append(
                    SymbolReferenceFinding(
                        consumer=pos,
                        symbol=sym,
                        status=ref_status,
                        producers=(prod_pos,),
                    )
                )
                continue

            # Multiple producers: producers are NOT interchangeable.
            prior_defs = [(d_pos, d_kind) for d_pos, d_kind in defs if d_pos < pos]
            later_defs = [(d_pos, d_kind) for d_pos, d_kind in defs if d_pos > pos]
            all_prod_positions = tuple(d_pos for d_pos, _ in defs)

            if not prior_defs:
                findings.append(
                    SymbolReferenceFinding(
                        consumer=pos,
                        symbol=sym,
                        status=ReferenceStatus.AMBIGUOUS,
                        producers=all_prod_positions,
                        detail=(
                            f"Symbol {sym!r} is used at pos {pos} before multiple "
                            f"definitions at {all_prod_positions}."
                        ),
                    )
                )
                continue

            nearest_prior_pos, nearest_prior_kind = prior_defs[-1]
            # If the nearest prior definition is conditional (MAY_DEF) and preceded by another def,
            # or if the prior definition itself is conditional, mark AMBIGUOUS / CONDITIONAL.
            if nearest_prior_kind is DefinitionKind.MAY_DEF:
                findings.append(
                    SymbolReferenceFinding(
                        consumer=pos,
                        symbol=sym,
                        status=ReferenceStatus.AMBIGUOUS,
                        producers=all_prod_positions,
                        detail=(
                            f"Symbol {sym!r} at pos {pos} is preceded by conditional "
                            f"definition MAY_DEF at pos {nearest_prior_pos}."
                        ),
                    )
                )
            else:
                raw_edges.append(
                    DependencyEdge(
                        source=nearest_prior_pos,
                        target=pos,
                        kind=EdgeKind.RAW,
                        symbol=sym,
                        status=ReferenceStatus.SATISFIED,
                    )
                )
                findings.append(
                    SymbolReferenceFinding(
                        consumer=pos,
                        symbol=sym,
                        status=ReferenceStatus.SATISFIED,
                        producers=(nearest_prior_pos,),
                    )
                )

            # WAR constraints: consumer pos must precede later redefinitions of sym.
            for later_pos, _ in later_defs:
                war_edges.append(
                    DependencyEdge(
                        source=pos,
                        target=later_pos,
                        kind=EdgeKind.WAR,
                        symbol=sym,
                    )
                )

    # Barrier constraints: OPAQUE_BARRIER and CONFIG_BARRIER.
    for p in profiles:
        b_pos = p.position
        if p.is_opaque_barrier:
            for u in range(b_pos):
                opaque_barrier_edges.append(
                    DependencyEdge(source=u, target=b_pos, kind=EdgeKind.OPAQUE_BARRIER)
                )
            for v in range(b_pos + 1, node_count):
                opaque_barrier_edges.append(
                    DependencyEdge(source=b_pos, target=v, kind=EdgeKind.OPAQUE_BARRIER)
                )
        if p.is_config_barrier:
            for u in range(b_pos):
                config_barrier_edges.append(
                    DependencyEdge(source=u, target=b_pos, kind=EdgeKind.CONFIG_BARRIER)
                )
            for v in range(b_pos + 1, node_count):
                config_barrier_edges.append(
                    DependencyEdge(source=b_pos, target=v, kind=EdgeKind.CONFIG_BARRIER)
                )

    raw_cycles = _find_cycles(node_count, raw_edges)
    combined_edges = [
        *raw_edges,
        *waw_edges,
        *war_edges,
        *opaque_barrier_edges,
        *config_barrier_edges,
    ]
    combined_conflict_cycles = (
        () if raw_cycles else _find_cycles(node_count, combined_edges)
    )

    graph = DependencyGraph(
        node_count=node_count,
        raw_edges=tuple(raw_edges),
        waw_edges=tuple(waw_edges),
        war_edges=tuple(war_edges),
        opaque_barrier_edges=tuple(opaque_barrier_edges),
        config_barrier_edges=tuple(config_barrier_edges),
        raw_cycles=raw_cycles,
        combined_conflict_cycles=combined_conflict_cycles,
    )

    # Determine global diagnostic status.
    statuses = {f.status for f in findings}
    has_non_analyzable = any(
        p.analyzability is CellAnalyzability.NON_ANALYZABLE for p in profiles
    )
    if raw_cycles:
        global_status = StateDiagnosticStatus.CYCLIC
    elif ReferenceStatus.AMBIGUOUS in statuses:
        global_status = StateDiagnosticStatus.AMBIGUOUS
    elif (
        ReferenceStatus.INCONCLUSIVE in statuses
        or ReferenceStatus.CONDITIONAL_PRODUCER in statuses
        or has_non_analyzable
    ):
        global_status = StateDiagnosticStatus.INCONCLUSIVE
    elif ReferenceStatus.UNDEFINED_REFERENCE in statuses:
        global_status = StateDiagnosticStatus.UNDEFINED_SYMBOL
    elif ReferenceStatus.ORDER_CONTRADICTION in statuses:
        global_status = StateDiagnosticStatus.ORDER_ISSUE_DETECTED
    else:
        global_status = StateDiagnosticStatus.CLEAN

    return StateAnalysisResult(
        status=global_status,
        profiles=profiles,
        graph=graph,
        findings=tuple(findings),
        execution_count_anomalies=_detect_execution_count_anomalies(profiles),
        redefined_builtins=redefined_builtins,
    )
