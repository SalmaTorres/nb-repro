"""Pure domain logic for safe static resource reference matching and cell rewriting."""

from __future__ import annotations

import ast
import ntpath
import posixpath
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath, PurePosixPath, PureWindowsPath

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_FILE_ACCESS_PATH_ARGUMENTS = {
    "open": ("file",),
    "read_csv": ("filepath_or_buffer", "path", "path_or_buf"),
    "read_table": ("filepath_or_buffer", "path", "path_or_buf"),
    "read_fwf": ("filepath_or_buffer", "path", "path_or_buf"),
    "read_excel": ("io", "path"),
    "read_json": ("path_or_buf", "path"),
    "read_pickle": ("filepath_or_buffer", "path"),
    "read_parquet": ("path",),
    "read_feather": ("path",),
    "read_hdf": ("path_or_buf", "path"),
    "read_xml": ("path_or_buffer", "path"),
}


class ResourceMatchStatus(StrEnum):
    """Diagnostic outcome for a local resource path."""

    AVAILABLE = "available"
    RELOCATED = "relocated"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class StaticStringLiteral:
    """Immutable AST location of a static single-line string literal in cell source."""

    value: str
    lineno: int
    col_offset: int
    end_lineno: int
    end_col_offset: int


@dataclass(frozen=True, slots=True)
class ResourceMatchResult:
    """Pure domain result for matching a missing resource and rewriting a cell."""

    status: ResourceMatchStatus
    decision: str
    detail: str
    original_reference: str | None = None
    replacement_reference: str | None = None
    matched_project_path: str | None = None
    updated_source: str | None = None
    candidates: tuple[str, ...] = ()


class _ResourceAccessCollector(ast.NodeVisitor):
    """Collect arguments to a bounded set of file-reading operations."""

    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:  # noqa: N802
        # Never descend into f-strings; their Constant parts are dynamic templates.
        return

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        return

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
        return

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        name = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else None
        )
        if name in _FILE_ACCESS_PATH_ARGUMENTS:
            self.calls.append(node)
        self.generic_visit(node)


def _literal_from_node(node: ast.Constant) -> StaticStringLiteral | None:
    if (
        not isinstance(node.value, str)
        or node.end_lineno is None
        or node.end_col_offset is None
        or node.lineno != node.end_lineno
    ):
        return None
    return StaticStringLiteral(
        value=node.value,
        lineno=node.lineno,
        col_offset=node.col_offset,
        end_lineno=node.end_lineno,
        end_col_offset=node.end_col_offset,
    )


def _access_path_arguments(call: ast.Call) -> tuple[ast.expr, ...]:
    name = call.func.id if isinstance(call.func, ast.Name) else (
        call.func.attr if isinstance(call.func, ast.Attribute) else None
    )
    if name not in _FILE_ACCESS_PATH_ARGUMENTS:
        return ()

    args: list[ast.expr] = []
    if call.args:
        args.append(call.args[0])
    accepted_keywords = _FILE_ACCESS_PATH_ARGUMENTS[name]
    args.extend(
        keyword.value
        for keyword in call.keywords
        if keyword.arg in accepted_keywords
    )
    return tuple(args)


def _resolve_static_access_literal(
    argument: ast.expr,
    *,
    tree: ast.Module,
    parent_by_node: dict[ast.AST, ast.AST],
    store_counts: dict[str, int],
    load_counts: dict[str, int],
) -> StaticStringLiteral | None:
    if isinstance(argument, ast.Constant):
        return _literal_from_node(argument)
    if not isinstance(argument, ast.Name) or not isinstance(argument.ctx, ast.Load):
        return None

    name = argument.id
    if store_counts.get(name) != 1 or load_counts.get(name) != 1:
        return None

    assignment: ast.Assign | ast.AnnAssign | None = None
    value: ast.expr | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                assignment, value = node, node.value
                break
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name:
                assignment, value = node, node.value
                break
    if (
        assignment is None
        or parent_by_node.get(assignment) is not tree
        or not isinstance(value, ast.Constant)
        or not isinstance(value.value, str)
        or value.end_lineno is None
        or value.end_col_offset is None
        or value.lineno != value.end_lineno
        or assignment.end_lineno is None
        or assignment.end_col_offset is None
        or (assignment.end_lineno, assignment.end_col_offset)
        > (argument.lineno, argument.col_offset)
    ):
        return None
    return _literal_from_node(value)


def _is_windows_path(path_str: str) -> bool:
    return bool(_WINDOWS_DRIVE_RE.match(path_str) or path_str.startswith("\\\\"))


def _make_pure_path(path_str: str, *, windows: bool) -> PurePath:
    if windows:
        return PureWindowsPath(ntpath.normpath(path_str))
    return PurePosixPath(posixpath.normpath(path_str.replace("\\", "/")))


def _join_and_normalize(base: PurePath, rel: str, *, windows: bool) -> PurePath:
    if windows:
        return PureWindowsPath(ntpath.normpath(str(base / rel)))
    return PurePosixPath(posixpath.normpath((base / rel.replace("\\", "/")).as_posix()))


def _normalize_project_relative(path_str: str) -> str | None:
    """Normalize a relative project path to POSIX separators, rejecting escapes."""
    if not path_str or "\x00" in path_str or _is_external_reference(path_str):
        return None
    normalized = posixpath.normpath(path_str.replace("\\", "/"))
    if normalized in ("", ".", "..") or normalized.startswith("../"):
        return None
    return normalized


def _is_external_reference(path_str: str) -> bool:
    """Return True for URLs, absolute paths, drive-qualified paths, or UNC paths."""
    if not path_str:
        return False
    if _URL_SCHEME_RE.match(path_str):
        return True
    if path_str.startswith(("/", "\\")) or _WINDOWS_DRIVE_RE.match(path_str):
        return True
    return PurePosixPath(path_str).is_absolute() or PureWindowsPath(path_str).is_absolute()


def _literal_matches_error_path(
    literal_value: str,
    error_path: str,
    workdir_path: PurePath,
    *,
    windows: bool,
) -> bool:
    """Return True when a static literal and the error path denote the same location."""
    if not literal_value or not error_path or "\x00" in literal_value:
        return False

    lit_external = _is_external_reference(literal_value)
    err_external = _is_external_reference(error_path)

    if lit_external and err_external:
        if _URL_SCHEME_RE.match(literal_value) or _URL_SCHEME_RE.match(error_path):
            return literal_value == error_path
        if _is_windows_path(literal_value) != _is_windows_path(error_path):
            return False
        return _make_pure_path(literal_value, windows=_is_windows_path(literal_value)) == _make_pure_path(
            error_path, windows=_is_windows_path(error_path)
        )

    if lit_external:
        return False

    lit_resolved = _join_and_normalize(workdir_path, literal_value, windows=windows)
    if err_external:
        if _URL_SCHEME_RE.match(error_path):
            return False
        if _is_windows_path(error_path) != windows:
            return False
        err_resolved = _make_pure_path(error_path, windows=windows)
        return lit_resolved == err_resolved

    err_resolved = _join_and_normalize(workdir_path, error_path, windows=windows)
    return lit_resolved == err_resolved


def _format_literal_like(original_token: str, new_value: str) -> str | None:
    """Format new_value using the original quote style when safe, else None."""
    if len(original_token) >= 2 and original_token[0] == original_token[-1] and original_token[0] in ("'", '"'):
        quote = original_token[0]
        escaped = new_value.replace("\\", "\\\\").replace(quote, f"\\{quote}")
        return f"{quote}{escaped}{quote}"
    return None


def rewrite_static_literal(
    cell_source: str,
    literal: StaticStringLiteral,
    replacement_value: str,
) -> str | None:
    """Rewrite a single static string literal using AST UTF-8 byte offsets."""
    lines = cell_source.splitlines(keepends=True)
    line_idx = literal.lineno - 1
    if line_idx < 0 or line_idx >= len(lines):
        return None

    line_bytes = lines[line_idx].encode("utf-8")
    if literal.col_offset < 0 or literal.end_col_offset > len(line_bytes) or literal.col_offset >= literal.end_col_offset:
        return None

    prefix = line_bytes[: literal.col_offset].decode("utf-8")
    original_token = line_bytes[literal.col_offset : literal.end_col_offset].decode("utf-8")
    suffix = line_bytes[literal.end_col_offset :].decode("utf-8")

    formatted = _format_literal_like(original_token, replacement_value)
    if formatted is None:
        return None

    lines[line_idx] = f"{prefix}{formatted}{suffix}"
    return "".join(lines)


def prepare_resource_correction(
    *,
    cell_source: str,
    missing_resource: str,
    workdir: str,
    copy_root: str,
    project_files: tuple[str, ...],
) -> ResourceMatchResult:
    """Diagnose a resource path and prepare a rewrite only for a safe case-only relocation."""
    if not missing_resource or "\x00" in missing_resource:
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="invalid_missing_resource",
            detail="Extracted resource path is empty or invalid.",
        )

    if _URL_SCHEME_RE.match(missing_resource):
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="external_resource_url",
            detail=f"External URL resource {missing_resource!r} is out of scope.",
        )

    use_windows = _is_windows_path(copy_root) or _is_windows_path(workdir)
    copy_root_path = _make_pure_path(copy_root, windows=use_windows)
    workdir_path = _make_pure_path(workdir, windows=use_windows)

    if not workdir_path.is_relative_to(copy_root_path):
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="workdir_outside_copy_root",
            detail="Working directory is outside the isolated project copy root.",
        )

    try:
        tree = ast.parse(cell_source)
    except SyntaxError:
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="invalid_cell_syntax",
            detail="Could not parse cell source to locate static resource references.",
        )

    access_collector = _ResourceAccessCollector()
    access_collector.visit(tree)
    parent_by_node = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    store_counts: dict[str, int] = {}
    load_counts: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            counts = store_counts if isinstance(node.ctx, ast.Store) else load_counts
            counts[node.id] = counts.get(node.id, 0) + 1

    access_arguments = tuple(
        argument
        for call in access_collector.calls
        for argument in _access_path_arguments(call)
    )
    access_literals = tuple(
        literal
        for argument in access_arguments
        if (
            literal := _resolve_static_access_literal(
                argument,
                tree=tree,
                parent_by_node=parent_by_node,
                store_counts=store_counts,
                load_counts=load_counts,
            )
        ) is not None
    )
    matching_literals = [
        lit
        for lit in access_literals
        if _literal_matches_error_path(lit.value, missing_resource, workdir_path, windows=use_windows)
    ]

    if not matching_literals:
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="dynamic_or_unmatched_literal",
            detail=(
                f"No unambiguous static file-access argument in the failing cell matches "
                f"missing resource {missing_resource!r}."
            ),
        )

    if len(matching_literals) > 1:
        return ResourceMatchResult(
            status=ResourceMatchStatus.AMBIGUOUS,
            decision="multiple_matching_static_references",
            detail=(
                f"Found {len(matching_literals)} static literals matching {missing_resource!r}; "
                f"a single identifiable reference is required."
            ),
        )

    target_literal = matching_literals[0]
    original_ref = target_literal.value

    if _is_external_reference(original_ref):
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="external_resource_out_of_scope",
            detail=f"Reference {original_ref!r} is an external or absolute path.",
            original_reference=original_ref,
        )

    resolved_from_workdir = _join_and_normalize(workdir_path, original_ref, windows=use_windows)
    if not resolved_from_workdir.is_relative_to(copy_root_path):
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="reference_escapes_copy_root",
            detail=f"Reference {original_ref!r} escapes the isolated project copy root.",
            original_reference=original_ref,
        )

    rel_from_workdir = _normalize_project_relative(
        resolved_from_workdir.relative_to(copy_root_path).as_posix()
    )
    if rel_from_workdir is None:
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="unsafe_expected_path",
            detail="Could not safely normalize the expected path inside the project copy.",
            original_reference=original_ref,
        )

    normalized_inventory = tuple(
        (actual, _normalize_project_relative(actual)) for actual in project_files
    )
    exact_matches = tuple(
        actual for actual, normalized in normalized_inventory if normalized == rel_from_workdir
    )
    if exact_matches:
        return ResourceMatchResult(
            status=ResourceMatchStatus.AVAILABLE,
            decision="resource_available_at_expected_path",
            detail=f"Resource {rel_from_workdir!r} exists at the expected project path.",
            original_reference=original_ref,
            matched_project_path=exact_matches[0],
            candidates=exact_matches,
        )

    expected_folded = tuple(part.casefold() for part in rel_from_workdir.split("/"))
    candidates = tuple(
        actual
        for actual, normalized in normalized_inventory
        if normalized is not None
        and tuple(part.casefold() for part in normalized.split("/")) == expected_folded
    )
    if not candidates:
        return ResourceMatchResult(
            status=ResourceMatchStatus.NOT_FOUND,
            decision="resource_not_found_in_project",
            detail=f"Resource {rel_from_workdir!r} not found in the successfully scanned project copy.",
            original_reference=original_ref,
        )
    if len(candidates) > 1:
        return ResourceMatchResult(
            status=ResourceMatchStatus.AMBIGUOUS,
            decision="multiple_case_insensitive_path_matches",
            detail=f"Multiple project paths match {rel_from_workdir!r} when case is ignored.",
            original_reference=original_ref,
            candidates=candidates,
        )

    matched_rel = candidates[0]
    workdir_rel = workdir_path.relative_to(copy_root_path).as_posix()
    replacement_ref = posixpath.relpath(matched_rel, start=workdir_rel)
    updated_source = rewrite_static_literal(cell_source, target_literal, replacement_ref)
    if updated_source is None:
        return ResourceMatchResult(
            status=ResourceMatchStatus.INCONCLUSIVE,
            decision="unsupported_literal_syntax",
            detail=f"Could not safely rewrite static literal {original_ref!r}.",
            original_reference=original_ref,
        )

    return ResourceMatchResult(
        status=ResourceMatchStatus.RELOCATED,
        decision="prepared_static_resource_rewrite",
        detail=(
            f"Prepared case-insensitive path correction for {original_ref!r} -> "
            f"{replacement_ref!r} (matched project path {matched_rel!r})."
        ),
        original_reference=original_ref,
        replacement_reference=replacement_ref,
        matched_project_path=matched_rel,
        updated_source=updated_source,
        candidates=(matched_rel,),
    )
