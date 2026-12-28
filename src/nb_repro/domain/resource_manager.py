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


class ResourceMatchStatus(StrEnum):
    """Outcome of matching and preparing a static resource path correction."""

    PREPARED = "prepared"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"
    NON_TREATABLE = "non_treatable"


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


class _StaticStringCollector(ast.NodeVisitor):
    """Collect static single-line string literals while skipping f-strings (JoinedStr)."""

    def __init__(self) -> None:
        self.literals: list[StaticStringLiteral] = []

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:  # noqa: N802
        # Never descend into f-strings; their Constant parts are dynamic templates.
        return

    def visit_Constant(self, node: ast.Constant) -> None:  # noqa: N802
        if (
            isinstance(node.value, str)
            and node.end_lineno is not None
            and node.end_col_offset is not None
            and node.lineno == node.end_lineno
        ):
            self.literals.append(
                StaticStringLiteral(
                    value=node.value,
                    lineno=node.lineno,
                    col_offset=node.col_offset,
                    end_lineno=node.end_lineno,
                    end_col_offset=node.end_col_offset,
                )
            )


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
    """Identify a unique static reference in cell_source and prepare a safe POSIX rewrite."""
    if not missing_resource or "\x00" in missing_resource:
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="invalid_missing_resource",
            detail="Extracted resource path is empty or invalid.",
        )

    if _URL_SCHEME_RE.match(missing_resource):
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="external_resource_url",
            detail=f"External URL resource {missing_resource!r} is out of scope.",
        )

    use_windows = _is_windows_path(copy_root) or _is_windows_path(workdir)
    copy_root_path = _make_pure_path(copy_root, windows=use_windows)
    workdir_path = _make_pure_path(workdir, windows=use_windows)

    if not workdir_path.is_relative_to(copy_root_path):
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="workdir_outside_copy_root",
            detail="Working directory is outside the isolated project copy root.",
        )

    try:
        tree = ast.parse(cell_source)
    except SyntaxError:
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="invalid_cell_syntax",
            detail="Could not parse cell source to locate static resource references.",
        )

    collector = _StaticStringCollector()
    collector.visit(tree)

    matching_literals = [
        lit
        for lit in collector.literals
        if _literal_matches_error_path(lit.value, missing_resource, workdir_path, windows=use_windows)
    ]

    if not matching_literals:
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="dynamic_or_unmatched_literal",
            detail=(
                f"No static string literal in the failing cell matches missing resource "
                f"{missing_resource!r}."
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
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="external_resource_out_of_scope",
            detail=f"Reference {original_ref!r} is an external or absolute path.",
            original_reference=original_ref,
        )

    resolved_from_workdir = _join_and_normalize(workdir_path, original_ref, windows=use_windows)
    if not resolved_from_workdir.is_relative_to(copy_root_path):
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="reference_escapes_copy_root",
            detail=f"Reference {original_ref!r} escapes the isolated project copy root.",
            original_reference=original_ref,
        )

    rel_from_workdir = resolved_from_workdir.relative_to(copy_root_path).as_posix()
    if not rel_from_workdir or rel_from_workdir not in project_files:
        return ResourceMatchResult(
            status=ResourceMatchStatus.NOT_FOUND,
            decision="resource_not_found_in_project",
            detail=f"Resource {rel_from_workdir!r} (from workdir) not found in isolated project copy.",
            original_reference=original_ref,
        )

    matched_rel = rel_from_workdir
    workdir_rel = workdir_path.relative_to(copy_root_path).as_posix()
    replacement_ref = posixpath.relpath(matched_rel, start=workdir_rel)
    updated_source = rewrite_static_literal(cell_source, target_literal, replacement_ref)
    if updated_source is None:
        return ResourceMatchResult(
            status=ResourceMatchStatus.NON_TREATABLE,
            decision="unsupported_literal_syntax",
            detail=f"Could not safely rewrite static literal {original_ref!r}.",
            original_reference=original_ref,
        )

    return ResourceMatchResult(
        status=ResourceMatchStatus.PREPARED,
        decision="prepared_static_resource_rewrite",
        detail=(
            f"Prepared candidate rewrite for {original_ref!r} -> {replacement_ref!r} "
            f"(matched project path {matched_rel!r})."
        ),
        original_reference=original_ref,
        replacement_reference=replacement_ref,
        matched_project_path=matched_rel,
        updated_source=updated_source,
        candidates=(matched_rel,),
    )
