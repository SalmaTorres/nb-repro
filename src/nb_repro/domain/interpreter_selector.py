"""Pure domain pre-validation and interpreter compatibility selector.

Validates that a notebook targets Python, has valid language/kernelspec metadata,
and selects a compatible local interpreter for the notebook before checking grammar.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from nb_repro.domain.models import NotebookDoc, SkipReason


class CellTransformer(Protocol):
    """Transform notebook cell syntax into Python source for grammar validation."""

    def __call__(self, source: str, /) -> str: ...

_VERSION_RE = re.compile(
    r"^\s*(\d+)\.(\d+)(?:\.(\d+))?(?:[a-zA-Z0-9._+-]*)?\s*$"
)
_KERNELSPEC_PY_RE = re.compile(
    r"^python(\d+)(?:\.(\d+))?(?:[-_].*)?$",
    re.IGNORECASE,
)
_NON_PYTHON_KERNEL_NAMES = frozenset(
    {
        "ir",
        "r",
        "julia",
        "bash",
        "sh",
        "zsh",
        "octave",
        "scala",
        "rust",
        "c",
        "cpp",
        "javascript",
        "typescript",
        "deno",
        "ruby",
        "go",
        "gophernotes",
        "ihaskell",
        "ifsharp",
        "dotnet-csharp",
        "dotnet-fsharp",
        "sas",
        "stata",
        "sql",
    }
)


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of notebook pre-validation and interpreter selection."""

    is_valid: bool
    skip_reason: SkipReason | None = None
    detail: str = ""
    detected_python_version: tuple[int, int, int] | None = None
    host_python_version: tuple[int, int, int] = (
        sys.version_info.major,
        sys.version_info.minor,
        sys.version_info.micro,
    )
    selected_executable: str | None = None
    selected_python_version: tuple[int, int, int] | None = None


def _parse_version_tuple(raw: object) -> tuple[int, int, int] | None:
    if not isinstance(raw, str):
        return None
    match = _VERSION_RE.match(raw)
    if match is None:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    micro = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, micro)


def _parse_kernelspec_version(name: str) -> tuple[int, int | None] | None:
    match = _KERNELSPEC_PY_RE.match(name.strip())
    if match is None:
        return None
    major = int(match.group(1))
    minor = int(match.group(2)) if match.group(2) is not None else None
    return (major, minor)


def _check_language_metadata(doc: NotebookDoc) -> tuple[SkipReason | None, str, tuple[int, int | None] | None]:
    lang_info = doc.language_info
    kernelspec = doc.kernelspec

    lang_name = lang_info.get("name")
    ks_language = kernelspec.get("language")
    ks_name = kernelspec.get("name")
    ks_ver_req: tuple[int, int | None] | None = None

    if lang_name is not None:
        if not isinstance(lang_name, str) or not lang_name.strip():
            return (
                SkipReason.MISSING_LANGUAGE_METADATA,
                "language_info.name is empty or invalid.",
                None,
            )
        if lang_name.strip().lower() != "python":
            return (
                SkipReason.NON_PYTHON_LANGUAGE,
                f"Unsupported language_info.name: {lang_name!r}.",
                None,
            )

    if ks_language is not None:
        if not isinstance(ks_language, str) or not ks_language.strip():
            return (
                SkipReason.INCOMPATIBLE_KERNELSPEC,
                "kernelspec.language is empty or invalid.",
                None,
            )
        if ks_language.strip().lower() != "python":
            return (
                SkipReason.NON_PYTHON_LANGUAGE,
                f"Unsupported kernelspec.language: {ks_language!r}.",
                None,
            )

    if ks_name is not None:
        if not isinstance(ks_name, str) or not ks_name.strip():
            return (
                SkipReason.INCOMPATIBLE_KERNELSPEC,
                "kernelspec.name is empty or invalid.",
                None,
            )
        ks_name_clean = ks_name.strip()
        ks_lower = ks_name_clean.lower()
        if ks_lower in _NON_PYTHON_KERNEL_NAMES or ks_lower.startswith(("julia-", "ir-", "r-")):
            return (
                SkipReason.NON_PYTHON_LANGUAGE,
                f"Non-Python kernelspec.name: {ks_name_clean!r}.",
                None,
            )
        ks_ver_req = _parse_kernelspec_version(ks_name_clean)

    if lang_name is None and ks_language is None and ks_name is None:
        return (
            SkipReason.MISSING_LANGUAGE_METADATA,
            "Notebook lacks both language_info and kernelspec metadata.",
            None,
        )

    return (None, "", ks_ver_req)


def _extract_version_requirement(
    doc: NotebookDoc,
) -> tuple[tuple[int, int, int] | None, SkipReason | None, str]:
    lang_info = doc.language_info
    kernelspec = doc.kernelspec

    if "version" in lang_info:
        raw_version = lang_info.get("version")
        parsed = _parse_version_tuple(raw_version)
        if parsed is None:
            return (
                None,
                SkipReason.INVALID_VERSION_METADATA,
                f"Invalid language_info.version: {raw_version!r}.",
            )
        return (parsed, None, "")

    if not kernelspec:
        return (
            None,
            SkipReason.MISSING_LANGUAGE_METADATA,
            "Missing language_info.version and kernelspec metadata.",
        )

    return (None, None, "")


def _is_candidate_compatible(
    candidate_ver: tuple[int, int, int],
    detected_ver: tuple[int, int, int] | None,
    ks_ver_req: tuple[int, int | None] | None,
) -> tuple[bool, SkipReason | None, str]:
    if ks_ver_req is not None:
        ks_major, ks_minor = ks_ver_req
        if ks_major != candidate_ver[0]:
            return (
                False,
                SkipReason.INCOMPATIBLE_KERNELSPEC,
                f"Kernelspec major version {ks_major} != interpreter {candidate_ver[0]}.",
            )
        if ks_minor is not None and ks_minor != candidate_ver[1]:
            return (
                False,
                SkipReason.INCOMPATIBLE_KERNELSPEC,
                (
                    f"Kernelspec targets Python {ks_major}.{ks_minor}, "
                    f"interpreter {candidate_ver[0]}.{candidate_ver[1]}."
                ),
            )

    if detected_ver is not None:
        major, minor, _ = detected_ver
        if major != candidate_ver[0] or minor != candidate_ver[1]:
            return (
                False,
                SkipReason.INCOMPATIBLE_PYTHON_VERSION,
                (
                    f"Notebook requires Python {detected_ver[0]}.{detected_ver[1]}; "
                    f"interpreter is "
                    f"{candidate_ver[0]}.{candidate_ver[1]}.{candidate_ver[2]}."
                ),
            )

    return (True, None, "")


def _select_best_candidate(
    candidates: Sequence[tuple[str | None, tuple[int, int, int]]],
    detected_ver: tuple[int, int, int] | None,
    ks_ver_req: tuple[int, int | None] | None,
) -> tuple[tuple[str | None, tuple[int, int, int]] | None, SkipReason | None, str]:
    compatible: list[tuple[int, tuple[int, int, int], str | None]] = []
    last_reason: SkipReason | None = None
    last_detail = ""

    for exe, ver in candidates:
        ok, reason, detail = _is_candidate_compatible(ver, detected_ver, ks_ver_req)
        if ok:
            rank = 0 if detected_ver is not None and ver[:2] == detected_ver[:2] else 1
            compatible.append((rank, ver, exe))
        else:
            last_reason = reason
            last_detail = detail

    if not compatible:
        return (None, last_reason, last_detail)

    compatible.sort(key=lambda item: (item[0], item[1]))
    best_rank, best_ver, best_exe = compatible[0]
    _ = best_rank
    return ((best_exe, best_ver), None, "")


def _check_grammar_compatibility(
    doc: NotebookDoc,
    target_version: tuple[int, int, int],
    *,
    cell_transformer: CellTransformer,
) -> tuple[SkipReason | None, str]:
    runtime_py = (sys.version_info.major, sys.version_info.minor)
    target_py = (target_version[0], target_version[1])

    for cell in doc.cells:
        if not cell.source.strip():
            continue
        try:
            source = cell_transformer(cell.source)
            if (3, 4) <= target_py <= runtime_py:
                ast.parse(source, mode="exec", feature_version=target_py)
            elif target_py <= runtime_py:
                ast.parse(source, mode="exec")
            else:
                # Target interpreter is newer than the current host AST parser:
                # skip strict host-parser rejection if a newer local interpreter was discovered.
                return (None, "")
        except SyntaxError as exc:
            return (
                SkipReason.SYNTAX_INCOMPATIBLE,
                f"Syntax error in cell index {cell.index} (line {exc.lineno}): {exc.msg}.",
            )
    return (None, "")


def select_compatible_interpreter(
    doc: NotebookDoc,
    available_interpreters: Sequence[tuple[str, tuple[int, int, int]]] = (),
    host_version: tuple[int, int, int] | None = None,
    allow_host_fallback: bool = False,
    *,
    cell_transformer: CellTransformer,
) -> ValidationResult:
    """Validate notebook metadata/grammar and choose the best compatible local interpreter."""
    effective_host = (
        host_version
        if host_version is not None
        else (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    )

    reason, detail, ks_ver_req = _check_language_metadata(doc)
    if reason is not None:
        return ValidationResult(
            is_valid=False,
            skip_reason=reason,
            detail=detail,
            host_python_version=effective_host,
        )

    detected_ver, ver_reason, ver_detail = _extract_version_requirement(doc)
    if ver_reason is not None:
        return ValidationResult(
            is_valid=False,
            skip_reason=ver_reason,
            detail=ver_detail,
            detected_python_version=detected_ver,
            host_python_version=effective_host,
        )

    candidates: list[tuple[str | None, tuple[int, int, int]]] = [
        (exe, ver) for exe, ver in available_interpreters
    ]
    if not candidates and allow_host_fallback:
        candidates = [(None, effective_host)]

    chosen, sel_reason, sel_detail = _select_best_candidate(
        candidates=candidates,
        detected_ver=detected_ver,
        ks_ver_req=ks_ver_req,
    )
    if chosen is None:
        return ValidationResult(
            is_valid=False,
            skip_reason=sel_reason or SkipReason.INCOMPATIBLE_PYTHON_VERSION,
            detail=sel_detail or (
                f"No local interpreter matches the notebook's required Python "
                f"{detected_ver[0]}.{detected_ver[1]} minor version."
                if detected_ver is not None
                else "No usable local Python interpreter was discovered."
            ),
            detected_python_version=detected_ver,
            host_python_version=effective_host,
        )

    selected_exe, selected_ver = chosen
    grammar_reason, grammar_detail = _check_grammar_compatibility(
        doc, selected_ver, cell_transformer=cell_transformer
    )
    if grammar_reason is not None:
        return ValidationResult(
            is_valid=False,
            skip_reason=grammar_reason,
            detail=grammar_detail,
            detected_python_version=detected_ver,
            host_python_version=effective_host,
            selected_executable=selected_exe,
            selected_python_version=selected_ver,
        )

    return ValidationResult(
        is_valid=True,
        skip_reason=None,
        detail=(
            f"Notebook is valid and compatible with Python "
            f"{selected_ver[0]}.{selected_ver[1]}.{selected_ver[2]}."
        ),
        detected_python_version=detected_ver,
        host_python_version=effective_host,
        selected_executable=selected_exe,
        selected_python_version=selected_ver,
    )


def validate_notebook(
    doc: NotebookDoc,
    host_version: tuple[int, int, int] | None = None,
    *,
    cell_transformer: CellTransformer,
) -> ValidationResult:
    """Validate notebook language, version/kernelspec metadata, and grammar against host."""
    return select_compatible_interpreter(
        doc=doc,
        available_interpreters=((None, host_version or (
            sys.version_info.major, sys.version_info.minor, sys.version_info.micro
        )),),
        host_version=host_version,
        cell_transformer=cell_transformer,
    )
