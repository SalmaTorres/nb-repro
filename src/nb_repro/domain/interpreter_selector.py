"""Pure domain pre-validation and interpreter compatibility selector.

Validates that a notebook targets Python, has valid language/kernelspec metadata,
and is grammatically compatible with the host Python interpreter.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass

from nb_repro.domain.models import NotebookDoc, SkipReason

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
    """Outcome of notebook pre-validation."""

    is_valid: bool
    skip_reason: SkipReason | None = None
    detail: str = ""
    detected_python_version: tuple[int, int, int] | None = None
    host_python_version: tuple[int, int, int] = (
        sys.version_info.major,
        sys.version_info.minor,
        sys.version_info.micro,
    )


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


def _check_language_and_kernelspec(
    doc: NotebookDoc,
    host_version: tuple[int, int, int],
) -> tuple[SkipReason | None, str]:
    lang_info = doc.language_info
    kernelspec = doc.kernelspec

    lang_name = lang_info.get("name")
    ks_language = kernelspec.get("language")
    ks_name = kernelspec.get("name")

    if lang_name is not None:
        if not isinstance(lang_name, str) or not lang_name.strip():
            return (
                SkipReason.MISSING_LANGUAGE_METADATA,
                "language_info.name is empty or invalid.",
            )
        if lang_name.strip().lower() != "python":
            return (
                SkipReason.NON_PYTHON_LANGUAGE,
                f"Unsupported language_info.name: {lang_name!r}.",
            )

    if ks_language is not None:
        if not isinstance(ks_language, str) or not ks_language.strip():
            return (
                SkipReason.INCOMPATIBLE_KERNELSPEC,
                "kernelspec.language is empty or invalid.",
            )
        if ks_language.strip().lower() != "python":
            return (
                SkipReason.NON_PYTHON_LANGUAGE,
                f"Unsupported kernelspec.language: {ks_language!r}.",
            )

    if ks_name is not None:
        if not isinstance(ks_name, str) or not ks_name.strip():
            return (
                SkipReason.INCOMPATIBLE_KERNELSPEC,
                "kernelspec.name is empty or invalid.",
            )
        ks_name_clean = ks_name.strip()
        ks_lower = ks_name_clean.lower()
        if ks_lower in _NON_PYTHON_KERNEL_NAMES or ks_lower.startswith(("julia-", "ir-", "r-")):
            return (
                SkipReason.NON_PYTHON_LANGUAGE,
                f"Non-Python kernelspec.name: {ks_name_clean!r}.",
            )
        ks_ver = _parse_kernelspec_version(ks_name_clean)
        if ks_ver is not None:
            ks_major, ks_minor = ks_ver
            if ks_major != host_version[0]:
                return (
                    SkipReason.INCOMPATIBLE_KERNELSPEC,
                    f"Kernelspec {ks_name_clean!r} major version {ks_major} != host {host_version[0]}.",
                )
            if ks_minor is not None and ks_minor > host_version[1]:
                return (
                    SkipReason.INCOMPATIBLE_KERNELSPEC,
                    f"Kernelspec {ks_name_clean!r} targets Python {ks_major}.{ks_minor} > host {host_version[0]}.{host_version[1]}.",
                )

    if lang_name is None and ks_language is None and ks_name is None:
        return (
            SkipReason.MISSING_LANGUAGE_METADATA,
            "Notebook lacks both language_info and kernelspec metadata.",
        )

    return (None, "")


def _check_python_version_metadata(
    doc: NotebookDoc,
    host_version: tuple[int, int, int],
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
        major, minor, _ = parsed
        if major != host_version[0] or minor > host_version[1]:
            return (
                parsed,
                SkipReason.INCOMPATIBLE_PYTHON_VERSION,
                (
                    f"Notebook Python version {parsed[0]}.{parsed[1]}.{parsed[2]} "
                    f"is incompatible with host {host_version[0]}.{host_version[1]}.{host_version[2]}."
                ),
            )
        return (parsed, None, "")

    if not kernelspec:
        return (
            None,
            SkipReason.MISSING_LANGUAGE_METADATA,
            "Missing language_info.version and kernelspec metadata.",
        )

    return (None, None, "")


def _check_grammar_compatibility(
    doc: NotebookDoc,
    host_version: tuple[int, int, int],
) -> tuple[SkipReason | None, str]:
    runtime_py = (sys.version_info.major, sys.version_info.minor)
    target_py = (host_version[0], host_version[1])

    for cell in doc.cells:
        if not cell.source.strip():
            continue
        try:
            if (3, 4) <= target_py <= runtime_py:
                ast.parse(cell.source, mode="exec", feature_version=target_py)
            else:
                ast.parse(cell.source, mode="exec")
        except SyntaxError as exc:
            return (
                SkipReason.SYNTAX_INCOMPATIBLE,
                f"Syntax error in cell index {cell.index} (line {exc.lineno}): {exc.msg}.",
            )
    return (None, "")


def validate_notebook(
    doc: NotebookDoc,
    host_version: tuple[int, int, int] | None = None,
) -> ValidationResult:
    """Validate notebook language, version/kernelspec metadata, and Python grammar."""
    effective_host = (
        host_version
        if host_version is not None
        else (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    )

    reason, detail = _check_language_and_kernelspec(doc, effective_host)
    if reason is not None:
        return ValidationResult(
            is_valid=False,
            skip_reason=reason,
            detail=detail,
            host_python_version=effective_host,
        )

    detected_ver, ver_reason, ver_detail = _check_python_version_metadata(doc, effective_host)
    if ver_reason is not None:
        return ValidationResult(
            is_valid=False,
            skip_reason=ver_reason,
            detail=ver_detail,
            detected_python_version=detected_ver,
            host_python_version=effective_host,
        )

    grammar_reason, grammar_detail = _check_grammar_compatibility(doc, effective_host)
    if grammar_reason is not None:
        return ValidationResult(
            is_valid=False,
            skip_reason=grammar_reason,
            detail=grammar_detail,
            detected_python_version=detected_ver,
            host_python_version=effective_host,
        )

    return ValidationResult(
        is_valid=True,
        skip_reason=None,
        detail="Notebook is valid and compatible with host Python interpreter.",
        detected_python_version=detected_ver,
        host_python_version=effective_host,
    )
