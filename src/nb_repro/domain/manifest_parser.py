"""Parse declared dependency constraints without resolving or installing packages."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterable, Protocol

import yaml
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version


class ManifestTextReader(Protocol):
    """Read UTF-8 manifest content, propagating read and decoding errors."""

    def __call__(self, path: Path, /) -> str: ...


class ConstraintStatus(StrEnum):
    """Meaning of the combined constraints for one normalized distribution."""

    COMPATIBLE = "compatible"
    CONFLICT = "conflict"
    NO_STABLE_VERSION = "no_stable_version"
    DEFERRED = "deferred"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class DependencyConstraint:
    """One PEP 508 requirement and its source location."""

    package_name: str
    specifier: str
    marker: str | None
    source_file: str
    line_number: int | None
    extras: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PackageConstraintResult:
    package_name: str
    constraints: tuple[DependencyConstraint, ...]
    status: ConstraintStatus
    stable_candidate: str | None = None


class ManifestIssueKind(StrEnum):
    """Processing conditions reported alongside human-readable notes."""

    READ_ERROR = "read_error"
    INVALID_TOML = "invalid_toml"
    INVALID_YAML = "invalid_yaml"
    INVALID_STRUCTURE = "invalid_structure"
    INVALID_REQUIREMENT = "invalid_requirement"
    OMITTED_ENTRY = "omitted_entry"
    INCLUDE_CYCLE = "include_cycle"
    DEPTH_LIMIT = "depth_limit"
    FILE_LIMIT = "file_limit"


@dataclass(frozen=True, slots=True)
class ManifestIssue:
    kind: ManifestIssueKind
    source_file: str
    line_number: int | None = None
    detail: str = ""


class CondaDeclarationKind(StrEnum):
    CONTEXT = "context"
    UNTRANSLATED = "untranslated"


@dataclass(frozen=True, slots=True)
class CondaDeclaration:
    """A Conda entry retained without treating it as a PyPI constraint."""

    raw: str
    name: str | None
    source_file: str
    kind: CondaDeclarationKind
    reason: str


@dataclass(frozen=True, slots=True)
class ManifestAnalysis:
    constraints: tuple[DependencyConstraint, ...] = ()
    notes: tuple[str, ...] = ()
    incomplete: bool = False
    issues: tuple[ManifestIssue, ...] = ()
    conda_declarations: tuple[CondaDeclaration, ...] = ()

    def for_package(self, package_name: str) -> tuple[DependencyConstraint, ...]:
        normalized = canonicalize_name(package_name)
        return tuple(item for item in self.constraints if item.package_name == normalized)

    def analyze_package(self, package_name: str) -> PackageConstraintResult:
        normalized = canonicalize_name(package_name)
        restrictions = self.for_package(normalized)
        if not restrictions:
            return PackageConstraintResult(normalized, (), ConstraintStatus.COMPATIBLE, None)
        # A marker can make a declaration inactive for the target interpreter. Until
        # that environment is known, combining it with unconditional requirements
        # could manufacture a conflict that does not apply.
        if any(item.marker is not None for item in restrictions):
            return PackageConstraintResult(normalized, restrictions, ConstraintStatus.DEFERRED)
        specifiers = tuple(item.specifier for item in restrictions if item.specifier)
        result = _classify_intersection(specifiers)
        return PackageConstraintResult(normalized, restrictions, result.status, result.candidate)


_INCLUDE_RE = re.compile(r"^\s*-{1,2}(?:r|requirement)(?:\s+|=)(.+?)\s*$", re.IGNORECASE)
_OPTION_RE = re.compile(r"^\s*--?[A-Za-z][A-Za-z0-9_-]*(?:\s|=|$)")


class DependencyManifestParser:
    """Read dependency manifests under a project root."""

    def __init__(self, project_root: str | Path, *, max_depth: int = 8, max_files: int = 64) -> None:
        if max_depth < 0 or max_files < 1:
            raise ValueError("max_depth must be >= 0 and max_files must be >= 1")
        self.root = Path(project_root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("project_root must be a directory")
        self.max_depth = max_depth
        self.max_files = max_files

    def parse_requirements(
        self, path: str | Path, *, read_text: ManifestTextReader
    ) -> ManifestAnalysis:
        constraints: list[DependencyConstraint] = []
        notes: list[str] = []
        issues: list[ManifestIssue] = []
        seen: set[Path] = set()
        incomplete = [False]
        self._parse_requirements_file(
            self._resolve(path, self.root), 0, (), seen, constraints, notes, incomplete, issues,
            read_text=read_text,
        )
        return ManifestAnalysis(tuple(constraints), tuple(notes), incomplete[0], tuple(issues))

    def parse_pyproject(
        self, path: str | Path, *, read_text: ManifestTextReader
    ) -> ManifestAnalysis:
        manifest = self._resolve(path, self.root)
        notes: list[str] = []
        try:
            payload = tomllib.loads(read_text(manifest))
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
            note = f"Could not parse {manifest}: {exc}"
            kind = (
                ManifestIssueKind.INVALID_TOML
                if isinstance(exc, tomllib.TOMLDecodeError)
                else ManifestIssueKind.READ_ERROR
            )
            return ManifestAnalysis(
                notes=(note,), incomplete=True,
                issues=(ManifestIssue(kind, str(manifest), detail=note),),
            )
        project = payload.get("project")
        if not isinstance(project, dict):
            note = f"{manifest}: missing [project] table"
            return ManifestAnalysis(notes=(note,), issues=(
                ManifestIssue(ManifestIssueKind.INVALID_STRUCTURE, str(manifest), detail=note),
            ))
        dependencies = project.get("dependencies", [])
        if not isinstance(dependencies, list):
            note = f"{manifest}: [project].dependencies must be an array"
            return ManifestAnalysis(notes=(note,), incomplete=True, issues=(
                ManifestIssue(ManifestIssueKind.INVALID_STRUCTURE, str(manifest), detail=note),
            ))
        constraints: list[DependencyConstraint] = []
        issues: list[ManifestIssue] = []
        for index, raw in enumerate(dependencies, 1):
            if not isinstance(raw, str):
                notes.append(f"{manifest}: dependency entry {index} is not a string; ignored")
                issues.append(ManifestIssue(
                    ManifestIssueKind.INVALID_REQUIREMENT, str(manifest), detail=notes[-1]
                ))
                continue
            self._parse_requirement(raw, str(manifest), None, constraints, notes, issues)
        return ManifestAnalysis(tuple(constraints), tuple(notes), issues=tuple(issues))

    def parse_environment(
        self, path: str | Path, *, read_text: ManifestTextReader
    ) -> ManifestAnalysis:
        """Read pip requirements and retain Conda declarations without translating them."""
        manifest = self._resolve(path, self.root)
        source = str(manifest)
        try:
            payload = yaml.safe_load(read_text(manifest))
        except (OSError, ValueError, yaml.YAMLError) as exc:
            note = f"Could not parse {manifest}: {exc}"
            kind = (
                ManifestIssueKind.INVALID_YAML
                if isinstance(exc, yaml.YAMLError) or isinstance(exc, ValueError) and not isinstance(exc, UnicodeError)
                else ManifestIssueKind.READ_ERROR
            )
            return ManifestAnalysis(
                notes=(note,), incomplete=True, issues=(ManifestIssue(kind, source, detail=note),)
            )

        if not isinstance(payload, dict) or not isinstance(payload.get("dependencies", []), list):
            note = f"{manifest}: dependencies must be a list in a YAML mapping"
            return ManifestAnalysis(
                notes=(note,), incomplete=True,
                issues=(ManifestIssue(ManifestIssueKind.INVALID_STRUCTURE, source, detail=note),),
            )

        constraints: list[DependencyConstraint] = []
        conda: list[CondaDeclaration] = []
        notes: list[str] = []
        issues: list[ManifestIssue] = []
        incomplete = False

        def invalid_structure(detail: str) -> None:
            nonlocal incomplete
            incomplete = True
            notes.append(f"{manifest}: {detail}")
            issues.append(ManifestIssue(ManifestIssueKind.INVALID_STRUCTURE, source, detail=notes[-1]))

        for entry in payload.get("dependencies", []):
            if isinstance(entry, str):
                match = re.match(r"^(?:[^\s:]+::)?([A-Za-z0-9_][A-Za-z0-9_.-]*)", entry.strip())
                name = match.group(1).lower() if match else None
                context = name in {"python", "pip"}
                conda.append(CondaDeclaration(
                    raw=entry, name=name, source_file=source,
                    kind=CondaDeclarationKind.CONTEXT if context else CondaDeclarationKind.UNTRANSLATED,
                    reason="environment_tool_or_interpreter" if context else "conda_spec_not_translated",
                ))
            elif isinstance(entry, dict) and set(entry) == {"pip"} and isinstance(entry["pip"], list):
                for raw in entry["pip"]:
                    if not isinstance(raw, str):
                        invalid_structure("pip dependency entry must be a string")
                        continue
                    self._parse_requirement(raw, source, None, constraints, notes, issues)
            else:
                invalid_structure("unexpected dependency entry or pip section")
        return ManifestAnalysis(tuple(constraints), tuple(notes), incomplete, tuple(issues), tuple(conda))

    def _resolve(self, path: str | Path, base: Path) -> Path:
        supplied = Path(path)
        candidate = supplied if supplied.is_absolute() else base / supplied
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Manifest path escapes project root: {path}")
        return resolved

    def _parse_requirements_file(
        self, path: Path, depth: int, stack: tuple[Path, ...], seen: set[Path],
        constraints: list[DependencyConstraint], notes: list[str], incomplete: list[bool],
        issues: list[ManifestIssue],
        *, read_text: ManifestTextReader,
    ) -> None:
        path = self._resolve(path, self.root)
        if depth > self.max_depth:
            notes.append(f"{path}: include depth limit ({self.max_depth}) reached; ignored")
            issues.append(ManifestIssue(ManifestIssueKind.DEPTH_LIMIT, str(path), detail=notes[-1]))
            incomplete[0] = True
            return
        if path in stack:
            notes.append(f"{path}: requirements inclusion cycle detected; ignored")
            issues.append(ManifestIssue(ManifestIssueKind.INCLUDE_CYCLE, str(path), detail=notes[-1]))
            return
        if path in seen:
            return
        if len(seen) >= self.max_files:
            notes.append(f"{path}: included file limit ({self.max_files}) reached; ignored")
            issues.append(ManifestIssue(ManifestIssueKind.FILE_LIMIT, str(path), detail=notes[-1]))
            incomplete[0] = True
            return
        seen.add(path)
        try:
            lines = read_text(path).splitlines()
        except (OSError, UnicodeError) as exc:
            notes.append(f"{path}: cannot read requirements file: {exc}")
            issues.append(ManifestIssue(ManifestIssueKind.READ_ERROR, str(path), detail=notes[-1]))
            incomplete[0] = True
            return
        for number, raw in enumerate(lines, 1):
            line = _strip_comment(raw).strip()
            if not line:
                continue
            include = _INCLUDE_RE.match(line)
            if include:
                include_value = include.group(1).strip().strip("\"'")
                try:
                    included = self._resolve(include_value, path.parent)
                except ValueError as exc:
                    notes.append(f"{path}:{number}: {exc}; inclusion ignored")
                    continue
                self._parse_requirements_file(
                    included, depth + 1, (*stack, path), seen, constraints, notes, incomplete, issues,
                    read_text=read_text,
                )
            elif _OPTION_RE.match(line) or line.startswith(("-e ", "--editable ")):
                notes.append(f"{path}:{number}: pip option or editable requirement ignored: {line}")
                issues.append(ManifestIssue(ManifestIssueKind.OMITTED_ENTRY, str(path), number, notes[-1]))
            else:
                self._parse_requirement(line, str(path), number, constraints, notes, issues)

    @staticmethod
    def _parse_requirement(
        raw: str, source: str, line: int | None, constraints: list[DependencyConstraint],
        notes: list[str], issues: list[ManifestIssue],
    ) -> None:
        try:
            requirement = Requirement(raw)
        except InvalidRequirement as exc:
            location = f"{source}:{line}" if line is not None else source
            notes.append(f"{location}: invalid requirement ignored ({exc}): {raw}")
            issues.append(ManifestIssue(ManifestIssueKind.INVALID_REQUIREMENT, source, line, notes[-1]))
            return
        if requirement.url:
            location = f"{source}:{line}" if line is not None else source
            notes.append(f"{location}: direct URL/VCS requirement ignored: {raw}")
            issues.append(ManifestIssue(ManifestIssueKind.OMITTED_ENTRY, source, line, notes[-1]))
            return
        constraints.append(DependencyConstraint(
            package_name=canonicalize_name(requirement.name),
            specifier=str(requirement.specifier),
            marker=str(requirement.marker) if requirement.marker else None,
            source_file=source,
            line_number=line,
            extras=tuple(sorted(requirement.extras)),
        ))


def _strip_comment(line: str) -> str:
    # PEP 508 permits # in quoted URL fragments; URL requirements are ignored anyway.
    return line.split("#", 1)[0]


@dataclass(frozen=True, slots=True)
class _IntersectionClassification:
    status: ConstraintStatus
    candidate: str | None = None


def _classify_intersection(specifiers: Iterable[str]) -> _IntersectionClassification:
    """Classify conservatively: samples prove existence, never prove general emptiness."""
    from packaging.specifiers import Specifier, SpecifierSet

    values = tuple(specifier for specifier in specifiers if specifier)
    # SpecifierSet treats arbitrary-equality specifiers as equal after parsing
    # their version operands. That loses the raw spelling required by `===`:
    # unlike `==`, it compares the prospective version text without PEP 440
    # normalization. Preserve each operand before constructing the set.
    arbitrary_equalities = tuple(
        spec.version
        for value in values
        for raw_specifier in value.split(",")
        if (spec := Specifier(raw_specifier.strip())).operator == "==="
    )
    if len({value.lower() for value in arbitrary_equalities}) > 1:
        return _IntersectionClassification(ConstraintStatus.CONFLICT)

    combined = SpecifierSet(",".join(values))
    stable = _find_stable_candidate(values)
    if stable is not None:
        return _IntersectionClassification(ConstraintStatus.COMPATIBLE, str(stable))

    prerelease_pin = _find_accepted_exact_pin(combined, prerelease_only=True)
    if prerelease_pin is not None:
        return _IntersectionClassification(ConstraintStatus.NO_STABLE_VERSION)

    # A failed exact pin is a proof that the intersection cannot contain a version.
    pins = _exact_pins(combined)
    if pins and not any(combined.contains(pin, prereleases=True) for pin in pins):
        return _IntersectionClassification(ConstraintStatus.CONFLICT)
    if pins:
        accepted = next(pin for pin in pins if combined.contains(pin, prereleases=True))
        if accepted.is_prerelease or accepted.is_devrelease:
            return _IntersectionClassification(ConstraintStatus.NO_STABLE_VERSION)
        return _IntersectionClassification(ConstraintStatus.COMPATIBLE, str(accepted))
    return _IntersectionClassification(ConstraintStatus.INDETERMINATE)


def _exact_pins(specifiers: object) -> tuple[Version, ...]:
    from packaging.specifiers import SpecifierSet

    if not isinstance(specifiers, SpecifierSet):
        return ()
    pins: list[Version] = []
    for spec in specifiers:
        if spec.operator not in {"==", "==="} or "*" in spec.version:
            continue
        try:
            pins.append(Version(spec.version))
        except InvalidVersion:
            # Arbitrary equality can contain values that are not PEP 440 versions;
            # those cannot be used as wheel versions by this parser.
            continue
    return tuple(pins)


def _find_accepted_exact_pin(specifiers: object, *, prerelease_only: bool) -> Version | None:
    from packaging.specifiers import SpecifierSet

    if not isinstance(specifiers, SpecifierSet):
        return None
    for pin in _exact_pins(specifiers):
        if prerelease_only and not (pin.is_prerelease or pin.is_devrelease):
            continue
        if specifiers.contains(pin, prereleases=True):
            return pin
    return None


def _find_stable_candidate(specifiers: Iterable[str]) -> Version | None:
    return _find_candidate(specifiers, stable_only=True)


def _find_candidate(specifiers: Iterable[str], *, stable_only: bool) -> Version | None:
    from packaging.specifiers import SpecifierSet

    values = tuple(specifiers)
    if not values:
        return Version("0")
    combined = SpecifierSet(",".join(value for value in values if value))
    candidates: set[Version] = {Version("0"), Version("1"), Version("999999")}
    for spec in combined:
        try:
            version = Version(spec.version.rstrip(".*"))
        except InvalidVersion:
            continue
        candidates.add(version)
        release = version.release or (0,)
        # Preserve epoch, post, dev and local anchors. Nearby release samples are
        # useful witnesses, but their absence never proves an empty intersection.
        for suffix in (".post1", ".dev1", "+local"):
            try:
                candidates.add(Version(f"{version}{suffix}"))
            except InvalidVersion:
                pass
        if version.post is not None:
            try:
                candidates.add(Version(f"{version.epoch}!{'.'.join(map(str, release))}.post{version.post + 1}" if version.epoch else f"{'.'.join(map(str, release))}.post{version.post + 1}"))
            except InvalidVersion:
                pass
        for index in range(min(len(release), 3)):
            for delta in (-1, 1):
                parts = list(release[: index + 1])
                parts[index] += delta
                if parts[index] < 0:
                    continue
                parts.extend([0] * (3 - len(parts)))
                candidates.add(Version(".".join(map(str, parts))))
        nearby = (
            Version(".".join(map(str, (*release, 1))))
            if len(release) < 3
            else Version(".".join(map(str, release[:2] + (release[2] + 1,))))
        )
        if version.epoch:
            nearby = Version(f"{version.epoch}!{nearby}")
        candidates.add(nearby)
    for candidate in sorted(candidates):
        if stable_only and (candidate.is_prerelease or candidate.is_devrelease):
            continue
        if combined.contains(candidate, prereleases=True):
            return candidate
    return None
