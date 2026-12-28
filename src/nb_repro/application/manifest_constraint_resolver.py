"""Application service for locating and resolving declared manifest constraints."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from tempfile import gettempdir

from packaging.markers import Marker
from packaging.utils import canonicalize_name

from nb_repro.domain.manifest_parser import (
    CondaDeclarationKind,
    ConstraintStatus,
    DependencyConstraint,
    DependencyManifestParser,
    ManifestAnalysis,
    ManifestTextReader,
)
from nb_repro.domain.ports import EnvironmentPort

_MANIFEST_SEARCH_MAX_PARENTS = 8
_PEP508_MARKER_KEYS = frozenset(
    {
        "implementation_name",
        "implementation_version",
        "os_name",
        "platform_machine",
        "platform_release",
        "platform_system",
        "platform_version",
        "python_full_version",
        "platform_python_implementation",
        "python_version",
        "sys_platform",
        "extra",
    }
)
_SUPPORTED_MANIFEST_NAMES = ("requirements.txt", "pyproject.toml", "environment.yml", "environment.yaml")


class ManifestSearchStatus(StrEnum):
    ABSENT = "absent"
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


class ExplicitProjectRootStatus(StrEnum):
    VALID = "valid"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class ExplicitProjectRootValidation:
    status: ExplicitProjectRootStatus
    root: Path | None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ManifestSearchResult:
    status: ManifestSearchStatus
    root: Path | None = None
    manifests: tuple[Path, ...] = ()
    detail: str = ""
    explicit_root_validation: ExplicitProjectRootValidation | None = None
    requirements_variants: tuple[Path, ...] = ()
    environment_file_requested: str | None = None
    selected_environment_file: Path | None = None


class ManifestConstraintResolver:
    """Resolve a package's manifest constraints for the isolated target interpreter."""

    def __init__(self, env_port: EnvironmentPort, read_text: ManifestTextReader) -> None:
        self._env_port = env_port
        self._read_text = read_text

    def _get_marker_environment(self, python_exe: str) -> dict[str, str] | None:
        getter = getattr(self._env_port, "get_marker_environment", None)
        if callable(getter):
            values = getter(python_exe)
            if isinstance(values, dict) and all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in values.items()
            ) and _PEP508_MARKER_KEYS.issubset(values):
                return dict(values)
        return None

    @staticmethod
    def _discover_directory(directory: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        manifests = tuple(directory / name for name in _SUPPORTED_MANIFEST_NAMES
                          if (directory / name).is_file())
        variants = tuple(sorted(
            (path for path in directory.iterdir()
             if path.name.startswith("requirements") and path.name.endswith(".txt")
             and path.name != "requirements.txt" and path.is_file()),
            key=lambda path: path.name,
        )) if directory.is_dir() else ()
        return manifests, variants

    @staticmethod
    def find_project_manifest_root(
        notebook_path: str,
        project_root: str | None = None,
        environment_file: str | None = None,
    ) -> ManifestSearchResult:
        """Find the project root and, when requested, select one Conda YAML file."""
        search = ManifestConstraintResolver._find_project_manifest_root(
            notebook_path, project_root
        )
        if environment_file is None:
            return search
        return ManifestConstraintResolver._select_environment_file(search, environment_file)

    @staticmethod
    def _select_environment_file(
        search: ManifestSearchResult, environment_file: str
    ) -> ManifestSearchResult:
        requested = Path(environment_file)
        if requested.suffix.lower() not in {".yml", ".yaml"}:
            return replace(
                search,
                status=ManifestSearchStatus.INCOMPLETE,
                detail=(
                    "Selected environment file must have a .yml or .yaml extension: "
                    f"{environment_file}"
                ),
                environment_file_requested=environment_file,
            )
        if search.root is None:
            return replace(
                search,
                status=ManifestSearchStatus.INCOMPLETE,
                detail=(
                    f"Cannot select environment file {environment_file}: "
                    "the project root could not be identified"
                ),
                environment_file_requested=environment_file,
            )
        try:
            candidate = requested if requested.is_absolute() else search.root / requested
            selected = candidate.resolve(strict=True)
            if not selected.is_relative_to(search.root):
                raise ValueError("selected file resolves outside the project root")
            if not selected.is_file():
                raise ValueError("selected path is not a file")
        except (OSError, RuntimeError, ValueError) as exc:
            return replace(
                search,
                status=ManifestSearchStatus.INCOMPLETE,
                detail=f"Invalid selected environment file {environment_file}: {exc}",
                environment_file_requested=environment_file,
            )

        selected_names = {"environment.yml", "environment.yaml"}
        manifests = tuple(
            path for path in search.manifests if path.name not in selected_names
        )
        manifests += (selected,)
        status = (
            ManifestSearchStatus.INCOMPLETE
            if search.status is ManifestSearchStatus.INCOMPLETE
            else ManifestSearchStatus.COMPLETE
        )
        return replace(
            search,
            status=status,
            manifests=manifests,
            detail=f"{search.detail}; selected environment file: {selected}",
            environment_file_requested=environment_file,
            selected_environment_file=selected,
        )

    @staticmethod
    def _find_project_manifest_root(
        notebook_path: str, project_root: str | None = None
    ) -> ManifestSearchResult:
        """Find a .git boundary or use a caller supplied project root.

        Manifest files are never evidence that an ancestor belongs to the project.
        The user's home and system temporary directory are not automatic project
        roots: they may contain unrelated repositories. A project rooted there can
        still be supplied explicitly.
        """
        notebook = Path(notebook_path).resolve(strict=False)
        if project_root is not None:
            try:
                root = Path(project_root).resolve(strict=True)
                if not root.is_dir():
                    raise NotADirectoryError(str(root))
                if not notebook.parent.is_relative_to(root):
                    validation = ExplicitProjectRootValidation(
                        ExplicitProjectRootStatus.INVALID,
                        root,
                        f"Notebook {notebook} is outside explicit project root {root}",
                    )
                    return ManifestSearchResult(
                        ManifestSearchStatus.INCOMPLETE,
                        detail=validation.detail,
                        explicit_root_validation=validation,
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                validation = ExplicitProjectRootValidation(
                    ExplicitProjectRootStatus.INVALID,
                    None,
                    f"Invalid explicit project root {project_root}: {exc}",
                )
                return ManifestSearchResult(
                    ManifestSearchStatus.INCOMPLETE,
                    detail=validation.detail,
                    explicit_root_validation=validation,
                )
            validation = ExplicitProjectRootValidation(
                ExplicitProjectRootStatus.VALID, root
            )
            current = notebook.parent
            manifests: list[Path] = []
            variants: list[Path] = []
            while True:
                try:
                    found, found_variants = ManifestConstraintResolver._discover_directory(current)
                    manifests.extend(found)
                    variants.extend(found_variants)
                except OSError as exc:
                    return ManifestSearchResult(
                        ManifestSearchStatus.INCOMPLETE,
                        root=root,
                        manifests=tuple(manifests),
                        detail=f"Could not inspect {current}: {exc}",
                        explicit_root_validation=validation,
                        requirements_variants=tuple(variants),
                    )
                if current == root:
                    break
                current = current.parent
            ordered = tuple(reversed(manifests))
            status = (
                ManifestSearchStatus.COMPLETE
                if ordered
                else ManifestSearchStatus.ABSENT
            )
            return ManifestSearchResult(
                status,
                root=root,
                manifests=ordered,
                detail=(
                    "explicit_project_root"
                    if ordered
                    else "explicit_project_root_without_manifests"
                ),
                explicit_root_validation=validation,
                requirements_variants=tuple(reversed(variants)),
            )

        current = notebook.parent
        try:
            user_home = Path.home().resolve(strict=False)
            temp_root = Path(gettempdir()).resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            return ManifestSearchResult(
                ManifestSearchStatus.INCOMPLETE,
                detail=f"Could not determine the automatic search boundaries: {exc}",
            )
        manifests_by_dir: dict[Path, tuple[Path, ...]] = {}
        variants_by_dir: list[Path] = []
        visited_root = False

        for depth in range(_MANIFEST_SEARCH_MAX_PARENTS + 1):
            if current in (user_home, temp_root):
                return ManifestSearchResult(
                    ManifestSearchStatus.INCOMPLETE,
                    manifests=tuple(path for items in manifests_by_dir.values() for path in items),
                    detail=f"Reached non-project boundary {current}; provide project_root",
                    requirements_variants=tuple(variants_by_dir),
                )
            try:
                found, variants = ManifestConstraintResolver._discover_directory(current)
                variants_by_dir.extend(variants)
                is_repository_root = (current / ".git").exists()
            except OSError as exc:
                return ManifestSearchResult(
                    ManifestSearchStatus.INCOMPLETE,
                    detail=f"Could not inspect {current}: {exc}",
                )
            if found:
                manifests_by_dir[current] = found
            if is_repository_root:
                ordered = tuple(
                    manifest
                    for directory, items in manifests_by_dir.items()
                    if directory == current or directory.is_relative_to(current)
                    for manifest in items
                )
                return ManifestSearchResult(
                    ManifestSearchStatus.COMPLETE if ordered else ManifestSearchStatus.ABSENT,
                    root=current,
                    manifests=ordered,
                    detail="repository_root" if ordered else "repository_root_without_manifests",
                    requirements_variants=tuple(variants_by_dir),
                )

            parent = current.parent
            if parent == current:
                visited_root = True
                break
            if depth == _MANIFEST_SEARCH_MAX_PARENTS:
                break
            current = parent

        if visited_root:
            detail = "No .git boundary; project root is not identifiable"
        else:
            detail = (
                f"No .git boundary found within {_MANIFEST_SEARCH_MAX_PARENTS} "
                "parent levels; project root is not identifiable"
            )
        return ManifestSearchResult(
            ManifestSearchStatus.INCOMPLETE,
            manifests=tuple(path for items in manifests_by_dir.values() for path in items),
            detail=detail,
            requirements_variants=tuple(variants_by_dir),
        )

    def resolve_declared_constraints(
        self,
        notebook_path: str,
        package_name: str,
        target_python: str,
        project_root: str | None = None,
        search_result: ManifestSearchResult | None = None,
    ) -> tuple[ConstraintStatus, str | None, dict[str, object]]:
        """Read project manifests and return only the target-active package constraints."""
        search = search_result or self.find_project_manifest_root(notebook_path, project_root)
        analyses: list[ManifestAnalysis] = []
        notes: list[str] = []
        incomplete_manifests: list[str] = []
        search_evidence: dict[str, object] = {
            "manifest_search_status": search.status.value,
            "manifest_project_root": str(search.root) if search.root is not None else None,
            "manifest_files": [str(path) for path in search.manifests],
            "requirements_variants": [str(path) for path in search.requirements_variants],
            "manifest_search_detail": search.detail,
            "environment_file_requested": search.environment_file_requested,
            "selected_environment_file": (
                str(search.selected_environment_file)
                if search.selected_environment_file is not None
                else None
            ),
        }
        if search.status is ManifestSearchStatus.INCOMPLETE:
            return ConstraintStatus.DEFERRED, None, {
                **search_evidence,
                "constraint_status": ConstraintStatus.DEFERRED.value,
                "effective_specifier": None,
                "declared_constraints": [],
                "manifest_notes": [search.detail],
                "marker_environment_source": None,
            }
        if search.status is ManifestSearchStatus.COMPLETE and search.root is not None:
            parser = DependencyManifestParser(search.root)
            for manifest_path in search.manifests:
                try:
                    if manifest_path.name == "requirements.txt":
                        analysis = parser.parse_requirements(manifest_path, read_text=self._read_text)
                    elif manifest_path.name == "pyproject.toml":
                        analysis = parser.parse_pyproject(manifest_path, read_text=self._read_text)
                    else:
                        analysis = parser.parse_environment(manifest_path, read_text=self._read_text)
                except ValueError as exc:
                    cause = f"{manifest_path}: manifest rejected for path security: {exc}"
                    return ConstraintStatus.DEFERRED, None, {
                        **search_evidence,
                        "manifest_search_status": ManifestSearchStatus.INCOMPLETE.value,
                        "manifest_rejected_path": str(manifest_path),
                        "manifest_rejection_cause": str(exc),
                        "constraint_status": ConstraintStatus.DEFERRED.value,
                        "effective_specifier": None,
                        "declared_constraints": [],
                        "manifest_notes": [cause],
                        "marker_environment_source": None,
                    }
                except OSError as exc:
                    notes.append(f"{manifest_path}: manifest rejected: {exc}")
                    continue
                security_notes = tuple(
                    note for note in analysis.notes if "escapes project root" in note
                )
                if security_notes:
                    return ConstraintStatus.DEFERRED, None, {
                        **search_evidence,
                        "manifest_search_status": ManifestSearchStatus.INCOMPLETE.value,
                        "manifest_rejected_path": str(manifest_path),
                        "manifest_rejection_cause": list(security_notes),
                        "constraint_status": ConstraintStatus.DEFERRED.value,
                        "effective_specifier": None,
                        "declared_constraints": [],
                        "manifest_notes": [*notes, *analysis.notes],
                        "marker_environment_source": None,
                    }
                analyses.append(analysis)
                notes.extend(analysis.notes)
                if analysis.incomplete:
                    incomplete_manifests.append(str(manifest_path))

        search_evidence["conda_declarations"] = [
            {"raw": item.raw, "name": item.name, "source_file": item.source_file,
             "kind": item.kind.value, "reason": item.reason}
            for analysis in analyses for item in analysis.conda_declarations
        ]
        normalized_package = canonicalize_name(package_name)
        blocking_conda = [
            item for analysis in analyses for item in analysis.conda_declarations
            if item.kind is CondaDeclarationKind.UNTRANSLATED
            and item.name is not None
            and canonicalize_name(item.name) == normalized_package
        ]
        if blocking_conda:
            search_evidence["conda_blocking_declarations"] = [
                {"raw": item.raw, "name": item.name, "source_file": item.source_file,
                 "kind": item.kind.value, "reason": item.reason,
                 "blocking_reason": "name_match_without_verified_translation"}
                for item in blocking_conda
            ]
        if incomplete_manifests:
            partial_constraints = tuple(
                constraint
                for analysis in analyses
                for constraint in analysis.for_package(package_name)
            )
            return ConstraintStatus.DEFERRED, None, {
                **search_evidence,
                "manifest_search_status": ManifestSearchStatus.INCOMPLETE.value,
                "constraint_status": ConstraintStatus.DEFERRED.value,
                "effective_specifier": None,
                "declared_constraints": [
                    self._constraint_evidence(item, None) for item in partial_constraints
                ],
                "manifest_incomplete_files": incomplete_manifests,
                "manifest_notes": notes,
                "marker_environment_source": None,
            }

        declared = tuple(
            constraint
            for analysis in analyses
            for constraint in analysis.for_package(package_name)
        )
        all_declared = tuple(constraint for analysis in analyses for constraint in analysis.constraints)
        normalized_package = canonicalize_name(package_name)
        evidence_items: list[dict[str, object]] = []
        active: list[DependencyConstraint] = []
        pip_constraints: list[str] = []
        marker_errors: list[dict[str, object]] = []
        marker_environment: dict[str, str] | None = None
        has_markers = any(item.marker is not None for item in all_declared)
        if has_markers:
            marker_environment = self._get_marker_environment(target_python)
            if marker_environment is None:
                evidence_items = [self._constraint_evidence(item, None) for item in declared]
                return ConstraintStatus.DEFERRED, None, {
                    **search_evidence,
                    "constraint_status": ConstraintStatus.DEFERRED.value,
                    "effective_specifier": None,
                    "declared_constraints": evidence_items,
                    "manifest_notes": notes,
                    "marker_environment_source": "target_interpreter_unavailable",
                }

        marker_failed = False
        for item in all_declared:
            applies = True
            marker_error: str | None = None
            if item.marker is not None:
                try:
                    applies = Marker(item.marker).evaluate(environment=marker_environment)
                except Exception as exc:  # malformed or unsupported target marker environment
                    applies = None
                    marker_error = str(exc)
                    marker_failed = True
            if item.package_name == normalized_package:
                evidence_items.append(self._constraint_evidence(item, applies, marker_error))
            if marker_error is not None:
                marker_errors.append(self._constraint_evidence(item, applies, marker_error))
            if applies is True:
                if item.package_name == normalized_package:
                    active.append(replace(item, marker=None))
                if item.specifier:
                    # pip constraints cannot contain extras. The marker was evaluated
                    # against the target interpreter above.
                    pip_constraints.append(f"{item.package_name}{item.specifier}")

        if marker_failed:
            return ConstraintStatus.DEFERRED, None, {
                **search_evidence,
                "constraint_status": ConstraintStatus.DEFERRED.value,
                "effective_specifier": None,
                "declared_constraints": evidence_items,
                "manifest_notes": notes,
                "pip_constraint_marker_errors": marker_errors,
                "marker_environment_source": "target_interpreter_query",
            }

        combined = ManifestAnalysis(tuple(active), tuple(notes)).analyze_package(package_name)
        effective_specifier = ",".join(item.specifier for item in active if item.specifier) or None
        evidence = {
            **search_evidence,
            "constraint_status": combined.status.value,
            "effective_specifier": effective_specifier,
            "declared_constraints": evidence_items,
            "pip_constraints": list(dict.fromkeys(pip_constraints)),
            "active_constraint_sources": [
                {"source_file": item.source_file, "line_number": item.line_number}
                for item in active
            ],
            "manifest_notes": notes,
            "marker_environment_source": "target_interpreter_query" if has_markers else None,
        }
        if blocking_conda:
            # A matching name signals uncertainty, not Conda–PyPI equivalence.
            # No Conda-to-PyPI translations are established by the current catalog.
            evidence["pep508_constraint_status"] = combined.status.value
            evidence["pep508_effective_specifier"] = effective_specifier
            evidence["constraint_status"] = ConstraintStatus.DEFERRED.value
            evidence["effective_specifier"] = None
            return ConstraintStatus.DEFERRED, None, evidence
        return combined.status, effective_specifier, evidence

    @staticmethod
    def _constraint_evidence(
        constraint: DependencyConstraint, active: bool | None, marker_error: str | None = None
    ) -> dict[str, object]:
        return {
            "package_name": constraint.package_name,
            "specifier": constraint.specifier,
            "marker": constraint.marker,
            "active_for_target": active,
            "marker_evaluation_error": marker_error,
            "source_file": constraint.source_file,
            "line_number": constraint.line_number,
            "extras": list(constraint.extras),
        }
