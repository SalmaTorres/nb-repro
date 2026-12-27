"""Application service for resolving and installing one missing dependency."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from packaging.utils import canonicalize_name

from nb_repro.application.manifest_constraint_resolver import (
    ManifestConstraintResolver,
    ManifestSearchResult,
)
from nb_repro.domain.dependency_manager import (
    evaluate_module_origin,
    is_module_provided_by_wheel,
    select_compatible_wheel,
)
from nb_repro.domain.manifest_parser import ConstraintStatus
from nb_repro.domain.models import (
    InvalidRegistryMetadataError,
    RegistryLookupError,
    ResolutionStatus,
)
from nb_repro.domain.ports import EnvironmentPort, FileSystemPort, PackageRegistryPort


@dataclass(frozen=True, slots=True)
class DependencyResolutionResult:
    """Technical outcome for one dependency attempt, independent of notebook reports."""

    resolution_status: ResolutionStatus
    decision: str
    detail: str
    installed_spec: str | None = None
    evidence: dict[str, object] = field(default_factory=dict)

    @property
    def installed(self) -> bool:
        return (
            self.resolution_status is ResolutionStatus.DETECTED
            and self.installed_spec is not None
        )


class DependencyResolutionService:
    """Resolve an import to a package and install a verified compatible wheel."""

    def __init__(
        self,
        fs_port: FileSystemPort,
        env_port: EnvironmentPort,
        registry_port: PackageRegistryPort,
        manifest_constraint_resolver: ManifestConstraintResolver,
    ) -> None:
        self._fs_port = fs_port
        self._env_port = env_port
        self._registry_port = registry_port
        self._manifest_constraint_resolver = manifest_constraint_resolver

    @staticmethod
    def _result(
        status: ResolutionStatus,
        decision: str,
        detail: str,
        evidence: dict[str, object] | None = None,
        installed_spec: str | None = None,
    ) -> DependencyResolutionResult:
        return DependencyResolutionResult(
            resolution_status=status,
            decision=decision,
            detail=detail,
            installed_spec=installed_spec,
            evidence={"decision": decision, **(evidence or {})},
        )

    def _get_stdlib_modules(self, python_exe: str) -> frozenset[str] | None:
        getter = getattr(self._env_port, "get_stdlib_modules", None)
        return getter(python_exe) if callable(getter) else None

    def _get_python_version(self, python_exe: str) -> tuple[int, int, int] | None:
        getter = getattr(self._env_port, "get_python_version", None)
        return getter(python_exe) if callable(getter) else None

    def _get_installed_packages(self, python_exe: str) -> dict[str, str] | None:
        getter = getattr(self._env_port, "get_installed_packages", None)
        if not callable(getter):
            return None
        packages = getter(python_exe)
        return dict(packages) if packages is not None else None

    def _get_wheel_tags(self, python_exe: str) -> tuple[str, ...] | None:
        getter = getattr(self._env_port, "get_wheel_tags", None)
        if not callable(getter):
            return None
        tags = getter(python_exe)
        return tuple(tags) if tags is not None else None

    def _has_local_module(self, workdir: str, module_name: str) -> bool:
        checker = getattr(self._fs_port, "has_local_module", None)
        return bool(checker(workdir, module_name)) if callable(checker) else False

    def resolve_and_install(
        self,
        *,
        top_module: str,
        missing_module: str,
        optional_package_hint: str | None,
        workdir: str,
        notebook_path: str,
        venv_python: str,
        network_timeout: float,
        temp_dirs: list[str],
        project_root: str | None = None,
        manifest_search_result: ManifestSearchResult | None = None,
    ) -> DependencyResolutionResult:
        """Resolve and install a mapped package without controlling notebook retries."""
        stdlib_modules = self._get_stdlib_modules(venv_python)
        if stdlib_modules is None:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "target_stdlib_query_unavailable",
                "Could not query standard-library modules from the target interpreter.",
            )

        target_py_ver = self._get_python_version(venv_python)
        local_in_workdir = self._has_local_module(workdir, missing_module)
        search = manifest_search_result
        if not local_in_workdir and search is None:
            search = self._manifest_constraint_resolver.find_project_manifest_root(
                notebook_path, project_root
            )
        local_in_root = (
            not local_in_workdir
            and search is not None
            and search.root is not None
            and self._has_local_module(str(search.root), missing_module)
        )
        origin = evaluate_module_origin(
            top_module,
            stdlib_modules=stdlib_modules,
            has_local_module=local_in_workdir or local_in_root,
            optional_package_hint=optional_package_hint,
            target_python_version=target_py_ver,
        )
        if not origin.is_external_candidate:
            if origin.reason == "local_module_not_installable" and local_in_root:
                return self._result(
                    ResolutionStatus.UNRESOLVED,
                    "local_module_outside_workdir",
                    f"Local module {missing_module!r} was found in the project root "
                    "but not in the isolated working directory; no external package was installed.",
                    {"project_root": str(search.root), "module": missing_module},
                )
            status = (
                ResolutionStatus.AMBIGUOUS
                if origin.is_ambiguous
                else (
                    ResolutionStatus.SKIPPED
                    if origin.reason == "standard_library_module"
                    else ResolutionStatus.UNRESOLVED
                )
            )
            return self._result(
                status,
                origin.reason,
                f"Dependency rejected ({origin.reason}) for module {top_module!r}.",
                {"candidate_packages": list(origin.candidate_packages)},
            )

        if len(origin.candidate_packages) != 1:
            return self._result(
                ResolutionStatus.AMBIGUOUS,
                "ambiguous_candidates",
                f"Ambiguous package candidates for module {top_module!r}.",
                {"candidate_packages": list(origin.candidate_packages)},
            )

        package_name = origin.candidate_packages[0]
        installed_pkgs = self._get_installed_packages(venv_python)
        if installed_pkgs is None:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "target_installed_packages_query_unavailable",
                "Could not query installed packages from the target interpreter.",
            )
        normalized_package = canonicalize_name(package_name)
        if normalized_package in installed_pkgs:
            installed_version = installed_pkgs[normalized_package]
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "already_installed_import_failed",
                f"Package {package_name!r} is already installed ({installed_version}); skipping reinstall.",
                {"package_name": package_name, "installed_version": installed_version},
            )

        constraint_status, effective_specifier, constraint_evidence = (
            self._manifest_constraint_resolver.resolve_declared_constraints(
                notebook_path,
                package_name,
                venv_python,
                project_root,
                search,
            )
        )
        if constraint_status in {
            ConstraintStatus.CONFLICT,
            ConstraintStatus.DEFERRED,
            ConstraintStatus.INDETERMINATE,
            ConstraintStatus.NO_STABLE_VERSION,
        }:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                f"manifest_constraints_{constraint_status.value}",
                f"Cannot install {package_name!r}: project manifest constraints are "
                f"{constraint_status.value}; no wheel was selected or installed.",
                {"package_name": package_name, **constraint_evidence},
            )

        try:
            metadata = self._registry_port.get_package_metadata(
                package_name, network_timeout=network_timeout
            )
        except InvalidRegistryMetadataError as exc:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "invalid_or_insufficient_metadata",
                f"Invalid PyPI metadata for {package_name!r}: {exc}",
                {"package_name": package_name, "error": str(exc), **constraint_evidence},
            )
        except RegistryLookupError as exc:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "registry_lookup_error",
                f"PyPI lookup failed for {package_name!r}: {exc}",
                {"package_name": package_name, "error": str(exc), **constraint_evidence},
            )

        if not metadata:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "package_not_found",
                f"Package {package_name!r} was not found on PyPI.",
                {
                    "package_name": package_name,
                    "mapping_source": origin.mapping_source,
                    **constraint_evidence,
                },
            )

        supported_tags = self._get_wheel_tags(venv_python)
        unavailable_queries = []
        if target_py_ver is None:
            unavailable_queries.append("python_version")
        if supported_tags is None:
            unavailable_queries.append("wheel_tags")
        if unavailable_queries:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "target_compatibility_query_unavailable",
                "Cannot select a wheel because target-interpreter queries failed: "
                + ", ".join(unavailable_queries)
                + ".",
                {"unavailable_queries": unavailable_queries, **constraint_evidence},
            )

        selection = select_compatible_wheel(
            metadata,
            package_name=package_name,
            target_python_version=target_py_ver,
            supported_tags=supported_tags,
            version_specifier=effective_specifier,
        )
        if selection.selected is None:
            reason_details = {
                "incompatible_python_version": "all usable wheels require a different Python version",
                "no_compatible_wheel": "no wheel matches the target interpreter's compatibility tags",
                "source_distribution_only": "only source distributions are available; source builds are disabled",
                "release_without_usable_files": "the published releases contain no usable files",
                "invalid_or_insufficient_metadata": "the release metadata is incomplete or invalid",
                "invalid_metadata": "the registry release metadata is invalid",
                "no_releases_found": "the package has no releases with files",
                "no_version_satisfies_constraint": "no published version satisfies the project manifest constraint",
                "invalid_version_constraint": "the effective project manifest constraint is invalid",
            }
            return self._result(
                ResolutionStatus.UNRESOLVED,
                selection.reason,
                f"Cannot install {package_name!r}: "
                f"{reason_details.get(selection.reason, selection.reason)} "
                f"(Python {target_py_ver[0]}.{target_py_ver[1]}.{target_py_ver[2]} "
                f"; {selection.reason}).",
                {
                    "package_name": package_name,
                    "evaluated_releases": selection.evaluated_releases,
                    "evaluated_files": selection.evaluated_files,
                    **constraint_evidence,
                },
            )

        wheel = selection.selected
        wheel_dir = tempfile.mkdtemp(prefix="nb_repro_whl_")
        temp_dirs.append(wheel_dir)
        wheel_dest = str(Path(wheel_dir) / wheel.filename)
        try:
            wheel_path = self._registry_port.download_wheel(
                wheel.url,
                wheel_dest,
                expected_sha256=wheel.sha256,
                network_timeout=network_timeout,
            )
            provided_modules = self._registry_port.inspect_wheel_modules(wheel_path)
        except RegistryLookupError as exc:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "wheel_download_or_hash_error",
                f"Wheel download/verification failed for {wheel.filename}: {exc}",
                {
                    "package_name": wheel.package_name,
                    "selected_version": wheel.version,
                    "wheel_filename": wheel.filename,
                    "wheel_sha256": wheel.sha256,
                    **constraint_evidence,
                },
            )

        if not is_module_provided_by_wheel(origin, provided_modules):
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "wheel_record_module_mismatch",
                f"Wheel {wheel.filename} does not provide module {top_module!r} "
                "in its RECORD/top_level metadata.",
                {
                    "package_name": wheel.package_name,
                    "selected_version": wheel.version,
                    "wheel_filename": wheel.filename,
                    "provided_modules": sorted(provided_modules),
                    **constraint_evidence,
                },
            )

        installer = getattr(self._env_port, "install_wheel_package", None)
        if not callable(installer):
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "missing_installer",
                "EnvironmentPort does not support wheel installation.",
            )
        pip_constraints = constraint_evidence.get("pip_constraints", [])
        constraint_file = None
        if pip_constraints:
            constraint_file = str(Path(wheel_dir) / "constraints.txt")
            try:
                Path(constraint_file).write_text(
                    "\n".join(pip_constraints) + "\n", encoding="utf-8"
                )
            except OSError as exc:
                return self._result(
                    ResolutionStatus.UNRESOLVED,
                    "constraint_file_write_failed",
                    f"Could not write pip constraints: {exc}",
                    constraint_evidence,
                )
        if constraint_file is None:
            installed_ok, install_err = installer(
                venv_python, wheel_path, network_timeout=network_timeout
            )
        else:
            installed_ok, install_err = installer(
                venv_python, wheel_path, network_timeout=network_timeout,
                constraint_file=constraint_file,
            )
        if not installed_ok:
            return self._result(
                ResolutionStatus.UNRESOLVED,
                "pip_install_failed",
                f"pip failed installing {wheel.filename}: {install_err}",
                {
                    "package_name": wheel.package_name,
                    "selected_version": wheel.version,
                    "wheel_filename": wheel.filename,
                    "wheel_sha256": wheel.sha256,
                    "pip_error": install_err,
                    **constraint_evidence,
                },
            )

        installed_spec = f"{wheel.package_name}=={wheel.version}"
        return self._result(
            ResolutionStatus.DETECTED,
            "installed_verified_wheel",
            f"Installed {installed_spec} into isolated venv; awaiting notebook re-execution to verify the dependency.",
            {
                "package_name": wheel.package_name,
                "selected_version": wheel.version,
                "wheel_filename": wheel.filename,
                "wheel_sha256": wheel.sha256,
                "requires_python": wheel.requires_python,
                "mapping_source": origin.mapping_source,
                "provided_modules": sorted(provided_modules),
                **constraint_evidence,
            },
            installed_spec,
        )
