"""Application orchestrator implementing reproducibility verification and Increment 2 dependency management."""

from __future__ import annotations

import inspect
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from packaging.utils import canonicalize_name

from nb_repro.domain.comparator import ComparisonResult, compare_notebooks
from nb_repro.domain.dependency_manager import (
    evaluate_module_origin,
    is_module_provided_by_wheel,
    select_compatible_wheel,
)
from nb_repro.domain.exception_classifier import (
    ClassifiedFailure,
    classify_error_output,
    classify_first_failed_cell,
)
from nb_repro.domain.interpreter_selector import (
    ValidationResult,
    select_compatible_interpreter,
    validate_notebook,
)
from nb_repro.domain.models import (
    BatchReport,
    CellResult,
    CodeCell,
    CycleRecord,
    DocumentReport,
    ExecutionStatus,
    Inconsistency,
    InconsistencyCategory,
    InvalidRegistryMetadataError,
    KernelExecutionError,
    NotebookDoc,
    NotebookReadError,
    RegistryLookupError,
    ResolutionStatus,
    RuntimeConfig,
    SkipReason,
    WorkdirLimitError,
)
from nb_repro.domain.ports import (
    EnvironmentPort,
    FileSystemPort,
    KernelPort,
    PackageRegistryPort,
)

def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()

def _extract_cycle_inconsistencies(
    cell_results: tuple[CellResult, ...],
    cycle_number: int,
    *,
    classified_failure: ClassifiedFailure | None = None,
    classified_inconsistency: Inconsistency | None = None,
) -> tuple[Inconsistency, ...]:
    findings: list[Inconsistency] = []
    classified_replaced = False

    for res in cell_results:
        if res.status is ExecutionStatus.FAILED:
            if (
                not classified_replaced
                and classified_inconsistency is not None
                and classified_failure is not None
                and res.index == classified_failure.cell_index
            ):
                findings.append(classified_inconsistency)
                classified_replaced = True
                continue

            err_out = next(
                (
                    out
                    for out in res.executed_outputs
                    if out.output_type == "error"
                ),
                None,
            )

            if err_out is not None:
                failure = classify_error_output(
                    err_out.ename,
                    err_out.evalue,
                    cell_id=res.cell_id,
                    cell_index=res.index,
                )
                findings.append(
                    failure.to_inconsistency(
                        cycle_number=cycle_number,
                        resolution_status=ResolutionStatus.DETECTED,
                        detail=res.error_message or failure.reason or failure.evalue,
                        extra_evidence={
                            "diff_summary": res.diff_summary,
                            "execution_count": res.execution_count,
                        },
                    )
                )
            else:
                findings.append(
                    Inconsistency(
                        category=InconsistencyCategory.UNKNOWN,
                        manifestation=res.error_message or "CellExecutionError",
                        evidence={
                            "diff_summary": res.diff_summary,
                            "execution_count": res.execution_count,
                        },
                        resolution_status=ResolutionStatus.DETECTED,
                        cell_id=res.cell_id,
                        cell_index=res.index,
                        cycle_number=cycle_number,
                        detail=res.error_message or "Execution failed with cell error.",
                    )
                )

        elif res.status is ExecutionStatus.MISMATCHED:
            findings.append(
                Inconsistency(
                    category=InconsistencyCategory.UNKNOWN,
                    manifestation="OutputMismatch",
                    evidence={
                        "diff_summary": res.diff_summary,
                        "match_method": res.match_method.value,
                    },
                    resolution_status=ResolutionStatus.DETECTED,
                    cell_id=res.cell_id,
                    cell_index=res.index,
                    cycle_number=cycle_number,
                    detail=res.diff_summary or "Executed outputs differ from original outputs.",
                )
            )

    return tuple(findings)


class ReproducibilityOrchestrator:
    """Coordinates validation, isolated execution, dependency treatment, comparison, and cleanup."""

    def __init__(
        self,
        fs_port: FileSystemPort,
        env_port: EnvironmentPort,
        kernel_port: KernelPort,
        registry_port: PackageRegistryPort | None = None,
    ) -> None:
        self._fs_port = fs_port
        self._env_port = env_port
        self._kernel_port = kernel_port
        self._registry_port = registry_port

    def _emit_report(
        self,
        report: DocumentReport,
        output_dir: str | None,
        filename: str = "report.json",
    ) -> None:
        if output_dir is not None:
            self._fs_port.write_report(report, output_dir, filename=filename)

    def _validate_and_select_interpreter(self, doc: NotebookDoc) -> tuple[ValidationResult, str | None]:
        host_version = self._env_port.get_host_python_version()
        discover_candidates = getattr(self._env_port, "discover_python_candidates", None)
        if callable(discover_candidates):
            candidates = discover_candidates(None)
            validation = select_compatible_interpreter(
                doc,
                available_interpreters=candidates,
                host_version=host_version,
                allow_host_fallback=False,
            )
            if validation.selected_executable is not None:
                return validation, validation.selected_executable
            return validation, None

        validation = validate_notebook(doc, host_version=host_version)
        interpreters = self._env_port.discover_python_interpreters(
            validation.detected_python_version
        )
        return validation, (interpreters[0] if interpreters else None)

    def _create_venv(
        self,
        venv_dir: str,
        python_executable: str | None,
        network_timeout: float,
    ) -> str:
        sig = inspect.signature(self._env_port.create_isolated_venv)
        if "network_timeout" in sig.parameters:
            return self._env_port.create_isolated_venv(
                venv_dir,
                python_executable=python_executable,
                network_timeout=network_timeout,
            )
        return self._env_port.create_isolated_venv(
            venv_dir,
            python_executable=python_executable,
        )

    def _get_stdlib_modules(self, python_exe: str) -> frozenset[str] | None:
        getter = getattr(self._env_port, "get_stdlib_modules", None)
        if callable(getter):
            return getter(python_exe)
        return None

    def _has_local_module(self, workdir: str, module_name: str) -> bool:
        checker = getattr(self._fs_port, "has_local_module", None)
        if callable(checker):
            return bool(checker(workdir, module_name))
        return False

    def _get_installed_packages(self, python_exe: str) -> dict[str, str] | None:
        getter = getattr(self._env_port, "get_installed_packages", None)
        if callable(getter):
            packages = getter(python_exe)
            return dict(packages) if packages is not None else None
        return None

    def _get_python_version(
        self, python_exe: str
    ) -> tuple[int, int, int] | None:
        getter = getattr(self._env_port, "get_python_version", None)
        if callable(getter):
            return getter(python_exe)
        return None

    def _get_wheel_tags(self, python_exe: str) -> tuple[str, ...] | None:
        getter = getattr(self._env_port, "get_wheel_tags", None)
        if callable(getter):
            tags = getter(python_exe)
            return tuple(tags) if tags is not None else None
        return None

    def _attempt_dependency_treatment(
        self,
        failure: ClassifiedFailure,
        *,
        cycle_number: int,
        workdir: str,
        venv_python: str,
        config: RuntimeConfig,
        attempted_modules: set[str],
        temp_dirs: list[str],
    ) -> tuple[bool, Inconsistency, str | None]:
        """Attempt to resolve a missing dependency inside the isolated venv.

        Returns (installed_successfully, inconsistency_record, installed_spec_or_none).
        """
        assert self._registry_port is not None
        top_module = failure.top_module or ""
        missing_module = failure.missing_module or top_module

        if top_module in attempted_modules:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=f"Repeated dependency failure for module {top_module!r}; skipping retry.",
                    extra_evidence={"decision": "skipped_repeated_attempt"},
                ),
                None,
            )
        attempted_modules.add(top_module)

        stdlib_modules = self._get_stdlib_modules(venv_python)
        if stdlib_modules is None:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail="Could not query standard-library modules from the target interpreter.",
                    extra_evidence={"decision": "target_stdlib_query_unavailable"},
                ),
                None,
            )
        target_py_ver = self._get_python_version(venv_python)
        has_local = self._has_local_module(workdir, missing_module)
        origin = evaluate_module_origin(
            top_module,
            stdlib_modules=stdlib_modules,
            has_local_module=has_local,
            optional_package_hint=failure.optional_package_hint,
            target_python_version=target_py_ver,
        )

        if not origin.is_external_candidate:
            status = (
                ResolutionStatus.AMBIGUOUS
                if origin.is_ambiguous
                else (
                    ResolutionStatus.SKIPPED
                    if origin.reason == "standard_library_module"
                    else ResolutionStatus.UNRESOLVED
                )
            )
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=status,
                    detail=f"Dependency rejected ({origin.reason}) for module {top_module!r}.",
                    extra_evidence={
                        "decision": origin.reason,
                        "candidate_packages": list(origin.candidate_packages),
                    },
                ),
                None,
            )

        if len(origin.candidate_packages) != 1:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.AMBIGUOUS,
                    detail=f"Ambiguous package candidates for module {top_module!r}.",
                    extra_evidence={
                        "decision": "ambiguous_candidates",
                        "candidate_packages": list(origin.candidate_packages),
                    },
                ),
                None,
            )

        pkg_name = origin.candidate_packages[0]
        installed_pkgs = self._get_installed_packages(venv_python)
        if installed_pkgs is None:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail="Could not query installed packages from the target interpreter.",
                    extra_evidence={"decision": "target_installed_packages_query_unavailable"},
                ),
                None,
            )
        if canonicalize_name(pkg_name) in installed_pkgs:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=(
                        f"Package {pkg_name!r} is already installed "
                        f"({installed_pkgs[canonicalize_name(pkg_name)]}); skipping reinstall."
                    ),
                    extra_evidence={
                        "decision": "already_installed_import_failed",
                        "package_name": pkg_name,
                        "installed_version": installed_pkgs[canonicalize_name(pkg_name)],
                    },
                ),
                None,
            )

        try:
            metadata = self._registry_port.get_package_metadata(
                pkg_name,
                network_timeout=config.network_timeout,
            )
        except InvalidRegistryMetadataError as exc:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=f"Invalid PyPI metadata for {pkg_name!r}: {exc}",
                    extra_evidence={
                        "decision": "invalid_or_insufficient_metadata",
                        "package_name": pkg_name,
                        "error": str(exc),
                    },
                ),
                None,
            )
        except RegistryLookupError as exc:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=f"PyPI lookup failed for {pkg_name!r}: {exc}",
                    extra_evidence={
                        "decision": "registry_lookup_error",
                        "package_name": pkg_name,
                        "error": str(exc),
                    },
                ),
                None,
            )

        if not metadata:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=f"Package {pkg_name!r} was not found on PyPI.",
                    extra_evidence={
                        "decision": "package_not_found",
                        "package_name": pkg_name,
                        "mapping_source": origin.mapping_source,
                    },
                ),
                None,
            )

        supported_tags = self._get_wheel_tags(venv_python)
        unavailable_queries = []
        if target_py_ver is None:
            unavailable_queries.append("python_version")
        if supported_tags is None:
            unavailable_queries.append("wheel_tags")
        if unavailable_queries:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=(
                        "Cannot select a wheel because target-interpreter queries failed: "
                        + ", ".join(unavailable_queries)
                        + "."
                    ),
                    extra_evidence={
                        "decision": "target_compatibility_query_unavailable",
                        "unavailable_queries": unavailable_queries,
                    },
                ),
                None,
            )
        selection = select_compatible_wheel(
            metadata,
            package_name=pkg_name,
            target_python_version=target_py_ver,
            supported_tags=supported_tags,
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
            }
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=(
                        f"Cannot install {pkg_name!r}: "
                        f"{reason_details.get(selection.reason, selection.reason)} "
                        f"(Python "
                        f"{target_py_ver[0]}.{target_py_ver[1]}.{target_py_ver[2]} "
                        f"; {selection.reason})."
                    ),
                    extra_evidence={
                        "decision": selection.reason,
                        "package_name": pkg_name,
                        "evaluated_releases": selection.evaluated_releases,
                        "evaluated_files": selection.evaluated_files,
                    },
                ),
                None,
            )

        wheel_cand = selection.selected
        dl_dir = tempfile.mkdtemp(prefix="nb_repro_whl_")
        temp_dirs.append(dl_dir)
        wheel_dest = str(Path(dl_dir) / wheel_cand.filename)

        try:
            wheel_path = self._registry_port.download_wheel(
                wheel_cand.url,
                wheel_dest,
                expected_sha256=wheel_cand.sha256,
                network_timeout=config.network_timeout,
            )
            provided_modules = self._registry_port.inspect_wheel_modules(wheel_path)
        except RegistryLookupError as exc:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=f"Wheel download/verification failed for {wheel_cand.filename}: {exc}",
                    extra_evidence={
                        "decision": "wheel_download_or_hash_error",
                        "package_name": wheel_cand.package_name,
                        "selected_version": wheel_cand.version,
                        "wheel_filename": wheel_cand.filename,
                        "wheel_sha256": wheel_cand.sha256,
                    },
                ),
                None,
            )

        if not is_module_provided_by_wheel(origin, provided_modules):
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=(
                        f"Wheel {wheel_cand.filename} does not provide module {top_module!r} "
                        f"in its RECORD/top_level metadata."
                    ),
                    extra_evidence={
                        "decision": "wheel_record_module_mismatch",
                        "package_name": wheel_cand.package_name,
                        "selected_version": wheel_cand.version,
                        "wheel_filename": wheel_cand.filename,
                        "provided_modules": sorted(provided_modules),
                    },
                ),
                None,
            )

        installer = getattr(self._env_port, "install_wheel_package", None)
        if not callable(installer):
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail="EnvironmentPort does not support wheel installation.",
                    extra_evidence={"decision": "missing_installer"},
                ),
                None,
            )

        installed_ok, install_err = installer(
            venv_python,
            wheel_path,
            network_timeout=config.network_timeout,
        )
        if not installed_ok:
            return (
                False,
                failure.to_inconsistency(
                    cycle_number=cycle_number,
                    resolution_status=ResolutionStatus.UNRESOLVED,
                    detail=f"pip failed installing {wheel_cand.filename}: {install_err}",
                    extra_evidence={
                        "decision": "pip_install_failed",
                        "package_name": wheel_cand.package_name,
                        "selected_version": wheel_cand.version,
                        "wheel_filename": wheel_cand.filename,
                        "wheel_sha256": wheel_cand.sha256,
                        "pip_error": install_err,
                    },
                ),
                None,
            )

        installed_spec = f"{wheel_cand.package_name}=={wheel_cand.version}"
        return (
            True,
            failure.to_inconsistency(
                cycle_number=cycle_number,
                resolution_status=ResolutionStatus.DETECTED,
                detail=(
                    f"Installed {installed_spec} into isolated venv; "
                    "awaiting notebook re-execution to verify the dependency."
                ),
                extra_evidence={
                    "decision": "installed_verified_wheel",
                    "package_name": wheel_cand.package_name,
                    "selected_version": wheel_cand.version,
                    "wheel_filename": wheel_cand.filename,
                    "wheel_sha256": wheel_cand.sha256,
                    "requires_python": wheel_cand.requires_python,
                    "mapping_source": origin.mapping_source,
                    "provided_modules": sorted(provided_modules),
                },
            ),
            installed_spec,
        )

    def verify_notebook(
        self,
        notebook_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
        report_filename: str = "report.json",
    ) -> DocumentReport:
        """Execute the reproducibility verification and Increment 2 dependency state machine."""
        doc_started_at = _utc_now_iso()
        doc_deadline = time.monotonic() + config.doc_timeout
        source_dir = str(Path(notebook_path).parent)

        try:
            initial_sha256 = self._fs_port.compute_directory_sha256(source_dir)
        except OSError:
            initial_sha256 = ""

        try:
            doc = self._fs_port.read_notebook(notebook_path)
        except NotebookReadError as exc:
            notebook_sha256 = ""
            try:
                notebook_sha256 = self._fs_port.compute_file_sha256(notebook_path)
            except OSError:
                notebook_sha256 = ""
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=safety_confirmed,
                initial_sha256=initial_sha256,
                final_sha256=initial_sha256,
                final_status=ExecutionStatus.SKIPPED,
                skip_reason=SkipReason.CORRUPT_NOTEBOOK,
                notebook_sha256=notebook_sha256,
                notes=(str(exc),),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
                effective_config=config,
            )
            self._emit_report(report, output_dir, filename=report_filename)
            return report

        validation, selected_python = self._validate_and_select_interpreter(doc)

        if not validation.is_valid:
            final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=safety_confirmed,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=ExecutionStatus.SKIPPED,
                skip_reason=validation.skip_reason,
                notebook_sha256=doc.sha256,
                total_cells=len(doc.cells),
                matched_cells=0,
                mismatched_cells=0,
                failed_cells=0,
                match_rate=0.0,
                exact_match=False,
                cycles=(),
                notes=(validation.detail,) if validation.detail else (),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
                effective_config=config,
            )
            self._emit_report(report, output_dir, filename=report_filename)
            return report

        if not safety_confirmed:
            final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=False,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=ExecutionStatus.ABORTED,
                notebook_sha256=doc.sha256,
                total_cells=len(doc.cells),
                notes=("Execution aborted: explicit safety confirmation is required.",),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
                effective_config=config,
            )
            self._emit_report(report, output_dir, filename=report_filename)
            return report

        try:
            self._fs_port.validate_workdir_size(source_dir, config.max_workdir_bytes)
        except WorkdirLimitError as exc:
            final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=safety_confirmed,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=ExecutionStatus.SKIPPED,
                skip_reason=SkipReason.WORKDIR_LIMIT_EXCEEDED,
                notebook_sha256=doc.sha256,
                total_cells=len(doc.cells),
                notes=(str(exc),),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
                effective_config=config,
            )
            self._emit_report(report, output_dir, filename=report_filename)
            return report

        cycles: list[CycleRecord] = []
        all_inconsistencies: list[Inconsistency] = []
        installed_dependencies: list[str] = []
        temp_dirs: list[str] = []
        attempted_modules: set[str] = set()
        pending_dependency: tuple[ClassifiedFailure, Inconsistency] | None = None
        last_comparison: ComparisonResult | None = None
        cleaned_dirs: set[str] = set()
        venv_dir: str | None = None
        venv_python: str | None = None
        max_diagnostic_cycles = 1 + config.max_retries
        provisioning_error: str | None = None
        cleanup_failures = 0

        try:
            for attempt in range(1, max_diagnostic_cycles + 2):

                # Allow one additional cycle only to verify a successfully
                # installed dependency.
                if attempt > max_diagnostic_cycles and pending_dependency is None:
                    break

                if time.monotonic() >= doc_deadline:
                    timeout_inc = Inconsistency(
                        category=InconsistencyCategory.UNKNOWN,
                        manifestation="TimeoutError",
                        resolution_status=ResolutionStatus.UNRESOLVED,
                        cycle_number=attempt,
                        detail="Document execution exceeded doc_timeout before cycle start.",
                    )
                    all_inconsistencies.append(timeout_inc)
                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=ExecutionStatus.TIMEOUT,
                            total_cells=len(doc.cells),
                            error_message=timeout_inc.detail,
                            started_at=_utc_now_iso(),
                            finished_at=_utc_now_iso(),
                            inconsistencies=(timeout_inc,),
                        )
                    )
                    break

                workdir = self._fs_port.create_isolated_copy(source_dir)
                temp_dirs.append(workdir)

                if venv_dir is None or venv_python is None:
                    venv_dir = f"{workdir}_venv"
                    temp_dirs.append(venv_dir)   
                    try:
                        venv_python = self._create_venv(
                            venv_dir,
                            python_executable=selected_python,
                            network_timeout=config.network_timeout,
                        )
                    except KernelExecutionError as exc:
                        provisioning_error = str(exc)

                        provisioning_inc = Inconsistency(
                            category=InconsistencyCategory.UNKNOWN,
                            manifestation="EnvironmentProvisioningError",
                            resolution_status=ResolutionStatus.UNRESOLVED,
                            detail=provisioning_error,
                        )
                        all_inconsistencies.append(provisioning_inc)
                        break

                clean_env = self._env_port.build_clean_env(venv_dir, workdir)
                cycle_started_at = _utc_now_iso()
                started = time.monotonic()
                should_retry_after_cleanup = False

                try:
                    remaining_before_start = max(0.1, doc_deadline - time.monotonic())
                    self._kernel_port.start(
                        python_executable=venv_python,
                        cwd=workdir,
                        env=clean_env,
                        startup_timeout=min(config.cell_timeout, remaining_before_start),
                    )
                    executed_cells: list[CodeCell] = []
                    cell_durations: dict[tuple[str | None, int], float] = {}

                    for cell in doc.cells:
                        remaining_doc = doc_deadline - time.monotonic()
                        if remaining_doc <= 0:
                            raise TimeoutError("Document execution exceeded doc_timeout.")
                        cell_timeout = min(config.cell_timeout, remaining_doc)
                        cell_started = time.monotonic()
                        executed_cell = self._kernel_port.execute_cell(
                            cell,
                            cell_timeout=cell_timeout,
                            max_output_bytes=config.max_output_bytes,
                        )
                        cell_durations[(executed_cell.id, executed_cell.index)] = (
                            time.monotonic() - cell_started
                        )
                        executed_cells.append(executed_cell)

                    executed_doc = NotebookDoc(
                        path=doc.path,
                        cells=tuple(executed_cells),
                        metadata=doc.metadata,
                        nbformat=doc.nbformat,
                        nbformat_minor=doc.nbformat_minor,
                        sha256=doc.sha256,
                    )
                    comparison = compare_notebooks(
                        doc,
                        executed_doc,
                        rtol=config.rtol,
                        atol=config.atol,
                    )
                    timed_results = tuple(
                        replace(
                            res,
                            duration_seconds=cell_durations.get(
                                (res.cell_id, res.index),
                                res.duration_seconds,
                            ),
                        )
                        for res in comparison.cell_results
                    )
                    comparison = replace(comparison, cell_results=timed_results)
                    last_comparison = comparison

                    classified_failure = (
                        classify_first_failed_cell(comparison.cell_results)
                        if comparison.failed_cells > 0
                        else None
                    )

                    # Verify the dependency installed in the previous cycle.
                    if pending_dependency is not None:
                        pending_failure, pending_inc = pending_dependency

                        original_cell_result = next(
                            (
                                result
                                for result in comparison.cell_results
                                if result.index == pending_failure.cell_index
                                and (
                                    pending_failure.cell_id is None
                                    or result.cell_id == pending_failure.cell_id
                                )
                            ),
                            None,
                        )

                        verified_status: ResolutionStatus | None = None
                        verification_detail: str | None = None

                        if original_cell_result is not None and (
                            original_cell_result.status
                            in {
                                ExecutionStatus.MATCHED,
                                ExecutionStatus.MISMATCHED,
                            }
                        ):
                            verified_status = ResolutionStatus.RESOLVED
                            verification_detail = (
                                f"Dependency verified after re-execution: "
                                f"the original cell no longer fails."
                            )

                        elif (
                            original_cell_result is not None
                            and original_cell_result.status is ExecutionStatus.FAILED
                            and classified_failure is not None
                            and classified_failure.cell_index == pending_failure.cell_index
                            and classified_failure.cell_id == pending_failure.cell_id
                            and classified_failure.ename == pending_failure.ename
                            and classified_failure.missing_module
                            == pending_failure.missing_module
                            and classified_failure.evalue == pending_failure.evalue
                        ):
                            verified_status = ResolutionStatus.UNRESOLVED
                            verification_detail = (
                                "Dependency remains unresolved: the original "
                                "dependency error persists after re-execution."
                            )

                        elif (
                            original_cell_result is not None
                            and original_cell_result.status is ExecutionStatus.FAILED
                            and classified_failure is not None
                            and classified_failure.cell_index == pending_failure.cell_index
                            and classified_failure.cell_id == pending_failure.cell_id
                            and classified_failure.category is InconsistencyCategory.DEPENDENCY
                            and classified_failure.treatable_dependency
                            and classified_failure.top_module is not None
                            and classified_failure.top_module != pending_failure.top_module
                        ):
                            verified_status = ResolutionStatus.RESOLVED
                            verification_detail = (
                                f"Dependency {pending_failure.top_module!r} verified after "
                                f"re-execution: execution progressed to a different missing "
                                f"module ({classified_failure.missing_module!r})."
                            )

                        if verified_status is not None:
                            updated_inc = replace(
                                pending_inc,
                                resolution_status=verified_status,
                                detail=verification_detail,
                            )

                            all_inconsistencies = [
                                updated_inc if item is pending_inc else item
                                for item in all_inconsistencies
                            ]

                            cycles = [
                                replace(
                                    cycle,
                                    inconsistencies=tuple(
                                        updated_inc if item is pending_inc else item
                                        for item in cycle.inconsistencies
                                    ),
                                )
                                if any(
                                    item is pending_inc
                                    for item in cycle.inconsistencies
                                )
                                else cycle
                                for cycle in cycles
                            ]

                        pending_dependency = None

                    classified_inconsistency: Inconsistency | None = None

                    if comparison.exact_match:
                        cycle_status = ExecutionStatus.MATCHED
                        cycle_err = None
                    elif comparison.failed_cells > 0:
                        cycle_status = ExecutionStatus.FAILED
                        failed_msgs = [
                            r.error_message
                            for r in comparison.cell_results
                            if r.status is ExecutionStatus.FAILED and r.error_message
                        ]
                        cycle_err = "; ".join(failed_msgs) if failed_msgs else None

                        if (
                            classified_failure is not None
                            and classified_failure.treatable_dependency
                            and self._registry_port is not None
                            and attempt <= max_diagnostic_cycles
                        ):
                            treated_ok, classified_inconsistency, installed_spec = (
                                self._attempt_dependency_treatment(
                                    classified_failure,
                                    cycle_number=attempt,
                                    workdir=workdir,
                                    venv_python=venv_python,
                                    config=config,
                                    attempted_modules=attempted_modules,
                                    temp_dirs=temp_dirs,
                                )
                            )
                            if installed_spec is not None:
                                installed_dependencies.append(installed_spec)

                            if (
                                treated_ok
                                and installed_spec is not None
                                and classified_inconsistency is not None
                            ):
                                pending_dependency = (
                                    classified_failure,
                                    classified_inconsistency,
                                )

                            # A successful installation must always be verified by re-execution.
                            should_retry_after_cleanup = treated_ok and installed_spec is not None
                        elif classified_failure is not None:
                            extra_ev = (
                                {"decision": "max_retries_exhausted"}
                                if (
                                    classified_failure.treatable_dependency
                                    and self._registry_port is not None
                                    and attempt > max_diagnostic_cycles
                                )
                                else None
                            )
                            classified_inconsistency = classified_failure.to_inconsistency(
                                cycle_number=attempt,
                                resolution_status=ResolutionStatus.UNRESOLVED,
                                extra_evidence=extra_ev,
                            )
                            if classified_failure.category is InconsistencyCategory.DEPENDENCY:
                                should_retry_after_cleanup = False
                            else:
                                should_retry_after_cleanup = attempt < max_diagnostic_cycles
                    else:
                        cycle_status = ExecutionStatus.MISMATCHED
                        cycle_err = None

                    duration = time.monotonic() - started
                    cycle_finished_at = _utc_now_iso()
                    cycle_inconsistencies = _extract_cycle_inconsistencies(
                        comparison.cell_results,
                        cycle_number=attempt,
                        classified_failure=classified_failure,
                        classified_inconsistency=classified_inconsistency,
                    )
                    all_inconsistencies.extend(cycle_inconsistencies)

                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=cycle_status,
                            cell_results=comparison.cell_results,
                            matched_cells=comparison.matched_cells,
                            total_cells=comparison.total_cells,
                            duration_seconds=duration,
                            error_message=cycle_err,
                            started_at=cycle_started_at,
                            finished_at=cycle_finished_at,
                            inconsistencies=cycle_inconsistencies,
                        )
                    )
                    if not should_retry_after_cleanup:
                        break

                except TimeoutError as exc:
                    duration = time.monotonic() - started
                    timeout_inc = Inconsistency(
                        category=InconsistencyCategory.UNKNOWN,
                        manifestation="TimeoutError",
                        resolution_status=ResolutionStatus.UNRESOLVED,
                        cycle_number=attempt,
                        detail=str(exc),
                    )
                    all_inconsistencies.append(timeout_inc)
                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=ExecutionStatus.TIMEOUT,
                            total_cells=len(doc.cells),
                            duration_seconds=duration,
                            error_message=str(exc),
                            started_at=cycle_started_at,
                            finished_at=_utc_now_iso(),
                            inconsistencies=(timeout_inc,),
                        )
                    )
                    if time.monotonic() >= doc_deadline:
                        break
                except KernelExecutionError as exc:
                    duration = time.monotonic() - started
                    kernel_inc = Inconsistency(
                        category=InconsistencyCategory.UNKNOWN,
                        manifestation="KernelExecutionError",
                        resolution_status=ResolutionStatus.UNRESOLVED,
                        cycle_number=attempt,
                        detail=str(exc),
                    )
                    all_inconsistencies.append(kernel_inc)
                    cycles.append(
                        CycleRecord(
                            cycle_number=attempt,
                            status=ExecutionStatus.FAILED,
                            total_cells=len(doc.cells),
                            duration_seconds=duration,
                            error_message=str(exc),
                            started_at=cycle_started_at,
                            finished_at=_utc_now_iso(),
                            inconsistencies=(kernel_inc,),
                        )
                    )
                finally:
                    try:
                        self._kernel_port.shutdown()
                    except Exception:  # noqa: BLE001
                        pass

                # Clean dirty copy before attempting next cycle (preserving validated venv)
                if workdir not in cleaned_dirs:
                    cleanup_succeeded = self._fs_port.cleanup_temp_dir(
                        workdir,
                        delete_retries=config.delete_retries,
                    )
                    if cleanup_succeeded:
                        cleaned_dirs.add(workdir)
        finally:
            try:
                self._kernel_port.shutdown()
            except Exception:  # noqa: BLE001
                pass
            for temp_dir in reversed(temp_dirs):
                if temp_dir not in cleaned_dirs:
                    try:
                        cleanup_succeeded = self._fs_port.cleanup_temp_dir(
                            temp_dir,
                            delete_retries=config.delete_retries,
                        )
                        if cleanup_succeeded:
                            cleaned_dirs.add(temp_dir)
                        else:
                            cleanup_failures += 1
                    except Exception:  # noqa: BLE001
                        cleanup_failures += 1

        final_sha256 = self._fs_port.compute_directory_sha256(source_dir)
        notes: list[str] = []
        if cleanup_failures:
            notes.append(
                "One or more temporary directories could not be removed "
                "after all cleanup attempts."
            )
        integrity_ok = final_sha256 == initial_sha256
        if not integrity_ok:
            notes.append(
                "Integrity check failed: original directory SHA-256 changed during execution."
            )

        if last_comparison is None:
            if provisioning_error is not None:
                notes.append(
                    f"Isolated environment provisioning failed: {provisioning_error}"
                )
            last_status = cycles[-1].status if cycles else ExecutionStatus.FAILED
            if not integrity_ok:
                last_status = ExecutionStatus.ABORTED
            notes.append("Execution failed or timed out across all cycles.")
            report = DocumentReport(
                document_path=notebook_path,
                safety_confirmed=safety_confirmed,
                initial_sha256=initial_sha256,
                final_sha256=final_sha256,
                final_status=last_status,
                notebook_sha256=doc.sha256,
                total_cells=len(doc.cells),
                failed_cells=len(doc.cells),
                match_rate=0.0,
                exact_match=False,
                cycles=tuple(cycles),
                notes=tuple(notes),
                started_at=doc_started_at,
                finished_at=_utc_now_iso(),
                inconsistencies=tuple(all_inconsistencies),
                effective_config=config,
                installed_dependencies=tuple(installed_dependencies),
            )
            self._emit_report(report, output_dir, filename=report_filename)
            return report

        if not integrity_ok:
            final_status = ExecutionStatus.ABORTED
            exact_match = False
        elif (
            cycles
            and cycles[-1].status in {
                ExecutionStatus.TIMEOUT,
                ExecutionStatus.FAILED,
            }
            and not cycles[-1].cell_results
        ):
            final_status = cycles[-1].status
            exact_match = False
        elif last_comparison.exact_match:
            final_status = ExecutionStatus.MATCHED
            exact_match = True
        elif last_comparison.failed_cells > 0:
            final_status = ExecutionStatus.FAILED
            exact_match = False
        else:
            final_status = ExecutionStatus.MISMATCHED
            exact_match = False

        report = DocumentReport(
            document_path=notebook_path,
            safety_confirmed=safety_confirmed,
            initial_sha256=initial_sha256,
            final_sha256=final_sha256,
            final_status=final_status,
            notebook_sha256=doc.sha256,
            total_cells=last_comparison.total_cells,
            matched_cells=last_comparison.matched_cells,
            mismatched_cells=last_comparison.mismatched_cells,
            failed_cells=last_comparison.failed_cells,
            match_rate=last_comparison.match_rate,
            exact_match=exact_match,
            cycles=tuple(cycles),
            notes=tuple(notes),
            started_at=doc_started_at,
            finished_at=_utc_now_iso(),
            inconsistencies=tuple(all_inconsistencies),
            effective_config=config,
            installed_dependencies=tuple(installed_dependencies),
        )
        self._emit_report(report, output_dir, filename=report_filename)
        return report

    def verify_target(
        self,
        target_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
    ) -> BatchReport:
        """Verify reproducibility of either a single .ipynb file or a directory of notebooks."""
        batch_started_at = _utc_now_iso()

        if not self._fs_port.is_directory(target_path):
            single_report = self.verify_notebook(
                notebook_path=target_path,
                config=config,
                safety_confirmed=safety_confirmed,
                output_dir=output_dir,
                report_filename="report.json",
            )
            return self._build_batch_report(
                target_path=target_path,
                safety_confirmed=safety_confirmed,
                reports=(single_report,),
                config=config,
                notes=(),
                started_at=batch_started_at,
            )

        notebook_paths = self._fs_port.discover_notebooks(target_path, exclude_dir=output_dir)
        if not notebook_paths:
            batch = BatchReport(
                target_path=target_path,
                safety_confirmed=safety_confirmed,
                total_documents=0,
                matched_documents=0,
                mismatched_documents=0,
                failed_documents=0,
                skipped_documents=0,
                aborted_documents=0,
                document_reports=(),
                effective_config=config,
                notes=("No .ipynb files discovered in target directory.",),
                started_at=batch_started_at,
                finished_at=_utc_now_iso(),
            )
            if output_dir is not None:
                self._fs_port.write_batch_report(batch, output_dir)
            return batch

        reports_list: list[DocumentReport] = []
        for idx, nb_path in enumerate(notebook_paths, start=1):
            stem = Path(nb_path).stem
            report_filename = f"report_{idx:03d}_{stem}.json"
            try:
                doc_report = self.verify_notebook(
                    notebook_path=nb_path,
                    config=config,
                    safety_confirmed=safety_confirmed,
                    output_dir=output_dir,
                    report_filename=report_filename,
                )
            except Exception as exc:  # noqa: BLE001
                doc_report = DocumentReport(
                    document_path=nb_path,
                    safety_confirmed=safety_confirmed,
                    initial_sha256="",
                    final_sha256="",
                    final_status=ExecutionStatus.FAILED,
                    notes=(f"Unhandled document error: {exc}",),
                    started_at=_utc_now_iso(),
                    finished_at=_utc_now_iso(),
                    effective_config=config,
                )
                self._emit_report(doc_report, output_dir, filename=report_filename)
            reports_list.append(doc_report)

        batch = self._build_batch_report(
            target_path=target_path,
            safety_confirmed=safety_confirmed,
            reports=tuple(reports_list),
            config=config,
            notes=(),
            started_at=batch_started_at,
        )
        if output_dir is not None:
            self._fs_port.write_batch_report(batch, output_dir)
        return batch

    @staticmethod
    def _build_batch_report(
        *,
        target_path: str,
        safety_confirmed: bool,
        reports: tuple[DocumentReport, ...],
        config: RuntimeConfig,
        notes: tuple[str, ...],
        started_at: str,
    ) -> BatchReport:
        matched = sum(
            1 for r in reports if r.final_status is ExecutionStatus.MATCHED and r.exact_match
        )
        mismatched = sum(1 for r in reports if r.final_status is ExecutionStatus.MISMATCHED)
        failed = sum(
            1
            for r in reports
            if r.final_status in (ExecutionStatus.FAILED, ExecutionStatus.TIMEOUT)
        )
        skipped = sum(1 for r in reports if r.final_status is ExecutionStatus.SKIPPED)
        aborted = sum(1 for r in reports if r.final_status is ExecutionStatus.ABORTED)
        return BatchReport(
            target_path=target_path,
            safety_confirmed=safety_confirmed,
            total_documents=len(reports),
            matched_documents=matched,
            mismatched_documents=mismatched,
            failed_documents=failed,
            skipped_documents=skipped,
            aborted_documents=aborted,
            document_reports=reports,
            effective_config=config,
            notes=notes,
            started_at=started_at,
            finished_at=_utc_now_iso(),
        )
