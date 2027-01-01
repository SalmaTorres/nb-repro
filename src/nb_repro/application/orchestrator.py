"""Application orchestrator implementing reproducibility verification and Increment 2 dependency management."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from nb_repro.application.dependency_resolution import DependencyResolutionService
from nb_repro.application.manifest_constraint_resolver import (
    ExplicitProjectRootStatus,
    ManifestConstraintResolver,
    ManifestSearchResult,
)
from nb_repro.application.notebook_cycle import NotebookCycleExecutor
from nb_repro.application.resource_resolution import ResourceResolutionService
from nb_repro.application.state_resolution import StateResolutionService

from nb_repro.domain.comparator import ComparisonResult
from nb_repro.domain.exception_classifier import (
    ClassifiedFailure,
    classify_error_output,
    classify_first_failed_cell,
)
from nb_repro.domain.interpreter_selector import (
    CellTransformer,
    ValidationResult,
    select_compatible_interpreter,
)
from nb_repro.domain.manifest_parser import ManifestTextReader
from nb_repro.domain.models import (
    BatchReport,
    CellResult,
    CycleRecord,
    DocumentReport,
    ExecutionStatus,
    Inconsistency,
    InconsistencyCategory,
    KernelExecutionError,
    MatchMethod,
    NotebookDoc,
    NotebookReadError,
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
    integrity_error: str | None = None,
) -> tuple[Inconsistency, ...]:
    if integrity_error is not None:
        return (
            Inconsistency(
                category=InconsistencyCategory.UNKNOWN,
                manifestation="ComparisonIntegrityError",
                evidence={"integrity_error": integrity_error},
                resolution_status=ResolutionStatus.UNRESOLVED,
                cycle_number=cycle_number,
                detail=integrity_error,
            ),
        )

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


def _find_inconsistency_cell_result(
    inconsistency: Inconsistency,
    original_doc: NotebookDoc,
    candidate_doc: NotebookDoc,
    cell_results: tuple[CellResult, ...],
) -> CellResult | None:
    if inconsistency.cell_id is None and inconsistency.cell_index is None:
        return None

    original_cells = [
        (position, cell)
        for position, cell in enumerate(original_doc.cells)
        if (
            inconsistency.cell_id is None
            or cell.id == inconsistency.cell_id
        )
        and (
            inconsistency.cell_index is None
            or cell.index == inconsistency.cell_index
        )
    ]
    if len(original_cells) != 1:
        return None

    original_position, original_cell = original_cells[0]
    tracking_id = original_cell.tracking_id
    if tracking_id is None:
        return None
    if sum(cell.tracking_id == tracking_id for cell in original_doc.cells) != 1:
        return None
    if sum(cell.tracking_id == tracking_id for cell in candidate_doc.cells) != 1:
        return None
    if original_position >= len(cell_results):
        return None

    result = cell_results[original_position]
    if (
        result.cell_id != original_cell.id
        or result.index != original_cell.index
        or result.match_method is not MatchMethod.BY_TRACKING_ID
    ):
        return None
    return result


def _resolve_verified_secondary_state_inconsistencies(
    all_inconsistencies: list[Inconsistency],
    cycles: list[CycleRecord],
    *,
    target_inconsistency: Inconsistency,
    original_doc: NotebookDoc,
    candidate_doc: NotebookDoc,
    candidate_cell_results: tuple[CellResult, ...],
    candidate_order: tuple[int, ...],
    integrity_error: str | None,
) -> tuple[list[Inconsistency], list[CycleRecord]]:
    detection_cycle = target_inconsistency.cycle_number
    if detection_cycle is None or integrity_error is not None:
        return all_inconsistencies, cycles

    updates: dict[int, Inconsistency] = {}
    for inconsistency in all_inconsistencies:
        if (
            inconsistency is target_inconsistency
            or inconsistency.category is not InconsistencyCategory.EXECUTION_STATE
            or inconsistency.cycle_number != detection_cycle
            or inconsistency.resolution_status is not ResolutionStatus.DETECTED
        ):
            continue

        result = _find_inconsistency_cell_result(
            inconsistency,
            original_doc,
            candidate_doc,
            candidate_cell_results,
        )
        if (
            result is None
            or result.status is not ExecutionStatus.MATCHED
            or result.match_method is not MatchMethod.BY_TRACKING_ID
        ):
            continue

        evidence = dict(inconsistency.evidence)
        evidence.update(
            {
                "candidate_order": list(candidate_order),
                "cell_outcome": "matched",
                "verification_match_method": result.match_method.value,
                "verification_reason": "execution_state_resolved",
            }
        )
        updates[id(inconsistency)] = replace(
            inconsistency,
            resolution_status=ResolutionStatus.RESOLVED,
            detail=(
                "Execution state inconsistency resolved and verified after reordering: "
                "the original cell now matches."
            ),
            evidence=evidence,
        )

    if not updates:
        return all_inconsistencies, cycles

    updated_inconsistencies = [
        updates.get(id(item), item) for item in all_inconsistencies
    ]
    updated_cycles: list[CycleRecord] = []
    for cycle in cycles:
        if cycle.cycle_number != detection_cycle or not any(
            id(item) in updates for item in cycle.inconsistencies
        ):
            updated_cycles.append(cycle)
            continue
        updated_cycles.append(
            replace(
                cycle,
                inconsistencies=tuple(
                    updates.get(id(item), item) for item in cycle.inconsistencies
                ),
            )
        )

    return updated_inconsistencies, updated_cycles


class ReproducibilityOrchestrator:
    """Coordinates validation, isolated execution, dependency treatment, comparison, and cleanup."""

    def __init__(
        self,
        fs_port: FileSystemPort,
        env_port: EnvironmentPort,
        kernel_port: KernelPort,
        registry_port: PackageRegistryPort | None = None,
        *,
        cell_transformer: CellTransformer,
        manifest_text_reader: ManifestTextReader,
    ) -> None:
        self._fs_port = fs_port
        self._env_port = env_port
        self._kernel_port = kernel_port
        self._cell_transformer = cell_transformer
        self._notebook_cycle_executor = NotebookCycleExecutor(kernel_port)
        self._resource_resolution_service = ResourceResolutionService(fs_port)
        self._state_resolution_service = StateResolutionService(cell_transformer)
        self._registry_port = registry_port
        self._manifest_constraint_resolver = ManifestConstraintResolver(env_port, manifest_text_reader)
        self._dependency_resolution_service = (
            DependencyResolutionService(
                fs_port, env_port, registry_port, self._manifest_constraint_resolver
            )
            if registry_port is not None
            else None
        )

    def _emit_report(
        self,
        report: DocumentReport,
        output_dir: str | None,
        filename: str = "report.json",
    ) -> None:
        if output_dir is not None:
            self._fs_port.write_report(report, output_dir, filename=filename)

    def _safe_directory_sha256(self, directory: str) -> str:
        try:
            return self._fs_port.compute_directory_sha256(directory)
        except OSError:
            return ""

    def _validate_and_select_interpreter(self, doc: NotebookDoc) -> tuple[ValidationResult, str | None]:
        host_version = self._env_port.get_host_python_version()
        candidates = self._env_port.discover_python_candidates(None)
        validation = select_compatible_interpreter(
            doc,
            available_interpreters=candidates,
            host_version=host_version,
            allow_host_fallback=False,
            cell_transformer=self._cell_transformer,
        )
        return validation, validation.selected_executable

    def _attempt_dependency_treatment(
        self,
        failure: ClassifiedFailure,
        *,
        cycle_number: int,
        workdir: str,
        notebook_path: str,
        venv_python: str,
        config: RuntimeConfig,
        attempted_modules: set[str],
        temp_dirs: list[str],
        project_root: str | None = None,
        manifest_search_result: ManifestSearchResult | None = None,
    ) -> tuple[bool, Inconsistency, str | None]:
        """Coordinate one dependency attempt with the resolution service."""
        top_module = failure.top_module or ""
        if top_module in attempted_modules:
            inconsistency = failure.to_inconsistency(
                cycle_number=cycle_number,
                resolution_status=ResolutionStatus.UNRESOLVED,
                detail=f"Repeated dependency failure for module {top_module!r}; skipping retry.",
                extra_evidence={"decision": "skipped_repeated_attempt"},
            )
            return False, inconsistency, None
        attempted_modules.add(top_module)

        assert self._dependency_resolution_service is not None
        result = self._dependency_resolution_service.resolve_and_install(
            top_module=top_module,
            missing_module=failure.missing_module or top_module,
            optional_package_hint=failure.optional_package_hint,
            workdir=workdir,
            notebook_path=notebook_path,
            venv_python=venv_python,
            network_timeout=config.network_timeout,
            temp_dirs=temp_dirs,
            project_root=project_root,
            manifest_search_result=manifest_search_result,
        )
        inconsistency = failure.to_inconsistency(
            cycle_number=cycle_number,
            resolution_status=result.resolution_status,
            detail=result.detail,
            extra_evidence=result.evidence,
        )
        return result.installed, inconsistency, result.installed_spec

    def verify_notebook(
        self,
        notebook_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
        report_filename: str = "report.json",
        project_root: str | None = None,
        environment_file: str | None = None,
    ) -> DocumentReport:
        """Execute the reproducibility verification and Increment 2 dependency state machine."""
        manifest_search_result = self._manifest_constraint_resolver.find_project_manifest_root(
            notebook_path, project_root, environment_file
        )
        validation = manifest_search_result.explicit_root_validation
        if validation is not None and validation.status is ExplicitProjectRootStatus.INVALID:
            raise ValueError(validation.detail)
        doc_started_at = _utc_now_iso()
        doc_deadline = time.monotonic() + config.doc_timeout
        project_source = manifest_search_result.root
        if project_source is None:
            source_dir = str(Path(notebook_path).parent)
            notebook_relative_dir = Path(".")
        else:
            source_dir = str(project_source)
            notebook_relative_dir = Path(notebook_path).resolve().parent.relative_to(project_source)

        initial_sha256 = self._safe_directory_sha256(source_dir)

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
            final_sha256 = self._safe_directory_sha256(source_dir)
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
            final_sha256 = self._safe_directory_sha256(source_dir)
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
            final_sha256 = self._safe_directory_sha256(source_dir)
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
        attempted_orders: set[tuple[str, ...]] = set()
        pending_dependency: tuple[ClassifiedFailure, Inconsistency] | None = None
        pending_resource: tuple[ClassifiedFailure, Inconsistency, str] | None = None
        pending_resource_doc: NotebookDoc | None = None
        pending_state: (
            tuple[
                ClassifiedFailure,
                Inconsistency,
                tuple[int, ...],
                frozenset[tuple[str | None, int]],
            ]
            | None
        ) = None
        pending_state_doc: NotebookDoc | None = None
        last_comparison: ComparisonResult | None = None
        cleaned_dirs: set[str] = set()
        unsafe_temp_dirs: set[str] = set()
        venv_dir: str | None = None
        venv_python: str | None = None
        max_diagnostic_cycles = 1 + config.max_retries
        provisioning_error: str | None = None
        cleanup_failures = 0
        kernel_shutdown_failures: list[str] = []
        kernel_shutdown_recovered = False

        try:
            for attempt in range(1, max_diagnostic_cycles + 2):

                # Allow one additional cycle only to verify a successfully
                # installed dependency.
                if (
                    attempt > max_diagnostic_cycles
                    and pending_dependency is None
                    and pending_resource is None
                    and pending_state is None
                ):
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

                copy_root = self._fs_port.create_isolated_copy(source_dir)
                temp_dirs.append(copy_root)
                workdir = (
                    copy_root if notebook_relative_dir == Path(".")
                    else str(Path(copy_root) / notebook_relative_dir)
                )

                if venv_dir is None or venv_python is None:
                    venv_dir = f"{copy_root}_venv"
                    temp_dirs.append(venv_dir)
                    try:
                        venv_python = self._env_port.create_isolated_venv(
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
                kernel_shutdown_confirmed = False

                try:
                    cycle_doc = pending_resource_doc or pending_state_doc or doc
                    if pending_state_doc is not None:
                        comparison = self._notebook_cycle_executor.execute(
                            doc=cycle_doc,
                            venv_python=venv_python,
                            workdir=workdir,
                            env=clean_env,
                            config=config,
                            doc_deadline=doc_deadline,
                            reference_doc=doc,
                        )
                    else:
                        comparison = self._notebook_cycle_executor.execute(
                            doc=cycle_doc,
                            venv_python=venv_python,
                            workdir=workdir,
                            env=clean_env,
                            config=config,
                            doc_deadline=doc_deadline,
                        )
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

                    if pending_resource is not None:
                        pending_failure, pending_inc, replacement_reference = pending_resource
                        resource_cell_result = next(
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

                        verified_status = ResolutionStatus.UNRESOLVED
                        verification_detail = (
                            "Resource correction could not be verified; the original "
                            "inconsistency remains unresolved."
                        )
                        if resource_cell_result is not None and (
                            resource_cell_result.status is ExecutionStatus.MATCHED
                            or (
                                resource_cell_result.status is ExecutionStatus.MISMATCHED
                                and resource_cell_result.match_method is not MatchMethod.UNMATCHED
                            )
                        ):
                            verified_status = ResolutionStatus.RESOLVED
                            verification_detail = (
                                "Resource correction verified after re-execution: "
                                "the original cell no longer fails."
                            )
                        elif (
                            resource_cell_result is not None
                            and resource_cell_result.status is ExecutionStatus.FAILED
                        ):
                            error_output = next(
                                (
                                    output
                                    for output in resource_cell_result.executed_outputs
                                    if output.output_type == "error"
                                ),
                                None,
                            )
                            if error_output is not None:
                                current_failure = classify_error_output(
                                    error_output.ename,
                                    error_output.evalue,
                                    cell_id=resource_cell_result.cell_id,
                                    cell_index=resource_cell_result.index,
                                )
                                same_missing_resource: bool | None = None
                                if (
                                    current_failure.category is InconsistencyCategory.RESOURCE
                                    and current_failure.missing_resource is not None
                                ):
                                    try:
                                        observed_path = Path(current_failure.missing_resource)
                                        if not observed_path.is_absolute():
                                            observed_path = Path(workdir) / observed_path
                                        expected_path = Path(workdir) / replacement_reference
                                        same_missing_resource = (
                                            observed_path.resolve() == expected_path.resolve()
                                        )
                                    except (OSError, RuntimeError, ValueError):
                                        same_missing_resource = None
                                elif current_failure.category is not InconsistencyCategory.RESOURCE:
                                    same_missing_resource = False

                                if same_missing_resource is True:
                                    verification_detail = (
                                        "Resource correction remains unresolved: the "
                                        "corrected resource path still fails during re-execution."
                                    )
                                elif same_missing_resource is False:
                                    verified_status = ResolutionStatus.RESOLVED
                                    verification_detail = (
                                        "Resource correction verified after re-execution: "
                                        "the original resource access error disappeared."
                                    )

                        updated_resource_inc = replace(
                            pending_inc,
                            resolution_status=verified_status,
                            detail=verification_detail,
                        )
                        all_inconsistencies = [
                            updated_resource_inc if item is pending_inc else item
                            for item in all_inconsistencies
                        ]
                        cycles = [
                            replace(
                                cycle,
                                inconsistencies=tuple(
                                    updated_resource_inc if item is pending_inc else item
                                    for item in cycle.inconsistencies
                                ),
                            )
                            if any(item is pending_inc for item in cycle.inconsistencies)
                            else cycle
                            for cycle in cycles
                        ]
                        pending_resource = None
                        pending_resource_doc = None

                    classified_inconsistency: Inconsistency | None = None

                    if pending_state is not None:
                        (
                            pending_failure,
                            pending_inc,
                            _candidate_order,
                            prev_matched_keys,
                        ) = pending_state
                        state_cell_result = next(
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
                        regressed_cells = [
                            (result.cell_id, result.index)
                            for result in comparison.cell_results
                            if (result.cell_id, result.index) in prev_matched_keys
                            and result.status is not ExecutionStatus.MATCHED
                        ]

                        verified_status = ResolutionStatus.UNRESOLVED
                        verification_detail = (
                            "Cell reordering could not be verified; the execution state "
                            "inconsistency remains unresolved."
                        )
                        extra_state_ev: dict[str, object] = {}

                        if comparison.integrity_error is not None:
                            verification_detail = (
                                "Cell reordering rejected due to comparison integrity error: "
                                f"{comparison.integrity_error}"
                            )
                            extra_state_ev["verification_reason"] = "integrity_error"
                            pending_state_doc = None
                        elif regressed_cells:
                            verification_detail = (
                                "Cell reordering rejected: regression detected in previously "
                                f"matched cell(s) {regressed_cells}."
                            )
                            extra_state_ev["verification_reason"] = "regression_in_matched_cell"
                            extra_state_ev["regressed_cells"] = [list(c) for c in regressed_cells]
                            pending_state_doc = None
                        elif state_cell_result is None:
                            verification_detail = (
                                "Cell reordering rejected: target cell missing from comparison."
                            )
                            extra_state_ev["verification_reason"] = "target_cell_missing"
                            pending_state_doc = None
                        elif state_cell_result.status is ExecutionStatus.FAILED:
                            err_out = next(
                                (
                                    out
                                    for out in state_cell_result.executed_outputs
                                    if out.output_type == "error"
                                ),
                                None,
                            )
                            if err_out is not None:
                                current_failure = classify_error_output(
                                    err_out.ename,
                                    err_out.evalue,
                                    cell_id=state_cell_result.cell_id,
                                    cell_index=state_cell_result.index,
                                )
                                if current_failure.category is not InconsistencyCategory.EXECUTION_STATE:
                                    verified_status = ResolutionStatus.RESOLVED
                                    verification_detail = (
                                        "Execution state inconsistency resolved after reordering: "
                                        f"execution progressed to {current_failure.ename}."
                                    )
                                    extra_state_ev["verification_reason"] = "progressed_to_other_error"
                                    extra_state_ev["cell_outcome"] = "failed_other_category"
                                else:
                                    verification_detail = (
                                        "Execution state inconsistency persists after reordering: "
                                        f"{current_failure.ename}: {current_failure.evalue}"
                                    )
                                    extra_state_ev["verification_reason"] = "execution_state_persists"
                                    pending_state_doc = None
                            else:
                                verification_detail = (
                                    "Execution state inconsistency remains unresolved after "
                                    "reordering: target cell still failed."
                                )
                                extra_state_ev["verification_reason"] = "target_cell_failed"
                                pending_state_doc = None
                        elif (
                            state_cell_result.status is ExecutionStatus.MATCHED
                            or (
                                state_cell_result.status is ExecutionStatus.MISMATCHED
                                and state_cell_result.match_method is not MatchMethod.UNMATCHED
                            )
                        ):
                            verified_status = ResolutionStatus.RESOLVED
                            cell_outcome = (
                                "matched"
                                if state_cell_result.status is ExecutionStatus.MATCHED
                                else "mismatched"
                            )
                            extra_state_ev["verification_reason"] = "execution_state_resolved"
                            extra_state_ev["cell_outcome"] = cell_outcome
                            if cell_outcome == "mismatched":
                                verification_detail = (
                                    "Execution state inconsistency resolved after reordering: "
                                    "the error disappeared, though cell output differs from the "
                                    "original notebook (MISMATCHED)."
                                )
                            else:
                                verification_detail = (
                                    "Execution state inconsistency resolved and verified after "
                                    "reordering: the original cell now matches."
                                )

                        merged_ev = dict(pending_inc.evidence)
                        merged_ev.update(extra_state_ev)
                        updated_state_inc = replace(
                            pending_inc,
                            resolution_status=verified_status,
                            detail=verification_detail,
                            evidence=merged_ev,
                        )
                        all_inconsistencies = [
                            updated_state_inc if item is pending_inc else item
                            for item in all_inconsistencies
                        ]
                        cycles = [
                            replace(
                                cycle,
                                inconsistencies=tuple(
                                    updated_state_inc if item is pending_inc else item
                                    for item in cycle.inconsistencies
                                ),
                            )
                            if any(item is pending_inc for item in cycle.inconsistencies)
                            else cycle
                            for cycle in cycles
                        ]
                        all_inconsistencies, cycles = (
                            _resolve_verified_secondary_state_inconsistencies(
                                all_inconsistencies,
                                cycles,
                                target_inconsistency=pending_inc,
                                original_doc=doc,
                                candidate_doc=cycle_doc,
                                candidate_cell_results=comparison.cell_results,
                                candidate_order=_candidate_order,
                                integrity_error=comparison.integrity_error,
                            )
                        )
                        pending_state = None

                    if comparison.integrity_error is not None:
                        cycle_status = ExecutionStatus.FAILED
                        cycle_err = comparison.integrity_error
                        should_retry_after_cleanup = False
                    elif comparison.exact_match:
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
                                    notebook_path=notebook_path,
                                    venv_python=venv_python,
                                    config=config,
                                    attempted_modules=attempted_modules,
                                    temp_dirs=temp_dirs,
                                    project_root=project_root,
                                    manifest_search_result=manifest_search_result,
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
                        elif (
                            classified_failure is not None
                            and classified_failure.category is InconsistencyCategory.RESOURCE
                        ):
                            resource_cell = next(
                                (
                                    cell for cell in cycle_doc.cells
                                    if cell.index == classified_failure.cell_index
                                ),
                                None,
                            )
                            if (
                                classified_failure.treatable_resource
                                and classified_failure.missing_resource is not None
                                and resource_cell is not None
                            ):
                                resource_result = self._resource_resolution_service.prepare_fix(
                                    cell=resource_cell,
                                    missing_resource=classified_failure.missing_resource,
                                    workdir=workdir,
                                    copy_root=copy_root,
                                )
                                resource_prepared = resource_result.prepared
                                resource_evidence = resource_result.evidence
                                resource_detail = resource_result.detail
                            else:
                                resource_result = None
                                resource_prepared = False
                                resource_evidence = {
                                    "resource_status": "inconclusive",
                                    "decision": "resource_reference_unavailable",
                                    "missing_resource": classified_failure.missing_resource,
                                }
                                resource_detail = classified_failure.reason or classified_failure.evalue

                            classified_inconsistency = classified_failure.to_inconsistency(
                                cycle_number=attempt,
                                resolution_status=ResolutionStatus.UNRESOLVED,
                                detail=resource_detail,
                                extra_evidence=resource_evidence,
                            )
                            if (
                                resource_prepared
                                and resource_result is not None
                                and resource_result.updated_cell is not None
                                and resource_result.replacement_reference is not None
                                and attempt <= max_diagnostic_cycles
                            ):
                                updated_cell = resource_result.updated_cell
                                pending_resource_doc = replace(
                                    cycle_doc,
                                    cells=tuple(
                                        updated_cell
                                        if cell.index == updated_cell.index
                                        and cell.id == updated_cell.id
                                        else cell
                                        for cell in cycle_doc.cells
                                    ),
                                    all_cells=tuple(
                                        updated_cell
                                        if cell.index == updated_cell.index
                                        and cell.id == updated_cell.id
                                        else cell
                                        for cell in cycle_doc.all_cells
                                    ),
                                )
                                pending_resource = (
                                    classified_failure,
                                    classified_inconsistency,
                                    resource_result.replacement_reference,
                                )
                                should_retry_after_cleanup = True
                            else:
                                should_retry_after_cleanup = False
                        elif (
                            classified_failure is not None
                            and classified_failure.category is InconsistencyCategory.EXECUTION_STATE
                        ):
                            state_result = self._state_resolution_service.prepare_reorder(
                                doc=cycle_doc,
                                failure=classified_failure,
                                attempted_orders=attempted_orders,
                            )
                            classified_inconsistency = classified_failure.to_inconsistency(
                                cycle_number=attempt,
                                resolution_status=ResolutionStatus.UNRESOLVED,
                                detail=state_result.detail,
                                extra_evidence=state_result.evidence,
                            )
                            if (
                                state_result.prepared
                                and state_result.candidate_doc is not None
                                and attempt <= max_diagnostic_cycles
                            ):
                                attempted_orders.add(state_result.candidate_signature)
                                prev_matched_keys = frozenset(
                                    (r.cell_id, r.index)
                                    for r in comparison.cell_results
                                    if r.status is ExecutionStatus.MATCHED
                                )
                                pending_state_doc = state_result.candidate_doc
                                pending_state = (
                                    classified_failure,
                                    classified_inconsistency,
                                    state_result.candidate_order,
                                    prev_matched_keys,
                                )
                                should_retry_after_cleanup = True
                            else:
                                pending_state = None
                                pending_state_doc = None
                                should_retry_after_cleanup = False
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
                        integrity_error=comparison.integrity_error,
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
                    pending_state = None
                    pending_state_doc = None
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
                    pending_state = None
                    pending_state_doc = None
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
                        kernel_shutdown_confirmed = True
                    except Exception as first_exc:  # noqa: BLE001
                        try:
                            self._kernel_port.shutdown()
                            kernel_shutdown_confirmed = True
                            kernel_shutdown_recovered = True
                        except Exception as second_exc:  # noqa: BLE001
                            kernel_shutdown_confirmed = False
                            unsafe_temp_dirs.add(copy_root)
                            if venv_dir is not None:
                                unsafe_temp_dirs.add(venv_dir)
                            for exc in (first_exc, second_exc):
                                message = str(exc).strip()
                                kernel_shutdown_failures.append(
                                    message or f"{type(exc).__name__} (empty error message)"
                                )

                if not kernel_shutdown_confirmed:
                    break

                # Clean dirty copy before attempting next cycle (preserving validated venv)
                if copy_root not in cleaned_dirs:
                    cleanup_succeeded = self._fs_port.cleanup_temp_dir(
                        copy_root,
                        delete_retries=config.delete_retries,
                    )
                    if cleanup_succeeded:
                        cleaned_dirs.add(copy_root)
        finally:
            for temp_dir in reversed(temp_dirs):
                if temp_dir not in cleaned_dirs and temp_dir not in unsafe_temp_dirs:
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

        final_sha256 = self._safe_directory_sha256(source_dir)
        notes: list[str] = []
        if cleanup_failures:
            notes.append(
                "One or more temporary directories could not be removed "
                "after all cleanup attempts."
            )
        if unsafe_temp_dirs:
            notes.append(
                "One or more temporary directories were preserved because "
                "kernel termination could not be confirmed."
            )
        if kernel_shutdown_recovered and not kernel_shutdown_failures:
            notes.append("Kernel shutdown recovered on second attempt.")
        if kernel_shutdown_failures:
            unique_shutdown_failures = tuple(dict.fromkeys(kernel_shutdown_failures))
            repeated_failure_count = (
                len(kernel_shutdown_failures) - len(unique_shutdown_failures)
            )
            shutdown_note = "Kernel shutdown failed: " + "; ".join(
                unique_shutdown_failures
            )
            if repeated_failure_count:
                shutdown_note += (
                    f" (same message repeated {repeated_failure_count} "
                    "additional time(s))"
                )
            notes.append(shutdown_note)
        hashes_available = bool(initial_sha256) and bool(final_sha256)
        integrity_ok = hashes_available and final_sha256 == initial_sha256
        if not hashes_available:
            notes.append(
                "Integrity check failed: could not compute directory SHA-256 for integrity verification."
            )
        elif not integrity_ok:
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
            elif unsafe_temp_dirs:
                last_status = ExecutionStatus.FAILED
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
        elif unsafe_temp_dirs:
            final_status = ExecutionStatus.FAILED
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
        elif last_comparison.integrity_error is not None:
            final_status = ExecutionStatus.FAILED
            exact_match = False
            notes.append(
                f"Comparison integrity error: {last_comparison.integrity_error} "
                "(match_rate=0.0 does not indicate output irreproducibility)."
            )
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
        project_root: str | None = None,
        environment_file: str | None = None,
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
                project_root=project_root,
                environment_file=environment_file,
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

        batch_project_root = project_root
        if environment_file is not None:
            searches = tuple(
                self._manifest_constraint_resolver.find_project_manifest_root(
                    path, project_root, environment_file
                )
                for path in notebook_paths
            )
            roots = {search.root for search in searches}
            if len(roots) != 1 or None in roots:
                detail = (
                    "A batch using one --environment-file requires every notebook "
                    "to belong to the same identified project root."
                )
                reports = tuple(
                    DocumentReport(
                        document_path=nb_path,
                        safety_confirmed=safety_confirmed,
                        initial_sha256="",
                        final_sha256="",
                        final_status=ExecutionStatus.FAILED,
                        notes=(detail,),
                        started_at=_utc_now_iso(),
                        finished_at=_utc_now_iso(),
                        effective_config=config,
                    )
                    for nb_path in notebook_paths
                )
                for idx, report in enumerate(reports, start=1):
                    self._emit_report(
                        report,
                        output_dir,
                        filename=f"report_{idx:03d}_{Path(report.document_path).stem}.json",
                    )
                batch = self._build_batch_report(
                    target_path=target_path,
                    safety_confirmed=safety_confirmed,
                    reports=reports,
                    config=config,
                    notes=(detail,),
                    started_at=batch_started_at,
                )
                if output_dir is not None:
                    self._fs_port.write_batch_report(batch, output_dir)
                return batch
            batch_project_root = str(next(iter(roots)))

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
                    project_root=batch_project_root,
                    environment_file=environment_file,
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
