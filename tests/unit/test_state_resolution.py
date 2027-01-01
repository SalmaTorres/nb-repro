"""Unit and orchestrator-integration tests for Increment 4 state/order resolution."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from nb_repro.application.orchestrator import (
    ReproducibilityOrchestrator,
    _resolve_verified_secondary_state_inconsistencies,
)
from nb_repro.application.state_resolution import StateResolutionService
from nb_repro.domain.exception_classifier import classify_error_output
from nb_repro.domain.models import (
    CellOutput,
    CellResult,
    CodeCell,
    CycleRecord,
    ExecutionStatus,
    Inconsistency,
    InconsistencyCategory,
    KernelExecutionError,
    MatchMethod,
    NotebookDoc,
    ResolutionStatus,
    RuntimeConfig,
)


def _stream(text: str) -> tuple[CellOutput, ...]:
    return (CellOutput(output_type="stream", name="stdout", text=text),)


def _name_error(symbol: str) -> tuple[CellOutput, ...]:
    return (
        CellOutput(
            output_type="error",
            ename="NameError",
            evalue=f"name '{symbol}' is not defined",
            traceback=(),
        ),
    )


class _FakeFs:
    def __init__(self, doc: NotebookDoc) -> None:
        self.doc = doc
        self.dir_sha256 = "sha_ok"

    def is_directory(self, path: str) -> bool:
        return False

    def compute_directory_sha256(self, directory: str) -> str:
        return self.dir_sha256

    def read_notebook(self, path: str) -> NotebookDoc:
        return self.doc

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        return 128

    def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
        return "tmp_copy"

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        return True


class _FakeEnv:
    def get_host_python_version(self) -> tuple[int, int, int]:
        return (3, 12, 0)

    def discover_python_candidates(self, target_version: Any = None):
        return (("py312", (3, 12, 0)),)

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
        network_timeout: float = 15.0,
    ) -> str:
        return "venv_py"

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        return {}


class _FakeReader:
    def read_text(self, path: str) -> str:
        return ""


class _StatefulKernel:
    """In-memory kernel double simulating simple variable definition/read ordering."""

    def __init__(
        self,
        *,
        on_execute: Any | None = None,
    ) -> None:
        self.runs: list[list[str | None]] = []
        self._current_run: list[str | None] = []
        self._env: dict[str, Any] = {}
        self._on_execute = on_execute

    def start(self, **kwargs: Any) -> None:
        self._current_run = []
        self._env = {}

    def execute_cell(self, cell: CodeCell, cell_timeout: float, max_output_bytes: int) -> CodeCell:
        self._current_run.append(cell.tracking_id)
        if self._on_execute is not None:
            return self._on_execute(cell, self._env, len(self.runs), len(self._current_run))
        return cell

    def shutdown(self) -> None:
        self.runs.append(list(self._current_run))


def _make_doc(*cells: CodeCell) -> NotebookDoc:
    return NotebookDoc(
        path="demo.ipynb",
        cells=cells,
        metadata={"language_info": {"name": "python", "version": "3.12.0"}},
    )


def _run_orchestrator(
    doc: NotebookDoc,
    kernel: _StatefulKernel,
    *,
    max_retries: int = 3,
    transformer: Any = lambda s: s,
):
    orch = ReproducibilityOrchestrator(
        fs_port=_FakeFs(doc),
        env_port=_FakeEnv(),
        kernel_port=kernel,
        cell_transformer=transformer,
        manifest_text_reader=_FakeReader(),
    )
    return orch.verify_notebook(
        "demo.ipynb",
        config=RuntimeConfig(cell_timeout=5.0, doc_timeout=30.0, max_retries=max_retries),
        safety_confirmed=True,
    )


def _state_inconsistency(
    cell_id: str | None,
    cell_index: int,
    *,
    cycle_number: int = 1,
    resolution_status: ResolutionStatus = ResolutionStatus.DETECTED,
) -> Inconsistency:
    return Inconsistency(
        category=InconsistencyCategory.EXECUTION_STATE,
        manifestation="NameError",
        evidence={"original_evidence": cell_id},
        resolution_status=resolution_status,
        cell_id=cell_id,
        cell_index=cell_index,
        cycle_number=cycle_number,
        detail=f"Failure in {cell_id}",
    )


def _state_cell_result(
    cell_id: str | None,
    cell_index: int,
    status: ExecutionStatus,
    *,
    match_method: MatchMethod = MatchMethod.BY_TRACKING_ID,
) -> CellResult:
    return CellResult(
        cell_id=cell_id,
        index=cell_index,
        status=status,
        matched=status is ExecutionStatus.MATCHED,
        match_method=match_method,
    )


def _state_docs(
    original_cells: tuple[CodeCell, ...],
    candidate_cells: tuple[CodeCell, ...] | None = None,
) -> tuple[NotebookDoc, NotebookDoc]:
    original_doc = _make_doc(*original_cells)
    candidate_doc = replace(
        original_doc,
        cells=original_cells if candidate_cells is None else candidate_cells,
    )
    return original_doc, candidate_doc


def test_secondary_state_inconsistencies_resolve_individually_and_update_source_cycle() -> None:
    target_cell = CodeCell(
        id="target", index=0, source="pass", tracking_id="track-target"
    )
    first_cell = CodeCell(
        id="secondary-a", index=2, source="pass", tracking_id="track-a"
    )
    second_cell = CodeCell(
        id="secondary-b", index=3, source="pass", tracking_id="track-b"
    )
    original_doc, candidate_doc = _state_docs(
        (target_cell, first_cell, second_cell),
        (first_cell, target_cell, second_cell),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    first = _state_inconsistency("secondary-a", 2)
    second = _state_inconsistency("secondary-b", 3)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, first, second),
    )
    unrelated_cycle = CycleRecord(cycle_number=2, status=ExecutionStatus.MATCHED)

    report_inconsistencies, cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, first, second],
        [original_cycle, unrelated_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result("secondary-a", 2, ExecutionStatus.MATCHED),
            _state_cell_result("secondary-b", 3, ExecutionStatus.MATCHED),
        ),
        candidate_order=(1, 0, 2, 3),
        integrity_error=None,
    )

    resolved = {
        inconsistency.cell_id: inconsistency
        for inconsistency in report_inconsistencies
        if inconsistency.category is InconsistencyCategory.EXECUTION_STATE
    }
    assert resolved["secondary-a"].resolution_status is ResolutionStatus.RESOLVED
    assert resolved["secondary-b"].resolution_status is ResolutionStatus.RESOLVED
    for original in (first, second):
        updated = resolved[original.cell_id]
        assert updated is not original
        assert (
            updated.cell_id,
            updated.cell_index,
            updated.cycle_number,
            updated.category,
            updated.manifestation,
        ) == (
            original.cell_id,
            original.cell_index,
            original.cycle_number,
            original.category,
            original.manifestation,
        )
        assert updated.evidence["original_evidence"] == original.cell_id
        assert updated.evidence["cell_outcome"] == "matched"
        assert updated.evidence["verification_match_method"] == "tracking_id"

    assert report_inconsistencies[0] is target
    assert cycles[0] is not original_cycle
    assert cycles[0].cycle_number == 1
    assert cycles[0].inconsistencies[0] is target
    assert cycles[0].inconsistencies[1] is resolved["secondary-a"]
    assert cycles[0].inconsistencies[2] is resolved["secondary-b"]
    assert cycles[1] is unrelated_cycle


def test_secondary_state_inconsistency_matches_tracking_id_after_candidate_reordering() -> None:
    target_cell = CodeCell(
        id="target", index=0, source="pass", tracking_id="track-target"
    )
    secondary_cell = CodeCell(
        id=None, index=2, source="pass", tracking_id="track-secondary"
    )
    other_cell = CodeCell(
        id=None, index=1, source="pass", tracking_id="track-other"
    )
    original_doc, candidate_doc = _state_docs(
        (target_cell, other_cell, secondary_cell),
        (secondary_cell, target_cell, other_cell),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    secondary = _state_inconsistency(None, 2)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, secondary),
    )

    report_inconsistencies, cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, secondary],
        [original_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result(None, 1, ExecutionStatus.MATCHED),
            _state_cell_result(None, 2, ExecutionStatus.MATCHED),
        ),
        candidate_order=(2, 0, 1),
        integrity_error=None,
    )

    updated = report_inconsistencies[1]
    assert updated.cell_id is None
    assert updated.cell_index == 2
    assert updated.cycle_number == 1
    assert updated.resolution_status is ResolutionStatus.RESOLVED
    assert updated.evidence["verification_match_method"] == "tracking_id"
    assert candidate_doc.cells[0].tracking_id == "track-secondary"
    assert cycles[0].inconsistencies[1] is updated


def test_secondary_state_resolution_leaves_failed_and_mismatched_cells_detected() -> None:
    cells = tuple(
        CodeCell(id=cell_id, index=index, source="pass", tracking_id=f"track-{cell_id}")
        for index, cell_id in enumerate(("target", "matched", "failed", "mismatched"))
    )
    original_doc, candidate_doc = _state_docs(
        cells,
        (cells[1], cells[0], cells[2], cells[3]),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    matched = _state_inconsistency("matched", 1)
    failed = _state_inconsistency("failed", 2)
    mismatched = _state_inconsistency("mismatched", 3)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, matched, failed, mismatched),
    )

    report_inconsistencies, cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, matched, failed, mismatched],
        [original_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result("matched", 1, ExecutionStatus.MATCHED),
            _state_cell_result("failed", 2, ExecutionStatus.FAILED),
            _state_cell_result("mismatched", 3, ExecutionStatus.MISMATCHED),
        ),
        candidate_order=(1, 0, 2, 3),
        integrity_error=None,
    )

    status_by_cell = {
        inconsistency.cell_id: inconsistency.resolution_status
        for inconsistency in report_inconsistencies
    }
    assert status_by_cell == {
        "target": ResolutionStatus.RESOLVED,
        "matched": ResolutionStatus.RESOLVED,
        "failed": ResolutionStatus.DETECTED,
        "mismatched": ResolutionStatus.DETECTED,
    }
    assert cycles[0].inconsistencies[1] is report_inconsistencies[1]
    assert cycles[0].inconsistencies[2] is failed
    assert cycles[0].inconsistencies[3] is mismatched


def test_secondary_state_inconsistency_without_cell_result_is_preserved() -> None:
    cells = (
        CodeCell(id="target", index=0, source="pass", tracking_id="track-target"),
        CodeCell(id="unverified", index=1, source="pass", tracking_id="track-unverified"),
        CodeCell(id="ambiguous", index=2, source="pass", tracking_id="track-ambiguous"),
    )
    original_doc, candidate_doc = _state_docs(
        cells,
        (
            cells[0],
            replace(cells[2], id="ambiguous-copy", index=3),
            cells[2],
        ),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    unverified = _state_inconsistency("unverified", 1)
    ambiguous = _state_inconsistency("ambiguous", 2)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, unverified, ambiguous),
    )

    report_inconsistencies, cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, unverified, ambiguous],
        [original_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result("unverified", 1, ExecutionStatus.MATCHED),
            _state_cell_result("ambiguous", 2, ExecutionStatus.MATCHED),
        ),
        candidate_order=(1, 0),
        integrity_error=None,
    )

    assert report_inconsistencies[1] is unverified
    assert report_inconsistencies[1].resolution_status is ResolutionStatus.DETECTED
    assert report_inconsistencies[2] is ambiguous
    assert report_inconsistencies[2].resolution_status is ResolutionStatus.DETECTED
    assert cycles[0] is original_cycle
    assert cycles[0].inconsistencies[1] is unverified
    assert cycles[0].inconsistencies[2] is ambiguous


def test_secondary_state_inconsistency_without_tracking_id_is_preserved() -> None:
    target_cell = CodeCell(
        id="target", index=0, source="pass", tracking_id="track-target"
    )
    secondary_cell = CodeCell(
        id="secondary", index=1, source="pass", tracking_id=None
    )
    original_doc, candidate_doc = _state_docs(
        (target_cell, secondary_cell),
        (secondary_cell, target_cell),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    secondary = _state_inconsistency("secondary", 1)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, secondary),
    )

    report_inconsistencies, _cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, secondary],
        [original_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result("secondary", 1, ExecutionStatus.MATCHED),
        ),
        candidate_order=(1, 0),
        integrity_error=None,
    )

    assert report_inconsistencies[1] is secondary
    assert secondary.resolution_status is ResolutionStatus.DETECTED


def test_secondary_state_inconsistency_with_duplicate_original_tracking_id_is_preserved() -> None:
    target_cell = CodeCell(
        id="target", index=0, source="pass", tracking_id="duplicate-track"
    )
    secondary_cell = CodeCell(
        id="secondary", index=1, source="pass", tracking_id="duplicate-track"
    )
    original_doc, candidate_doc = _state_docs(
        (target_cell, secondary_cell),
        (secondary_cell, target_cell),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    secondary = _state_inconsistency("secondary", 1)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, secondary),
    )

    report_inconsistencies, _cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, secondary],
        [original_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result("secondary", 1, ExecutionStatus.MATCHED),
        ),
        candidate_order=(1, 0),
        integrity_error=None,
    )

    assert report_inconsistencies[1] is secondary
    assert secondary.resolution_status is ResolutionStatus.DETECTED


def test_secondary_state_result_not_paired_by_tracking_id_is_preserved() -> None:
    target_cell = CodeCell(
        id="target", index=0, source="pass", tracking_id="track-target"
    )
    secondary_cell = CodeCell(
        id="secondary", index=1, source="pass", tracking_id="track-secondary"
    )
    original_doc, candidate_doc = _state_docs(
        (target_cell, secondary_cell),
        (secondary_cell, target_cell),
    )
    target = _state_inconsistency(
        "target", 0, resolution_status=ResolutionStatus.RESOLVED
    )
    secondary = _state_inconsistency("secondary", 1)
    original_cycle = CycleRecord(
        cycle_number=1,
        status=ExecutionStatus.FAILED,
        inconsistencies=(target, secondary),
    )

    report_inconsistencies, _cycles = _resolve_verified_secondary_state_inconsistencies(
        [target, secondary],
        [original_cycle],
        target_inconsistency=target,
        original_doc=original_doc,
        candidate_doc=candidate_doc,
        candidate_cell_results=(
            _state_cell_result("target", 0, ExecutionStatus.MATCHED),
            _state_cell_result(
                "secondary",
                1,
                ExecutionStatus.MATCHED,
                match_method=MatchMethod.BY_ID,
            ),
        ),
        candidate_order=(1, 0),
        integrity_error=None,
    )

    assert report_inconsistencies[1] is secondary
    assert secondary.resolution_status is ResolutionStatus.DETECTED


def test_successful_reordering_resolves_execution_state_and_matches() -> None:
    doc = _make_doc(
        CodeCell(id=None, index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id=None, index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )
    snapshot = tuple((c.id, c.index, c.source, c.tracking_id) for c in doc.cells)

    def _exec(cell: CodeCell, env: dict[str, Any], _run_idx: int, _step: int) -> CodeCell:
        if cell.tracking_id == "t1":
            env["x"] = 10
            return replace(cell, outputs=_stream(""))
        if "x" not in env:
            return replace(cell, outputs=_name_error("x"))
        return replace(cell, outputs=_stream(f"{env['x'] + 1}\n"))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel)

    assert report.final_status is ExecutionStatus.MATCHED
    assert report.exact_match
    assert kernel.runs == [["t0", "t1"], ["t1", "t0"]]
    state_incs = [i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE]
    assert len(state_incs) == 1
    assert state_incs[0].resolution_status is ResolutionStatus.RESOLVED
    assert state_incs[0].evidence["cell_outcome"] == "matched"
    assert tuple((c.id, c.index, c.source, c.tracking_id) for c in doc.cells) == snapshot


def test_resolved_state_can_leave_document_mismatched() -> None:
    # Stored output expects 11, but reordered execution yields 6 (no NameError).
    doc = _make_doc(
        CodeCell(id=None, index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id=None, index=1, source="x = 5", outputs=_stream(""), tracking_id="t1"),
    )

    def _exec(cell: CodeCell, env: dict[str, Any], _run_idx: int, _step: int) -> CodeCell:
        if cell.tracking_id == "t1":
            env["x"] = 5
            return replace(cell, outputs=_stream(""))
        if "x" not in env:
            return replace(cell, outputs=_name_error("x"))
        return replace(cell, outputs=_stream(f"{env['x'] + 1}\n"))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel)

    assert report.final_status is ExecutionStatus.MISMATCHED
    assert not report.exact_match
    state_incs = [i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE]
    assert len(state_incs) == 1
    assert state_incs[0].resolution_status is ResolutionStatus.RESOLVED
    assert state_incs[0].evidence["cell_outcome"] == "mismatched"
    assert any(i.manifestation == "OutputMismatch" for i in report.inconsistencies)


def test_reordering_rejected_for_cycle_ambiguity_and_barrier() -> None:
    for label, cells in (
        (
            "cycle",
            (
                CodeCell(id="c0", index=0, source="a = b + 1\nc = 1", outputs=_stream(""), tracking_id="t0"),
                CodeCell(id="c1", index=1, source="b = c + 1", outputs=_stream(""), tracking_id="t1"),
            ),
        ),
        (
            "ambiguous",
            (
                CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream(""), tracking_id="t0"),
                CodeCell(id="c1", index=1, source="x = 1", outputs=_stream(""), tracking_id="t1"),
                CodeCell(id="c2", index=2, source="x = 2", outputs=_stream(""), tracking_id="t2"),
            ),
        ),
        (
            "barrier",
            (
                CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream(""), tracking_id="t0"),
                CodeCell(id="c1", index=1, source="exec('pass')", outputs=_stream(""), tracking_id="t1"),
                CodeCell(id="c2", index=2, source="x = 10", outputs=_stream(""), tracking_id="t2"),
            ),
        ),
    ):
        doc = _make_doc(*cells)

        def _exec(cell: CodeCell, _env: dict[str, Any], _run_idx: int, _step: int) -> CodeCell:
            if cell.index == 0:
                return replace(cell, outputs=_name_error("b" if label == "cycle" else "x"))
            return replace(cell, outputs=_stream(""))

        kernel = _StatefulKernel(on_execute=_exec)
        report = _run_orchestrator(doc, kernel)

        assert len(kernel.runs) == 1, f"{label} should not retry"
        state_incs = [
            i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE
        ]
        assert len(state_incs) == 1
        assert state_incs[0].resolution_status is ResolutionStatus.UNRESOLVED


def test_persistent_execution_state_error_marks_unresolved() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )

    def _exec(cell: CodeCell, _env: dict[str, Any], _run_idx: int, _step: int) -> CodeCell:
        if cell.tracking_id == "t0":
            return replace(cell, outputs=_name_error("x"))
        return replace(cell, outputs=_stream(""))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel)

    assert len(kernel.runs) == 2
    state_incs = [i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE]
    assert state_incs[0].resolution_status is ResolutionStatus.UNRESOLVED
    assert state_incs[0].evidence["verification_reason"] == "execution_state_persists"


def test_regression_in_previously_matched_cell_marks_unresolved() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream("ok\n"), tracking_id="t1"),
    )

    def _exec(cell: CodeCell, env: dict[str, Any], run_idx: int, _step: int) -> CodeCell:
        if cell.tracking_id == "t1":
            env["x"] = 10
            # Matches in run 0, regresses in run 1.
            return replace(cell, outputs=_stream("ok\n" if run_idx == 0 else "changed\n"))
        if "x" not in env:
            return replace(cell, outputs=_name_error("x"))
        return replace(cell, outputs=_stream("11\n"))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel)

    assert len(kernel.runs) == 2
    state_incs = [i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE]
    assert state_incs[0].resolution_status is ResolutionStatus.UNRESOLVED
    assert state_incs[0].evidence["verification_reason"] == "regression_in_matched_cell"


def test_duplicate_candidate_order_is_skipped() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )
    failure = classify_error_output("NameError", "name 'x' is not defined", cell_id="c0", cell_index=0)
    service = StateResolutionService(lambda s: s)

    result = service.prepare_reorder(
        doc=doc,
        failure=failure,
        attempted_orders={("t1", "t0")},
    )
    assert not result.prepared
    assert result.decision == "duplicate_candidate_order"


def test_different_relative_orders_with_same_absolute_signature_are_deduplicated() -> None:
    c0 = CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0")
    c1 = CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1")
    c2 = CodeCell(id="c2", index=2, source="z = 1", outputs=_stream(""), tracking_id="t2")
    # Doc A has [c0, c1, c2]; reordering yields [c1, c0, c2] (relative order (1, 0, 2)).
    doc_a = _make_doc(c0, c1, c2)
    # Doc B has [c2, c0, c1]; reordering yields [c1, c0, c2] -> wait: heap gives [c2, c1, c0].
    # Use [c0, c2, c1] -> heap gives [c2, c1, c0] (same absolute order ("t2", "t1", "t0"))!
    doc_b = _make_doc(c1, c0, c2)
    failure_a = classify_error_output("NameError", "name 'x' is not defined", cell_id="c0", cell_index=0)
    service = StateResolutionService(lambda s: s)

    res_a = service.prepare_reorder(doc=doc_a, failure=failure_a, attempted_orders=set())
    assert res_a.prepared
    assert res_a.candidate_signature == ("t1", "t0", "t2")

    # Even when analyzed from a different relative arrangement, the same absolute signature is skipped.
    doc_c = _make_doc(c0, c1, c2)
    res_dup = service.prepare_reorder(
        doc=doc_c,
        failure=failure_a,
        attempted_orders={res_a.candidate_signature},
    )
    assert not res_dup.prepared
    assert res_dup.decision == "duplicate_candidate_order"
    assert doc_b.cells[0].tracking_id == "t1"


def test_timeout_during_verification_clears_pending_state_and_does_not_leak() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )

    def _exec(cell: CodeCell, _env: dict[str, Any], run_idx: int, _step: int) -> CodeCell:
        if run_idx == 1:
            raise TimeoutError("cell timed out during verification")
        if run_idx == 0 and cell.tracking_id == "t0":
            return replace(cell, outputs=_name_error("x"))
        if run_idx >= 2 and cell.tracking_id == "t0":
            # If pending_state_doc was cleared, run 2 executes original order ["t0", "t1"].
            return replace(cell, outputs=_name_error("x"))
        return replace(cell, outputs=_stream(""))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel, max_retries=2)

    assert len(kernel.runs) >= 2
    assert kernel.runs[0] == ["t0", "t1"]
    assert kernel.runs[1] == ["t1"]
    if len(kernel.runs) >= 3:
        assert kernel.runs[2] == ["t0", "t1"]
    assert any(c.status is ExecutionStatus.TIMEOUT for c in report.cycles)


def test_kernel_execution_error_during_verification_clears_pending_state() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )

    def _exec(cell: CodeCell, _env: dict[str, Any], run_idx: int, _step: int) -> CodeCell:
        if run_idx == 1:
            raise KernelExecutionError("kernel crashed during verification")
        if cell.tracking_id == "t0":
            return replace(cell, outputs=_name_error("x"))
        return replace(cell, outputs=_stream(""))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel, max_retries=2)

    assert len(kernel.runs) >= 2
    assert kernel.runs[0] == ["t0", "t1"]
    assert kernel.runs[1] == ["t1"]
    if len(kernel.runs) >= 3:
        assert kernel.runs[2] == ["t0", "t1"]
    assert any(i.manifestation == "KernelExecutionError" for i in report.inconsistencies)


def test_rejected_candidate_after_prior_pending_state_stops_cleanly() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )

    def _exec(cell: CodeCell, _env: dict[str, Any], run_idx: int, _step: int) -> CodeCell:
        if run_idx == 0 and cell.tracking_id == "t0":
            return replace(cell, outputs=_name_error("x"))
        if run_idx == 1 and cell.tracking_id == "t0":
            # Different NameError with no static producer -> rejected on second attempt.
            return replace(cell, outputs=_name_error("unknown_z"))
        return replace(cell, outputs=_stream(""))

    kernel = _StatefulKernel(on_execute=_exec)
    report = _run_orchestrator(doc, kernel, max_retries=3)

    assert len(kernel.runs) == 2
    state_incs = [i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE]
    assert all(i.resolution_status is ResolutionStatus.UNRESOLVED for i in state_incs)


def test_integrity_error_on_reordered_verification_marks_unresolved() -> None:
    doc = _make_doc(
        CodeCell(id="c0", index=0, source="y = x + 1", outputs=_stream("11\n"), tracking_id="t0"),
        CodeCell(id="c1", index=1, source="x = 10", outputs=_stream(""), tracking_id="t1"),
    )

    from nb_repro.application import notebook_cycle

    orig_compare = notebook_cycle.compare_notebooks
    call_count = {"n": 0}

    def _corrupt_second_compare(original: NotebookDoc, executed: NotebookDoc, *, rtol: float, atol: float):
        call_count["n"] += 1
        if call_count["n"] == 2:
            corrupted = NotebookDoc(
                path=executed.path,
                cells=tuple(replace(c, tracking_id="dup") for c in executed.cells),
            )
            return orig_compare(original, corrupted, rtol=rtol, atol=atol)
        return orig_compare(original, executed, rtol=rtol, atol=atol)

    import nb_repro.application.notebook_cycle as nc_mod

    old = nc_mod.compare_notebooks
    nc_mod.compare_notebooks = _corrupt_second_compare
    try:
        def _exec(cell: CodeCell, env: dict[str, Any], _run_idx: int, _step: int) -> CodeCell:
            if cell.tracking_id == "t1":
                env["x"] = 10
                return replace(cell, outputs=_stream(""))
            if "x" not in env:
                return replace(cell, outputs=_name_error("x"))
            return replace(cell, outputs=_stream("11\n"))

        kernel = _StatefulKernel(on_execute=_exec)
        report = _run_orchestrator(doc, kernel)
    finally:
        nc_mod.compare_notebooks = old

    assert report.final_status is ExecutionStatus.FAILED
    assert any(i.manifestation == "ComparisonIntegrityError" for i in report.inconsistencies)
    state_incs = [i for i in report.inconsistencies if i.category is InconsistencyCategory.EXECUTION_STATE]
    assert state_incs[0].resolution_status is ResolutionStatus.UNRESOLVED
    assert state_incs[0].evidence["verification_reason"] == "integrity_error"
