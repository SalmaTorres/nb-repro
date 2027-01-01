"""Unit tests for tracking_id-based cell pairing rules in compare_notebooks."""

from __future__ import annotations

import pytest

from nb_repro.application.orchestrator import _extract_cycle_inconsistencies
from nb_repro.domain.comparator import compare_notebooks
from nb_repro.domain.models import (
    CellOutput,
    CodeCell,
    ExecutionStatus,
    MatchMethod,
    NotebookDoc,
    ResolutionStatus,
)


def _stream(text: str) -> tuple[CellOutput, ...]:
    return (CellOutput(output_type="stream", name="stdout", text=text),)


def test_unique_tracking_ids_pair_reordered_cells() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="a", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="b", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id="b", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
            CodeCell(id="a", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
        )
    )

    result = compare_notebooks(orig, executed)

    assert result.exact_match
    assert result.matched_cells == 2
    assert [r.match_method for r in result.cell_results] == [
        MatchMethod.BY_TRACKING_ID,
        MatchMethod.BY_TRACKING_ID,
    ]
    assert result.unmatched_executed_indices == ()


def test_cells_without_cell_id_pair_by_tracking_id_even_when_source_and_index_change() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id=None, index=0, source="open('a.csv')", outputs=_stream("ok\n"), tracking_id="t1"),
            CodeCell(id=None, index=1, source="print(2)", outputs=_stream("2\n"), tracking_id="t2"),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id=None, index=1, source="print(2)", outputs=_stream("2\n"), tracking_id="t2"),
            CodeCell(id=None, index=0, source="open('data/a.csv')", outputs=_stream("ok\n"), tracking_id="t1"),
        )
    )

    result = compare_notebooks(orig, executed)

    assert result.exact_match
    assert all(r.match_method is MatchMethod.BY_TRACKING_ID for r in result.cell_results)


def test_same_cell_id_different_tracking_id_does_not_fallback() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="dup", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id="dup", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t2"),
        )
    )

    result = compare_notebooks(orig, executed)

    assert not result.exact_match
    assert result.matched_cells == 0
    assert result.cell_results[0].match_method is MatchMethod.UNMATCHED
    assert result.cell_results[0].status is ExecutionStatus.MISMATCHED
    assert result.unmatched_executed_indices == (0,)


def test_both_without_tracking_id_preserves_legacy_behavior() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="a = 1", outputs=_stream("1\n")),
            CodeCell(id=None, index=1, source="b = 2", outputs=_stream("2\n")),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id=None, index=1, source="b = 2", outputs=_stream("2\n")),
            CodeCell(id="c0", index=0, source="a = 1", outputs=_stream("1\n")),
        )
    )

    result = compare_notebooks(orig, executed)

    assert result.exact_match
    assert [r.match_method for r in result.cell_results] == [
        MatchMethod.BY_ID,
        MatchMethod.BY_INDEX_SOURCE,
    ]


def test_asymmetric_tracking_id_rejects_without_fallback() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id=None),
        )
    )

    result = compare_notebooks(orig, executed)

    assert not result.exact_match
    assert result.integrity_error is not None
    assert result.matched_cells == 0
    assert result.mismatched_cells == 0
    assert result.cell_results[0].match_method is MatchMethod.UNMATCHED
    assert "partial or asymmetric" in (result.cell_results[0].diff_summary or "").lower()
    assert result.unmatched_executed_indices == (0,)


def test_partial_tracking_id_assignment_rejects_without_fallback() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id=None),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
        )
    )

    result = compare_notebooks(orig, executed)

    assert not result.exact_match
    assert result.integrity_error is not None
    assert result.matched_cells == 0
    assert result.mismatched_cells == 0
    assert all(r.match_method is MatchMethod.UNMATCHED for r in result.cell_results)
    assert all("partial or asymmetric" in (r.diff_summary or "").lower() for r in result.cell_results)


def test_duplicate_tracking_ids_in_original_or_executed_reject_without_fallback() -> None:
    dup_doc = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="dup"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="dup"),
        )
    )
    valid_doc = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
        )
    )

    res_orig_dup = compare_notebooks(dup_doc, valid_doc)
    res_exec_dup = compare_notebooks(valid_doc, dup_doc)

    for res in (res_orig_dup, res_exec_dup):
        assert not res.exact_match
        assert res.integrity_error is not None
        assert res.matched_cells == 0
        assert res.mismatched_cells == 0
        assert all(r.match_method is MatchMethod.UNMATCHED for r in res.cell_results)
        assert all("duplicate tracking_id" in (r.diff_summary or "").lower() for r in res.cell_results)


def test_unmatched_cells_with_tracking_id_are_reported() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c2", index=5, source="z = 3", outputs=_stream("3\n"), tracking_id="t3"),
        )
    )

    result = compare_notebooks(orig, executed)

    assert not result.exact_match
    assert result.integrity_error is None
    assert result.matched_cells == 1
    assert result.mismatched_cells == 1
    assert result.cell_results[0].match_method is MatchMethod.BY_TRACKING_ID
    assert result.cell_results[1].match_method is MatchMethod.UNMATCHED
    assert result.unmatched_executed_indices == (5,)


def test_real_output_mismatch_has_no_integrity_error() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="print(1)", outputs=_stream("1\n"), tracking_id="t1"),
        )
    )
    executed = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="print(1)", outputs=_stream("2\n"), tracking_id="t1"),
        )
    )

    result = compare_notebooks(orig, executed)

    assert not result.exact_match
    assert result.integrity_error is None
    assert result.mismatched_cells == 1
    assert result.cell_results[0].match_method is MatchMethod.BY_TRACKING_ID
    assert result.cell_results[0].status is ExecutionStatus.MISMATCHED

    incs = _extract_cycle_inconsistencies(
        result.cell_results, cycle_number=1, integrity_error=result.integrity_error
    )
    assert len(incs) == 1
    assert incs[0].manifestation == "OutputMismatch"


def test_integrity_error_emits_comparison_integrity_error_not_output_mismatch() -> None:
    orig = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
        )
    )
    dup_exec = NotebookDoc(
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="dup"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="dup"),
        )
    )

    result = compare_notebooks(orig, dup_exec)
    incs = _extract_cycle_inconsistencies(
        result.cell_results, cycle_number=1, integrity_error=result.integrity_error
    )

    assert len(incs) == 1
    assert incs[0].manifestation == "ComparisonIntegrityError"
    assert incs[0].resolution_status is ResolutionStatus.UNRESOLVED
    assert incs[0].evidence["integrity_error"] == result.integrity_error
    assert all(i.manifestation != "OutputMismatch" for i in incs)


def test_orchestrator_report_preserves_integrity_error_without_output_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nb_repro.application import notebook_cycle
    from nb_repro.application.orchestrator import ReproducibilityOrchestrator
    from nb_repro.domain.models import RuntimeConfig

    doc = NotebookDoc(
        path="demo.ipynb",
        cells=(
            CodeCell(id="c0", index=0, source="x = 1", outputs=_stream("1\n"), tracking_id="t1"),
            CodeCell(id="c1", index=1, source="y = 2", outputs=_stream("2\n"), tracking_id="t2"),
        ),
        metadata={"language_info": {"name": "python", "version": "3.12.0"}},
    )

    class _FakeFs:
        def is_directory(self, path: str) -> bool:
            return False

        def compute_directory_sha256(self, directory: str) -> str:
            return "sha_ok"

        def read_notebook(self, path: str) -> NotebookDoc:
            return doc

        def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
            return 100

        def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
            return "tmp_copy"

        def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
            return True

    class _FakeEnv:
        def get_host_python_version(self) -> tuple[int, int, int]:
            return (3, 12, 0)

        def discover_python_candidates(self, target_version=None, *, deadline=None):
            return (("py312", (3, 12, 0)),)

        def create_isolated_venv(
            self,
            venv_dir: str,
            python_executable=None,
            network_timeout=15.0,
            *,
            deadline=None,
        ) -> str:
            return "venv_py"

        def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
            return {}

    class _FakeKernel:
        def start(self, **kwargs) -> None:
            return None

        def execute_cell(self, cell: CodeCell, cell_timeout: float, max_output_bytes: int) -> CodeCell:
            return cell

        def shutdown(self) -> None:
            return None

    class _FakeReader:
        def read_text(self, path: str) -> str:
            return ""

    orig_compare = notebook_cycle.compare_notebooks

    def _dup_compare(original: NotebookDoc, executed: NotebookDoc, *, rtol: float, atol: float):
        dup_exec = NotebookDoc(
            path=executed.path,
            cells=tuple(
                CodeCell(
                    id=c.id,
                    index=c.index,
                    source=c.source,
                    outputs=c.outputs,
                    tracking_id="dup",
                )
                for c in executed.cells
            ),
        )
        return orig_compare(original, dup_exec, rtol=rtol, atol=atol)

    monkeypatch.setattr(notebook_cycle, "compare_notebooks", _dup_compare)

    orch = ReproducibilityOrchestrator(
        fs_port=_FakeFs(),
        env_port=_FakeEnv(),
        kernel_port=_FakeKernel(),
        cell_transformer=lambda s: s,
        manifest_text_reader=_FakeReader(),
    )
    report = orch.verify_notebook(
        "demo.ipynb",
        config=RuntimeConfig(cell_timeout=5.0, doc_timeout=30.0),
        safety_confirmed=True,
    )

    assert report.final_status is ExecutionStatus.FAILED
    assert not report.exact_match
    assert report.mismatched_cells == 0
    assert any(i.manifestation == "ComparisonIntegrityError" for i in report.inconsistencies)
    assert all(i.manifestation != "OutputMismatch" for i in report.inconsistencies)
    assert any("Comparison integrity error:" in note for note in report.notes)
    assert any("does not indicate output irreproducibility" in note for note in report.notes)
