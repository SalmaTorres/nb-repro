"""Pure domain output comparator for notebook reproducibility.

Pairs original and executed cells by cell id first, falling back to (index, source),
and compares CellOutput sequences using exact comparison with configurable rtol/atol
for scalar numeric text representations.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass

from nb_repro.domain.models import (
    CellOutput,
    CellResult,
    CodeCell,
    ExecutionStatus,
    MatchMethod,
    NotebookDoc,
)


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Aggregated result of comparing an original notebook against an executed one."""

    cell_results: tuple[CellResult, ...]
    total_cells: int
    matched_cells: int
    mismatched_cells: int
    failed_cells: int
    match_rate: float
    exact_match: bool
    unmatched_executed_indices: tuple[int, ...] = ()
    integrity_error: str | None = None


def _try_parse_finite_float(raw: object) -> float | None:
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _text_values_match(expected: str | None, actual: str | None, rtol: float, atol: float) -> bool:
    if expected == actual:
        return True
    exp_num = _try_parse_finite_float(expected)
    act_num = _try_parse_finite_float(actual)
    if exp_num is not None and act_num is not None:
        return math.isclose(exp_num, act_num, rel_tol=rtol, abs_tol=atol)
    return False


def _outputs_equal(
    expected: CellOutput,
    actual: CellOutput,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> tuple[bool, str | None]:
    if expected.output_type != actual.output_type:
        return False, (
            f"output_type mismatch: expected {expected.output_type!r}, "
            f"got {actual.output_type!r}"
        )
    if expected.name != actual.name:
        return False, f"stream name mismatch: expected {expected.name!r}, got {actual.name!r}"
    if not _text_values_match(expected.text, actual.text, rtol=rtol, atol=atol):
        return False, "text output mismatch"
    if expected.data != actual.data:
        expected_keys = set(expected.data.keys())
        actual_keys = set(actual.data.keys())
        if expected_keys != actual_keys:
            return False, (
                f"data MIME keys mismatch: expected {sorted(expected_keys)}, "
                f"got {sorted(actual_keys)}"
            )
        differing: list[str] = []
        for k in sorted(expected_keys):
            exp_val = expected.data[k]
            act_val = actual.data[k]
            if exp_val == act_val:
                continue
            if k == "text/plain" and _text_values_match(
                exp_val if isinstance(exp_val, str) else None,
                act_val if isinstance(act_val, str) else None,
                rtol=rtol,
                atol=atol,
            ):
                continue
            differing.append(k)
        if differing:
            return False, f"data content mismatch on MIME keys {differing}"
    if expected.ename != actual.ename:
        return False, f"ename mismatch: expected {expected.ename!r}, got {actual.ename!r}"
    if expected.evalue != actual.evalue:
        return False, f"evalue mismatch: expected {expected.evalue!r}, got {actual.evalue!r}"
    if expected.traceback != actual.traceback:
        return False, "traceback mismatch"
    return True, None


def _compare_cell_outputs(
    original_outputs: tuple[CellOutput, ...],
    executed_outputs: tuple[CellOutput, ...],
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> tuple[bool, str | None]:
    if len(original_outputs) != len(executed_outputs):
        return False, (
            f"Output count mismatch: expected {len(original_outputs)}, "
            f"got {len(executed_outputs)}"
        )
    for out_idx, (orig_out, exec_out) in enumerate(zip(original_outputs, executed_outputs)):
        equal, reason = _outputs_equal(orig_out, exec_out, rtol=rtol, atol=atol)
        if not equal:
            return False, f"Output[{out_idx}] {reason}"
    return True, None


def _has_error_output(outputs: tuple[CellOutput, ...]) -> bool:
    return any(output.output_type == "error" for output in outputs)


def _pair_executed_cell(
    orig_cell: CodeCell,
    executed_cells: tuple[CodeCell, ...],
    by_id: dict[str, deque[int]],
    by_index_source: dict[tuple[int, str], deque[int]],
    used_exec_positions: set[int],
) -> tuple[CodeCell | None, MatchMethod]:
    if orig_cell.id:
        candidates = by_id.get(orig_cell.id)
        if candidates:
            while candidates:
                pos = candidates.popleft()
                if pos not in used_exec_positions:
                    used_exec_positions.add(pos)
                    return executed_cells[pos], MatchMethod.BY_ID

    key = (orig_cell.index, orig_cell.source)
    fallback_candidates = by_index_source.get(key)
    if fallback_candidates:
        while fallback_candidates:
            pos = fallback_candidates.popleft()
            if pos not in used_exec_positions:
                used_exec_positions.add(pos)
                return executed_cells[pos], MatchMethod.BY_INDEX_SOURCE

    return None, MatchMethod.UNMATCHED


def _inspect_tracking_ids(cells: tuple[CodeCell, ...]) -> tuple[bool, bool, bool]:
    """Return ``(any_present, all_present, has_duplicates)`` for a cell sequence."""
    present = [cell.tracking_id for cell in cells if cell.tracking_id is not None]
    any_present = bool(present)
    all_present = len(present) == len(cells)
    has_duplicates = len(set(present)) != len(present)
    return any_present, all_present, has_duplicates


def _integrity_error_result(
    original_cells: tuple[CodeCell, ...],
    executed_cells: tuple[CodeCell, ...],
    reason: str,
) -> ComparisonResult:
    """Return an explicit non-matching ComparisonResult without silent fallback."""
    results = tuple(
        CellResult(
            cell_id=orig_cell.id,
            index=orig_cell.index,
            status=ExecutionStatus.MISMATCHED,
            matched=False,
            match_method=MatchMethod.UNMATCHED,
            original_outputs=orig_cell.outputs,
            executed_outputs=(),
            diff_summary=reason,
        )
        for orig_cell in original_cells
    )
    total = len(original_cells)
    return ComparisonResult(
        cell_results=results,
        total_cells=total,
        matched_cells=0,
        mismatched_cells=0,
        failed_cells=0,
        match_rate=0.0,
        exact_match=False,
        unmatched_executed_indices=tuple(cell.index for cell in executed_cells),
        integrity_error=reason,
    )


def compare_notebooks(
    original: NotebookDoc,
    executed: NotebookDoc,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> ComparisonResult:
    """Compare outputs of original and executed notebooks cell-by-cell."""
    original_cells = original.cells
    executed_cells = executed.cells

    orig_any, orig_all, orig_dup = _inspect_tracking_ids(original_cells)
    exec_any, exec_all, exec_dup = _inspect_tracking_ids(executed_cells)

    use_tracking_id = False
    if orig_dup or exec_dup:
        return _integrity_error_result(
            original_cells,
            executed_cells,
            "Tracking ID integrity error: duplicate tracking_id detected; "
            "pairing rejected without fallback.",
        )

    if orig_any or exec_any:
        orig_invalid = bool(original_cells) and not orig_all
        exec_invalid = bool(executed_cells) and not exec_all
        asymmetric = (
            bool(original_cells) and bool(executed_cells) and (orig_any != exec_any)
        )
        if orig_invalid or exec_invalid or asymmetric:
            return _integrity_error_result(
                original_cells,
                executed_cells,
                "Tracking ID integrity error: partial or asymmetric tracking_id assignment; "
                "pairing rejected without fallback.",
            )
        use_tracking_id = True

    by_tracking_id: dict[str, int] = {}
    by_id: dict[str, deque[int]] = defaultdict(deque)
    by_index_source: dict[tuple[int, str], deque[int]] = defaultdict(deque)

    for pos, exec_cell in enumerate(executed_cells):
        if use_tracking_id and exec_cell.tracking_id is not None:
            by_tracking_id[exec_cell.tracking_id] = pos
        else:
            if exec_cell.id:
                by_id[exec_cell.id].append(pos)
            by_index_source[(exec_cell.index, exec_cell.source)].append(pos)

    used_exec_positions: set[int] = set()
    results: list[CellResult] = []
    matched_count = 0
    mismatched_count = 0
    failed_count = 0

    for orig_cell in original_cells:
        if use_tracking_id:
            pos = (
                by_tracking_id.get(orig_cell.tracking_id)
                if orig_cell.tracking_id is not None
                else None
            )
            if pos is not None and pos not in used_exec_positions:
                used_exec_positions.add(pos)
                exec_cell, method = executed_cells[pos], MatchMethod.BY_TRACKING_ID
            else:
                exec_cell, method = None, MatchMethod.UNMATCHED
            unmatched_msg = "No matching executed cell found by tracking_id."
        else:
            exec_cell, method = _pair_executed_cell(
                orig_cell=orig_cell,
                executed_cells=executed_cells,
                by_id=by_id,
                by_index_source=by_index_source,
                used_exec_positions=used_exec_positions,
            )
            unmatched_msg = "No matching executed cell found by id or (index, source)."

        if exec_cell is None:
            mismatched_count += 1
            results.append(
                CellResult(
                    cell_id=orig_cell.id,
                    index=orig_cell.index,
                    status=ExecutionStatus.MISMATCHED,
                    matched=False,
                    match_method=MatchMethod.UNMATCHED,
                    original_outputs=orig_cell.outputs,
                    executed_outputs=(),
                    diff_summary=unmatched_msg,
                )
            )
            continue

        outputs_match, diff_summary = _compare_cell_outputs(
            orig_cell.outputs,
            exec_cell.outputs,
            rtol=rtol,
            atol=atol,
        )

        if outputs_match:
            matched_count += 1
            status = ExecutionStatus.MATCHED
            error_msg = None
        elif _has_error_output(exec_cell.outputs) and not _has_error_output(orig_cell.outputs):
            failed_count += 1
            status = ExecutionStatus.FAILED
            err_out = next(o for o in exec_cell.outputs if o.output_type == "error")
            error_msg = f"{err_out.ename or 'Error'}: {err_out.evalue or ''}".strip(": ")
        else:
            mismatched_count += 1
            status = ExecutionStatus.MISMATCHED
            error_msg = None

        results.append(
            CellResult(
                cell_id=orig_cell.id,
                index=orig_cell.index,
                status=status,
                matched=outputs_match,
                match_method=method,
                original_outputs=orig_cell.outputs,
                executed_outputs=exec_cell.outputs,
                execution_count=exec_cell.execution_count,
                error_message=error_msg,
                diff_summary=diff_summary,
            )
        )

    unmatched_exec = tuple(
        executed_cells[pos].index
        for pos in range(len(executed_cells))
        if pos not in used_exec_positions
    )

    total = len(original.cells)
    if total == 0:
        match_rate = 1.0 if not unmatched_exec else 0.0
    else:
        match_rate = matched_count / total

    exact_match = (matched_count == total) and (len(unmatched_exec) == 0)

    return ComparisonResult(
        cell_results=tuple(results),
        total_cells=total,
        matched_cells=matched_count,
        mismatched_cells=mismatched_count,
        failed_cells=failed_count,
        match_rate=match_rate,
        exact_match=exact_match,
        unmatched_executed_indices=unmatched_exec,
    )
