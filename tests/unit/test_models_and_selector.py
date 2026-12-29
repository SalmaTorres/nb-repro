"""Deterministic unit tests for domain models, interpreter selector, and comparator."""

from __future__ import annotations

import ast
import inspect
from dataclasses import FrozenInstanceError

import pytest

from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.domain import (
    comparator,
    dependency_manager,
    exception_classifier,
    interpreter_selector,
    models,
    ports,
)
from nb_repro.domain.comparator import compare_notebooks
from nb_repro.domain.interpreter_selector import (
    select_compatible_interpreter,
    validate_notebook,
)
from nb_repro.domain.models import (
    BatchReport,
    Celda,
    CellOutput,
    CellResult,
    CodeCell,
    CycleRecord,
    DocumentReport,
    ExecutionStatus,
    Inconsistencia,
    Inconsistency,
    InconsistencyCategory,
    MatchMethod,
    Notebook,
    NotebookDoc,
    Reporte,
    ResolutionStatus,
    RuntimeConfig,
    SkipReason,
)


class TestDomainPurityAndModels:
    """Verify domain immutability, defaults, validation, and zero forbidden imports."""

    def test_domain_modules_have_no_forbidden_imports(self) -> None:
        forbidden = {
            "nbformat",
            "jupyter_client",
            "typer",
            "psutil",
            "subprocess",
            "multiprocessing",
            "socket",
            "urllib",
            "http",
            "requests",
            "httpx",
            "os",
            "pathlib",
            "shutil",
            "io",
        }
        for module in (
            models,
            ports,
            interpreter_selector,
            comparator,
            exception_classifier,
            dependency_manager,
        ):
            tree = ast.parse(inspect.getsource(module))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            assert imported.isdisjoint(forbidden), (
                f"{module.__name__} imported forbidden modules: {imported & forbidden}"
            )

    def test_models_are_deeply_immutable(self) -> None:
        out = CellOutput(
            output_type="execute_result",
            data={"text/plain": "42", "nested": {"k": [1, 2]}},
            traceback=["line 1"],
        )
        cell = CodeCell(
            id="c1",
            index=0,
            source="40 + 2",
            execution_count=1,
            outputs=[out],  # type: ignore[arg-type]
        )
        doc = NotebookDoc(
            path="demo.ipynb",
            cells=[cell],  # type: ignore[arg-type]
            metadata={"language_info": {"name": "python", "version": "3.12.1"}},
            sha256="abc123",
        )

        with pytest.raises(FrozenInstanceError):
            out.output_type = "stream"  # type: ignore[misc]
        with pytest.raises(TypeError):
            out.data["text/plain"] = "99"  # type: ignore[index]
        with pytest.raises(TypeError):
            out.data["nested"]["k"] = [3]  # type: ignore[index]
        assert isinstance(out.traceback, tuple)

        with pytest.raises(FrozenInstanceError):
            cell.source = "0"  # type: ignore[misc]
        assert isinstance(cell.outputs, tuple)

        with pytest.raises(FrozenInstanceError):
            doc.path = "other.ipynb"  # type: ignore[misc]
        with pytest.raises(TypeError):
            doc.metadata["language_info"]["version"] = "3.11.0"  # type: ignore[index]
        assert isinstance(doc.cells, tuple)

    def test_runtime_config_defaults_and_validation(self) -> None:
        cfg = RuntimeConfig()
        assert cfg.cell_timeout == 60.0
        assert cfg.doc_timeout == 300.0
        assert cfg.document_timeout == 300.0
        assert cfg.max_retries == 5
        assert cfg.network_timeout == 15.0
        assert cfg.max_workdir_bytes == 500 * 1024 * 1024
        assert cfg.max_workspace_mb == 500.0
        assert cfg.max_output_bytes == 10 * 1024 * 1024
        assert cfg.delete_retries == 3
        assert cfg.rtol == 1e-5
        assert cfg.atol == 1e-8

        with pytest.raises(ValueError):
            RuntimeConfig(cell_timeout=0)
        with pytest.raises(ValueError):
            RuntimeConfig(max_retries=-1)
        with pytest.raises(ValueError):
            RuntimeConfig(rtol=-0.1)
        with pytest.raises(ValueError):
            RuntimeConfig(atol=-1e-9)

    @pytest.mark.parametrize(
        "field", ("cell_timeout", "doc_timeout", "network_timeout", "rtol", "atol")
    )
    @pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
    def test_runtime_config_rejects_nonfinite_timeouts_and_tolerances(
        self, field: str, value: float
    ) -> None:
        with pytest.raises(ValueError, match=field):
            RuntimeConfig(**{field: value})

    @pytest.mark.parametrize(
        ("field", "value"),
        (
            ("cell_timeout", 0.5),
            ("doc_timeout", 1.5),
            ("network_timeout", 2.5),
            ("rtol", 0.0),
            ("atol", 0.0),
        ),
    )
    def test_runtime_config_accepts_finite_timeouts_and_tolerances(
        self, field: str, value: float
    ) -> None:
        assert getattr(RuntimeConfig(**{field: value}), field) == value

    def test_inconsistency_model_and_base_model_serialization(self) -> None:
        assert Notebook is NotebookDoc
        assert Celda is CodeCell
        assert Inconsistencia is Inconsistency
        assert Reporte is DocumentReport

        inc = Inconsistency(
            category=InconsistencyCategory.DEPENDENCY,
            manifestation="ModuleNotFoundError",
            evidence={"module": "pandas", "nested": ["a", "b"]},
            resolution_status=ResolutionStatus.DETECTED,
            cell_id="c1",
            cell_index=0,
            cycle_number=1,
            detail="No module named 'pandas'",
        )
        with pytest.raises(TypeError):
            inc.evidence["module"] = "numpy"  # type: ignore[index]

        inc_roundtrip = Inconsistency.from_dict(inc.to_dict())
        assert inc_roundtrip == inc
        assert '"dependency"' in inc.to_json()

        out = CellOutput(
            output_type="execute_result",
            data={"text/plain": "42"},
            metadata={"isolated": True},
            execution_count=1,
        )
        md_cell = CodeCell(
            id="md-1",
            index=0,
            source="# Heading",
            cell_type="markdown",
            metadata={"tags": ["intro"]},
        )
        code_cell = CodeCell(
            id="c1",
            index=1,
            source="40 + 2",
            execution_count=1,
            outputs=(out,),
            cell_type="code",
            metadata={"scrolled": False},
        )
        doc = NotebookDoc(
            path="demo.ipynb",
            cells=(code_cell,),
            all_cells=(md_cell, code_cell),
            metadata={"language_info": {"name": "python", "version": "3.12.0"}},
            sha256="deadbeef",
        )
        doc_roundtrip = NotebookDoc.from_dict(doc.to_dict())
        assert doc_roundtrip == doc
        assert len(doc_roundtrip.all_cells) == 2
        assert doc_roundtrip.all_cells[0].cell_type == "markdown"

        cfg = RuntimeConfig()
        report = DocumentReport(
            document_path="demo.ipynb",
            safety_confirmed=True,
            initial_sha256="aaa",
            final_sha256="aaa",
            final_status=ExecutionStatus.FAILED,
            total_cells=1,
            failed_cells=1,
            inconsistencies=(inc,),
            effective_config=cfg,
            notebook_sha256="nb_deadbeef",
        )
        report_roundtrip = DocumentReport.from_dict(report.to_dict())
        assert report_roundtrip == report
        assert report_roundtrip.notebook_sha256 == "nb_deadbeef"
        assert report_roundtrip.effective_config == cfg
        assert '"notebook_sha256": "nb_deadbeef"' in report.to_json()

        legacy_payload = report.to_dict()
        legacy_payload.pop("notebook_sha256", None)
        legacy_roundtrip = DocumentReport.from_dict(legacy_payload)
        assert legacy_roundtrip.notebook_sha256 == ""

        legacy_none_payload = dict(legacy_payload, notebook_sha256=None)
        assert DocumentReport.from_dict(legacy_none_payload).notebook_sha256 == ""

        batch = BatchReport(
            target_path="repo",
            safety_confirmed=True,
            total_documents=1,
            matched_documents=0,
            mismatched_documents=0,
            failed_documents=1,
            skipped_documents=0,
            document_reports=(report,),
            effective_config=cfg,
        )
        assert batch.exact_match is False
        assert '"effective_config"' in batch.to_json()

    def test_cycle_record_and_document_report_fields(self) -> None:
        cell_res = CellResult(
            cell_id="c1",
            index=0,
            status=ExecutionStatus.MATCHED,
            matched=True,
            match_method=MatchMethod.BY_ID,
        )
        cycle = CycleRecord(
            cycle_number=1,
            status=ExecutionStatus.MATCHED,
            cell_results=(cell_res,),
            matched_cells=1,
            total_cells=1,
            duration_seconds=0.25,
        )
        assert cycle.match_ratio == 1.0

        report = DocumentReport(
            document_path="sample.ipynb",
            safety_confirmed=True,
            initial_sha256="deadbeef",
            final_sha256="deadbeef",
            final_status=ExecutionStatus.MATCHED,
            total_cells=1,
            matched_cells=1,
            mismatched_cells=0,
            failed_cells=0,
            match_rate=1.0,
            exact_match=True,
            cycles=(cycle,),
        )
        assert report.safety_confirmed is True
        assert report.initial_sha256 == report.final_sha256
        assert report.final_status is ExecutionStatus.MATCHED
        assert report.match_rate == 1.0
        assert report.exact_match is True


class TestInterpreterSelector:
    """Verify pre-validation rules for language, metadata, and Python grammar."""

    def test_cell_transformer_is_propagated_to_grammar_check(self) -> None:
        doc = self._make_doc(
            source="%custom command",
            metadata={"language_info": {"name": "python", "version": "3.12.0"}},
        )
        calls: list[str] = []

        def transform(source: str) -> str:
            calls.append(source)
            return "value = 1"

        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=transform)
        assert result.is_valid is True
        assert calls == ["%custom command"]

    @staticmethod
    def _make_doc(
        source: str = "x = 1\nprint(x)",
        metadata: dict | None = None,
    ) -> NotebookDoc:
        return NotebookDoc(
            path="nb.ipynb",
            cells=(CodeCell(id="c0", index=0, source=source),),
            metadata=metadata if metadata is not None else {},
        )

    def test_valid_python_notebook_same_version(self) -> None:
        doc = self._make_doc(
            source="type Point = tuple[float, float]\np: Point = (1.0, 2.0)",
            metadata={
                "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"},
                "language_info": {"name": "python", "version": "3.12.4"},
            },
        )
        result = validate_notebook(doc, host_version=(3, 12, 4), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is True
        assert result.skip_reason is None
        assert result.detected_python_version == (3, 12, 4)

    def test_host_is_not_silently_selected_for_older_minor_notebook(self) -> None:
        doc = self._make_doc(
            source="values = [i * 2 for i in range(5)]",
            metadata={
                "kernelspec": {"name": "python3", "language": "python"},
                "language_info": {"name": "python", "version": "3.10.12"},
            },
        )
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.INCOMPATIBLE_PYTHON_VERSION
        assert result.detected_python_version == (3, 10, 12)

    def test_valid_notebook_with_only_python3_kernelspec(self) -> None:
        doc = self._make_doc(
            source="a = 2 + 2",
            metadata={"kernelspec": {"name": "python3", "language": "python"}},
        )
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is True
        assert result.skip_reason is None

    @pytest.mark.parametrize(
        "metadata",
        [
            {"language_info": {"name": "R", "version": "4.3.1"}},
            {"kernelspec": {"name": "ir", "language": "R"}},
            {"kernelspec": {"name": "julia-1.10"}},
            {"language_info": {"name": "python", "version": "3.12.0"}, "kernelspec": {"language": "julia", "name": "julia-1.10"}},
        ],
    )
    def test_non_python_language_is_skipped(self, metadata: dict) -> None:
        doc = self._make_doc(source="x <- 1", metadata=metadata)
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.NON_PYTHON_LANGUAGE

    def test_missing_language_metadata_is_skipped(self) -> None:
        doc = self._make_doc(metadata={})
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.MISSING_LANGUAGE_METADATA

    def test_language_info_without_version_and_without_kernelspec_is_skipped(self) -> None:
        doc = self._make_doc(metadata={"language_info": {"name": "python"}})
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.MISSING_LANGUAGE_METADATA

    @pytest.mark.parametrize("bad_version", ["", "invalid", "3", None, 312])
    def test_invalid_version_metadata_is_skipped(self, bad_version: object) -> None:
        doc = self._make_doc(
            metadata={"language_info": {"name": "python", "version": bad_version}},
        )
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.INVALID_VERSION_METADATA

    @pytest.mark.parametrize("notebook_ver", ["2.7.18", "3.13.0", "3.14.0rc1"])
    def test_incompatible_python_version_is_skipped(self, notebook_ver: str) -> None:
        doc = self._make_doc(
            metadata={"language_info": {"name": "python", "version": notebook_ver}},
        )
        result = validate_notebook(doc, host_version=(3, 12, 5), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.INCOMPATIBLE_PYTHON_VERSION

    @pytest.mark.parametrize("kernel_name", ["python2", "python3.14"])
    def test_incompatible_kernelspec_is_skipped(self, kernel_name: str) -> None:
        doc = self._make_doc(
            metadata={
                "kernelspec": {"name": kernel_name, "language": "python"},
                "language_info": {"name": "python", "version": "3.12.0"},
            },
        )
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.INCOMPATIBLE_KERNELSPEC

    def test_python2_syntax_fails_grammar_check(self) -> None:
        doc = self._make_doc(
            source='print "hello python 2"',
            metadata={"language_info": {"name": "python", "version": "3.12.0"}},
        )
        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.SYNTAX_INCOMPATIBLE

    @pytest.mark.parametrize(
        "source",
        [
            "%time x = 1",
            "!echo hello",
            "%%bash\necho hello",
        ],
    )
    def test_ipython_syntax_is_accepted_by_grammar_check(
        self,
        source: str,
    ) -> None:
        doc = self._make_doc(
            source=source,
            metadata={"language_info": {"name": "python", "version": "3.12.0"}},
        )

        result = validate_notebook(doc, host_version=(3, 12, 0), cell_transformer=IPythonCellTransformer())

        assert result.is_valid is True
        assert result.skip_reason is None

    def test_pep695_syntax_rejected_when_host_is_3_11(self) -> None:
        doc = self._make_doc(
            source="type Vector = list[float]",
            metadata={"language_info": {"name": "python", "version": "3.11.8"}},
        )
        result = validate_notebook(doc, host_version=(3, 11, 8), cell_transformer=IPythonCellTransformer())
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.SYNTAX_INCOMPATIBLE

    def test_select_compatible_interpreter_picks_discovered_local_interpreter(self) -> None:
        doc = self._make_doc(
            source="x = 1\nprint(x)",
            metadata={"language_info": {"name": "python", "version": "3.13.0"}},
        )
        result = select_compatible_interpreter(
            doc,
            available_interpreters=[
                ("/usr/bin/python3.12", (3, 12, 4)),
                ("/usr/bin/python3.13", (3, 13, 1)),
            ],
            host_version=(3, 12, 4),
            cell_transformer=IPythonCellTransformer(),
        )
        assert result.is_valid is True
        assert result.selected_executable == "/usr/bin/python3.13"
        assert result.selected_python_version == (3, 13, 1)

    @pytest.mark.parametrize("minor", [6, 7, 8, 9, 10, 11, 13])
    def test_selects_exact_declared_minor(self, minor: int) -> None:
        doc = self._make_doc(
            metadata={"language_info": {"name": "python", "version": f"3.{minor}.4"}},
        )
        result = select_compatible_interpreter(
            doc,
            available_interpreters=[
                (f"python3.{minor + 1}", (3, minor + 1, 0)),
                (f"python3.{minor}", (3, minor, 9)),
            ],
            host_version=(3, 12, 0),
            allow_host_fallback=False,
            cell_transformer=IPythonCellTransformer(),
        )
        assert result.is_valid
        assert result.selected_executable == f"python3.{minor}"

    def test_required_minor_unavailable_does_not_fallback_to_host(self) -> None:
        doc = self._make_doc(
            metadata={"language_info": {"name": "python", "version": "3.8.12"}},
        )
        result = select_compatible_interpreter(
            doc,
            available_interpreters=[("python3.12", (3, 12, 0))],
            host_version=(3, 12, 0),
            allow_host_fallback=False,
            cell_transformer=IPythonCellTransformer(),
        )
        assert result.is_valid is False
        assert result.skip_reason is SkipReason.INCOMPATIBLE_PYTHON_VERSION
        assert result.selected_executable is None
        assert "Notebook requires Python 3.8" in result.detail


class TestExactComparator:
    """Verify cell pairing (by id or index+source) and exact output comparison."""

    def test_exact_match_paired_by_id_even_if_index_changed(self) -> None:
        orig_out = CellOutput(output_type="stream", name="stdout", text="hello\n")
        exec_out = CellOutput(output_type="stream", name="stdout", text="hello\n")
        res_out = CellOutput(output_type="execute_result", data={"text/plain": "42"})

        original = NotebookDoc(
            cells=(
                CodeCell(id="cell-a", index=0, source="print('hello')", outputs=(orig_out,)),
                CodeCell(id="cell-b", index=1, source="40 + 2", outputs=(res_out,)),
            )
        )
        executed = NotebookDoc(
            cells=(
                CodeCell(id="cell-b", index=2, source="40 + 2", outputs=(res_out,)),
                CodeCell(id="cell-a", index=0, source="print('hello')", outputs=(exec_out,)),
            )
        )

        cmp_result = compare_notebooks(original, executed)
        assert cmp_result.exact_match is True
        assert cmp_result.matched_cells == 2
        assert cmp_result.mismatched_cells == 0
        assert cmp_result.failed_cells == 0
        assert cmp_result.match_rate == 1.0
        assert all(r.match_method is MatchMethod.BY_ID for r in cmp_result.cell_results)

    def test_exact_match_paired_by_index_and_source_when_id_missing(self) -> None:
        out = CellOutput(output_type="execute_result", data={"text/plain": "9"})
        original = NotebookDoc(
            cells=(CodeCell(id=None, index=0, source="3 * 3", outputs=(out,)),)
        )
        executed = NotebookDoc(
            cells=(CodeCell(id=None, index=0, source="3 * 3", outputs=(out,)),)
        )

        cmp_result = compare_notebooks(original, executed)
        assert cmp_result.exact_match is True
        assert cmp_result.matched_cells == 1
        assert cmp_result.cell_results[0].match_method is MatchMethod.BY_INDEX_SOURCE

    def test_output_text_mismatch_is_detected(self) -> None:
        original = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="print(1)",
                    outputs=(CellOutput(output_type="stream", name="stdout", text="1\n"),),
                ),
            )
        )
        executed = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="print(1)",
                    outputs=(CellOutput(output_type="stream", name="stdout", text="2\n"),),
                ),
            )
        )

        cmp_result = compare_notebooks(original, executed)
        assert cmp_result.exact_match is False
        assert cmp_result.matched_cells == 0
        assert cmp_result.mismatched_cells == 1
        assert cmp_result.match_rate == 0.0
        assert cmp_result.cell_results[0].status is ExecutionStatus.MISMATCHED
        assert cmp_result.cell_results[0].diff_summary is not None

    def test_mime_data_mismatch_and_unexpected_error(self) -> None:
        original = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="x = 1\nx",
                    outputs=(CellOutput(output_type="execute_result", data={"text/plain": "1"}),),
                ),
                CodeCell(
                    id="c2",
                    index=1,
                    source="1 / 0",
                    outputs=(CellOutput(output_type="execute_result", data={"text/plain": "0"}),),
                ),
            )
        )
        executed = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="x = 1\nx",
                    outputs=(
                        CellOutput(
                            output_type="execute_result",
                            data={"text/plain": "1", "text/html": "<b>1</b>"},
                        ),
                    ),
                ),
                CodeCell(
                    id="c2",
                    index=1,
                    source="1 / 0",
                    outputs=(
                        CellOutput(
                            output_type="error",
                            ename="ZeroDivisionError",
                            evalue="division by zero",
                            traceback=("tb",),
                        ),
                    ),
                ),
            )
        )

        cmp_result = compare_notebooks(original, executed)
        assert cmp_result.exact_match is False
        assert cmp_result.mismatched_cells == 1
        assert cmp_result.failed_cells == 1
        assert cmp_result.cell_results[0].status is ExecutionStatus.MISMATCHED
        assert cmp_result.cell_results[1].status is ExecutionStatus.FAILED
        assert "ZeroDivisionError" in (cmp_result.cell_results[1].error_message or "")

    def test_unmatched_original_cell_when_source_differs_without_id(self) -> None:
        original = NotebookDoc(
            cells=(CodeCell(id=None, index=0, source="a = 1", outputs=()),)
        )
        executed = NotebookDoc(
            cells=(CodeCell(id=None, index=0, source="a = 2", outputs=()),)
        )

        cmp_result = compare_notebooks(original, executed)
        assert cmp_result.exact_match is False
        assert cmp_result.mismatched_cells == 1
        assert cmp_result.cell_results[0].match_method is MatchMethod.UNMATCHED
        assert cmp_result.unmatched_executed_indices == (0,)

    def test_numeric_tolerance_rtol_atol_in_comparator(self) -> None:
        original = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="1.0 / 3.0",
                    outputs=(CellOutput(output_type="execute_result", data={"text/plain": "1.000000"}),),
                ),
            )
        )
        within_tol = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="1.0 / 3.0",
                    outputs=(CellOutput(output_type="execute_result", data={"text/plain": "1.000005"}),),
                ),
            )
        )
        outside_tol = NotebookDoc(
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="1.0 / 3.0",
                    outputs=(CellOutput(output_type="execute_result", data={"text/plain": "1.001"}),),
                ),
            )
        )
        assert compare_notebooks(original, within_tol, rtol=1e-5, atol=1e-8).exact_match is True
        assert compare_notebooks(original, outside_tol, rtol=1e-5, atol=1e-8).exact_match is False
