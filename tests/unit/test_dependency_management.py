"""Unit tests for Increment 2 dependency classification, mapping, wheel selection, and orchestration."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.adapters.secondary.manifest_text_reader import UTF8ManifestTextReader
from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.application.dependency_resolution import DependencyResolutionService
from nb_repro.application.manifest_constraint_resolver import (
    ExplicitProjectRootStatus,
    ManifestConstraintResolver,
)

TEST_NOTEBOOK_PATH = str(Path(__file__).resolve().parents[2] / "nb.ipynb")
from nb_repro.adapters.secondary import pypi_adapter
from nb_repro.adapters.secondary.pypi_adapter import PyPIRegistryAdapter
from nb_repro.domain.dependency_manager import (
    evaluate_module_origin,
    is_module_provided_by_wheel,
    select_compatible_wheel,
)
from nb_repro.domain.exception_classifier import (
    classify_error_output,
    classify_first_failed_cell,
)
from nb_repro.domain.models import (
    CellOutput,
    CellResult,
    CodeCell,
    DocumentReport,
    ExecutionStatus,
    KernelExecutionError,
    InconsistencyCategory,
    InvalidRegistryMetadataError,
    NotebookDoc,
    RegistryLookupError,
    ResolutionStatus,
    RuntimeConfig,
)
from nb_repro.domain.manifest_parser import ConstraintStatus


class TestExceptionClassifier:
    """Verify precise classification of ModuleNotFoundError, ImportError, and deferred errors."""

    def test_module_not_found_extracts_top_and_full_module(self) -> None:
        res = classify_error_output(
            "ModuleNotFoundError",
            "\x1b[31mNo module named 'sklearn.ensemble'\x1b[0m",
            cell_id="c1",
            cell_index=2,
        )
        assert res.category is InconsistencyCategory.DEPENDENCY
        assert res.treatable_dependency is True
        assert res.missing_module == "sklearn.ensemble"
        assert res.top_module == "sklearn"

    def test_module_not_a_package_is_not_treated_as_installable(self) -> None:
        res = classify_error_output(
            "ModuleNotFoundError",
            "No module named 'foo.bar'; 'foo' is not a package",
        )
        assert res.category is InconsistencyCategory.DEPENDENCY
        assert res.treatable_dependency is False
        assert res.reason == "module_not_a_package"

    @pytest.mark.parametrize(
        "evalue",
        [
            "cannot import name 'OldSymbol' from 'pkg' (/venv/pkg/__init__.py)",
            "cannot import name 'x' from partially initialized module 'mod' (most likely due to a circular import)",
            "attempted relative import with no known parent package",
            "DLL load failed while importing _multiarray_umath: The specified module could not be found.",
            "libGL.so.1: cannot open shared object file: No such file or directory",
            "some custom binary load failure",
        ],
    )
    def test_non_installable_import_errors_are_rejected(self, evalue: str) -> None:
        res = classify_error_output("ImportError", evalue)
        assert res.category is InconsistencyCategory.DEPENDENCY
        assert res.treatable_dependency is False
        assert res.reason == "non_installable_import_error"

    def test_import_error_no_module_and_optional_dep_are_treatable(self) -> None:
        r1 = classify_error_output("ImportError", "No module named 'bs4'")
        assert r1.treatable_dependency is True
        assert r1.top_module == "bs4"

        r2 = classify_error_output(
            "ImportError",
            "Missing optional dependency 'openpyxl'. Use pip or conda to install openpyxl.",
        )
        assert r2.treatable_dependency is True
        assert r2.optional_package_hint == "openpyxl"

    def test_resource_state_and_preexisting_matching_errors(self) -> None:
        assert classify_error_output("FileNotFoundError", "x.csv").category is InconsistencyCategory.RESOURCE
        assert classify_error_output("NameError", "name 'x' is not defined").category is InconsistencyCategory.EXECUTION_STATE
        assert classify_error_output("ZeroDivisionError", "division by zero").category is InconsistencyCategory.UNKNOWN

        preexisting = CellResult(
            cell_id="c0",
            index=0,
            status=ExecutionStatus.MATCHED,
            matched=True,
            executed_outputs=(CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'x'"),),
        )
        assert classify_first_failed_cell((preexisting,)) is None


def _make_test_wheel_file(version: str, requires_python: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "filename": f"pkg-{version}-py3-none-any.whl",
        "packagetype": "bdist_wheel",
        "url": f"https://example.test/pkg-{version}.whl",
        "digests": {"sha256": "a" * 64},
    }
    if requires_python is not None:
        record["requires_python"] = requires_python
    return record


class TestDependencyMappingAndWheelSelection:
    """Verify stdlib/local filtering, curated mapping, ambiguity rejection, and PEP 440 selection."""

    def test_stdlib_and_local_modules_are_rejected(self) -> None:
        stdlib = frozenset({"json", "sys", "pathlib"})
        d_std = evaluate_module_origin("json", stdlib_modules=stdlib, has_local_module=False)
        assert d_std.is_external_candidate is False
        assert d_std.reason == "standard_library_module"

        d_loc = evaluate_module_origin("my_helper", stdlib_modules=stdlib, has_local_module=True)
        assert d_loc.is_external_candidate is False
        assert d_loc.reason == "local_module_not_installable"

    @pytest.mark.parametrize(
        ("mod", "expected_pkg"),
        [
            ("yaml", "PyYAML"),
            ("sklearn", "scikit-learn"),
            ("cv2", "opencv-python"),
            ("PIL", "Pillow"),
            ("bs4", "beautifulsoup4"),
        ],
    )
    def test_curated_mapping_divergent_names(self, mod: str, expected_pkg: str) -> None:
        decision = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset(),
            has_local_module=False,
        )
        assert decision.is_external_candidate is True
        assert decision.candidate_packages == (expected_pkg,)
        assert decision.mapping_source == "curated_catalog"

    @pytest.mark.parametrize("mod", ["google", "mpl_toolkits", "azure", "zope", "jaraco", "backports", "ruamel", "sphinxcontrib"])
    def test_ambiguous_mapping_is_rejected(self, mod: str) -> None:
        decision = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset(),
            has_local_module=False,
        )
        assert decision.is_external_candidate is False
        assert decision.is_ambiguous is True
        assert decision.reason == "ambiguous_import_mapping"

    @pytest.mark.parametrize("mod", ["distutils", "imp"])
    def test_retired_stdlib_modules_are_rejected_without_pypi(self, mod: str) -> None:
        # On Python 3.12+, removed stdlib modules are not in stdlib_modules -> PEP 632 rejection
        decision_312 = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset({"json", "sys"}),
            has_local_module=False,
            target_python_version=(3, 12, 0),
        )
        assert decision_312.is_external_candidate is False
        assert decision_312.is_ambiguous is False
        assert decision_312.reason == "retired_stdlib_module_python_incompatibility"

        # On older Python where it still exists in stdlib_modules, stdlib check applies first
        decision_38 = evaluate_module_origin(
            mod,
            stdlib_modules=frozenset({"json", "sys", mod}),
            has_local_module=False,
            target_python_version=(3, 8, 10),
        )
        assert decision_38.is_external_candidate is False
        assert decision_38.reason == "standard_library_module"

    def test_optional_dependency_hint_matches_curated_package_module_in_record(self) -> None:
        decision = evaluate_module_origin(
            "beautifulsoup4",
            stdlib_modules=frozenset(),
            has_local_module=False,
            optional_package_hint="beautifulsoup4",
        )
        assert is_module_provided_by_wheel(decision, frozenset({"bs4"})) is True
        assert is_module_provided_by_wheel(decision, frozenset({"unrelated"})) is False

    def test_optional_dependency_hint_does_not_match_distribution_name_as_module(self) -> None:
        decision = evaluate_module_origin(
            "example_package",
            stdlib_modules=frozenset(),
            has_local_module=False,
            optional_package_hint="example-package",
        )
        assert is_module_provided_by_wheel(
            decision, frozenset({"example_package"})
        ) is True
        assert is_module_provided_by_wheel(
            decision, frozenset({"example-package"})
        ) is False

    def test_select_compatible_wheel_filters_yanked_sdist_python_req_and_tags(self) -> None:
        metadata = {
            "info": {"name": "PyYAML", "requires_python": ">=3.8"},
            "releases": {
                "6.0.0": [
                    {
                        "filename": "PyYAML-6.0.0.tar.gz",
                        "packagetype": "sdist",
                        "url": "https://example.test/PyYAML-6.0.0.tar.gz",
                        "digests": {"sha256": "a" * 64},
                        "yanked": False,
                    },
                    {
                        "filename": "PyYAML-6.0.0-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.0-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "b" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    },
                ],
                "6.0.2": [
                    {
                        "filename": "PyYAML-6.0.2-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.2-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "c" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    },
                    {
                        "filename": "PyYAML-6.0.2-py3-none-any.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.2-py3-none-any.whl",
                        "digests": {"sha256": "d" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    },
                ],
                "6.0.3": [
                    {
                        "filename": "PyYAML-6.0.3-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-6.0.3-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "e" * 64},
                        "requires_python": ">=3.8",
                        "yanked": True,  # Yanked must be skipped
                    }
                ],
                "7.0.0": [
                    {
                        "filename": "PyYAML-7.0.0-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-7.0.0-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "f" * 64},
                        "requires_python": ">=3.14",  # Incompatible Python
                        "yanked": False,
                    }
                ],
                "8.0.0a1": [
                    {
                        "filename": "PyYAML-8.0.0a1-cp312-cp312-win_amd64.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/PyYAML-8.0.0a1-cp312-cp312-win_amd64.whl",
                        "digests": {"sha256": "1" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    }
                ],
            },
        }
        tags = ("cp312-cp312-win_amd64", "py3-none-any")
        res = select_compatible_wheel(
            metadata,
            package_name="PyYAML",
            target_python_version=(3, 12, 0),
            supported_tags=tags,
        )
        assert res.selected is not None
        assert res.selected.version == "6.0.2"
        assert res.selected.filename == "PyYAML-6.0.2-cp312-cp312-win_amd64.whl"
        assert res.selected.tag_rank == 0

        # Linux tags reject win_amd64 wheel, falling back to py3-none-any
        linux_res = select_compatible_wheel(
            metadata,
            package_name="PyYAML",
            target_python_version=(3, 12, 0),
            supported_tags=("cp312-cp312-manylinux_2_17_x86_64", "py3-none-any"),
        )
        assert linux_res.selected is not None
        assert linux_res.selected.filename == "PyYAML-6.0.2-py3-none-any.whl"

        # Incompatible interpreter tags yield no candidate
        no_match = select_compatible_wheel(
            {"info": {"name": "pkg"}, "releases": {"1.0.0": [{"filename": "pkg-1.0.0-cp311-cp311-win_amd64.whl", "packagetype": "bdist_wheel", "url": "https://example.test/x.whl", "digests": {"sha256": "a" * 64}}]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("cp312-cp312-win_amd64", "py3-none-any"),
        )
        assert no_match.selected is None
        assert no_match.reason == "no_compatible_wheel"

    def test_select_compatible_wheel_applies_optional_version_constraint(self) -> None:
        metadata = {
            "info": {"name": "pkg"},
            "releases": {
                "1.0.0": [_make_test_wheel_file("1.0.0")],
                "1.5.0": [_make_test_wheel_file("1.5.0")],
                "2.0.0": [_make_test_wheel_file("2.0.0")],
            },
        }
        selected = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
            version_specifier=">=1.2,<2",
        )
        assert selected.selected is not None
        assert selected.selected.version == "1.5.0"

        unavailable = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
            version_specifier=">2.0,<3",
        )
        assert unavailable.selected is None
        assert unavailable.reason == "no_version_satisfies_constraint"

        unrestricted = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
        )
        assert unrestricted.selected is not None
        assert unrestricted.selected.version == "2.0.0"

    def test_version_constraint_does_not_override_python_tags_yanked_or_hash_checks(self) -> None:
        base = _make_test_wheel_file("1.5.0", requires_python=">=3.13")
        result = select_compatible_wheel(
            {"releases": {"1.5.0": [base]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
            version_specifier="==1.5.0",
        )
        assert result.selected is None
        assert result.reason == "incompatible_python_version"

        wrong_tags = dict(base, filename="pkg-1.5.0-cp311-cp311-win_amd64.whl", requires_python=">=3.8")
        result = select_compatible_wheel(
            {"releases": {"1.5.0": [wrong_tags]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
            version_specifier="==1.5.0",
        )
        assert result.selected is None
        assert result.reason == "no_compatible_wheel"

        yanked = dict(base, requires_python=">=3.8", yanked=True)
        result = select_compatible_wheel(
            {"releases": {"1.5.0": [yanked]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
            version_specifier="==1.5.0",
        )
        assert result.selected is None

        bad_hash = dict(base, requires_python=">=3.8", digests={"sha256": "bad"})
        result = select_compatible_wheel(
            {"releases": {"1.5.0": [bad_hash]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("py3-none-any",),
            version_specifier="==1.5.0",
        )
        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    def test_old_release_uses_its_file_metadata_not_latest_requires_python(self) -> None:
        metadata = {
            "info": {"name": "pkg", "version": "2.0.0", "requires_python": ">=3.9"},
            "releases": {
                "1.0.0": [_make_test_wheel_file("1.0.0")],
                "2.0.0": [_make_test_wheel_file("2.0.0", ">=3.9")],
            },
        }

        result = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 6, 15),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.version == "1.0.0"
        assert result.selected.requires_python is None

    def test_requires_python_is_evaluated_per_release(self) -> None:
        metadata = {
            "info": {"name": "pkg", "version": "2.0.0", "requires_python": ">=3.9"},
            "releases": {
                "1.0.0": [_make_test_wheel_file("1.0.0", ">=3.6")],
                "2.0.0": [_make_test_wheel_file("2.0.0", ">=3.9")],
            },
        }

        result = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.version == "1.0.0"

    def test_matching_info_requires_python_allows_target_python(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0", "requires_python": ">=3.6"},
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.requires_python == ">=3.6"

    def test_matching_info_requires_python_rejects_target_python(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0", "requires_python": ">=3.9"},
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is None
        assert result.reason == "incompatible_python_version"

    def test_matching_info_requires_python_fills_empty_wheel_field(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0", "requires_python": ">=3.6"},
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0", "")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.requires_python == ">=3.6"

    def test_matching_info_with_invalid_requires_python_rejects_wheel(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {
                    "name": "pkg",
                    "version": "1.0.0",
                    "requires_python": ">=not-a-version",
                },
                "releases": {"1.0.0": [_make_test_wheel_file("1.0.0")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 18),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    @pytest.mark.parametrize("requires_python", [None, ""])
    def test_wheel_without_requires_python_uses_compatible_tags(
        self, requires_python: str | None
    ) -> None:
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [_make_test_wheel_file("1.0.0", requires_python)]}},
            package_name="pkg",
            target_python_version=(3, 6, 15),
            supported_tags=("py3-none-any",),
        )

        assert result.selected is not None
        assert result.selected.requires_python is None

    def test_wheel_filename_version_must_match_release(self) -> None:
        bad = _make_test_wheel_file("1.0.0")
        bad["filename"] = "pkg-2.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [bad]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    def test_invalid_wheel_does_not_block_valid_wheel_in_same_release(self) -> None:
        invalid = _make_test_wheel_file("1.0.0")
        invalid["filename"] = "pkg-2.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [invalid, _make_test_wheel_file("1.0.0")]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is not None
        assert result.selected.version == "1.0.0"

    def test_invalid_release_does_not_block_valid_wheel_in_another_release(self) -> None:
        invalid = _make_test_wheel_file("1.0.0")
        invalid["filename"] = "pkg-9.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [invalid], "2.0.0": [_make_test_wheel_file("2.0.0")]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is not None
        assert result.selected.version == "2.0.0"

    def test_invalid_metadata_takes_priority_over_tag_mismatch(self) -> None:
        incompatible_tags = _make_test_wheel_file("1.0.0")
        incompatible_tags["filename"] = "pkg-1.0.0-cp311-cp311-win_amd64.whl"
        invalid = _make_test_wheel_file("1.0.0")
        invalid["filename"] = "pkg-2.0.0-py3-none-any.whl"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [incompatible_tags, invalid]}},
            package_name="pkg",
            target_python_version=(3, 12, 0),
            supported_tags=("cp312-cp312-win_amd64",),
        )
        assert result.selected is None
        assert result.reason == "invalid_or_insufficient_metadata"

    def test_invalid_file_does_not_block_another_valid_file(self) -> None:
        invalid = _make_test_wheel_file("1.0.0")
        invalid["requires_python"] = ">=not-a-version"
        result = select_compatible_wheel(
            {"releases": {"1.0.0": [invalid, _make_test_wheel_file("1.0.0")]}},
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is not None

    def test_all_releases_rejected_by_requires_python_are_distinguished(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "2.0.0", "requires_python": ">=3.9"},
                "releases": {"2.0.0": [_make_test_wheel_file("2.0.0", ">=3.9")]},
            },
            package_name="pkg",
            target_python_version=(3, 8, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == "incompatible_python_version"

    def test_sdist_only_is_distinguished_from_incompatible_wheels(self) -> None:
        result = select_compatible_wheel(
            {
                "info": {"name": "pkg", "version": "1.0.0"},
                "releases": {
                    "1.0.0": [{
                        "filename": "pkg-1.0.0.tar.gz",
                        "packagetype": "sdist",
                        "url": "https://example.test/pkg-1.0.0.tar.gz",
                        "digests": {"sha256": "a" * 64},
                    }]
                },
            },
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == "source_distribution_only"

    @pytest.mark.parametrize(
        ("metadata", "reason"),
        [
            ({"releases": {"1.0.0": []}}, "release_without_usable_files"),
            ({"releases": "invalid"}, "invalid_metadata"),
            (
                {
                    "info": {"name": "pkg", "version": "1.0.0"},
                    "releases": {"1.0.0": [_make_test_wheel_file("1.0.0", ">=not-a-version")]},
                },
                "invalid_or_insufficient_metadata",
            ),
        ],
    )
    def test_absent_or_invalid_release_metadata_is_distinguished(
        self, metadata: dict[str, Any], reason: str
    ) -> None:
        result = select_compatible_wheel(
            metadata,
            package_name="pkg",
            target_python_version=(3, 9, 0),
            supported_tags=("py3-none-any",),
        )
        assert result.selected is None
        assert result.reason == reason


def test_dependency_service_does_not_fall_back_to_host_query_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _MockEnv()
    for query in ("get_stdlib_modules", "get_python_version", "get_installed_packages", "get_wheel_tags"):
        monkeypatch.setattr(env, query, lambda _python: None)
    registry = _MockRegistry()
    service = DependencyResolutionService(
        _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
    )
    result = service.resolve_and_install(
        top_module="yaml", missing_module="yaml", optional_package_hint=None,
        workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
        venv_python="target-python", network_timeout=1, temp_dirs=[],
    )

    assert env.get_host_python_version() == (3, 12, 0)
    assert result.decision == "target_stdlib_query_unavailable"
    assert not result.installed
    assert registry.queried_packages == []
    assert registry.download_calls == []
    assert env.install_calls == []

def test_successful_pypi_response_without_releases_is_invalid_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response(BytesIO):
        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> None:
            self.close()

    monkeypatch.setattr(
        pypi_adapter.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: Response(b"{}"),
    )

    with pytest.raises(InvalidRegistryMetadataError):
        PyPIRegistryAdapter().get_package_metadata("empty-response")


class _MockFS:
    def __init__(self, doc: NotebookDoc, local_modules: set[str] | None = None) -> None:
        self.doc = doc
        self.local_modules = local_modules or set()
        self.reports: list[DocumentReport] = []

    def is_directory(self, path: str) -> bool:
        return False

    def discover_notebooks(self, directory: str, exclude_dir: str | None = None) -> tuple[str, ...]:
        return ()

    def has_local_module(self, directory: str, module_name: str) -> bool:
        return module_name.split(".")[0] in self.local_modules or module_name in self.local_modules

    def compute_file_sha256(self, path: str) -> str:
        return "sha"

    def compute_directory_manifest(self, directory: str) -> dict[str, str]:
        return {"nb.ipynb": "sha"}

    def compute_directory_sha256(self, directory: str) -> str:
        return "dirsha"

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        return 100

    def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
        return "/tmp/work"

    def read_notebook(self, path: str) -> NotebookDoc:
        return self.doc

    def write_report(self, report: DocumentReport, output_dir: str, filename: str = "report.json") -> str:
        self.reports.append(report)
        return f"{output_dir}/{filename}"

    def write_batch_report(self, report: Any, output_dir: str, filename: str = "batch_report.json") -> str:
        return f"{output_dir}/{filename}"

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        return True


class _MockEnv:
    def __init__(
        self,
        *,
        installed: dict[str, str] | None = None,
        install_ok: bool = True,
        install_err: str = "",
        marker_environment: dict[str, str] | None = None,
        marker_query_available: bool = True,
    ) -> None:
        self.installed = dict(installed or {})
        self.install_ok = install_ok
        self.install_err = install_err
        self.marker_environment = marker_environment or {
            "implementation_name": "cpython",
            "implementation_version": "3.12.0",
            "os_name": "nt",
            "platform_machine": "AMD64",
            "platform_python_implementation": "CPython",
            "platform_release": "test",
            "platform_system": "Windows",
            "platform_version": "test",
            "python_full_version": "3.12.0",
            "platform_version": "test",
            "python_version": "3.12",
            "sys_platform": "win32",
            "extra": "",
        }
        self.marker_query_available = marker_query_available
        self.install_calls: list[str] = []

    def get_host_python_version(self) -> tuple[int, int, int]:
        return (3, 12, 0)

    def discover_python_candidates(self, target_version: tuple[int, int, int] | None = None) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        return (("/usr/bin/python3.12", (3, 12, 0)),)

    def discover_python_interpreters(self, target_version: tuple[int, int, int] | None = None) -> tuple[str, ...]:
        return ("/usr/bin/python3.12",)

    def create_isolated_venv(self, venv_dir: str, python_executable: str | None = None, network_timeout: float = 15.0) -> str:
        return f"{venv_dir}/bin/python"

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        return {"VIRTUAL_ENV": venv_dir, "PIP_REQUIRE_VIRTUALENV": "1", "PYTHONNOUSERSITE": "1"}

    def get_python_version(self, python_executable: str) -> tuple[int, int, int]:
        return (3, 12, 0)

    def get_stdlib_modules(self, python_executable: str) -> frozenset[str]:
        return frozenset({"json", "sys", "os", "math"})

    def get_wheel_tags(self, python_executable: str) -> tuple[str, ...]:
        return ("cp312-cp312-win_amd64", "py3-none-any")

    def get_marker_environment(self, python_executable: str) -> dict[str, str] | None:
        return dict(self.marker_environment) if self.marker_query_available else None

    def get_installed_packages(self, python_executable: str) -> dict[str, str]:
        return dict(self.installed)

    def install_wheel_package(
        self, python_executable: str, wheel_path: str, network_timeout: float = 15.0,
        constraint_file: str | None = None,
    ) -> tuple[bool, str]:
        self.install_calls.append(wheel_path)
        if self.install_ok:
            self.installed["pyyaml"] = "6.0.2"
        return (self.install_ok, self.install_err)


class _MockRegistry:
    def __init__(
        self,
        metadata_by_pkg: dict[str, Mapping[str, Any]] | None = None,
        wheel_modules: frozenset[str] = frozenset({"yaml"}),
        lookup_error: Exception | None = None,
    ) -> None:
        self.metadata_by_pkg = metadata_by_pkg or {}
        self.wheel_modules = wheel_modules
        self.lookup_error = lookup_error
        self.queried_packages: list[str] = []
        self.download_calls: list[str] = []

    def get_package_metadata(self, package_name: str, network_timeout: float = 15.0) -> Mapping[str, Any]:
        self.queried_packages.append(package_name)
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.metadata_by_pkg.get(package_name, {})

    def download_wheel(self, url: str, dest_path: str, expected_sha256: str, network_timeout: float = 15.0) -> str:
        self.download_calls.append(url)
        return dest_path

    def inspect_wheel_modules(self, wheel_path: str) -> frozenset[str]:
        return self.wheel_modules


class _ScriptedKernel:
    def __init__(self, outputs_by_cycle: dict[int, tuple[CellOutput, ...]]) -> None:
        self.outputs_by_cycle = outputs_by_cycle
        self.cycle = 0

    def start(self, python_executable: str, cwd: str, env: Mapping[str, str], startup_timeout: float = 30.0) -> None:
        self.cycle += 1

    def execute_cell(self, cell: CodeCell, cell_timeout: float, max_output_bytes: int) -> CodeCell:
        outs = self.outputs_by_cycle[self.cycle]
        return CodeCell(id=cell.id, index=cell.index, source=cell.source, execution_count=1, outputs=outs)

    def shutdown(self) -> None:
        pass


class _PerCellScriptedKernel:
    def __init__(
        self,
        outputs_by_cycle: dict[int, dict[str, tuple[CellOutput, ...]]],
    ) -> None:
        self.outputs_by_cycle = outputs_by_cycle
        self.cycle = 0

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> None:
        self.cycle += 1

    def execute_cell(
        self,
        cell: CodeCell,
        cell_timeout: float,
        max_output_bytes: int,
    ) -> CodeCell:
        outs = self.outputs_by_cycle[self.cycle][cell.id]
        return CodeCell(
            id=cell.id,
            index=cell.index,
            source=cell.source,
            execution_count=1,
            outputs=outs,
        )

    def shutdown(self) -> None:
        pass



def _yaml_metadata() -> dict[str, Any]:
    return {
        "info": {"name": "PyYAML", "requires_python": ">=3.8"},
        "releases": {
            "6.0.2": [
                {
                    "filename": "PyYAML-6.0.2-py3-none-any.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://example.test/PyYAML-6.0.2-py3-none-any.whl",
                    "digests": {"sha256": "a" * 64},
                    "requires_python": ">=3.8",
                    "yanked": False,
                }
            ]
        },
    }


def _sample_doc(source: str = "import yaml\nprint('ok')") -> NotebookDoc:
    return NotebookDoc(
        path=TEST_NOTEBOOK_PATH,
        cells=(
            CodeCell(
                id="c1",
                index=0,
                source=source,
                outputs=(CellOutput(output_type="stream", name="stdout", text="ok\n"),),
            ),
        ),
        metadata={"language_info": {"name": "python", "version": "3.12.0"}},
    )


def _run_manifest_dependency_attempt(
    project: Path,
    *,
    env: _MockEnv | None = None,
    metadata: Mapping[str, Any] | None = None,
    notebook_path: Path | None = None,
    project_root: Path | None = None,
    environment_file: str | None = None,
) -> tuple[tuple[bool, Any, str | None], _MockEnv, _MockRegistry]:
    environment = env or _MockEnv()
    registry = _MockRegistry(
        metadata_by_pkg={"PyYAML": metadata or _yaml_metadata()},
        wheel_modules=frozenset({"yaml"}),
    )
    orchestrator = ReproducibilityOrchestrator(
        _MockFS(_sample_doc()), environment, _ScriptedKernel({}), registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
    )
    failure = classify_error_output("ModuleNotFoundError", "No module named 'yaml'")
    search_result = None
    if environment_file is not None:
        search_result = ManifestConstraintResolver(
            environment, UTF8ManifestTextReader()
        ).find_project_manifest_root(
            str(notebook_path or project / "notebook.ipynb"),
            str(project_root) if project_root is not None else None,
            environment_file,
        )
    temp_dirs: list[str] = []
    try:
        outcome = orchestrator._attempt_dependency_treatment(
            failure,
            cycle_number=1,
            workdir=str(project),
            notebook_path=str(notebook_path or project / "notebook.ipynb"),
            venv_python="target-python",
            config=RuntimeConfig(),
            attempted_modules=set(),
            temp_dirs=temp_dirs,
            project_root=str(project_root) if project_root is not None else None,
            manifest_search_result=search_result,
        )
        return outcome, environment, registry
    finally:
        import shutil

        for temp_dir in temp_dirs:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestDependencyResolutionService:
    @pytest.mark.parametrize("layout", ["module", "package", "src"])
    def test_root_local_module_outside_workdir_is_not_installed(
        self, tmp_path: Path, layout: str
    ) -> None:
        project = tmp_path / "project"
        notebook_dir = project / "notebooks"
        notebook_dir.mkdir(parents=True)
        (project / ".git").mkdir()
        workdir = tmp_path / "work"
        workdir.mkdir()
        module = "localdemo"
        if layout == "module":
            (project / f"{module}.py").write_text("", encoding="utf-8")
        else:
            package = (project / "src" if layout == "src" else project) / module
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")

        fs = FsAdapter()
        assert fs.has_local_module(str(project), module)
        assert not fs.has_local_module(str(workdir), module)
        env = _MockEnv()
        registry = _MockRegistry()
        resolver = ManifestConstraintResolver(env, UTF8ManifestTextReader())
        result = DependencyResolutionService(fs, env, registry, resolver).resolve_and_install(
            top_module=module, missing_module=module, optional_package_hint=None,
            workdir=str(workdir), notebook_path=str(notebook_dir / "example.ipynb"),
            venv_python="target-python", network_timeout=1, temp_dirs=[],
        )
        assert result.decision == "local_module_outside_workdir"
        assert result.evidence["project_root"] == str(project.resolve())
        assert not result.installed
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_local_workdir_module_keeps_existing_decision(self, tmp_path: Path) -> None:
        (tmp_path / "localdemo.py").write_text("", encoding="utf-8")
        env = _MockEnv()
        registry = _MockRegistry()
        service = DependencyResolutionService(
            FsAdapter(), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        result = service.resolve_and_install(
            top_module="localdemo", missing_module="localdemo", optional_package_hint=None,
            workdir=str(tmp_path), notebook_path=str(tmp_path / "example.ipynb"),
            venv_python="target-python", network_timeout=1, temp_dirs=[],
        )
        assert result.decision == "local_module_not_installable"
        assert not result.installed
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_external_module_without_local_code_still_resolves(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").mkdir()
        workdir = tmp_path / "work"
        workdir.mkdir()
        env = _MockEnv()
        registry = _MockRegistry({"PyYAML": _yaml_metadata()})
        service = DependencyResolutionService(
            FsAdapter(), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        temp_dirs: list[str] = []
        try:
            result = service.resolve_and_install(
                top_module="yaml", missing_module="yaml", optional_package_hint=None,
                workdir=str(workdir), notebook_path=str(project / "example.ipynb"),
                venv_python="target-python", network_timeout=1, temp_dirs=temp_dirs,
            )
            assert result.installed
            assert registry.queried_packages == ["PyYAML"]
            assert len(env.install_calls) == 1
        finally:
            for directory in temp_dirs:
                FsAdapter().cleanup_temp_dir(directory)

    def test_unidentified_root_does_not_use_ancestor_modules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "project"
        notebooks = project / "notebooks"
        notebooks.mkdir(parents=True)
        (project / "localdemo.py").write_text("", encoding="utf-8")
        workdir = tmp_path / "work"
        workdir.mkdir()
        original_exists = Path.exists

        def exists_without_git(path: Path, *args: Any, **kwargs: Any) -> bool:
            return False if path.name == ".git" else original_exists(path, *args, **kwargs)

        monkeypatch.setattr(Path, "exists", exists_without_git)
        env = _MockEnv()
        registry = _MockRegistry()
        service = DependencyResolutionService(
            FsAdapter(), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        result = service.resolve_and_install(
            top_module="localdemo", missing_module="localdemo", optional_package_hint=None,
            workdir=str(workdir), notebook_path=str(notebooks / "example.ipynb"),
            venv_python="target-python", network_timeout=1, temp_dirs=[],
        )
        assert result.decision == "manifest_constraints_deferred"
        assert result.evidence["manifest_search_status"] == "incomplete"
        assert not result.installed
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_registry_checks_download_digest_and_reads_wheel_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import hashlib
        import zipfile

        wheel = tmp_path / "sample-1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("sample-1.0.dist-info/top_level.txt", "from_top\n")
            archive.writestr("sample-1.0.dist-info/RECORD", "from_record/__init__.py,,\n")
        content = wheel.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        monkeypatch.setattr(
            "nb_repro.adapters.secondary.pypi_adapter.urllib.request.urlopen",
            lambda *_args, **_kwargs: BytesIO(content),
        )
        registry = PyPIRegistryAdapter()
        destination = tmp_path / "download.whl"
        assert registry.download_wheel("https://example.test/wheel", str(destination), digest) == str(destination)
        assert registry.inspect_wheel_modules(str(destination)) == frozenset({"from_top", "from_record"})
        with pytest.raises(RegistryLookupError, match="SHA-256 mismatch"):
            registry.download_wheel("https://example.test/wheel", str(tmp_path / "bad.whl"), "0" * 64)
        assert not (tmp_path / "bad.whl").exists()

    @pytest.mark.parametrize("query", ["get_stdlib_modules", "get_installed_packages", "get_python_version", "get_wheel_tags"])
    def test_unavailable_target_queries_do_not_install(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str
    ) -> None:
        (tmp_path / ".git").mkdir()
        env = _MockEnv()
        monkeypatch.setattr(env, query, lambda _python: None)
        registry = _MockRegistry({"PyYAML": _yaml_metadata()})
        service = DependencyResolutionService(
            _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        result = service.resolve_and_install(
            top_module="yaml", missing_module="yaml", optional_package_hint=None,
            workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
            venv_python="target-python", network_timeout=1, temp_dirs=[],
        )
        assert not result.installed
        assert result.decision in {
            "target_stdlib_query_unavailable",
            "target_installed_packages_query_unavailable",
            "target_compatibility_query_unavailable",
        }
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_wheel_mismatch_stops_installation(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        env = _MockEnv()
        registry = _MockRegistry({"PyYAML": _yaml_metadata()}, wheel_modules=frozenset({"other"}))
        service = DependencyResolutionService(
            _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        temp_dirs: list[str] = []
        try:
            result = service.resolve_and_install(
                top_module="yaml", missing_module="yaml", optional_package_hint=None,
                workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
                venv_python="target-python", network_timeout=1, temp_dirs=temp_dirs,
            )
            assert result.decision == "wheel_record_module_mismatch"
            assert result.evidence["provided_modules"] == ["other"]
            assert registry.download_calls
            assert env.install_calls == []
            assert len(temp_dirs) == 1
        finally:
            import shutil

            for directory in temp_dirs:
                shutil.rmtree(directory, ignore_errors=True)

    def test_rejects_noninstallable_origins_without_registry_calls(self, tmp_path: Path) -> None:
        env = _MockEnv()
        registry = _MockRegistry()
        fs = _MockFS(_sample_doc(), local_modules={"localmod"})
        service = DependencyResolutionService(fs, env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader()))
        for module, status, decision in (
            ("json", ResolutionStatus.SKIPPED, "standard_library_module"),
            ("localmod", ResolutionStatus.UNRESOLVED, "local_module_not_installable"),
            ("google", ResolutionStatus.AMBIGUOUS, "ambiguous_import_mapping"),
            ("bad-name", ResolutionStatus.UNRESOLVED, "invalid_module_identifier"),
        ):
            result = service.resolve_and_install(
                top_module=module, missing_module=module, optional_package_hint=None,
                workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
                venv_python="target-python", network_timeout=1, temp_dirs=[],
            )
            assert result.resolution_status is status
            assert result.decision == decision
            assert result.evidence["decision"] == decision
            assert not result.installed
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    @pytest.mark.parametrize("status", list(ConstraintStatus))
    def test_manifest_status_controls_registry_access(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: ConstraintStatus
    ) -> None:
        (tmp_path / ".git").mkdir()
        env = _MockEnv()
        registry = _MockRegistry({"PyYAML": _yaml_metadata()})
        resolver = ManifestConstraintResolver(env, UTF8ManifestTextReader())
        monkeypatch.setattr(
            resolver, "resolve_declared_constraints",
            lambda *_args: (status, None, {"constraint_status": status.value}),
        )
        service = DependencyResolutionService(_MockFS(_sample_doc()), env, registry, resolver)
        temp_dirs: list[str] = []
        result = service.resolve_and_install(
            top_module="yaml", missing_module="yaml", optional_package_hint=None,
            workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
            venv_python="target-python", network_timeout=1, temp_dirs=temp_dirs,
        )
        try:
            if status is ConstraintStatus.COMPATIBLE:
                assert result.installed
                assert result.installed_spec == "PyYAML==6.0.2"
                assert result.decision == "installed_verified_wheel"
                assert registry.queried_packages == ["PyYAML"]
                assert len(temp_dirs) == 1
            else:
                assert not result.installed
                assert result.decision == f"manifest_constraints_{status.value}"
                assert result.evidence["constraint_status"] == status.value
                assert registry.queried_packages == []
                assert registry.download_calls == []
                assert env.install_calls == []
                assert temp_dirs == []
        finally:
            import shutil

            for directory in temp_dirs:
                shutil.rmtree(directory, ignore_errors=True)

    def test_installed_package_is_not_queried_or_reinstalled(self, tmp_path: Path) -> None:
        env = _MockEnv(installed={"pyyaml": "6.0.2"})
        registry = _MockRegistry()
        service = DependencyResolutionService(
            _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        result = service.resolve_and_install(
            top_module="yaml", missing_module="yaml", optional_package_hint=None,
            workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
            venv_python="target-python", network_timeout=1, temp_dirs=[],
        )
        assert result.decision == "already_installed_import_failed"
        assert result.evidence["installed_version"] == "6.0.2"
        assert registry.queried_packages == []
        assert env.install_calls == []

    @pytest.mark.parametrize("failure_stage", ["download", "inspect", "install"])
    def test_temporary_directory_is_registered_on_later_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_stage: str
    ) -> None:
        env = _MockEnv(install_ok=failure_stage != "install", install_err="failed")
        registry = _MockRegistry({"PyYAML": _yaml_metadata()})
        if failure_stage in {"download", "inspect"}:
            def fail(*_args: object, **_kwargs: object) -> Any:
                raise RegistryLookupError("failed")

            monkeypatch.setattr(
                registry, "download_wheel" if failure_stage == "download" else "inspect_wheel_modules", fail
            )
        (tmp_path / ".git").mkdir()
        service = DependencyResolutionService(
            _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        temp_dirs: list[str] = []
        try:
            result = service.resolve_and_install(
                top_module="yaml", missing_module="yaml", optional_package_hint=None,
                workdir=str(tmp_path), notebook_path=str(tmp_path / "nb.ipynb"),
                venv_python="target-python", network_timeout=1, temp_dirs=temp_dirs,
            )
            assert result.decision == (
                "pip_install_failed" if failure_stage == "install" else "wheel_download_or_hash_error"
            )
            assert not result.installed
            assert len(temp_dirs) == 1
            assert Path(temp_dirs[0]).is_dir()
            if failure_stage != "install":
                assert env.install_calls == []
        finally:
            import shutil

            for directory in temp_dirs:
                shutil.rmtree(directory, ignore_errors=True)


class TestManifestConstraintIntegration:
    def test_batch_selected_environment_requires_one_common_project_root(self, tmp_path: Path) -> None:
        first_root = tmp_path / "first"
        second_root = tmp_path / "second"
        first_nb = first_root / "notebooks" / "one.ipynb"
        second_nb = second_root / "notebooks" / "two.ipynb"
        (first_root / ".git").mkdir(parents=True)
        (second_root / ".git").mkdir(parents=True)
        first_nb.parent.mkdir(parents=True)
        second_nb.parent.mkdir(parents=True)

        class BatchFS(_MockFS):
            def is_directory(self, path: str) -> bool:
                return True

            def discover_notebooks(
                self, directory: str, exclude_dir: str | None = None
            ) -> tuple[str, ...]:
                return (str(first_nb), str(second_nb))

        fs = BatchFS(_sample_doc())
        env = _MockEnv()
        kernel = _ScriptedKernel({})
        orchestrator = ReproducibilityOrchestrator(
            fs,
            env,
            kernel,
            registry_port=_MockRegistry(),
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        batch = orchestrator.verify_target(
            str(tmp_path),
            RuntimeConfig(),
            safety_confirmed=True,
            environment_file="environment_py3.yml",
        )
        assert batch.failed_documents == 2
        assert all(
            "same identified project root" in report.notes[0]
            for report in batch.document_reports
        )
        assert kernel.cycle == 0

    def test_without_environment_file_keeps_automatic_manifest_behavior(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        automatic = tmp_path / "environment.yml"
        alternate = tmp_path / "environment_py3.yml"
        automatic.write_text("dependencies: [python=3.12]\n", encoding="utf-8")
        alternate.write_text("dependencies: [PyYAML=1]\n", encoding="utf-8")
        resolver = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader())

        search = resolver.find_project_manifest_root(str(tmp_path / "notebook.ipynb"))
        status, _, evidence = resolver.resolve_declared_constraints(
            str(tmp_path / "notebook.ipynb"), "PyYAML", "target-python", search_result=search
        )
        assert search.manifests == (automatic,)
        assert search.environment_file_requested is None
        assert search.selected_environment_file is None
        assert status is ConstraintStatus.COMPATIBLE
        assert evidence["conda_declarations"][0]["name"] == "python"
        assert "PyYAML=1" not in str(evidence)

    def test_selected_environment_file_combines_supported_manifests_and_excludes_other_yaml(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / ".git").mkdir()
        requirements = tmp_path / "requirements.txt"
        pyproject = tmp_path / "pyproject.toml"
        automatic_environment = tmp_path / "environment.yml"
        selected_environment = tmp_path / "environment_py3.yml"
        other_environment = tmp_path / "environment-test.yaml"
        requirements.write_text("PyYAML>=6\n", encoding="utf-8")
        pyproject.write_text('[project]\ndependencies = ["PyYAML<7"]\n', encoding="utf-8")
        automatic_environment.write_text("dependencies: [PyYAML=1]\n", encoding="utf-8")
        selected_environment.write_text(
            "dependencies:\n  - selected-conda-package=1\n  - pip:\n      - PyYAML!=6.0.1\n",
            encoding="utf-8",
        )
        other_environment.write_text("dependencies: [PyYAML=2]\n", encoding="utf-8")

        resolver = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader())
        search = resolver.find_project_manifest_root(
            str(tmp_path / "notebooks" / "example.ipynb"),
            environment_file="environment_py3.yml",
        )
        assert search.status.value == "complete"
        assert search.selected_environment_file == selected_environment.resolve()
        assert search.environment_file_requested == "environment_py3.yml"
        assert search.manifests == (requirements, pyproject, selected_environment.resolve())
        assert automatic_environment not in search.manifests
        assert other_environment not in search.manifests

        status, specifier, evidence = resolver.resolve_declared_constraints(
            str(tmp_path / "notebooks" / "example.ipynb"),
            "PyYAML",
            "target-python",
            search_result=search,
        )
        assert status is ConstraintStatus.COMPATIBLE
        assert set(specifier.split(",")) == {">=6", "<7", "!=6.0.1"}
        assert evidence["selected_environment_file"] == str(selected_environment.resolve())
        assert {item["source_file"] for item in evidence["conda_declarations"]} == {
            str(selected_environment.resolve())
        }

    @pytest.mark.parametrize(
        ("selection", "expected_detail"),
        [
            ("missing.yml", "Invalid selected environment file"),
            ("environment.txt", "must have a .yml or .yaml extension"),
            ("../outside/environment.yml", "outside the project root"),
        ],
    )
    def test_invalid_selected_environment_file_defers_before_registry_or_install(
        self, tmp_path: Path, selection: str, expected_detail: str
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").mkdir()
        (project / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        (project / "environment.yml").write_text(
            "dependencies: [PyYAML=6]\n", encoding="utf-8"
        )
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "environment.yml").write_text("dependencies: []\n", encoding="utf-8")

        outcome, env, registry = _run_manifest_dependency_attempt(
            project, environment_file=selection
        )
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert outcome[1].evidence["environment_file_requested"] == selection
        assert expected_detail in outcome[1].evidence["manifest_search_detail"]
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_external_environment_symlink_defers_without_fallback(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").mkdir()
        external = tmp_path / "outside.yml"
        external.write_text("dependencies: []\n", encoding="utf-8")
        link = project / "environment_py3.yml"
        try:
            link.symlink_to(external)
        except OSError as exc:
            pytest.skip(f"platform does not allow symlink creation: {exc}")
        (project / "environment.yml").write_text("dependencies: [PyYAML=6]\n", encoding="utf-8")

        outcome, env, registry = _run_manifest_dependency_attempt(
            project, environment_file="environment_py3.yml"
        )
        assert outcome[0] is False
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert "outside the project root" in outcome[1].evidence["manifest_search_detail"]
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_selected_environment_pip_constraint_reaches_wheel_selection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "environment.yml").write_text(
            "dependencies: [PyYAML=1]\n", encoding="utf-8"
        )
        selected = tmp_path / "environment_py3.yml"
        selected.write_text(
            "dependencies:\n  - pip:\n      - PyYAML<6.0.3\n", encoding="utf-8"
        )
        metadata = _yaml_metadata()
        release = metadata["releases"]["6.0.2"][0]
        metadata["releases"]["6.0.3"] = [{
            **release,
            "filename": "PyYAML-6.0.3-py3-none-any.whl",
            "url": "https://example.test/PyYAML-6.0.3-py3-none-any.whl",
        }]
        specifiers: list[str | None] = []

        def capture_selection(*args: Any, **kwargs: Any) -> Any:
            specifiers.append(kwargs["version_specifier"])
            return select_compatible_wheel(*args, **kwargs)

        monkeypatch.setattr(
            "nb_repro.application.dependency_resolution.select_compatible_wheel",
            capture_selection,
        )
        outcome, env, registry = _run_manifest_dependency_attempt(
            tmp_path,
            metadata=metadata,
            project_root=tmp_path,
            environment_file="environment_py3.yml",
        )
        assert specifiers == ["<6.0.3"]
        assert outcome[0] is True
        assert outcome[2] == "PyYAML==6.0.2"
        assert outcome[1].evidence["selected_environment_file"] == str(selected.resolve())
        assert registry.download_calls == [release["url"]]
        assert len(env.install_calls) == 1

    def test_selected_matching_conda_declaration_defers_without_pypi(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "environment.yml").write_text(
            "dependencies: [different-conda-package=1]\n", encoding="utf-8"
        )
        (tmp_path / "environment_py3.yml").write_text(
            "dependencies: [PyYAML=6]\n", encoding="utf-8"
        )
        outcome, env, registry = _run_manifest_dependency_attempt(
            tmp_path, environment_file="environment_py3.yml"
        )
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert outcome[1].evidence["selected_environment_file"] == str(
            (tmp_path / "environment_py3.yml").resolve()
        )
        assert outcome[1].evidence["conda_blocking_declarations"][0]["raw"] == "PyYAML=6"
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_conda_name_normalization_blocks_matching_distribution(self, tmp_path: Path) -> None:
        (tmp_path / "environment.yml").write_text("dependencies: [scikit_learn]\n", encoding="utf-8")
        env = _MockEnv()
        registry = _MockRegistry()
        service = DependencyResolutionService(
            _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, UTF8ManifestTextReader())
        )
        temp_dirs: list[str] = []
        result = service.resolve_and_install(
            top_module="sklearn", missing_module="sklearn", optional_package_hint=None,
            workdir=str(tmp_path), notebook_path=str(tmp_path / "notebook.ipynb"),
            project_root=str(tmp_path), venv_python="target-python", network_timeout=1, temp_dirs=temp_dirs,
        )
        assert result.decision == "manifest_constraints_deferred"
        assert result.evidence["conda_blocking_declarations"][0]["name"] == "scikit_learn"
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []
        assert temp_dirs == []

    def test_environment_pip_constraint_reaches_and_filters_wheel_selection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "environment.yml").write_text(
            "dependencies:\n  - pip:\n      - PyYAML<6.0.3\n", encoding="utf-8"
        )
        metadata = _yaml_metadata()
        release = metadata["releases"]["6.0.2"][0]
        metadata["releases"]["6.0.3"] = [{
            **release, "filename": "PyYAML-6.0.3-py3-none-any.whl",
            "url": "https://example.test/PyYAML-6.0.3-py3-none-any.whl",
        }]
        specifiers: list[str | None] = []

        def capture_selection(*args: Any, **kwargs: Any) -> Any:
            specifiers.append(kwargs["version_specifier"])
            return select_compatible_wheel(*args, **kwargs)

        monkeypatch.setattr("nb_repro.application.dependency_resolution.select_compatible_wheel", capture_selection)
        outcome, env, registry = _run_manifest_dependency_attempt(tmp_path, metadata=metadata, project_root=tmp_path)
        assert specifiers == ["<6.0.3"]
        assert outcome[0] is True
        assert outcome[2] == "PyYAML==6.0.2"
        assert outcome[1].evidence["selected_version"] == "6.0.2"
        assert registry.download_calls == [release["url"]]
        assert len(env.install_calls) == 1

    def test_conda_blocking_evidence_is_written_to_json(self, tmp_path: Path) -> None:
        manifest = tmp_path / "environment.yml"
        manifest.write_text("dependencies: [PyYAML=6]\n", encoding="utf-8")
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel({1: (
            CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),
        )})
        orchestrator = ReproducibilityOrchestrator(
            _MockFS(_sample_doc()), env, kernel, registry_port=registry,
            cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader(),
        )
        report = orchestrator.verify_notebook(
            str(tmp_path / "notebook.ipynb"), config=RuntimeConfig(max_retries=2),
            safety_confirmed=True, project_root=str(tmp_path),
        )
        output = FsAdapter().write_report(report, str(tmp_path / "reports"))
        payload = json.loads(Path(output).read_text(encoding="utf-8"))
        assert payload["inconsistencies"][0]["evidence"]["conda_blocking_declarations"] == [{
            "raw": "PyYAML=6", "name": "pyyaml", "source_file": str(manifest.resolve()),
            "kind": "untranslated", "reason": "conda_spec_not_translated",
            "blocking_reason": "name_match_without_verified_translation",
        }]

    def test_requirements_variants_are_recorded_and_only_explicit_includes_apply(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        main = tmp_path / "requirements.txt"
        variant = tmp_path / "requirements-dev.txt"
        other = tmp_path / "requirements-test.txt"
        main.write_text("PyYAML>=6\n", encoding="utf-8")
        variant.write_text("PyYAML<7\n", encoding="utf-8")
        other.write_text("PyYAML<1\n", encoding="utf-8")
        resolver = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader())
        search = resolver.find_project_manifest_root(str(tmp_path / "notebook.ipynb"))
        assert search.manifests == (main,)
        assert search.requirements_variants == (variant, other)
        status, specifier, evidence = resolver.resolve_declared_constraints(
            str(tmp_path / "notebook.ipynb"), "PyYAML", "target-python", search_result=search
        )
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier == ">=6"
        assert evidence["requirements_variants"] == [str(variant), str(other)]
        main.write_text("-r requirements-dev.txt\nPyYAML>=6\n", encoding="utf-8")
        status, specifier, evidence = resolver.resolve_declared_constraints(
            str(tmp_path / "notebook.ipynb"), "PyYAML", "target-python", search_result=search
        )
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier == "<7,>=6"
        assert {item["source_file"] for item in evidence["declared_constraints"]} == {str(main), str(variant)}

    @pytest.mark.parametrize("name", ["environment.yml", "environment.yaml"])
    def test_environment_dispatch_records_conda_without_applying_it(self, tmp_path: Path, name: str) -> None:
        (tmp_path / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["PyYAML<7"]\n', encoding="utf-8")
        environment = tmp_path / name
        environment.write_text("dependencies:\n  - python=3.12\n  - numpy=5\n  - pip:\n      - PyYAML!=6.0.1\n", encoding="utf-8")
        resolver = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader())
        status, specifier, evidence = resolver.resolve_declared_constraints(
            str(tmp_path / "notebook.ipynb"), "PyYAML", "target-python", project_root=str(tmp_path)
        )
        assert status is ConstraintStatus.COMPATIBLE
        assert set(specifier.split(",")) == {">=6", "<7", "!=6.0.1"}
        assert {item["kind"] for item in evidence["conda_declarations"]} == {"context", "untranslated"}
        assert all(item["source_file"] == str(environment) for item in evidence["conda_declarations"])
        assert "conda_blocking_declarations" not in evidence

    @pytest.mark.parametrize("declaration", ["pyyaml>=6", "conda-forge::PyYAML=6.0=build_0"])
    def test_matching_conda_name_blocks_and_is_preserved_in_report(
        self, tmp_path: Path, declaration: str
    ) -> None:
        environment = tmp_path / "environment.yml"
        environment.write_text(
            f"dependencies:\n  - {declaration}\n  - pip:\n      - PyYAML>=6\n", encoding="utf-8"
        )
        fs = _MockFS(_sample_doc())
        env = _MockEnv()
        registry = _MockRegistry({"PyYAML": _yaml_metadata()})
        kernel = _ScriptedKernel({1: (
            CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),
        )})
        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        report = orchestrator.verify_notebook(
            str(tmp_path / "notebook.ipynb"), config=RuntimeConfig(max_retries=2),
            safety_confirmed=True, project_root=str(tmp_path), output_dir="reports",
        )
        finding = report.inconsistencies[0]
        assert finding.resolution_status is ResolutionStatus.UNRESOLVED
        evidence = finding.to_dict()["evidence"]
        assert evidence["decision"] == "manifest_constraints_deferred"
        assert evidence["constraint_status"] == "deferred"
        assert evidence["pep508_effective_specifier"] == ">=6"
        assert evidence["conda_blocking_declarations"] == [{
            "raw": declaration, "name": "pyyaml", "source_file": str(environment.resolve()),
            "kind": "untranslated", "reason": "conda_spec_not_translated",
            "blocking_reason": "name_match_without_verified_translation",
        }]
        assert fs.reports == [report]
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []
        assert kernel.cycle == 1

    @pytest.mark.parametrize("package", ["python", "pip"])
    def test_conda_context_never_blocks_even_when_name_matches(self, tmp_path: Path, package: str) -> None:
        (tmp_path / "environment.yaml").write_text("dependencies: [python=3.12, pip]\n", encoding="utf-8")
        resolver = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader())
        status, specifier, evidence = resolver.resolve_declared_constraints(
            str(tmp_path / "notebook.ipynb"), package, "target-python", project_root=str(tmp_path)
        )
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier is None
        assert len(evidence["conda_declarations"]) == 2
        assert "conda_blocking_declarations" not in evidence

    @pytest.mark.parametrize("failure", ["read", "decode", "toml", "dependencies_structure"])
    def test_pyproject_read_or_syntax_error_blocks_resolution(
        self, tmp_path: Path, failure: str
    ) -> None:
        manifest = tmp_path / "pyproject.toml"
        contents = {
            "toml": "[project\n",
            "dependencies_structure": '[project]\ndependencies = "demo<2"\n',
        }.get(failure, "[project]\n")
        manifest.write_text(contents, encoding="utf-8")

        def read_text(path: Path) -> str:
            if failure == "read":
                raise OSError("read failed")
            if failure == "decode":
                raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid byte")
            return UTF8ManifestTextReader()(path)

        env = _MockEnv()
        registry = _MockRegistry({"PyYAML": _yaml_metadata()})
        service = DependencyResolutionService(
            _MockFS(_sample_doc()), env, registry, ManifestConstraintResolver(env, read_text)
        )
        temp_dirs: list[str] = []
        result = service.resolve_and_install(
            top_module="yaml", missing_module="yaml", optional_package_hint=None,
            workdir=str(tmp_path), notebook_path=str(tmp_path / "notebook.ipynb"),
            project_root=str(tmp_path), venv_python="target-python", network_timeout=1,
            temp_dirs=temp_dirs,
        )
        assert result.installed is False
        assert result.decision == "manifest_constraints_deferred"
        assert result.evidence["manifest_search_status"] == "incomplete"
        assert result.evidence["constraint_status"] == "deferred"
        assert result.evidence["manifest_incomplete_files"] == [str(manifest.resolve())]
        assert result.evidence["manifest_notes"]
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []
        assert temp_dirs == []

    def test_valid_pyproject_without_dependencies_allows_resolution(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "example"\n', encoding="utf-8")
        outcome, env, registry = _run_manifest_dependency_attempt(tmp_path, project_root=tmp_path)
        assert outcome[0] is True
        assert outcome[1].evidence["constraint_status"] == "compatible"
        assert not outcome[1].evidence["declared_constraints"]
        assert registry.queried_packages == ["PyYAML"]
        assert env.install_calls

    def test_explicit_project_root_validation_is_typed(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        outside = tmp_path / "outside"
        (project / "notebooks").mkdir(parents=True)
        outside.mkdir()
        notebook = project / "notebooks" / "example.ipynb"

        valid = ManifestConstraintResolver.find_project_manifest_root(
            str(notebook), str(project)
        )
        assert valid.explicit_root_validation is not None
        assert valid.explicit_root_validation.status is ExplicitProjectRootStatus.VALID

        invalid = ManifestConstraintResolver.find_project_manifest_root(
            str(outside / "example.ipynb"), str(project)
        )
        assert invalid.explicit_root_validation is not None
        assert invalid.explicit_root_validation.status is ExplicitProjectRootStatus.INVALID

    def test_restriction_combined_from_manifests_selects_allowed_version_and_records_sources(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "requirements.txt").write_text("PyYAML>=6.0\n", encoding="utf-8")
        (tmp_path / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML<7"]\n', encoding="utf-8"
        )
        (outcome, env, registry) = _run_manifest_dependency_attempt(tmp_path, project_root=tmp_path)
        installed, inconsistency, spec = outcome
        assert installed is True
        assert spec == "PyYAML==6.0.2"
        assert env.install_calls
        assert registry.download_calls
        assert inconsistency.evidence["effective_specifier"] == "<7,>=6.0"
        assert len(inconsistency.evidence["active_constraint_sources"]) == 2

    def test_conflict_and_unavailable_version_do_not_download_or_install(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "requirements.txt").write_text("PyYAML==6.0.2\n", encoding="utf-8")
        (tmp_path / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML==7.0.0"]\n', encoding="utf-8"
        )
        outcome, env, registry = _run_manifest_dependency_attempt(tmp_path)
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "manifest_constraints_conflict"
        assert env.install_calls == []
        assert registry.queried_packages == []
        assert registry.download_calls == []

        (tmp_path / "requirements.txt").write_text("PyYAML>=7,<8\n", encoding="utf-8")
        (tmp_path / "pyproject.toml").unlink()
        outcome, env, registry = _run_manifest_dependency_attempt(tmp_path)
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "no_version_satisfies_constraint"
        assert env.install_calls == []
        assert registry.download_calls == []

    def test_target_markers_filter_active_and_inactive_constraints(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "requirements.txt").write_text(
            'PyYAML>=6; python_version >= "3.12"\n'
            'PyYAML<1; python_version < "3.12"\n',
            encoding="utf-8",
        )
        outcome, env, _ = _run_manifest_dependency_attempt(tmp_path)
        assert outcome[0] is True
        assert outcome[1].evidence["effective_specifier"] == ">=6"
        assert [
            item["active_for_target"]
            for item in outcome[1].evidence["declared_constraints"]
        ] == [True, False]
        assert env.install_calls

    def test_unavailable_target_marker_environment_fails_closed(self, tmp_path: Path) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "requirements.txt").write_text(
            'PyYAML>=6; python_version >= "3.12"\n', encoding="utf-8"
        )
        env = _MockEnv(marker_query_available=False)
        outcome, _, registry = _run_manifest_dependency_attempt(tmp_path, env=env)
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_marker_evaluation_exception_is_recorded_as_unknown_and_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".git").mkdir()
        (tmp_path / "requirements.txt").write_text(
            'PyYAML>=6; python_version >= "3.12"\n', encoding="utf-8"
        )

        def fail_evaluation(*_args: object, **_kwargs: object) -> bool:
            raise ValueError("simulated marker evaluation failure")

        monkeypatch.setattr(
            "nb_repro.application.manifest_constraint_resolver.Marker.evaluate",
            fail_evaluation,
        )
        outcome, env, registry = _run_manifest_dependency_attempt(tmp_path)
        item = outcome[1].evidence["declared_constraints"][0]
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert item["active_for_target"] is None
        assert "simulated marker evaluation failure" in item["marker_evaluation_error"]
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_automatic_root_does_not_select_user_home_git_for_temp_notebook(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "user"
        home.mkdir()
        (home / ".git").mkdir()
        (home / "requirements.txt").write_text("unrelated==1\n", encoding="utf-8")
        notebook = home / "AppData" / "Local" / "Temp" / "pytest" / "project" / "example.ipynb"
        notebook.parent.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

        result = ManifestConstraintResolver.find_project_manifest_root(str(notebook))

        assert result.status.value == "incomplete"
        assert result.root is None
        assert home / "requirements.txt" not in result.manifests

    def test_automatic_root_does_not_search_above_system_temp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parent = tmp_path / "workspace"
        parent.mkdir()
        (parent / ".git").mkdir()
        temp = parent / "temp"
        notebook = temp / "pytest" / "project" / "example.ipynb"
        notebook.parent.mkdir(parents=True)
        monkeypatch.setattr(
            "nb_repro.application.manifest_constraint_resolver.gettempdir", lambda: str(temp)
        )

        result = ManifestConstraintResolver.find_project_manifest_root(str(notebook))

        assert result.status.value == "incomplete"
        assert result.root is None

    def test_automatic_root_detects_git_repository_below_user_home(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        git = shutil.which("git")
        if git is None:
            pytest.skip("git is required to create a repository")
        home = tmp_path / "user"
        home.mkdir()
        (home / ".git").mkdir()
        project = home / "projects" / "repo"
        project.mkdir(parents=True)
        subprocess.run(
            [git, "init", "--quiet", "--template=", str(project)],
            check=True, capture_output=True, text=True,
        )
        notebooks = project / "notebooks"
        notebooks.mkdir()
        (project / "requirements.txt").write_text("demo>=1\n", encoding="utf-8")
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

        result = ManifestConstraintResolver.find_project_manifest_root(str(notebooks / "example.ipynb"))

        assert result.root == project
        assert result.status.value == "complete"
        assert result.manifests == (project / "requirements.txt",)

    def test_explicit_root_still_precedes_user_home_git(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "user"
        home.mkdir()
        (home / ".git").mkdir()
        project = home / "Temp" / "project"
        project.mkdir(parents=True)
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

        result = ManifestConstraintResolver.find_project_manifest_root(
            str(project / "example.ipynb"), str(project)
        )

        assert result.root == project
        assert result.status.value == "absent"
        assert result.explicit_root_validation is not None
        assert result.explicit_root_validation.status is ExplicitProjectRootStatus.VALID

    def test_manifest_search_is_bounded_and_uses_nearest_root(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        nested = project / "notebooks" / "deep"
        nested.mkdir(parents=True)
        (project / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        assert ManifestConstraintResolver.find_project_manifest_root(
            str(nested / "notebook.ipynb")
        ).status.value == "incomplete"

        too_deep = tmp_path
        for index in range(10):
            too_deep = too_deep / f"level{index}"
        too_deep.mkdir(parents=True)
        (tmp_path / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        assert ManifestConstraintResolver.find_project_manifest_root(
            str(too_deep / "notebook.ipynb")
        ).status.value == "incomplete"

    def test_manifests_in_nested_and_root_directories_are_combined(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        nested = project / "notebooks"
        nested.mkdir(parents=True)
        (project / ".git").mkdir()
        (nested / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        (project / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML<7"]\n', encoding="utf-8"
        )
        status, specifier, evidence = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader()).resolve_declared_constraints(str(nested / "notebook.ipynb"), "PyYAML", "target-python")
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier == ">=6,<7"
        assert len(evidence["manifest_files"]) == 2
        assert evidence["manifest_search_status"] == "complete"

        (nested / "requirements.txt").unlink()
        (project / "pyproject.toml").unlink()
        (nested / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML<7"]\n', encoding="utf-8"
        )
        (project / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        status, specifier, evidence = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader()).resolve_declared_constraints(str(nested / "notebook.ipynb"), "PyYAML", "target-python")
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier == "<7,>=6"
        assert len(evidence["manifest_files"]) == 2

    def test_same_directory_manifests_and_multiple_levels_are_all_read(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        nested = project / "one" / "two"
        nested.mkdir(parents=True)
        (project / ".git").mkdir()
        (project / "requirements.txt").write_text("PyYAML>=5\n", encoding="utf-8")
        (project / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML<9"]\n', encoding="utf-8"
        )
        (project / "one" / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        (nested / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML<8"]\n', encoding="utf-8"
        )
        status, specifier, evidence = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader()).resolve_declared_constraints(str(nested / "notebook.ipynb"), "PyYAML", "target-python")
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier == "<8,>=6,>=5,<9"
        assert len(evidence["manifest_files"]) == 4
        assert len(evidence["active_constraint_sources"]) == 4

    def test_manifests_above_git_root_are_not_read(self, tmp_path: Path) -> None:
        outside = tmp_path / "requirements.txt"
        outside.write_text("PyYAML==0.0\n", encoding="utf-8")
        project = tmp_path / "repo"
        project.mkdir()
        (project / ".git").mkdir()
        (project / "pyproject.toml").write_text(
            '[project]\ndependencies = ["PyYAML>=6"]\n', encoding="utf-8"
        )
        status, specifier, evidence = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader()).resolve_declared_constraints(str(project / "notebook.ipynb"), "PyYAML", "target-python")
        assert status is ConstraintStatus.COMPATIBLE
        assert specifier == ">=6"
        assert all(str(path).startswith(str(project)) for path in evidence["manifest_files"])
        assert str(outside) not in evidence["manifest_files"]

    def test_confirmed_absence_keeps_unrestricted_path_but_incomplete_search_blocks(self, tmp_path: Path) -> None:
        root = tmp_path / "empty-repository"
        root.mkdir()
        (root / ".git").mkdir()
        absent = ManifestConstraintResolver.find_project_manifest_root(str(root / "notebook.ipynb"))
        assert absent.status.value == "absent"
        result = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader()).resolve_declared_constraints(str(root / "notebook.ipynb"), "PyYAML", "target-python")
        assert result[0] is ConstraintStatus.COMPATIBLE
        assert result[1] is None

        deep = tmp_path
        for index in range(10):
            deep = deep / f"incomplete{index}"
        deep.mkdir(parents=True)
        outcome, env, registry = _run_manifest_dependency_attempt(deep)
        assert outcome[0] is False
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_manifest_symlink_cannot_import_constraints_from_outside_root(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").mkdir()
        outside = tmp_path / "outside-requirements.txt"
        outside.write_text("PyYAML==0.0\n", encoding="utf-8")
        try:
            (project / "requirements.txt").symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("symlink creation is unavailable")
        status, specifier, evidence = ManifestConstraintResolver(_MockEnv(), UTF8ManifestTextReader()).resolve_declared_constraints(str(project / "notebook.ipynb"), "PyYAML", "target-python")

        assert status is ConstraintStatus.DEFERRED
        assert specifier is None
        assert evidence["declared_constraints"] == []
        assert evidence["manifest_search_status"] == "incomplete"
        assert evidence["manifest_rejected_path"] == str(project / "requirements.txt")
        assert any("escapes project root" in note for note in evidence["manifest_notes"])
        outcome, env, registry = _run_manifest_dependency_attempt(project)
        assert outcome[0] is False
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    @pytest.mark.parametrize("parent_name", ["Users/asus", "trabajo"])
    def test_ancestor_requirements_without_project_marker_are_not_used(
        self, tmp_path: Path, parent_name: str
    ) -> None:
        foreign = tmp_path.joinpath(*parent_name.split("/"))
        project = foreign / "proyecto"
        notebook_dir = project / "notebooks"
        notebook_dir.mkdir(parents=True)
        (foreign / "requirements.txt").write_text("PyYAML==0.0\n", encoding="utf-8")
        outcome, env, registry = _run_manifest_dependency_attempt(
            project, notebook_path=notebook_dir / "ejemplo.ipynb"
        )
        assert outcome[0] is False
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert "provide project_root" in outcome[1].evidence["manifest_search_detail"]
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_requirements_only_without_project_root_evidence_is_incomplete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "requirements.txt").write_text("PyYAML==6.0.2\n", encoding="utf-8")

        original_exists = Path.exists

        def exists_without_git(path: Path) -> bool:
            if path.name == ".git":
                return False
            return original_exists(path)

        monkeypatch.setattr(Path, "exists", exists_without_git)
        outcome, env, registry = _run_manifest_dependency_attempt(project)
        assert outcome[0] is False
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_explicit_project_root_without_git_applies_manifest(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "requirements.txt").write_text("PyYAML==6.0.2\n", encoding="utf-8")
        outcome, env, registry = _run_manifest_dependency_attempt(project, project_root=project)
        assert outcome[0] is True
        assert outcome[1].evidence["manifest_search_status"] == "complete"
        assert outcome[1].evidence["effective_specifier"] == "==6.0.2"
        assert registry.download_calls
        assert env.install_calls

    def test_explicit_project_root_outside_notebook_fails_closed(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        unrelated = tmp_path / "unrelated"
        project.mkdir()
        unrelated.mkdir()
        (unrelated / "requirements.txt").write_text("PyYAML==6.0.2\n", encoding="utf-8")
        outcome, env, registry = _run_manifest_dependency_attempt(
            project, notebook_path=unrelated / "notebook.ipynb", project_root=project
        )
        assert outcome[0] is False
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_explicit_project_root_with_no_manifests_confirms_absence(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / "notebooks").mkdir(parents=True)
        result = ManifestConstraintResolver.find_project_manifest_root(
            str(project / "notebooks" / "notebook.ipynb"), str(project)
        )
        assert result.status.value == "absent"
        outcome, env, registry = _run_manifest_dependency_attempt(project, project_root=project)
        assert outcome[0] is True
        assert outcome[1].evidence["manifest_search_status"] == "absent"
        assert registry.queried_packages == ["PyYAML"]
        assert registry.download_calls
        assert env.install_calls

    @pytest.mark.parametrize("limit_kind", ["depth", "files"])
    def test_incomplete_requirements_inclusions_defer_before_registry_or_install(
        self, tmp_path: Path, limit_kind: str
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").mkdir()
        if limit_kind == "depth":
            chain = [project / f"level{index}.txt" for index in range(1, 11)]
            (project / "requirements.txt").write_text("-r level1.txt\n", encoding="utf-8")
            for index, path in enumerate(chain):
                content = "-r level" + str(index + 2) + ".txt\n" if index < len(chain) - 1 else "PyYAML==6.0.2\n"
                path.write_text(content, encoding="utf-8")
            expected_note = "depth limit"
        else:
            included = [project / f"dep{index}.txt" for index in range(65)]
            (project / "requirements.txt").write_text(
                "".join(f"-r {path.name}\n" for path in included), encoding="utf-8"
            )
            for path in included:
                path.write_text("PyYAML==6.0.2\n", encoding="utf-8")
            expected_note = "file limit"

        outcome, env, registry = _run_manifest_dependency_attempt(project)
        assert outcome[0] is False
        assert outcome[1].evidence["decision"] == "manifest_constraints_deferred"
        assert outcome[1].evidence["manifest_search_status"] == "incomplete"
        assert outcome[1].evidence["manifest_incomplete_files"]
        assert any(
            expected_note in note for note in outcome[1].evidence["manifest_notes"]
        )
        assert registry.queried_packages == []
        assert registry.download_calls == []
        assert env.install_calls == []

    def test_complete_empty_requirements_inclusion_remains_unrestricted(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        (project / "notebooks").mkdir(parents=True)
        (project / ".git").mkdir()
        (project / "requirements.txt").write_text("-r empty.txt\n", encoding="utf-8")
        (project / "empty.txt").write_text("# no constraints\n", encoding="utf-8")

        outcome, env, registry = _run_manifest_dependency_attempt(project)
        assert outcome[0] is True
        assert outcome[1].evidence["manifest_search_status"] == "complete"
        assert outcome[1].evidence["constraint_status"] == "compatible"
        assert outcome[1].evidence["effective_specifier"] is None
        assert registry.queried_packages == ["PyYAML"]
        assert registry.download_calls
        assert env.install_calls

    def test_git_file_is_a_valid_root_boundary(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / ".git").write_text("gitdir: C:/git/metadata\n", encoding="utf-8")
        (project / "requirements.txt").write_text("PyYAML>=6\n", encoding="utf-8")
        result = ManifestConstraintResolver.find_project_manifest_root(
            str(project / "notebook.ipynb")
        )
        assert result.status.value == "complete"
        assert result.root == project
        assert result.manifests == (project / "requirements.txt",)


class TestOrchestratorDependencyTreatment:
    """Verify end-to-end dependency resolution and rejection paths with mocked ports."""

    def test_unknown_nominal_distribution_is_verified_and_reexecuted(self) -> None:
        module = "demoalpha"
        origin = evaluate_module_origin(
            module, stdlib_modules=frozenset(), has_local_module=False
        )
        assert origin.is_external_candidate is True
        assert origin.candidate_packages == ("demoalpha",)
        assert origin.reason == "normalized_candidate_requires_record_verification"
        assert is_module_provided_by_wheel(origin, frozenset({module}))

        registry = _MockRegistry(
            metadata_by_pkg={
                module: {
                    "info": {"name": module},
                    "releases": {"1.0.0": [{
                        "filename": "demoalpha-1.0.0-py3-none-any.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/demoalpha-1.0.0-py3-none-any.whl",
                        "digests": {"sha256": "a" * 64},
                        "yanked": False,
                    }]},
                }
            },
            wheel_modules=frozenset({module}),
        )
        env = _MockEnv()
        kernel = _ScriptedKernel({
            1: (CellOutput(output_type="error", ename="ModuleNotFoundError",
                           evalue="No module named 'demoalpha'"),),
            2: (CellOutput(output_type="stream", name="stdout", text="ok\n"),),
        })
        orchestrator = ReproducibilityOrchestrator(
            _MockFS(_sample_doc("import demoalpha\nprint('ok')")), env, kernel,
            registry_port=registry, cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH, config=RuntimeConfig(max_retries=2), safety_confirmed=True
        )
        assert registry.queried_packages == [module]
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("demoalpha==1.0.0",)
        assert report.final_status is ExecutionStatus.MATCHED
        assert len(report.cycles) == 2
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[0].evidence["mapping_source"] == "pypi_record_verified"

    def test_resolves_divergent_package_and_reexecutes_to_matched(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),),
                2: (CellOutput(output_type="stream", name="stdout", text="ok\n"),),
            }
        )
        orchestrator = ReproducibilityOrchestrator(fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert len(report.cycles) == 2
        assert registry.queried_packages == ["PyYAML"]
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)
        assert len(report.inconsistencies) == 1
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[0].evidence["package_name"] == "PyYAML"

    def test_prevents_repetitive_install_when_module_still_missing_after_install(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        # Even after PyYAML is installed in cycle 1, cycle 2 still raises ModuleNotFoundError for 'yaml'
        kernel = _ScriptedKernel(
            {
                1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),),
                2: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),),
            }
        )
        orchestrator = ReproducibilityOrchestrator(fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=5),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 2  # Did NOT keep looping up to 6 cycles
        assert len(env.install_calls) == 1
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED
        assert report.inconsistencies[-1].resolution_status is ResolutionStatus.UNRESOLVED

        # The first cycle must reflect the final verification result too.
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.UNRESOLVED
        )

    def test_rejects_local_module_and_non_installable_import_error_without_querying_pypi(self) -> None:
        doc = _sample_doc("import my_local_mod")
        fs = _MockFS(doc, local_modules={"my_local_mod"})
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'my_local_mod'"),)}
        )
        orchestrator = ReproducibilityOrchestrator(fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())
        report = orchestrator.verify_notebook(TEST_NOTEBOOK_PATH, RuntimeConfig(), safety_confirmed=True)

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert registry.queried_packages == []
        assert env.install_calls == []
        assert report.inconsistencies[0].evidence["decision"] == "local_module_not_installable"

        # Non-installable ImportError
        kernel2 = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ImportError", evalue="cannot import name 'Foo' from 'bar'"),)}
        )
        orchestrator2 = ReproducibilityOrchestrator(fs, env, kernel2, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader())
        rep2 = orchestrator2.verify_notebook(TEST_NOTEBOOK_PATH, RuntimeConfig(), safety_confirmed=True)
        assert len(rep2.cycles) == 1
        assert registry.queried_packages == []
        assert rep2.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED

    def test_rejects_wheel_record_mismatch_network_error_and_pip_failure(self) -> None:
        doc = _sample_doc("import custom_pkg")
        fs = _MockFS(doc)
        env = _MockEnv()

        # RECORD does not provide 'custom_pkg'
        reg_mismatch = _MockRegistry(
            metadata_by_pkg={
                "custom-pkg": {
                    "info": {"name": "custom-pkg"},
                    "releases": {
                        "1.0.0": [
                            {
                                "filename": "custom_pkg-1.0.0-py3-none-any.whl",
                                "packagetype": "bdist_wheel",
                                "url": "https://example.test/custom_pkg-1.0.0-py3-none-any.whl",
                                "digests": {"sha256": "a" * 64},
                                "yanked": False,
                            }
                        ]
                    },
                }
            },
            wheel_modules=frozenset({"unrelated_module"}),
        )
        kernel = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'custom_pkg'"),)}
        )
        rep = ReproducibilityOrchestrator(fs, env, kernel, registry_port=reg_mismatch, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()).verify_notebook(
            TEST_NOTEBOOK_PATH, RuntimeConfig(), safety_confirmed=True
        )
        assert env.install_calls == []
        assert rep.inconsistencies[0].evidence["decision"] == "wheel_record_module_mismatch"

        # Network error
        reg_net = _MockRegistry(lookup_error=RegistryLookupError("Connection timed out"))
        kernel_net = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'custom_pkg'"),)}
        )
        rep_net = ReproducibilityOrchestrator(fs, env, kernel_net, registry_port=reg_net, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()).verify_notebook(
            TEST_NOTEBOOK_PATH, RuntimeConfig(), safety_confirmed=True
        )
        assert rep_net.inconsistencies[0].evidence["decision"] == "registry_lookup_error"
        assert env.install_calls == []

        # pip install failure
        env_fail = _MockEnv(install_ok=False, install_err="ResolutionImpossible")
        reg_ok = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel_fail = _ScriptedKernel(
            {1: (CellOutput(output_type="error", ename="ModuleNotFoundError", evalue="No module named 'yaml'"),)}
        )
        rep_pip = ReproducibilityOrchestrator(_MockFS(_sample_doc()), env_fail, kernel_fail, registry_port=reg_ok, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()).verify_notebook(
            TEST_NOTEBOOK_PATH, RuntimeConfig(), safety_confirmed=True
        )
        assert rep_pip.final_status is ExecutionStatus.FAILED
        assert len(rep_pip.cycles) == 1
        assert rep_pip.inconsistencies[0].evidence["decision"] == "pip_install_failed"


    def test_verifies_installed_dependency_when_no_retries_are_allowed(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="stream",
                        name="stdout",
                        text="ok\n",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        # Se ejecuta el ciclo inicial y una reejecución de verificación.
        assert len(report.cycles) == 2
        assert kernel.cycle == 2

        # La dependencia se instala una sola vez.
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)

        # La segunda ejecución supera el error original.
        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True

        # La inconsistencia termina resuelta.
        assert len(report.inconsistencies) == 1
        assert (
            report.inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

        # El primer ciclo refleja también el estado final actualizado.
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

    def test_resolves_dependency_and_detects_next_cell_error(self) -> None:
        doc = NotebookDoc(
            path=TEST_NOTEBOOK_PATH,
            cells=(
                CodeCell(
                    id="c1",
                    index=0,
                    source="import yaml\nprint('ok')",
                    outputs=(
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="ok\n",
                        ),
                    ),
                ),
                CodeCell(
                    id="c2",
                    index=1,
                    source="print('second cell')",
                    outputs=(
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="second ok\n",
                        ),
                    ),
                ),
            ),
            metadata={
                "language_info": {
                    "name": "python",
                    "version": "3.12.0",
                }
            },
        )

        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )

        kernel = _PerCellScriptedKernel(
            {
                1: {
                    "c1": (
                        CellOutput(
                            output_type="error",
                            ename="ModuleNotFoundError",
                            evalue="No module named 'yaml'",
                        ),
                    ),
                    "c2": (
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="second ok\n",
                        ),
                    ),
                },
                2: {
                    "c1": (
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="ok\n",
                        ),
                    ),
                    "c2": (
                        CellOutput(
                            output_type="error",
                            ename="ValueError",
                            evalue="invalid value",
                        ),
                    ),
                },
                3: {
                    "c1": (
                        CellOutput(
                            output_type="stream",
                            name="stdout",
                            text="ok\n",
                        ),
                    ),
                    "c2": (
                        CellOutput(
                            output_type="error",
                            ename="ValueError",
                            evalue="invalid value",
                        ),
                    ),
                },
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs,
            env,
            kernel,
            registry_port=registry,
            cell_transformer=IPythonCellTransformer(),
            manifest_text_reader=UTF8ManifestTextReader(),
        )

        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 3
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)

        # La dependencia original fue resuelta tras reejecutar c1.
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[0].cell_id == "c1"
        assert report.inconsistencies[0].cycle_number == 1

        # El ValueError independiente se registra en los ciclos 2 y 3.
        assert len(report.inconsistencies) == 3

        for inconsistency, cycle_number in zip(
            report.inconsistencies[1:], (2, 3)
        ):
            assert inconsistency.cell_id == "c2"
            assert "ValueError" in inconsistency.manifestation
            assert inconsistency.resolution_status is ResolutionStatus.UNRESOLVED
            assert inconsistency.cycle_number == cycle_number

        # El primer ciclo también refleja el estado final de la dependencia.
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

    def test_ambiguous_module_is_not_queried_or_installed(self) -> None:
        doc = _sample_doc("import google")
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'google'",
                    ),
                )
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            RuntimeConfig(),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert registry.queried_packages == []
        assert env.install_calls == []

        inconsistency = report.inconsistencies[0]
        assert inconsistency.resolution_status is ResolutionStatus.AMBIGUOUS
        assert inconsistency.evidence["decision"] == "ambiguous_import_mapping"
        assert inconsistency.evidence["candidate_packages"]


    def test_does_not_reinstall_dependency_when_verification_fails_with_no_retries(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.inconsistencies) == 2

        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 2
        assert all(
            item.resolution_status is ResolutionStatus.UNRESOLVED
            for item in dependency_inconsistencies
        )

        assert (
            report.inconsistencies[0].resolution_status
            is ResolutionStatus.UNRESOLVED
        )
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.UNRESOLVED
        )

    def test_keeps_dependency_detected_when_verification_is_inconclusive(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ValueError",
                        evalue="Unexpected error during verification",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1

        assert report.final_status is ExecutionStatus.FAILED

        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 1
        assert (
            dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

    def test_reports_timeout_when_dependency_verification_times_out(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )

        class _TimeoutOnSecondCycle(_ScriptedKernel):
            def execute_cell(
                self,
                cell: CodeCell,
                cell_timeout: float,
                max_output_bytes: int,
            ) -> CodeCell:
                if self.cycle == 2:
                    raise TimeoutError("Verification timed out")
                return super().execute_cell(
                    cell, cell_timeout, max_output_bytes
                )

        kernel = _TimeoutOnSecondCycle(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1
        assert report.cycles[-1].status is ExecutionStatus.TIMEOUT
        assert report.final_status is ExecutionStatus.TIMEOUT

        # La dependencia original queda DETECTED porque no pudo verificarse.
        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 1
        assert (
            dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

        # El primer ciclo conserva también el estado DETECTED.
        cycle_dependency_inconsistencies = [
            item
            for item in report.cycles[0].inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(cycle_dependency_inconsistencies) == 1
        assert (
            cycle_dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

    def test_reports_failed_when_dependency_verification_crashes(self) -> None:
        doc = _sample_doc()
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )

        class _CrashOnSecondCycle(_ScriptedKernel):
            def execute_cell(
                self,
                cell: CodeCell,
                cell_timeout: float,
                max_output_bytes: int,
            ) -> CodeCell:
                if self.cycle == 2:
                    raise KernelExecutionError("Kernel crashed")
                return super().execute_cell(
                    cell, cell_timeout, max_output_bytes
                )

        kernel = _CrashOnSecondCycle(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
            }
        )

        orchestrator = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        )
        report = orchestrator.verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert len(env.install_calls) == 1
        assert report.cycles[-1].status is ExecutionStatus.FAILED
        assert report.final_status is ExecutionStatus.FAILED

        # La dependencia original queda DETECTED porque no pudo verificarse.
        dependency_inconsistencies = [
            item
            for item in report.inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(dependency_inconsistencies) == 1
        assert (
            dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

        # El primer ciclo conserva también el estado DETECTED.
        cycle_dependency_inconsistencies = [
            item
            for item in report.cycles[0].inconsistencies
            if item.category is InconsistencyCategory.DEPENDENCY
        ]

        assert len(cycle_dependency_inconsistencies) == 1
        assert (
            cycle_dependency_inconsistencies[0].resolution_status
            is ResolutionStatus.DETECTED
        )

    @pytest.mark.parametrize("mod", ["distutils", "imp"])
    def test_orchestrator_rejects_retired_stdlib_module_without_querying_pypi(
        self, mod: str
    ) -> None:
        doc = _sample_doc(f"import {mod}")
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry()
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue=f"No module named '{mod}'",
                    ),
                )
            }
        )

        report = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        ).verify_notebook(TEST_NOTEBOOK_PATH, RuntimeConfig(), safety_confirmed=True)

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 1
        assert registry.queried_packages == []
        assert env.install_calls == []
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.UNRESOLVED
        assert (
            report.inconsistencies[0].evidence["decision"]
            == "retired_stdlib_module_python_incompatibility"
        )

    def test_same_cell_multiple_missing_imports_marks_first_resolved(self) -> None:
        doc = _sample_doc("import yaml\nimport requests\nprint('ok')")
        fs = _MockFS(doc)
        env = _MockEnv()
        requests_meta = {
            "info": {"name": "requests", "requires_python": ">=3.8"},
            "releases": {
                "2.32.3": [
                    {
                        "filename": "requests-2.32.3-py3-none-any.whl",
                        "packagetype": "bdist_wheel",
                        "url": "https://example.test/requests-2.32.3-py3-none-any.whl",
                        "digests": {"sha256": "b" * 64},
                        "requires_python": ">=3.8",
                        "yanked": False,
                    }
                ]
            },
        }
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata(), "requests": requests_meta},
            wheel_modules=frozenset({"yaml", "requests"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'requests'",
                    ),
                ),
                3: (
                    CellOutput(
                        output_type="stream",
                        name="stdout",
                        text="ok\n",
                    ),
                ),
            }
        )

        report = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        ).verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=2),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.MATCHED
        assert report.exact_match is True
        assert len(report.cycles) == 3
        assert report.installed_dependencies == ("PyYAML==6.0.2", "requests==2.32.3")
        assert len(report.inconsistencies) == 2
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[1].resolution_status is ResolutionStatus.RESOLVED
        assert (
            report.cycles[0].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )
        assert (
            report.cycles[1].inconsistencies[0].resolution_status
            is ResolutionStatus.RESOLVED
        )

    def test_grace_verification_cycle_does_not_install_new_dependency_when_max_retries_zero(
        self,
    ) -> None:
        doc = _sample_doc("import yaml\nimport requests\nprint('ok')")
        fs = _MockFS(doc)
        env = _MockEnv()
        registry = _MockRegistry(
            metadata_by_pkg={"PyYAML": _yaml_metadata()},
            wheel_modules=frozenset({"yaml"}),
        )
        kernel = _ScriptedKernel(
            {
                1: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'yaml'",
                    ),
                ),
                2: (
                    CellOutput(
                        output_type="error",
                        ename="ModuleNotFoundError",
                        evalue="No module named 'requests'",
                    ),
                ),
            }
        )

        report = ReproducibilityOrchestrator(
            fs, env, kernel, registry_port=registry, cell_transformer=IPythonCellTransformer(), manifest_text_reader=UTF8ManifestTextReader()
        ).verify_notebook(
            TEST_NOTEBOOK_PATH,
            config=RuntimeConfig(max_retries=0),
            safety_confirmed=True,
        )

        assert report.final_status is ExecutionStatus.FAILED
        assert len(report.cycles) == 2
        assert kernel.cycle == 2
        assert registry.queried_packages == ["PyYAML"]
        assert len(env.install_calls) == 1
        assert report.installed_dependencies == ("PyYAML==6.0.2",)
        assert report.inconsistencies[0].resolution_status is ResolutionStatus.RESOLVED
        assert report.inconsistencies[1].resolution_status is ResolutionStatus.UNRESOLVED
        assert report.inconsistencies[1].evidence["decision"] == "max_retries_exhausted"
