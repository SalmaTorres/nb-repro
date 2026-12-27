from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from nb_repro.adapters.secondary.manifest_text_reader import UTF8ManifestTextReader
from nb_repro.domain.manifest_parser import (
    CondaDeclarationKind,
    ConstraintStatus,
    DependencyManifestParser,
    ManifestAnalysis,
    ManifestIssue,
    ManifestIssueKind,
)


def parser(tmp_path: Path, **kwargs: int) -> DependencyManifestParser:
    return DependencyManifestParser(tmp_path, **kwargs)


def test_manifest_content_is_supplied_by_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path.resolve()
    contents = {
        root / "requirements.txt": "first>=1\n-r nested.txt\n",
        root / "nested.txt": "second<3\n",
        root / "pyproject.toml": '[project]\ndependencies = ["third==2"]\n',
    }
    calls: list[Path] = []

    def read_text(path: Path) -> str:
        calls.append(path)
        return contents[path]

    def unexpected_read(*args: object, **kwargs: object) -> str:
        raise AssertionError("Parser attempted a direct filesystem read")

    monkeypatch.setattr(Path, "read_text", unexpected_read)
    requirements = parser(root).parse_requirements("requirements.txt", read_text=read_text)
    project = parser(root).parse_pyproject("pyproject.toml", read_text=read_text)
    assert calls == list(contents)
    assert [(item.package_name, item.source_file, item.line_number) for item in requirements.constraints] == [
        ("first", str(root / "requirements.txt"), 1),
        ("second", str(root / "nested.txt"), 1),
    ]
    assert project.constraints[0].package_name == "third"
    assert project.constraints[0].source_file == str(root / "pyproject.toml")
    assert not requirements.incomplete and not project.incomplete


def test_reader_errors_preserve_manifest_results(tmp_path: Path) -> None:
    def failing_reader(path: Path) -> str:
        raise OSError("read failed")

    requirements = parser(tmp_path).parse_requirements("requirements.txt", read_text=failing_reader)
    project = parser(tmp_path).parse_pyproject("pyproject.toml", read_text=failing_reader)
    assert requirements.incomplete is True
    assert project.incomplete is True
    for result in (requirements, project):
        assert result.issues[0].kind is ManifestIssueKind.READ_ERROR
        assert result.issues[0].detail == result.notes[0]
        assert "read failed" in result.notes[0]


def test_parses_normalized_names_extras_markers_and_provenance(tmp_path: Path) -> None:
    req = tmp_path / "requirements.txt"
    req.write_text('Fancy_Pkg[extra]>=1.2,<2 ; python_version < "3.14"\n', encoding="utf-8")
    result = parser(tmp_path).parse_requirements(req, read_text=UTF8ManifestTextReader())
    item = result.constraints[0]
    assert item.package_name == "fancy-pkg"
    assert item.specifier == "<2,>=1.2"
    assert item.marker == 'python_version < "3.14"'
    assert item.extras == ("extra",)
    assert item.source_file == str(req.resolve())
    assert item.line_number == 1


@pytest.mark.parametrize(
    ("specs", "expected"),
    [
        ([">=1,<2", ">=1.5,<3"], ConstraintStatus.COMPATIBLE),
        (["==1.0", ">=2"], ConstraintStatus.CONFLICT),
        (["==1.0rc1"], ConstraintStatus.NO_STABLE_VERSION),
        (["~=1.4.5"], ConstraintStatus.COMPATIBLE),
        (["!=1.5", ">=1,<2"], ConstraintStatus.COMPATIBLE),
        (["==1.5", "!=1.5"], ConstraintStatus.CONFLICT),
        ([">1.0.0.1,<1.0.0.2"], ConstraintStatus.INDETERMINATE),
        ([">=2!1.0,<2!2.0"], ConstraintStatus.COMPATIBLE),
        ([">1.0.post1,<1.0.post3"], ConstraintStatus.COMPATIBLE),
        ([">1.0+local,<1.1"], ConstraintStatus.COMPATIBLE),
        ([">=1,<2,!=1,!=1.post1,!=1.post2,!=1.dev1,!=1+local,!=2.dev1,!=1.0.0,!=1.0.0.1,!=1.0.1,!=1.1,!=1.1.0"], ConstraintStatus.COMPATIBLE),
    ],
)
def test_analyzes_intersections(tmp_path: Path, specs: list[str], expected: ConstraintStatus) -> None:
    (tmp_path / "requirements.txt").write_text(
        "\n".join(f"demo{spec}" for spec in specs), encoding="utf-8"
    )
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert result.analyze_package("DEMO").status is expected


@pytest.mark.parametrize(
    ("specifiers", "expected"),
    [
        # Arbitrary equality compares the original version text; normal == uses
        # PEP 440 normalization and can therefore accept equivalent spellings.
        (["===1.0", ">=1,<2"], ConstraintStatus.COMPATIBLE),
        (["===1.0", "==2.0"], ConstraintStatus.CONFLICT),
        (["===1.0", "===1.0.0"], ConstraintStatus.CONFLICT),
        (["===1.0", "===1.0"], ConstraintStatus.COMPATIBLE),
        (["===1.0", "==1.0.0"], ConstraintStatus.COMPATIBLE),
        (["===1.0.0", "==1.0"], ConstraintStatus.COMPATIBLE),
        (["===1.0", "==1.0+local"], ConstraintStatus.CONFLICT),
        # PEP 440 normalizes release components for == comparisons.
        (["==1.0", "==1.0.0"], ConstraintStatus.COMPATIBLE),
        (["==1.0+local", "==1.0"], ConstraintStatus.COMPATIBLE),
        (["==1.0+local", "==1.0+other"], ConstraintStatus.CONFLICT),
        # A prefix wildcard is a range, while an exact version outside it proves conflict.
        (["==1.0.*", "==1.0.5"], ConstraintStatus.COMPATIBLE),
        (["==1.0.*", "==2.0"], ConstraintStatus.CONFLICT),
        (["==1.0.*", "!=1.0.5", "==1.0.5"], ConstraintStatus.CONFLICT),
    ],
)
def test_pep440_exact_wildcard_normalization_and_local_pin_semantics(
    tmp_path: Path, specifiers: list[str], expected: ConstraintStatus
) -> None:
    (tmp_path / "requirements.txt").write_text(
        "\n".join(f"demo{specifier}" for specifier in specifiers), encoding="utf-8"
    )
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader()).analyze_package("demo")
    assert result.status is expected


@pytest.mark.parametrize(
    "lines",
    [
        ['demo==1; python_version < "3.10"', 'demo==2; python_version >= "3.10"'],
        ['demo==1; python_version < "3.12"', 'demo==2; python_version >= "3.10"'],
    ],
)
def test_marked_constraints_are_deferred_until_target_environment_is_known(
    tmp_path: Path, lines: list[str]
) -> None:
    (tmp_path / "requirements.txt").write_text("\n".join(lines), encoding="utf-8")
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader()).analyze_package("demo")
    assert result.status is ConstraintStatus.DEFERRED
    assert [item.marker for item in result.constraints] == [line.split(";", 1)[1].strip() for line in lines]


def test_narrow_and_adjacent_ranges_are_never_declared_conflicts_without_proof(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("demo>1.0.0.1\ndemo<1.0.0.2\n", encoding="utf-8")
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader()).analyze_package("demo")
    assert result.status is ConstraintStatus.INDETERMINATE

    (tmp_path / "requirements.txt").write_text("demo==1!2.0\ndemo!=1!2.0\n", encoding="utf-8")
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader()).analyze_package("demo")
    assert result.status is ConstraintStatus.CONFLICT


def test_combines_requirements_and_pyproject_as_separate_results(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("demo>=1\n", encoding="utf-8")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\ndependencies = ["demo<2; python_version >= \\\"3.12\\\"", "other[fast]==4"]\n',
        encoding="utf-8",
    )
    result = parser(tmp_path).parse_pyproject(pyproject, read_text=UTF8ManifestTextReader())
    assert len(result.for_package("demo")) == 1
    assert result.for_package("other")[0].extras == ("fast",)
    assert result.for_package("other")[0].line_number is None
    assert result.for_package("other")[0].source_file == str(pyproject.resolve())


def test_nested_includes_keep_source_and_detect_cycle_and_depth(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("-r sub/one.txt\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/one.txt").write_text("one>=1\n-r two.txt\n", encoding="utf-8")
    (tmp_path / "sub/two.txt").write_text("two<3\n-r one.txt\n", encoding="utf-8")
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [item.package_name for item in result.constraints] == ["one", "two"]
    assert result.constraints[1].source_file.endswith("two.txt")
    assert any("cycle" in note for note in result.notes)

    limited = parser(tmp_path, max_depth=0).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert not limited.constraints
    assert any("depth limit" in note for note in limited.notes)
    assert limited.incomplete is True


def test_includes_accept_internal_absolute_paths_and_deduplicate_equivalent_paths(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    target = sub / "deps.txt"
    target.write_text("one>=1\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text(
        "-r sub/deps.txt\n-r sub/../sub/deps.txt\n-r " + str(target) + "\n", encoding="utf-8"
    )
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [item.package_name for item in result.constraints] == ["one"]
    assert result.constraints[0].source_file == str(target.resolve())


def test_internal_symlink_include_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "real.txt").write_text("inside>=1\n", encoding="utf-8")
    try:
        (tmp_path / "alias.txt").symlink_to(tmp_path / "real.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    (tmp_path / "requirements.txt").write_text("-r alias.txt\n", encoding="utf-8")
    result = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [item.package_name for item in result.constraints] == ["inside"]


def test_file_limit_and_invalid_or_noninstallable_entries_are_notes(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text(
        "-r a.txt\n-e .\n--index-url https://example.test/simple\nbad !!!\nthing @ https://example.test/thing.whl\n",
        encoding="utf-8",
    )
    (tmp_path / "a.txt").write_text("one>=1\n-r b.txt\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("two>=1\n", encoding="utf-8")
    result = parser(tmp_path, max_files=2).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [item.package_name for item in result.constraints] == ["one"]
    assert len(result.notes) >= 5
    assert any("file limit" in note for note in result.notes)
    assert result.incomplete is True


def test_rejects_absolute_escape_and_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("evil>=1\n", encoding="utf-8")
    (root / "requirements.txt").write_text(f"-r {outside}\n", encoding="utf-8")
    result = parser(root).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert not result.constraints
    assert any("escapes project root" in note for note in result.notes)
    with pytest.raises(ValueError, match="escapes project root"):
        parser(root).parse_requirements(outside, read_text=UTF8ManifestTextReader())

    try:
        (root / "link.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    (root / "requirements.txt").write_text("-r link.txt\n", encoding="utf-8")
    linked = parser(root).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert not linked.constraints
    assert any("escapes project root" in note for note in linked.notes)


def test_missing_empty_and_invalid_manifests_report_notes(tmp_path: Path) -> None:
    result = parser(tmp_path).parse_requirements("missing.txt", read_text=UTF8ManifestTextReader())
    assert not result.constraints
    assert result.notes
    (tmp_path / "empty.txt").write_text("# nothing\n", encoding="utf-8")
    empty = parser(tmp_path).parse_requirements("empty.txt", read_text=UTF8ManifestTextReader())
    assert not empty.constraints
    assert empty.incomplete is False
    (tmp_path / "bad.toml").write_text("[project\n", encoding="utf-8")
    assert parser(tmp_path).parse_pyproject("bad.toml", read_text=UTF8ManifestTextReader()).notes


def test_analysis_legacy_construction_and_immutability() -> None:
    result = ManifestAnalysis((), ("note",), True)
    assert result.constraints == ()
    assert result.notes == ("note",)
    assert result.incomplete is True
    assert result.issues == ()
    with pytest.raises(FrozenInstanceError):
        result.incomplete = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.issues = ()  # type: ignore[misc]
    issue = ManifestIssue(ManifestIssueKind.READ_ERROR, "requirements.txt", 3, "read failed")
    for field, value in (
        ("kind", ManifestIssueKind.FILE_LIMIT),
        ("source_file", "other.txt"),
        ("line_number", 4),
        ("detail", "changed"),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(issue, field, value)


def test_processing_issues_preserve_notes_and_sources(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text(
        "demo>=1\ninvalid !!!\n-e .\nother @ https://example.test/a.whl\n-r missing.txt\n",
        encoding="utf-8",
    )
    result = parser(tmp_path).parse_requirements(requirements, read_text=UTF8ManifestTextReader())
    assert result.incomplete is True
    assert [item.package_name for item in result.constraints] == ["demo"]
    assert [(issue.kind, issue.line_number) for issue in result.issues] == [
        (ManifestIssueKind.INVALID_REQUIREMENT, 2),
        (ManifestIssueKind.OMITTED_ENTRY, 3),
        (ManifestIssueKind.OMITTED_ENTRY, 4),
        (ManifestIssueKind.READ_ERROR, None),
    ]
    assert all(isinstance(issue, ManifestIssue) for issue in result.issues)
    assert [issue.source_file for issue in result.issues] == [
        str(requirements.resolve()), str(requirements.resolve()),
        str(requirements.resolve()), str((tmp_path / "missing.txt").resolve()),
    ]
    assert tuple(issue.detail for issue in result.issues) == result.notes


@pytest.mark.parametrize(
    ("contents", "kind", "incomplete"),
    [
        ("[project\n", ManifestIssueKind.INVALID_TOML, True),
        ("[tool.example]\n", ManifestIssueKind.INVALID_STRUCTURE, False),
        ('[project]\ndependencies = "demo<2"\n', ManifestIssueKind.INVALID_STRUCTURE, True),
        ('[project]\ndependencies = [42]\n', ManifestIssueKind.INVALID_REQUIREMENT, False),
    ],
)
def test_pyproject_issues_report_completion(
    tmp_path: Path, contents: str, kind: ManifestIssueKind, incomplete: bool
) -> None:
    manifest = tmp_path / "pyproject.toml"
    manifest.write_text(contents, encoding="utf-8")
    result = parser(tmp_path).parse_pyproject(manifest, read_text=UTF8ManifestTextReader())
    assert result.incomplete is incomplete
    assert result.constraints == ()
    assert len(result.issues) == 1
    assert result.issues[0].kind is kind
    assert result.issues[0].source_file == str(manifest.resolve())
    assert result.issues[0].line_number is None
    assert result.issues[0].detail == result.notes[0]


def test_missing_pyproject_reports_read_error(tmp_path: Path) -> None:
    manifest = tmp_path / "missing.toml"
    result = parser(tmp_path).parse_pyproject(manifest, read_text=UTF8ManifestTextReader())
    assert result.incomplete is True
    assert result.issues[0].kind is ManifestIssueKind.READ_ERROR
    assert result.issues[0].source_file == str(manifest.resolve())
    assert result.issues[0].detail == result.notes[0]


def test_environment_preserves_conda_and_parses_pip(tmp_path: Path) -> None:
    manifest = tmp_path / "environment.yaml"
    manifest.write_text(
        'dependencies:\n  - python=3.12\n  - pip\n  - conda-forge::numpy=1.26\n'
        '  - libxml2>=2\n  - pip:\n      - \'PyYAML>=6; python_version >= "3.12"\'\n'
        '      - "requests[socks]<3"\n', encoding="utf-8",
    )
    result = parser(tmp_path).parse_environment(manifest, read_text=UTF8ManifestTextReader())
    assert not result.incomplete
    assert [(c.package_name, c.specifier) for c in result.constraints] == [("pyyaml", ">=6"), ("requests", "<3")]
    assert result.constraints[0].marker == 'python_version >= "3.12"'
    assert result.constraints[1].extras == ("socks",)
    assert all(c.source_file == str(manifest.resolve()) for c in result.constraints)
    assert [(d.raw, d.name, d.kind) for d in result.conda_declarations] == [
        ("python=3.12", "python", CondaDeclarationKind.CONTEXT),
        ("pip", "pip", CondaDeclarationKind.CONTEXT),
        ("conda-forge::numpy=1.26", "numpy", CondaDeclarationKind.UNTRANSLATED),
        ("libxml2>=2", "libxml2", CondaDeclarationKind.UNTRANSLATED),
    ]
    assert all(d.source_file == str(manifest.resolve()) and d.reason for d in result.conda_declarations)


@pytest.mark.parametrize(("contents", "kind"), [
    ("dependencies: [\n", ManifestIssueKind.INVALID_YAML),
    ("dependencies: [2025-99-99]\n", ManifestIssueKind.INVALID_YAML),
    ("- python\n", ManifestIssueKind.INVALID_STRUCTURE),
    ("dependencies: wrong\n", ManifestIssueKind.INVALID_STRUCTURE),
    ("dependencies: [{pip: wrong}]\n", ManifestIssueKind.INVALID_STRUCTURE),
    ("dependencies: [{pip: [42]}]\n", ManifestIssueKind.INVALID_STRUCTURE),
])
def test_invalid_environment_is_incomplete(tmp_path: Path, contents: str, kind: ManifestIssueKind) -> None:
    manifest = tmp_path / "environment.yml"
    manifest.write_text(contents, encoding="utf-8")
    result = parser(tmp_path).parse_environment(manifest, read_text=UTF8ManifestTextReader())
    assert result.incomplete
    assert result.issues[0].kind is kind
    assert result.issues[0].source_file == str(manifest.resolve())
    assert result.issues[0].detail == result.notes[0]


def test_environment_read_error_is_incomplete(tmp_path: Path) -> None:
    def unreadable(path: Path) -> str:
        raise OSError("read failed")

    manifest = tmp_path / "environment.yml"
    result = parser(tmp_path).parse_environment(manifest, read_text=unreadable)
    assert result.incomplete
    assert result.issues[0].kind is ManifestIssueKind.READ_ERROR
    assert result.issues[0].source_file == str(manifest.resolve())


def test_include_limits_and_cycles_report_typed_issues(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text("-r a.txt\n", encoding="utf-8")
    (tmp_path / "a.txt").write_text("-r requirements.txt\n-r b.txt\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("demo>=1\n", encoding="utf-8")
    cycle = parser(tmp_path).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [issue.kind for issue in cycle.issues] == [ManifestIssueKind.INCLUDE_CYCLE]
    assert cycle.issues[0].source_file == str((tmp_path / "requirements.txt").resolve())
    assert cycle.incomplete is False
    depth = parser(tmp_path, max_depth=0).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [issue.kind for issue in depth.issues] == [ManifestIssueKind.DEPTH_LIMIT]
    assert depth.incomplete is True
    files = parser(tmp_path, max_files=1).parse_requirements("requirements.txt", read_text=UTF8ManifestTextReader())
    assert [issue.kind for issue in files.issues] == [ManifestIssueKind.FILE_LIMIT]
    assert files.incomplete is True
    assert depth.issues[0].source_file == files.issues[0].source_file == str((tmp_path / "a.txt").resolve())
    for result in (cycle, depth, files):
        assert tuple(issue.detail for issue in result.issues) == result.notes
