import importlib.metadata as importlib_metadata

from pathlib import Path
from types import SimpleNamespace

from nb_repro.adapters.secondary import env_adapter
from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter


def make_distribution(name, root, requires=(), version="1.0.0"):
    root.mkdir(parents=True, exist_ok=True)
    filename = f"{name}_module.py"
    source = root / filename
    source.write_text(f"# {name}\n", encoding="utf-8")

    return SimpleNamespace(
        metadata={"Name": name},
        files=[Path(filename)],
        requires=list(requires),
        locate_file=lambda path: root / path,
        version=version,
    )


def test_iter_dist_requirements_excludes_unrequested_extras():
    dist = SimpleNamespace(
        requires=[
            'comm>=0.1; python_version >= "3.0"',
            'optional-lib>=1; extra == "feature"',
        ]
    )

    result = LocalEnvironmentAdapter._iter_dist_requirements(dist)

    assert len(result) == 1
    assert result[0].name == "comm"
    assert str(result[0].specifier) == ">=0.1"


def test_provision_ipykernel_copies_transitive_dependencies(
    tmp_path, monkeypatch
):
    host = tmp_path / "host"
    ipykernel = make_distribution(
        "ipykernel", host / "ipykernel",
        requires=["comm>=0.1"],
    )
    comm = make_distribution("comm", host / "comm")

    monkeypatch.setattr(
        env_adapter.importlib_metadata,
        "distributions",
        lambda: iter([ipykernel, comm]),
    )

    target = tmp_path / "isolated" / "site-packages"
    adapter = LocalEnvironmentAdapter()

    result = adapter._provision_ipykernel_closure_from_host(target)

    assert result is True
    assert (target / "ipykernel_module.py").is_file()
    assert (target / "comm_module.py").is_file()


def test_provision_ipykernel_rejects_missing_required_dependency(
    tmp_path, monkeypatch
):
    host = tmp_path / "host"
    ipykernel = make_distribution(
        "ipykernel", host / "ipykernel",
        requires=["comm>=0.1"],
    )

    monkeypatch.setattr(
        env_adapter.importlib_metadata,
        "distributions",
        lambda: iter([ipykernel]),
    )

    target = tmp_path / "isolated" / "site-packages"
    adapter = LocalEnvironmentAdapter()

    result = adapter._provision_ipykernel_closure_from_host(target)

    assert result is False


def test_provision_ipykernel_rejects_incompatible_dependency_version(
    tmp_path, monkeypatch
):
    ipykernel = make_distribution(
        "ipykernel",
        tmp_path,
        requires=["comm>=0.1.1"],
    )
    comm = make_distribution(
        "comm",
        tmp_path,
        version="0.1.0",
    )

    monkeypatch.setattr(
        importlib_metadata,
        "distributions",
        lambda: [ipykernel, comm],
    )

    adapter = LocalEnvironmentAdapter()
    target = tmp_path / "isolated" / "site-packages"

    result = adapter._provision_ipykernel_closure_from_host(target)

    assert result is False
    assert not target.exists()
