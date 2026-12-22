"""Pure domain dependency resolver: module origin filtering, mapping, and wheel selection."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

# Curated module-to-PyPI-distribution catalog for well-known divergent names (Tabla 7 + common ecosystem)
CURATED_IMPORT_TO_PACKAGE: Mapping[str, str] = {
    "Bio": "biopython",
    "Crypto": "pycryptodome",
    "IPython": "ipython",
    "OpenSSL": "pyOpenSSL",
    "PIL": "Pillow",
    "attr": "attrs",
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python",
    "dateutil": "python-dateutil",
    "docx": "python-docx",
    "dotenv": "python-dotenv",
    "faiss": "faiss-cpu",
    "fitz": "PyMuPDF",
    "git": "GitPython",
    "googleapiclient": "google-api-python-client",
    "jupyter_client": "jupyter-client",
    "jwt": "PyJWT",
    "lxml": "lxml",
    "magic": "python-magic",
    "nbformat": "nbformat",
    "pkg_resources": "setuptools",
    "pptx": "python-pptx",
    "serial": "pyserial",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "telegram": "python-telegram-bot",
    "usb": "pyusb",
    "wx": "wxPython",
    "yaml": "PyYAML",
    "zmq": "pyzmq",
}

# Known ambiguous import names that map to multiple competing PyPI distributions
AMBIGUOUS_IMPORT_CANDIDATES: Mapping[str, tuple[str, ...]] = {
    "azure": ("azure-core", "azure-storage-blob", "azure-identity"),
    "backports": ("backports.zoneinfo", "backports.tarfile", "backports.cached-property"),
    "google": ("protobuf", "google-cloud-core", "google-auth"),
    "jaraco": ("jaraco.classes", "jaraco.functools", "jaraco.text"),
    "mpl_toolkits": ("matplotlib", "basemap"),
    "opentelemetry": ("opentelemetry-api", "opentelemetry-sdk"),
    "repoze": ("repoze.lru", "repoze.who"),
    "ruamel": ("ruamel.yaml", "ruamel.base"),
    "sphinxcontrib": ("sphinxcontrib-applehelp", "sphinxcontrib-htmlhelp", "sphinxcontrib-jsmath"),
    "zope": ("zope.interface", "zope.event", "zope.component"),
}

# Standard-library modules removed in Python 3.12 (PEP 632)
RETIRED_STDLIB_MODULES: Mapping[str, tuple[int, int]] = {
    "distutils": (3, 12),
    "imp": (3, 12),
}

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class ModuleOriginDecision:
    """Result of classifying whether a missing module is external, stdlib, or local."""

    is_external_candidate: bool
    reason: str
    top_module: str
    candidate_packages: tuple[str, ...] = ()
    mapping_source: str = ""
    requires_record_verification: bool = True
    is_ambiguous: bool = False


@dataclass(frozen=True, slots=True)
class WheelCandidate:
    """Selected binary wheel metadata validated against PEP 440 and target environment tags."""

    package_name: str
    version: str
    filename: str
    url: str
    sha256: str
    requires_python: str | None
    tag_rank: int


@dataclass(frozen=True, slots=True)
class WheelSelectionResult:
    """Outcome of evaluating PyPI release metadata for compatibility and determinism."""

    selected: WheelCandidate | None
    reason: str
    evaluated_releases: int = 0
    evaluated_files: int = 0
    compatible_versions: tuple[str, ...] = ()


def evaluate_module_origin(
    top_module: str,
    *,
    stdlib_modules: frozenset[str],
    has_local_module: bool,
    optional_package_hint: str | None = None,
    extra_catalog: Mapping[str, str | tuple[str, ...]] | None = None,
    target_python_version: tuple[int, int, int] | None = None,
) -> ModuleOriginDecision:
    """Filter stdlib/local modules and determine candidate PyPI packages without assuming identity."""
    clean_mod = top_module.strip()
    if not clean_mod or not _VALID_IDENT_RE.match(clean_mod):
        return ModuleOriginDecision(
            is_external_candidate=False,
            reason="invalid_module_identifier",
            top_module=clean_mod,
        )

    if clean_mod in stdlib_modules:
        return ModuleOriginDecision(
            is_external_candidate=False,
            reason="standard_library_module",
            top_module=clean_mod,
        )

    if clean_mod in RETIRED_STDLIB_MODULES:
        removed_in = RETIRED_STDLIB_MODULES[clean_mod]
        if target_python_version is None or target_python_version[:2] >= removed_in:
            return ModuleOriginDecision(
                is_external_candidate=False,
                reason="retired_stdlib_module_python_incompatibility",
                top_module=clean_mod,
                mapping_source="pep632_retired_stdlib",
            )

    if has_local_module:
        return ModuleOriginDecision(
            is_external_candidate=False,
            reason="local_module_not_installable",
            top_module=clean_mod,
        )

    if extra_catalog and clean_mod in extra_catalog:
        mapped = extra_catalog[clean_mod]
        if isinstance(mapped, tuple):
            if len(mapped) != 1:
                return ModuleOriginDecision(
                    is_external_candidate=False,
                    reason="ambiguous_catalog_mapping",
                    top_module=clean_mod,
                    candidate_packages=mapped,
                    mapping_source="custom_catalog",
                    is_ambiguous=True,
                )
            return ModuleOriginDecision(
                is_external_candidate=True,
                reason="curated_catalog_match",
                top_module=clean_mod,
                candidate_packages=(mapped[0],),
                mapping_source="curated_catalog",
                requires_record_verification=True,
            )
        return ModuleOriginDecision(
            is_external_candidate=True,
            reason="curated_catalog_match",
            top_module=clean_mod,
            candidate_packages=(mapped,),
            mapping_source="curated_catalog",
            requires_record_verification=True,
        )

    if optional_package_hint:
        return ModuleOriginDecision(
            is_external_candidate=True,
            reason="optional_dependency_hint",
            top_module=clean_mod,
            candidate_packages=(optional_package_hint,),
            mapping_source="optional_dependency_hint",
            requires_record_verification=True,
        )

    if clean_mod in CURATED_IMPORT_TO_PACKAGE:
        pkg = CURATED_IMPORT_TO_PACKAGE[clean_mod]
        return ModuleOriginDecision(
            is_external_candidate=True,
            reason="curated_catalog_match",
            top_module=clean_mod,
            candidate_packages=(pkg,),
            mapping_source="curated_catalog",
            requires_record_verification=True,
        )

    if clean_mod in AMBIGUOUS_IMPORT_CANDIDATES:
        return ModuleOriginDecision(
            is_external_candidate=False,
            reason="ambiguous_import_mapping",
            top_module=clean_mod,
            candidate_packages=AMBIGUOUS_IMPORT_CANDIDATES[clean_mod],
            mapping_source="ambiguous_catalog",
            is_ambiguous=True,
        )

    normalized = canonicalize_name(clean_mod)
    return ModuleOriginDecision(
        is_external_candidate=True,
        reason="normalized_candidate_requires_record_verification",
        top_module=clean_mod,
        candidate_packages=(normalized,),
        mapping_source="pypi_record_verified",
        requires_record_verification=True,
    )


def is_module_provided_by_wheel(
    origin: ModuleOriginDecision,
    provided_modules: frozenset[str],
) -> bool:
    """Verify whether the wheel's RECORD/top_level modules satisfy the missing import."""
    if not origin.requires_record_verification:
        return True
    if origin.top_module in provided_modules:
        return True
    if origin.mapping_source == "optional_dependency_hint" and origin.candidate_packages:
        hint_pkg = canonicalize_name(origin.candidate_packages[0])
        for mod_name, dist_name in CURATED_IMPORT_TO_PACKAGE.items():
            if canonicalize_name(dist_name) == hint_pkg and mod_name in provided_modules:
                return True
    return False


class _RequiresPythonStatus(Enum):
    UNSPECIFIED = auto()
    COMPATIBLE = auto()
    INCOMPATIBLE = auto()
    INVALID = auto()


def _is_requires_python_compatible(
    requires_python: str | None,
    target_python_version: tuple[int, int, int],
) -> _RequiresPythonStatus:
    """Classify Requires-Python; absent metadata leaves tag matching as the evidence."""
    if not requires_python or not requires_python.strip():
        return _RequiresPythonStatus.UNSPECIFIED
    try:
        spec = SpecifierSet(requires_python.strip())
    except InvalidSpecifier:
        return _RequiresPythonStatus.INVALID
    target_str = (
        f"{target_python_version[0]}.{target_python_version[1]}.{target_python_version[2]}"
    )
    if spec.contains(target_str, prereleases=True):
        return _RequiresPythonStatus.COMPATIBLE
    return _RequiresPythonStatus.INCOMPATIBLE


def select_compatible_wheel(
    metadata: Mapping[str, Any],
    *,
    package_name: str,
    target_python_version: tuple[int, int, int],
    supported_tags: Sequence[str],
    version_specifier: str | None = None,
) -> WheelSelectionResult:
    """Select the highest compatible non-yanked wheel, optionally constrained by PEP 440."""
    version_constraint: SpecifierSet | None = None
    if version_specifier:
        try:
            version_constraint = SpecifierSet(version_specifier)
        except InvalidSpecifier:
            return WheelSelectionResult(selected=None, reason="invalid_version_constraint")
    releases = metadata.get("releases")
    if not isinstance(releases, Mapping):
        return WheelSelectionResult(selected=None, reason="invalid_metadata")
    if not releases:
        return WheelSelectionResult(
            selected=None,
            reason="no_releases_found",
        )

    info = metadata.get("info")
    info_version: Version | None = None
    info_req_py: object | None = None
    if isinstance(info, Mapping):
        try:
            if info.get("version") is not None:
                info_version = Version(str(info["version"]))
        except InvalidVersion:
            info_version = None
        raw_info_req = info.get("requires_python")
        info_req_py = raw_info_req
    tag_rank_map = {tag: idx for idx, tag in enumerate(supported_tags)}
    canonical_pkg = canonicalize_name(package_name)

    evaluated_releases = 0
    evaluated_files = 0
    valid_wheels = 0
    python_compatible_wheels = 0
    python_incompatible_wheels = 0
    saw_source = False
    saw_any_file = False
    invalid_metadata = False
    compatible: list[tuple[Version, int, str, WheelCandidate]] = []
    compatible_ver_strs: set[str] = set()
    constraint_matched_releases = 0

    for ver_str, files in releases.items():
        evaluated_releases += 1
        try:
            parsed_ver = Version(str(ver_str))
        except InvalidVersion:
            invalid_metadata = True
            continue
        if version_constraint is not None and not version_constraint.contains(
            parsed_ver, prereleases=True
        ):
            continue
        constraint_matched_releases += 1
        if parsed_ver.is_prerelease or parsed_ver.is_devrelease:
            continue

        if not isinstance(files, Sequence) or isinstance(files, (str, bytes)):
            invalid_metadata = True
            continue
        for file_info in files:
            if not isinstance(file_info, Mapping):
                invalid_metadata = True
                continue
            evaluated_files += 1
            if file_info.get("yanked", False):
                continue
            file_type = file_info.get("packagetype")
            if file_type == "sdist":
                source_hashes = file_info.get("digests")
                source_sha256 = (
                    str(source_hashes.get("sha256") or "")
                    if isinstance(source_hashes, Mapping)
                    else ""
                )
                if (
                    not file_info.get("filename")
                    or not file_info.get("url")
                    or not _SHA256_RE.match(source_sha256)
                ):
                    invalid_metadata = True
                    continue
                saw_source = True
                saw_any_file = True
                continue
            if file_type != "bdist_wheel":
                invalid_metadata = True
                continue

            filename = str(file_info.get("filename") or "")
            url = str(file_info.get("url") or "")
            digests = file_info.get("digests")
            sha256 = str(digests.get("sha256") or "") if isinstance(digests, Mapping) else ""
            if not filename.lower().endswith(".whl") or not url or not _SHA256_RE.match(sha256):
                invalid_metadata = True
                continue
            try:
                wheel_dist, wheel_ver, _build, wheel_tags = parse_wheel_filename(filename)
            except InvalidWheelFilename:
                invalid_metadata = True
                continue
            if canonicalize_name(wheel_dist) != canonical_pkg:
                invalid_metadata = True
                continue
            if wheel_ver != parsed_ver:
                invalid_metadata = True
                continue

            saw_any_file = True
            valid_wheels += 1
            raw_req_py = file_info.get("requires_python")
            if (
                raw_req_py is None
                or (isinstance(raw_req_py, str) and not raw_req_py.strip())
            ) and info_version == parsed_ver:
                raw_req_py = info_req_py
            if raw_req_py is not None and not isinstance(raw_req_py, str):
                invalid_metadata = True
                continue
            effective_req_py = (
                raw_req_py.strip()
                if isinstance(raw_req_py, str) and raw_req_py.strip()
                else None
            )
            req_status = _is_requires_python_compatible(
                effective_req_py, target_python_version
            )
            if req_status is _RequiresPythonStatus.INVALID:
                invalid_metadata = True
                continue
            if req_status is _RequiresPythonStatus.INCOMPATIBLE:
                python_incompatible_wheels += 1
                continue
            python_compatible_wheels += 1

            matching_ranks = [
                tag_rank_map[str(tag)]
                for tag in wheel_tags
                if str(tag) in tag_rank_map
            ]
            if not matching_ranks:
                continue

            best_rank = min(matching_ranks)

            candidate = WheelCandidate(
                package_name=str(info.get("name") or package_name)
                if isinstance(info, Mapping)
                else package_name,
                version=str(parsed_ver),
                filename=filename,
                url=url,
                sha256=sha256.lower(),
                requires_python=effective_req_py,
                tag_rank=best_rank,
            )
            # Sort key maximizes Version, minimizes tag_rank, and breaks remaining ties deterministically
            compatible.append((parsed_ver, -best_rank, filename, candidate))
            compatible_ver_strs.add(str(parsed_ver))

    if not compatible:
        if version_constraint is not None and constraint_matched_releases == 0:
            reason = "no_version_satisfies_constraint"
        elif invalid_metadata:
            reason = "invalid_or_insufficient_metadata"
        elif valid_wheels and not python_compatible_wheels and python_incompatible_wheels:
            reason = "incompatible_python_version"
        elif python_compatible_wheels:
            reason = "no_compatible_wheel"
        elif valid_wheels == 0 and saw_source and not invalid_metadata:
            reason = "source_distribution_only"
        elif valid_wheels == 0 and not saw_any_file and not invalid_metadata:
            reason = "release_without_usable_files"
        else:
            reason = "release_without_usable_files"
        return WheelSelectionResult(
            selected=None,
            reason=reason,
            evaluated_releases=evaluated_releases,
            evaluated_files=evaluated_files,
        )

    compatible.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    selected = compatible[0][3]
    ordered_versions = tuple(
        sorted(compatible_ver_strs, key=Version, reverse=True)
    )
    return WheelSelectionResult(
        selected=selected,
        reason="selected_highest_compatible_wheel",
        evaluated_releases=evaluated_releases,
        evaluated_files=evaluated_files,
        compatible_versions=ordered_versions,
    )
