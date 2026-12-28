"""Hexagonal Architecture primary and secondary ports.

All interfaces are defined using typing.Protocol without any I/O or external dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from nb_repro.domain.models import (
    BatchReport,
    CodeCell,
    DocumentReport,
    NotebookDoc,
    RuntimeConfig,
)


class ReproducibilityUseCase(Protocol):
    """Primary port for verifying single-notebook or directory batch reproducibility."""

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
        """Verify reproducibility of a single target notebook."""
        ...

    def verify_target(
        self,
        target_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
        project_root: str | None = None,
        environment_file: str | None = None,
    ) -> BatchReport:
        """Verify reproducibility of a notebook file or a directory of notebooks."""
        ...


class FileSystemPort(Protocol):
    """Secondary port for deterministic manifests, isolated copies, notebook I/O, and cleanup."""

    def is_directory(self, path: str) -> bool:
        """Return True when path resolves to an existing directory."""
        ...

    def has_local_module(self, directory: str, module_name: str) -> bool:
        """Return True if module_name corresponds to a local .py file or package in directory."""
        ...

    def discover_notebooks(
        self,
        directory: str,
        exclude_dir: str | None = None,
    ) -> tuple[str, ...]:
        """Discover .ipynb files inside directory deterministically, excluding output/VCS/venv dirs."""
        ...

    def list_project_files(self, directory: str) -> tuple[str, ...]:
        """List relative POSIX paths of regular non-symlink files inside directory, excluding VCS/env/cache dirs."""
        ...

    def compute_file_sha256(self, path: str) -> str:
        """Compute the SHA-256 hex digest of a single file."""
        ...

    def compute_directory_manifest(self, directory: str) -> dict[str, str]:
        """Compute a deterministic mapping of relative POSIX paths to SHA-256 hex digests."""
        ...

    def compute_directory_sha256(self, directory: str) -> str:
        """Compute a deterministic SHA-256 hex digest over relative paths and file contents."""
        ...

    def validate_workdir_size(self, directory: str, max_workdir_bytes: int) -> int:
        """Validate that directory size does not exceed max_workdir_bytes and return byte count."""
        ...

    def create_isolated_copy(self, source_dir: str, dest_dir: str | None = None) -> str:
        """Copy source_dir excluding VCS/env/cache directories and return isolated copy path."""
        ...

    def read_notebook(self, path: str) -> NotebookDoc:
        """Read an .ipynb file and convert it into an immutable domain NotebookDoc."""
        ...

    def write_report(
        self,
        report: DocumentReport,
        output_dir: str,
        filename: str = "report.json",
    ) -> str:
        """Persist a DocumentReport as JSON inside output_dir and return the output file path."""
        ...

    def write_batch_report(
        self,
        report: BatchReport,
        output_dir: str,
        filename: str = "batch_report.json",
    ) -> str:
        """Persist a BatchReport as JSON inside output_dir and return the output file path."""
        ...

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        """Remove a temporary directory with bounded retries on transient OS errors."""
        ...


class EnvironmentPort(Protocol):
    """Secondary port for Python interpreter discovery, isolated venvs, and clean env."""

    def get_host_python_version(self) -> tuple[int, int, int]:
        """Return the host Python interpreter (major, minor, micro) version."""
        ...

    def discover_python_candidates(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        """Discover local Python 3.6+ kernel interpreters and their versions."""
        ...

    def discover_python_interpreters(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[str, ...]:
        """Discover Python 3.6+ interpreters, optionally matching target_version's minor."""
        ...

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
        network_timeout: float = 15.0,
    ) -> str:
        """Create an isolated venv with ipykernel available and return its Python executable."""
        ...

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        """Build a sanitized environment whitelist anchored to venv_dir and workdir."""
        ...

    def get_python_version(self, python_executable: str) -> tuple[int, int, int] | None:
        """Probe the target Python version, or return None when unavailable."""
        ...

    def get_stdlib_modules(self, python_executable: str) -> frozenset[str] | None:
        """Return target stdlib names, or None when the query is unavailable."""
        ...

    def get_wheel_tags(self, python_executable: str) -> tuple[str, ...] | None:
        """Return target wheel tags, or None when the query is unavailable."""
        ...

    def get_marker_environment(self, python_executable: str) -> dict[str, str] | None:
        """Return PEP 508 marker values queried from the target interpreter."""
        ...

    def get_installed_packages(self, python_executable: str) -> dict[str, str] | None:
        """Return target installed packages, or None when metadata cannot be queried."""
        ...

    def install_wheel_package(
        self,
        python_executable: str,
        wheel_path: str,
        network_timeout: float = 15.0,
        constraint_file: str | None = None,
    ) -> tuple[bool, str]:
        """Install a verified wheel inside the venv, letting pip resolve transitives."""
        ...


class KernelPort(Protocol):
    """Secondary port for executing notebook cells inside an isolated Jupyter kernel."""

    def start(
        self,
        python_executable: str,
        cwd: str,
        env: Mapping[str, str],
        startup_timeout: float = 30.0,
    ) -> None:
        """Start a kernel on the isolated venv interpreter with null stdin and clean env."""
        ...

    def execute_cell(
        self,
        cell: CodeCell,
        cell_timeout: float,
        max_output_bytes: int,
    ) -> CodeCell:
        """Execute a single cell with timeout, consolidating and bounding iopub outputs."""
        ...

    def shutdown(self) -> None:
        """Shut down the kernel and recursively terminate its process tree."""
        ...


class PackageRegistryPort(Protocol):
    """Secondary port for querying package metadata and binary distributions (PyPI)."""

    def get_package_metadata(
        self,
        package_name: str,
        network_timeout: float = 15.0,
    ) -> Mapping[str, Any]:
        """Retrieve PyPI metadata; empty mapping means not found, malformed payloads raise."""
        ...

    def download_wheel(
        self,
        url: str,
        dest_path: str,
        expected_sha256: str,
        network_timeout: float = 15.0,
    ) -> str:
        """Download a wheel distribution to dest_path and verify its SHA-256 digest."""
        ...

    def inspect_wheel_modules(self, wheel_path: str) -> frozenset[str]:
        """Read .dist-info/RECORD and top_level.txt inside wheel_path without extracting."""
        ...
