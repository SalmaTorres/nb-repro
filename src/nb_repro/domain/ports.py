"""Hexagonal Architecture primary and secondary ports.

All interfaces are defined using typing.Protocol without any I/O or external dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from nb_repro.domain.models import CodeCell, DocumentReport, NotebookDoc, RuntimeConfig


class ReproducibilityUseCase(Protocol):
    """Primary port for verifying notebook reproducibility."""

    def verify_notebook(
        self,
        notebook_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
        output_dir: str | None = None,
    ) -> DocumentReport:
        """Verify reproducibility of the target notebook or directory."""
        ...


class FileSystemPort(Protocol):
    """Secondary port for deterministic manifests, isolated copies, notebook I/O, and cleanup."""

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

    def write_notebook(self, notebook: NotebookDoc, path: str) -> None:
        """Serialize a domain NotebookDoc to an .ipynb file."""
        ...

    def write_report(
        self,
        report: DocumentReport,
        output_dir: str,
        filename: str = "report.json",
    ) -> str:
        """Persist a DocumentReport as JSON inside output_dir and return the output file path."""
        ...

    def cleanup_temp_dir(self, path: str, delete_retries: int = 3) -> bool:
        """Remove a temporary directory with bounded retries on transient OS errors."""
        ...


class EnvironmentPort(Protocol):
    """Secondary port for Python interpreter discovery, isolated venvs, and clean env."""

    def get_host_python_version(self) -> tuple[int, int, int]:
        """Return the host Python interpreter (major, minor, micro) version."""
        ...

    def discover_python_interpreters(
        self,
        target_version: tuple[int, int, int] | None = None,
    ) -> tuple[str, ...]:
        """Discover local Python 3.12+ interpreters compatible with target_version."""
        ...

    def create_isolated_venv(
        self,
        venv_dir: str,
        python_executable: str | None = None,
    ) -> str:
        """Create an isolated venv with ipykernel available and return its Python executable."""
        ...

    def build_clean_env(self, venv_dir: str, workdir: str) -> dict[str, str]:
        """Build a sanitized environment whitelist anchored to venv_dir and workdir."""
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
