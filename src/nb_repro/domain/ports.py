"""Hexagonal Architecture primary and secondary ports.

All interfaces are defined using typing.Protocol without any I/O or external dependencies.
"""

from __future__ import annotations

from typing import Protocol

from nb_repro.domain.models import DocumentReport, NotebookDoc, RuntimeConfig


class ReproducibilityUseCase(Protocol):
    """Primary port for verifying notebook reproducibility."""

    def verify_notebook(
        self,
        notebook_path: str,
        config: RuntimeConfig,
        safety_confirmed: bool = False,
    ) -> DocumentReport:
        """Verify reproducibility of the notebook at notebook_path."""
        ...


class NotebookRepositoryPort(Protocol):
    """Secondary port for loading notebooks, hashing files, and persisting reports."""

    def load(self, path: str) -> NotebookDoc:
        """Load and parse a notebook document into domain models."""
        ...

    def compute_sha256(self, path: str) -> str:
        """Compute the SHA-256 hex digest of a notebook file."""
        ...

    def save_report(self, report: DocumentReport, destination: str) -> None:
        """Persist a DocumentReport to a destination."""
        ...


class EnvironmentPort(Protocol):
    """Secondary port for host Python inspection and workdir safety checks."""

    def get_host_python_version(self) -> tuple[int, int, int]:
        """Return the host Python interpreter (major, minor, micro) version."""
        ...

    def get_workdir_size_bytes(self, workdir: str) -> int:
        """Return total size in bytes of the execution working directory."""
        ...

    def cleanup_workdir(self, workdir: str, retries: int) -> bool:
        """Remove temporary execution artifacts with retry support."""
        ...


class KernelExecutorPort(Protocol):
    """Secondary port for executing a notebook inside an isolated Jupyter kernel."""

    def execute_notebook(self, notebook: NotebookDoc, config: RuntimeConfig) -> NotebookDoc:
        """Execute all code cells of a notebook and return a new NotebookDoc with outputs."""
        ...
