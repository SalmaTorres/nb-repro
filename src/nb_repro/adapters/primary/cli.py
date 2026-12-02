"""Primary CLI adapter built with Typer."""

from __future__ import annotations

from pathlib import Path

import typer

from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter
from nb_repro.adapters.secondary.fs_adapter import FsNotebookAdapter
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.domain.models import ExecutionStatus, RuntimeConfig

app = typer.Typer(
    name="nb-repro",
    help="Verificador CLI de reproducibilidad de cuadernos Jupyter.",
    no_args_is_help=True,
)


@app.command("verify")
def verify_command(
    notebook: Path = typer.Argument(..., exists=True, dir_okay=False, help="Ruta al archivo .ipynb."),
    confirm_safety: bool = typer.Option(
        False,
        "--confirm-safety",
        "-y",
        help="Confirmar explícitamente la ejecución segura del cuaderno.",
    ),
    cell_timeout: float = typer.Option(60.0, help="Timeout por celda en segundos."),
    doc_timeout: float = typer.Option(600.0, help="Timeout por documento en segundos."),
    max_retries: int = typer.Option(1, help="Número máximo de reintentos."),
    report_out: Path | None = typer.Option(
        None,
        "--report-out",
        help="Ruta opcional para guardar el informe JSON.",
    ),
) -> None:
    """Verifica la reproducibilidad de un cuaderno Jupyter."""
    config = RuntimeConfig(
        cell_timeout=cell_timeout,
        doc_timeout=doc_timeout,
        max_retries=max_retries,
    )
    repo = FsNotebookAdapter()
    env = LocalEnvironmentAdapter()
    kernel = JupyterKernelAdapter()
    orchestrator = ReproducibilityOrchestrator(
        notebook_repo=repo,
        env_port=env,
        kernel_executor=kernel,
    )

    report = orchestrator.verify_notebook(
        notebook_path=str(notebook),
        config=config,
        safety_confirmed=confirm_safety,
    )

    if report_out is not None:
        repo.save_report(report, str(report_out))

    typer.echo(
        f"Estado: {report.final_status.value} | "
        f"Coincidencia: {report.matched_cells}/{report.total_cells} "
        f"({report.match_rate:.1%})"
    )
    if report.skip_reason is not None:
        typer.echo(f"Motivo de omisión: {report.skip_reason.value}")

    if report.final_status not in (ExecutionStatus.MATCHED, ExecutionStatus.SKIPPED):
        raise typer.Exit(code=1)


def main() -> None:
    """Entry point for console script."""
    app()


if __name__ == "__main__":
    main()
