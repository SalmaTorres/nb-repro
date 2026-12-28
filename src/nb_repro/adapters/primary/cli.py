"""Primary CLI adapter built with Typer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import typer

from nb_repro.adapters.secondary.env_adapter import LocalEnvironmentAdapter
from nb_repro.adapters.secondary.fs_adapter import FsAdapter
from nb_repro.adapters.secondary.ipython_cell_transformer import IPythonCellTransformer
from nb_repro.adapters.secondary.kernel_adapter import JupyterKernelAdapter
from nb_repro.adapters.secondary.manifest_text_reader import UTF8ManifestTextReader
from nb_repro.adapters.secondary.pypi_adapter import PyPIRegistryAdapter
from nb_repro.application.orchestrator import ReproducibilityOrchestrator
from nb_repro.domain.models import ExecutionStatus, RuntimeConfig
from nb_repro.domain.ports import ReproducibilityUseCase

SAFETY_WARNING_TEXT = (
    "ADVERTENCIA DE SEGURIDAD: El código del cuaderno se ejecutará con los permisos "
    "del usuario actual. El entorno virtual y la copia aislada NO aíslan la red "
    "ni el acceso al disco fuera de dicha copia."
)


def build_use_case() -> ReproducibilityUseCase:
    """Construct the default application orchestrator with concrete secondary adapters."""
    return ReproducibilityOrchestrator(
        fs_port=FsAdapter(),
        env_port=LocalEnvironmentAdapter(),
        kernel_port=JupyterKernelAdapter(),
        registry_port=PyPIRegistryAdapter(),
        cell_transformer=IPythonCellTransformer(),
        manifest_text_reader=UTF8ManifestTextReader(),
    )


def create_app(
    use_case_factory: Callable[[], ReproducibilityUseCase] | None = None,
) -> typer.Typer:
    """Create the Typer CLI application with optional primary-port factory injection."""
    cli_app = typer.Typer(
        name="nb-repro",
        help="Verificador CLI de reproducibilidad de cuadernos Jupyter.",
        no_args_is_help=True,
    )

    @cli_app.command("verify")
    def verify_command(
        target: Path = typer.Argument(
            ...,
            help="Ruta al archivo .ipynb o directorio del proyecto.",
        ),
        output_dir: Path = typer.Option(
            Path("nb_repro_output"),
            "--output-dir",
            "-o",
            help="Carpeta de salida donde se escribirá el reporte JSON.",
        ),
        project_root: Path | None = typer.Option(
            None,
            "--project-root",
            help="Raíz explícita del proyecto cuando no existe una frontera .git.",
        ),
        environment_file: Path | None = typer.Option(
            None,
            "--environment-file",
            help="Manifiesto Conda YAML del proyecto que se debe analizar explícitamente.",
        ),
        yes: bool = typer.Option(
            False,
            "--yes",
            "-y",
            help="Confirmación no interactiva para ejecutar código del cuaderno.",
        ),
        cell_timeout: float = typer.Option(
            60.0,
            "--cell-timeout",
            help="Timeout por celda en segundos.",
        ),
        doc_timeout: float = typer.Option(
            300.0,
            "--doc-timeout",
            "--document-timeout",
            help="Timeout acumulado por documento en segundos.",
        ),
        max_retries: int = typer.Option(
            5,
            "--max-retries",
            help="Número máximo de ciclos de reintento por documento.",
        ),
        network_timeout: float = typer.Option(
            15.0,
            "--network-timeout",
            help="Timeout de red para consultas e instalaciones en segundos.",
        ),
        max_workspace_mb: float = typer.Option(
            500.0,
            "--max-workspace-mb",
            help="Tamaño máximo permitido del directorio de trabajo en megabytes.",
        ),
        rtol: float = typer.Option(
            1e-5,
            "--rtol",
            help="Tolerancia relativa para comparación numérica.",
        ),
        atol: float = typer.Option(
            1e-8,
            "--atol",
            help="Tolerancia absoluta para comparación numérica.",
        ),
        delete_retries: int = typer.Option(
            3,
            "--delete-retries",
            help="Número de reintentos al limpiar temporales.",
        ),
    ) -> None:
        """Verifica la reproducibilidad de un cuaderno o proyecto Jupyter."""
        if not target.exists():
            typer.echo(f"Error de argumentos: la ruta no existe: {target}", err=True)
            raise typer.Exit(code=2)

        if target.is_file() and target.suffix.lower() != ".ipynb":
            typer.echo(
                f"Error de argumentos: el archivo debe ser .ipynb: {target}",
                err=True,
            )
            raise typer.Exit(code=2)

        if output_dir.exists() and output_dir.is_file():
            typer.echo(
                f"Error de argumentos: output_dir es un archivo existente: {output_dir}",
                err=True,
            )
            raise typer.Exit(code=2)

        if max_workspace_mb <= 0:
            typer.echo("Error de argumentos: max_workspace_mb must be > 0.", err=True)
            raise typer.Exit(code=2)

        try:
            config = RuntimeConfig(
                cell_timeout=cell_timeout,
                doc_timeout=doc_timeout,
                max_retries=max_retries,
                network_timeout=network_timeout,
                max_workdir_bytes=int(max_workspace_mb * 1024 * 1024),
                delete_retries=delete_retries,
                rtol=rtol,
                atol=atol,
            )
        except ValueError as exc:
            typer.echo(f"Error de argumentos: {exc}", err=True)
            raise typer.Exit(code=2) from exc

        typer.echo(SAFETY_WARNING_TEXT)

        safety_confirmed = yes
        if not safety_confirmed:
            try:
                safety_confirmed = typer.confirm(
                    "¿Confirmas explícitamente continuar con la ejecución?",
                    default=False,
                )
            except KeyboardInterrupt as exc:
                typer.echo("\nEjecución interrumpida por el usuario.", err=True)
                raise typer.Exit(code=130) from exc
            except typer.Abort:
                safety_confirmed = False

        if not safety_confirmed:
            typer.echo(
                "Confirmación requerida: usa --yes o confirma interactivamente para continuar.",
                err=True,
            )
            raise typer.Exit(code=2)

        factory = use_case_factory if use_case_factory is not None else build_use_case

        try:
            use_case = factory()
            if target.is_dir():
                batch = use_case.verify_target(
                    target_path=str(target),
                    config=config,
                    safety_confirmed=safety_confirmed,
                    output_dir=str(output_dir),
                    **({"project_root": str(project_root)} if project_root is not None else {}),
                    **(
                        {"environment_file": str(environment_file)}
                        if environment_file is not None
                        else {}
                    ),
                )
                typer.echo(
                    f"Lote procesado: {batch.matched_documents}/{batch.total_documents} coincidentes | "
                    f"Discrepantes: {batch.mismatched_documents} | "
                    f"Fallidos: {batch.failed_documents} | "
                    f"Omitidos: {batch.skipped_documents}"
                )
                if batch.exact_match:
                    raise typer.Exit(code=0)
                raise typer.Exit(code=1)

            report = use_case.verify_notebook(
                notebook_path=str(target),
                config=config,
                safety_confirmed=safety_confirmed,
                output_dir=str(output_dir),
                **({"project_root": str(project_root)} if project_root is not None else {}),
                **(
                    {"environment_file": str(environment_file)}
                    if environment_file is not None
                    else {}
                ),
            )
        except KeyboardInterrupt as exc:
            typer.echo("\nEjecución interrumpida por señal SIGINT.", err=True)
            raise typer.Exit(code=130) from exc
        except (typer.Exit, typer.Abort):
            raise
        except Exception as exc:  # noqa: BLE001
            typer.echo(f"Error interno: {exc}", err=True)
            raise typer.Exit(code=3) from exc

        typer.echo(
            f"Estado: {report.final_status.value} | "
            f"Coincidencia: {report.matched_cells}/{report.total_cells} "
            f"({report.match_rate:.1%})"
        )
        if report.skip_reason is not None:
            typer.echo(f"Motivo de omisión: {report.skip_reason.value}")

        if report.final_status is ExecutionStatus.MATCHED and report.exact_match:
            raise typer.Exit(code=0)
        raise typer.Exit(code=1)

    return cli_app


app = create_app()


def main() -> None:
    """Entry point for console script."""
    try:
        app()
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
