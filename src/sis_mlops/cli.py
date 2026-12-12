"""CLI única (Typer): ``python main.py <comando>``.

Cada etapa se puede ejecutar sola o encadenada; lee de disco lo que produjo la etapa anterior.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Annotated, Any

import typer

from sis_mlops import __version__
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger, setup_logging
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.pipelines.steps import (
    EdaStep,
    EvaluateStep,
    FeaturesStep,
    IngestStep,
    OptimizeStep,
    Pipeline,
    PipelineContext,
    PipelineStep,
    PreprocessStep,
    RegisterStep,
    TrainStep,
    ValidateStep,
)
from sis_mlops.pipelines.training_pipeline import (
    build_inference_pipeline,
    build_monitoring_pipeline,
    build_training_pipeline,
)
from sis_mlops.settings import ProjectPaths, get_config, get_hyperparameters, get_settings

app = typer.Typer(
    help="sis-mlops: pronóstico de atenciones mensuales del SIS (Perú)", no_args_is_help=True, add_completion=False
)
logger = get_logger(__name__)


def _context(**options: Any) -> PipelineContext:
    settings, config = get_settings(), get_config()
    paths = ProjectPaths(config)
    setup_logging(settings.log_level, paths.logs / "sis_mlops.log")
    return PipelineContext(config, get_hyperparameters(), settings, paths, options=options)


def _guard(action: Callable[[], object]) -> None:
    """Captura los errores de dominio: registra el mensaje y sale con código 1, sin traza."""
    try:
        action()
    except SisMlopsError as exc:
        logger.error("%s", exc)
        raise typer.Exit(code=1) from exc


def _run_step(step: PipelineStep, **options: Any) -> None:
    _guard(lambda: Pipeline([step]).run(_context(**options)))


@app.command()
def seed(
    fmt: Annotated[
        str, typer.Option("--format", help="parquet (Silver) | csv-zip (formato OPENDATA del SIS)")
    ] = "parquet",
    start_year: int = 2019,
    end_year: int = 2025,
    incomplete_last_month: bool = False,
) -> None:
    """Genera datos sintéticos con el esquema de la fuente en datasets/source."""
    from sis_mlops.data.synthetic import generate_source

    ctx = _context()
    _guard(
        lambda: generate_source(
            ctx.paths.source,
            start_year=start_year,
            end_year=end_year,
            fmt=fmt,
            incomplete_last_month=incomplete_last_month,
        )
    )
    typer.echo(f"Datos sintéticos generados en {ctx.paths.source}")


@app.command("inspect-source")
def inspect_source_cmd() -> None:
    """Muestra el esquema (columnas y primeras filas) del primer archivo de la fuente configurada."""
    from sis_mlops.data.ingestion import build_repository, inspect_source

    ctx = _context()

    def action() -> None:
        info = inspect_source(build_repository(ctx.config, ctx.settings, ctx.paths))
        typer.echo(json.dumps(info, indent=2, ensure_ascii=False, default=str))

    _guard(action)


@app.command()
def ingest() -> None:
    """Lee la fuente (MinIO o local), proyecta columnas y agrega por mes."""
    _run_step(IngestStep())


@app.command()
def validate() -> None:
    """Valida la calidad de los datos y escribe el reporte JSON."""
    _run_step(ValidateStep())


@app.command()
def eda() -> None:
    """EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG."""
    _run_step(EdaStep())


@app.command()
def preprocess() -> None:
    """Normaliza texto, completa meses, detecta el mes incompleto y recorta outliers."""
    _run_step(PreprocessStep())


@app.command()
def features() -> None:
    """Genera las variables sin fuga de información y persiste el transformador."""
    _run_step(FeaturesStep())


@app.command()
def optimize(n_trials: Annotated[int | None, typer.Option(help="Número de pruebas de Optuna")] = None) -> None:
    """Optimiza hiperparámetros con Optuna (TPE + pruning, CV de ventana expansiva)."""
    _run_step(OptimizeStep(), n_trials=n_trials)


@app.command()
def train() -> None:
    """Entrena con partición temporal, evalúa en el tramo de prueba y reentrena con todo el histórico."""
    _run_step(TrainStep())


@app.command()
def evaluate() -> None:
    """Evalúa el tramo de prueba frente a los baselines y genera los reportes."""
    _run_step(EvaluateStep())


@app.command()
def register() -> None:
    """Registra el modelo como challenger y lo promueve a champion si mejora la métrica."""
    _run_step(RegisterStep())


@app.command()
def models() -> None:
    """Lista las versiones del registro local."""
    ctx = _context()
    versions = LocalModelRegistry(ctx.paths.models / "registry").list_versions()
    if not versions:
        typer.echo("El registro está vacío. Ejecute: python main.py pipeline")
        return
    for v in versions:
        mark = " <- champion" if v["is_champion"] else ""
        primary = v["primary_metric"]
        typer.echo(
            f"v{v['version']:04d}  {primary}={v['metrics'][primary]:.4f}  etapa={v['stage']}  "
            f"{v['created_at'][:19]}{mark}"
        )


@app.command()
def promote(version: Annotated[int, typer.Argument(help="Número de versión a promover")]) -> None:
    """Promueve manualmente una versión a champion."""
    ctx = _context()
    _guard(lambda: LocalModelRegistry(ctx.paths.models / "registry").promote(version))
    typer.echo(f"Versión {version} promovida a champion")


@app.command()
def predict(horizon: Annotated[int | None, typer.Option(help="Meses a pronosticar")] = None) -> None:
    """Pronóstico recursivo multi-mes con el champion."""
    _guard(lambda: build_inference_pipeline().run(_context(horizon=horizon)))


@app.command()
def monitor(retrain: Annotated[bool, typer.Option(help="Reentrena si hay drift o degradación")] = False) -> None:
    """Monitorea drift (PSI + KS) y degradación del champion."""
    _guard(lambda: build_monitoring_pipeline().run(_context(retrain=retrain)))


@app.command()
def pipeline(
    eda: Annotated[bool, typer.Option(help="Incluye el EDA")] = False,
    optimize: Annotated[bool, typer.Option(help="Incluye la optimización con Optuna")] = False,
    register: Annotated[bool, typer.Option(help="Registra el modelo al final")] = True,
    n_trials: Annotated[int | None, typer.Option(help="Pruebas de Optuna")] = None,
) -> None:
    """Pipeline de entrenamiento: ingest -> validate -> preprocess -> features -> train -> evaluate -> register."""
    _guard(
        lambda: build_training_pipeline(eda=eda, optimize=optimize, register=register).run(_context(n_trials=n_trials))
    )


# =============================================================================
# Asistente: RAG + optimización + agente
# =============================================================================
@app.command("rag-index")
def rag_index() -> None:
    """Construye el índice RAG con los documentos de assistant.corpus_dir."""
    from sis_mlops.assistant.factory import build_index

    def run() -> None:
        config, paths = get_config(), ProjectPaths(get_config())
        index = build_index(config, paths)
        typer.echo(f"Índice creado: {len(index.chunks)} fragmentos de {len(index.sources)} documentos")
        for source in index.sources:
            typer.echo(f"  - {source}")

    _guard(run)


@app.command("rag-search")
def rag_search(
    question: Annotated[str, typer.Argument(help="Consulta en lenguaje natural")],
    k: Annotated[int, typer.Option(help="Fragmentos a devolver")] = 4,
) -> None:
    """Busca fragmentos relevantes en los documentos indexados (sin LLM)."""
    from sis_mlops.assistant.factory import load_or_build_index

    def run() -> None:
        config = get_config()
        hits = load_or_build_index(config, ProjectPaths(config)).search(question, k, config.assistant.min_score)
        if not hits:
            typer.echo("Sin fragmentos relevantes.")
        for hit in hits:
            typer.echo(f"[{hit['source']}] (similitud {hit['score']})\n{hit['text']}\n")

    _guard(run)


@app.command()
def allocate(
    professionals: Annotated[int, typer.Option(help="Profesionales disponibles")],
    horizon: Annotated[int, typer.Option(help="Meses del pronóstico")] = 3,
    region: Annotated[list[str] | None, typer.Option(help="Filtrar regiones (repetible)")] = None,
    min_coverage: Annotated[float, typer.Option(help="Cobertura mínima por serie (0-1)")] = 0.0,
) -> None:
    """Reparte profesionales entre regiones y niveles (optimización) usando el pronóstico del champion."""
    from sis_mlops.assistant.factory import build_tools

    def run() -> None:
        config = get_config()
        tools = build_tools(config, ProjectPaths(config))
        typer.echo(
            tools.run(
                "optimizar_asignacion",
                {
                    "profesionales": professionals,
                    "horizonte": horizon,
                    "regiones": region,
                    "cobertura_minima": min_coverage,
                },
            )
        )

    _guard(run)


@app.command()
def ask(question: Annotated[str, typer.Argument(help="Pregunta para el agente")]) -> None:
    """Pregunta al agente (Claude + herramientas). Requiere ANTHROPIC_API_KEY."""
    from sis_mlops.assistant.factory import build_agent

    def run() -> None:
        config, settings = get_config(), get_settings()
        agent = build_agent(config, settings, ProjectPaths(config))
        result = agent.ask(question)
        for call in result.tool_calls:
            typer.echo(f"[herramienta] {call['tool']} {json.dumps(call['input'], ensure_ascii=False)}")
        typer.echo(f"\n{result.answer}")

    _guard(run)


@app.command()
def serve(host: str | None = None, port: int | None = None) -> None:
    """Levanta la API FastAPI."""
    import uvicorn

    config, settings = get_config(), get_settings()
    uvicorn.run(
        "sis_mlops.api.main:create_app",
        factory=True,
        host=host or settings.api_bind,
        port=port or settings.api_port or config.api.port,
    )


@app.command()
def info() -> None:
    """Muestra la configuración efectiva (sin secretos) y el estado del registro."""
    config, settings = get_config(), get_settings()
    paths = ProjectPaths(config)
    registry = LocalModelRegistry(paths.models / "registry")
    typer.echo(
        json.dumps(
            {
                "version": __version__,
                "entorno": settings.sis_env,
                "fuente": config.data.source,
                "minio": {
                    "endpoint": settings.minio_endpoint,
                    "bucket": config.data.minio.bucket,
                    "prefijo": config.data.minio.prefix,
                },
                "mlflow": {"habilitado": config.mlflow.enabled, "uri": settings.mlflow_tracking_uri},
                "algoritmo": config.model.algorithm,
                "metrica_principal": config.evaluation.primary_metric,
                "raiz": str(paths.root),
                "champion": registry.champion_version,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


def run_cli(argv: list[str] | None = None) -> None:
    app(args=argv, prog_name="sis-mlops")


if __name__ == "__main__":
    app()
