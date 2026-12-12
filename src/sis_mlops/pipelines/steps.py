"""Etapas del pipeline (patrón Pipeline) con inyección de dependencias mediante ``PipelineContext``.

Cada etapa lee su entrada del contexto en memoria o, si no está, del disco (``StageStore``). Si falta,
el error indica qué comando ejecutar: ``No existe X. Ejecute primero: python main.py ingest``.
"""

from __future__ import annotations

import json
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import joblib
import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.data.eda import EdaAnalyzer
from sis_mlops.data.ingestion import DataIngestor, build_repository
from sis_mlops.data.preprocessing import Preprocessor
from sis_mlops.data.validation import DataValidator
from sis_mlops.exceptions import PipelineError, SisMlopsError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.inference.predictor import Predictor
from sis_mlops.logging_config import get_logger
from sis_mlops.monitoring.data_drift import DataDriftDetector
from sis_mlops.monitoring.model_performance import ModelPerformanceMonitor
from sis_mlops.persistence.joblib_manager import JoblibManager, ModelBundle, build_metadata
from sis_mlops.persistence.model_registry import ModelRegistryService
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig, ProjectPaths
from sis_mlops.training.evaluator import ModelEvaluator
from sis_mlops.training.optimization import HyperparameterOptimizer
from sis_mlops.training.trainer import ModelTrainer

logger = get_logger(__name__)

RAW_FILE = "atenciones_raw.parquet"
CUBE_FILE = "atenciones_cubo.parquet"
INTERIM_FILE = "atenciones_mensual.parquet"
FEATURES_FILE = "features.parquet"
ENGINEER_FILE = "feature_engineer.joblib"


# =============================================================================
# Contexto y almacén
# =============================================================================
class StageStore:
    """Persistencia en disco de lo que produce cada etapa (permite ejecutarlas por separado)."""

    def __init__(self, paths: ProjectPaths) -> None:
        self.paths = paths

    @staticmethod
    def _require(path: Path, command: str) -> Path:
        if not path.exists():
            raise SisMlopsError(f"No existe {path}. Ejecute primero: python main.py {command}")
        return path

    def save_frame(self, frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    def load_raw(self) -> pd.DataFrame:
        return pd.read_parquet(self._require(self.paths.raw / RAW_FILE, "ingest"))

    def load_interim(self) -> pd.DataFrame:
        return pd.read_parquet(self._require(self.paths.interim / INTERIM_FILE, "preprocess"))

    def load_features(self) -> tuple[pd.DataFrame, FeatureEngineer]:
        features = pd.read_parquet(self._require(self.paths.processed / FEATURES_FILE, "features"))
        engineer = joblib.load(self._require(self.paths.processed / ENGINEER_FILE, "features"))
        for column in engineer.categorical_features:  # parquet conserva las categorías, pero se asegura el orden
            features[column] = pd.Categorical(features[column].astype(str), categories=engineer.categories_[column])
        return features, engineer

    def save_features(self, features: pd.DataFrame, engineer: FeatureEngineer) -> None:
        self.save_frame(features, self.paths.processed / FEATURES_FILE)
        joblib.dump(engineer, self.paths.processed / ENGINEER_FILE)

    def load_best_params(self) -> dict[str, Any] | None:
        path = self.paths.experiments / "best_params.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@dataclass
class PipelineContext:
    """Dependencias y estado compartido entre etapas."""

    config: AppConfig
    hyperparameters: HyperparametersConfig
    settings: EnvSettings
    paths: ProjectPaths
    state: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.store = StageStore(self.paths)
        self.paths.ensure()

    def report_dir(self, name: str) -> Path:
        path = self.paths.reports / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_json(self, name: str, filename: str, content: dict[str, Any]) -> None:
        (self.report_dir(name) / filename).write_text(
            json.dumps(content, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )


class PipelineStep(ABC):
    """Una etapa ejecutable sola o encadenada."""

    name: ClassVar[str]

    @abstractmethod
    def run(self, ctx: PipelineContext) -> None: ...


class Pipeline:
    """Secuencia de etapas. Envuelve los errores inesperados en ``PipelineError``."""

    def __init__(self, steps: list[PipelineStep]) -> None:
        self.steps = steps

    def run(self, ctx: PipelineContext) -> PipelineContext:
        for step in self.steps:
            logger.info("▶ Etapa: %s", step.name)
            try:
                step.run(ctx)
            except SisMlopsError:
                raise
            except Exception as exc:
                raise PipelineError(step.name, exc) from exc
        return ctx


# =============================================================================
# Etapas
# =============================================================================
class IngestStep(PipelineStep):
    name = "ingest"

    def run(self, ctx: PipelineContext) -> None:
        repository = build_repository(ctx.config, ctx.settings, ctx.paths)
        ingestor = DataIngestor(ctx.config, repository)
        frame, report = ingestor.run()
        ctx.store.save_frame(frame, ctx.paths.raw / RAW_FILE)
        if not ingestor.cube.empty:
            ctx.store.save_frame(ingestor.cube, ctx.paths.raw / CUBE_FILE)
        report.save(ctx.report_dir("ingestion") / "ingestion_report.json")
        ctx.state["raw"] = frame


class ValidateStep(PipelineStep):
    name = "validate"

    def run(self, ctx: PipelineContext) -> None:
        frame = ctx.state.get("raw")
        if frame is None:
            frame = ctx.store.load_raw()
        try:
            report = DataValidator(ctx.config).validate(frame)
        except SisMlopsError as exc:
            report_dict = getattr(exc, "report", None)
            if report_dict:
                ctx.save_json("validation", "validation_report.json", report_dict)
            raise
        report.save(ctx.report_dir("validation") / "validation_report.json")
        ctx.state["validation"] = report.to_dict()


class EdaStep(PipelineStep):
    name = "eda"

    def run(self, ctx: PipelineContext) -> None:
        frame = ctx.state.get("interim")
        if frame is None:
            frame = ctx.store.load_interim()
        EdaAnalyzer(ctx.config).run(frame, ctx.report_dir("eda"))


class PreprocessStep(PipelineStep):
    name = "preprocess"

    def run(self, ctx: PipelineContext) -> None:
        raw = ctx.state.get("raw")
        if raw is None:
            raw = ctx.store.load_raw()
        frame, report = Preprocessor(ctx.config).run(raw)
        ctx.store.save_frame(frame, ctx.paths.interim / INTERIM_FILE)
        report.save(ctx.report_dir("preprocessing") / "preprocessing_report.json")
        ctx.state["interim"] = frame


class FeaturesStep(PipelineStep):
    name = "features"

    def run(self, ctx: PipelineContext) -> None:
        history = ctx.state.get("interim")
        if history is None:
            history = ctx.store.load_interim()
        engineer = FeatureEngineer(ctx.config).fit(history)
        features = engineer.transform(history)
        ctx.store.save_features(features, engineer)
        ctx.save_json(
            "features",
            "features_report.json",
            {
                "rows": len(features),
                "features": engineer.feature_names_,
                "horizon": ctx.config.features.horizon,
                "periods": [f"{features[PERIOD_COLUMN].min():%Y-%m}", f"{features[PERIOD_COLUMN].max():%Y-%m}"],
            },
        )
        ctx.state.update(features=features, engineer=engineer)


class OptimizeStep(PipelineStep):
    name = "optimize"

    def run(self, ctx: PipelineContext) -> None:
        features, engineer = ctx.state.get("features"), ctx.state.get("engineer")
        if features is None or engineer is None:
            features, engineer = ctx.store.load_features()
        optimizer = HyperparameterOptimizer(ctx.config, ctx.hyperparameters)
        best, trials = optimizer.optimize(features, engineer, ctx.options.get("n_trials"), ctx.options.get("timeout"))
        optimizer.save(best, trials, ctx.paths.experiments)
        ctx.state["best_params"] = best


class TrainStep(PipelineStep):
    name = "train"

    def run(self, ctx: PipelineContext) -> None:
        history = ctx.state.get("interim")
        if history is None:
            history = ctx.store.load_interim()
        features, engineer = ctx.state.get("features"), ctx.state.get("engineer")
        if features is None or engineer is None:
            features, engineer = ctx.store.load_features()
        best_params = ctx.state.get("best_params") or ctx.store.load_best_params()

        result = ModelTrainer(ctx.config, ctx.hyperparameters).train(history, features, engineer, best_params)
        metadata = build_metadata(result, engineer, history, best_params)
        JoblibManager().save(ModelBundle(result.strategy, engineer, metadata), ctx.paths.models)
        evaluator = ModelEvaluator(ctx.config)
        rows = result.evaluation["rows"]
        rows.to_parquet(ctx.paths.models / "holdout_predictions.parquet", index=False)
        evaluator.save_report(result.evaluation, ctx.report_dir("training"), result.feature_importance)
        ctx.state.update(train_result=result, metadata=metadata)


class EvaluateStep(PipelineStep):
    name = "evaluate"

    def run(self, ctx: PipelineContext) -> None:
        path = ctx.paths.models / "holdout_predictions.parquet"
        if not path.exists():
            raise SisMlopsError(f"No existe {path}. Ejecute primero: python main.py train")
        evaluator = ModelEvaluator(ctx.config)
        result = evaluator.summarize(pd.read_parquet(path))
        summary = evaluator.save_report(result, ctx.report_dir("evaluation"))
        ctx.state["evaluation"] = summary
        logger.info(
            "Evaluación: %s=%.4f frente a %s=%.4f (mejora %.1f %%)",
            summary["primary_metric"],
            summary["model"][summary["primary_metric"]],
            summary["best_baseline"],
            summary["baselines"][summary["best_baseline"]][summary["primary_metric"]],
            100 * summary["improvement_vs_best_baseline"],
        )


class RegisterStep(PipelineStep):
    name = "register"

    def run(self, ctx: PipelineContext) -> None:
        metadata_path = ctx.paths.models / "metadata.json"
        if not metadata_path.exists():
            raise SisMlopsError(f"No existe {metadata_path}. Ejecute primero: python main.py train")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        service = ModelRegistryService(ctx.config, ctx.settings, ctx.paths.models)
        result = service.register(ctx.paths.models, metadata, ctx.paths.reports / "training")
        ctx.state["registration"] = result
        ctx.save_json(
            "registry",
            "registration.json",
            {
                "version": result.version,
                "promoted": result.promoted,
                "reason": result.reason,
                "mlflow_version": result.mlflow_version,
            },
        )


def load_champion(ctx: PipelineContext) -> ModelBundle:
    registry = ModelRegistryService(ctx.config, ctx.settings, ctx.paths.models).local
    return JoblibManager().load(registry.champion_dir())


class PredictStep(PipelineStep):
    name = "predict"

    def run(self, ctx: PipelineContext) -> None:
        history = ctx.state.get("interim")
        if history is None:
            history = ctx.store.load_interim()
        bundle = load_champion(ctx)
        horizon = ctx.options.get("horizon") or ctx.config.inference.default_horizon
        predictor = Predictor(bundle, history, ctx.config)
        forecast = predictor.forecast(horizon)
        out = ctx.report_dir("forecast")
        stem = f"forecast_{predictor.last_period:%Y%m}_h{horizon}"
        forecast.to_csv(out / f"{stem}.csv", index=False)
        forecast.to_parquet(out / f"{stem}.parquet", index=False)
        ctx.state["forecast"] = forecast
        logger.info("Pronóstico guardado: %s (%d filas)", out / f"{stem}.csv", len(forecast))


class MonitorStep(PipelineStep):
    name = "monitor"

    def run(self, ctx: PipelineContext) -> None:
        features, _ = ctx.state.get("features"), ctx.state.get("engineer")
        if features is None:
            features, _ = ctx.store.load_features()
        bundle = load_champion(ctx)
        drift = DataDriftDetector(ctx.config).detect(features, bundle.engineer)
        performance = ModelPerformanceMonitor(ctx.config).check(features, bundle)
        retrain = bool(drift.get("drift_detected") or performance["degraded"])
        report = {"drift": drift, "performance": performance, "retrain_recommended": retrain}
        ctx.save_json("monitoring", "monitoring_report.json", report)
        ctx.state["monitoring"] = report
        logger.info(
            "Monitoreo: drift=%s, degradación=%s -> reentrenar=%s",
            drift.get("drift_detected"),
            performance["degraded"],
            retrain,
        )
        if retrain and ctx.options.get("retrain"):
            from sis_mlops.pipelines.training_pipeline import build_training_pipeline

            logger.warning("Se dispara el reentrenamiento condicional")
            build_training_pipeline(register=True).run(ctx)


def clear_directory(path: Path) -> None:
    """Utilidad para tests y limpieza manual."""
    shutil.rmtree(path, ignore_errors=True)
