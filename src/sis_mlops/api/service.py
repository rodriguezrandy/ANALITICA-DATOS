"""Servicio de modelo para la API (patrón Facade): carga el champion y pronostica."""

from __future__ import annotations

from typing import Any

import pandas as pd

from sis_mlops.constants import FORECAST_COLUMN, PREDICTION_COLUMN, SERIES_COLUMN
from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.inference.predictor import Predictor
from sis_mlops.logging_config import get_logger
from sis_mlops.persistence.joblib_manager import JoblibManager, ModelBundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.pipelines.steps import INTERIM_FILE
from sis_mlops.settings import AppConfig, ProjectPaths

logger = get_logger(__name__)


class ModelService:
    """Mantiene en memoria el champion y la historia; ``reload`` los vuelve a leer del disco."""

    def __init__(self, config: AppConfig, paths: ProjectPaths) -> None:
        self.config = config
        self.paths = paths
        self.registry = LocalModelRegistry(paths.models / "registry")
        self.bundle: ModelBundle | None = None
        self.history: pd.DataFrame | None = None
        self.version: int | None = None

    @property
    def loaded(self) -> bool:
        return self.bundle is not None and self.history is not None

    def load(self) -> None:
        directory = self.registry.champion_dir()
        history_path = self.paths.interim / INTERIM_FILE
        if not history_path.exists():
            raise ModelNotFoundError(f"No existe {history_path}. Ejecute primero: python main.py preprocess")
        self.bundle = JoblibManager().load(directory)
        self.history = pd.read_parquet(history_path)
        self.version = self.registry.champion_version
        logger.info("Modelo champion v%s cargado (%s)", self.version, self.bundle.metadata["algorithm"])

    def info(self) -> dict[str, Any]:
        if self.bundle is None:
            raise ModelNotFoundError("No hay un modelo cargado")
        meta = self.bundle.metadata
        return {
            "version": self.version,
            "algorithm": meta["algorithm"],
            "trained_at": meta["trained_at"],
            "primary_metric": meta["primary_metric"],
            "metrics": meta["metrics"],
            "best_baseline": meta["best_baseline"],
            "improvement_vs_best_baseline": meta["improvement_vs_best_baseline"],
            "split": meta["split"],
            "history_end": meta["history_end"],
            "series": meta["series"],
            "extra": {"best_n_estimators": meta["best_n_estimators"], "n_features": len(meta["feature_names"])},
        }

    def predict(self, horizon: int | None, filters: dict[str, list[str]] | None) -> tuple[pd.DataFrame, pd.Timestamp]:
        if not self.loaded or self.bundle is None or self.history is None:
            raise ModelNotFoundError("No hay un modelo cargado")
        predictor = Predictor(self.bundle, self.history, self.config)
        frame = predictor.forecast(horizon, filters)
        return frame, predictor.last_period

    def to_items(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        groups = self.config.data.columns.group_columns
        return [
            {
                "forecast_period": f"{row[FORECAST_COLUMN]:%Y-%m}",
                "series_id": row[SERIES_COLUMN],
                "groups": {g: str(row[g]) for g in groups},
                "prediction": float(row[PREDICTION_COLUMN]),
            }
            for _, row in frame.iterrows()
        ]
