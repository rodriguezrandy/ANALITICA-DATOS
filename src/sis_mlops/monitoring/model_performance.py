"""Degradación del modelo: compara la métrica reciente con la métrica de referencia del entrenamiento."""

from __future__ import annotations

from typing import Any

import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.persistence.joblib_manager import ModelBundle
from sis_mlops.settings import AppConfig
from sis_mlops.training.evaluator import LOWER_IS_BETTER, compute_metrics


class ModelPerformanceMonitor:
    """Evalúa el champion en los últimos meses con datos reales."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.rules = config.monitoring
        self.target = config.data.columns.monthly_target

    def check(self, features: pd.DataFrame, bundle: ModelBundle) -> dict[str, Any]:
        primary = bundle.metadata["primary_metric"]
        reference = float(bundle.metadata["metrics"][primary])
        periods = sorted(features[PERIOD_COLUMN].unique())
        recent = features[features[PERIOD_COLUMN] >= periods[-self.rules.current_window_months]]
        engineer = bundle.engineer
        predictions = bundle.strategy.predict(recent[engineer.feature_names_])
        current = compute_metrics(recent[self.target], predictions)[primary]

        if LOWER_IS_BETTER[primary]:
            degradation = (current - reference) / abs(reference) if reference else float("inf")
        else:
            degradation = (reference - current) / abs(reference) if reference else float("inf")
        return {
            "primary_metric": primary,
            "reference_value": reference,
            "current_value": float(current),
            "relative_degradation": float(degradation),
            "max_allowed": self.rules.max_metric_degradation,
            "degraded": bool(degradation > self.rules.max_metric_degradation),
            "window": f"{recent[PERIOD_COLUMN].min():%Y-%m} a {recent[PERIOD_COLUMN].max():%Y-%m}",
            "note": "El champion se reentrenó con todo el histórico: la ventana reciente ya está en su entrenamiento, "
            "por lo que esta métrica es optimista hasta que lleguen meses nuevos.",
        }
