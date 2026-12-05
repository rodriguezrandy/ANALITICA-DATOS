"""Drift de datos: PSI (Population Stability Index) + prueba de Kolmogorov-Smirnov.

Se compara la ventana reciente (``monitoring.current_window_months``) contra el resto de la historia
usada como referencia. Hay drift del conjunto si más del ``drift_share_threshold`` de las variables
numéricas lo presentan (PSI > umbral o KS con p < umbral).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.settings import AppConfig


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI con cortes por cuantiles de la referencia. < 0,1 estable · 0,1-0,2 moderado · > 0,2 cambio fuerte."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_share = np.histogram(current, bins=edges)[0] / len(current)
    eps = 1e-6
    ref_share, cur_share = np.clip(ref_share, eps, None), np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


class DataDriftDetector:
    """Detecta drift de las variables numéricas del modelo."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.rules = config.monitoring

    def detect(self, features: pd.DataFrame, engineer: FeatureEngineer) -> dict[str, Any]:
        periods = sorted(features[PERIOD_COLUMN].unique())
        window = self.rules.current_window_months
        if len(periods) <= window + 6:
            return {"drift_detected": False, "reason": "historia insuficiente para comparar", "features": []}
        cutoff = periods[-window]
        reference = features[features[PERIOD_COLUMN] < cutoff]
        current = features[features[PERIOD_COLUMN] >= cutoff]

        numeric = [
            c
            for c in engineer.feature_names_
            if c not in engineer.categorical_features and c not in ("month", "quarter", "month_sin", "month_cos")
        ]
        rows = []
        for name in numeric:
            ref, cur = reference[name].to_numpy(dtype="float64"), current[name].to_numpy(dtype="float64")
            psi = population_stability_index(ref, cur)
            ks = stats.ks_2samp(ref[~np.isnan(ref)], cur[~np.isnan(cur)])
            drifted = bool(psi > self.rules.psi_threshold or ks.pvalue < self.rules.ks_pvalue_threshold)
            rows.append(
                {
                    "feature": name,
                    "psi": psi,
                    "ks_statistic": float(ks.statistic),
                    "ks_pvalue": float(ks.pvalue),
                    "drift": drifted,
                }
            )
        share = float(np.mean([r["drift"] for r in rows])) if rows else 0.0
        return {
            "drift_detected": share > self.rules.drift_share_threshold,
            "drift_share": share,
            "threshold_share": self.rules.drift_share_threshold,
            "reference_period": f"{reference[PERIOD_COLUMN].min():%Y-%m} a {reference[PERIOD_COLUMN].max():%Y-%m}",
            "current_period": f"{current[PERIOD_COLUMN].min():%Y-%m} a {current[PERIOD_COLUMN].max():%Y-%m}",
            "features": rows,
        }
