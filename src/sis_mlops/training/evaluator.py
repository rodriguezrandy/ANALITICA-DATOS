"""Evaluación: varias métricas (WAPE principal), baselines obligatorios, métricas por grupo y gráficos.

Baselines: *naive* (último valor disponible, ``y(t − h)``) y *seasonal naive* (mismo mes del año anterior,
``y(t − 12)``). Un modelo solo se acepta si supera al mejor baseline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN, PREDICTION_COLUMN, SERIES_COLUMN
from sis_mlops.settings import AppConfig

LOWER_IS_BETTER = {"mae": True, "rmse": True, "mape": True, "smape": True, "wape": True, "r2": False}


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """MAE, RMSE, MAPE, sMAPE, WAPE (principal) y R²."""
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(y_pred, dtype="float64")
    error = y - p
    nonzero = y != 0
    denominator = np.abs(y) + np.abs(p)
    valid = denominator != 0
    total = float(np.abs(y).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "mape": float((np.abs(error[nonzero]) / np.abs(y[nonzero])).mean()) if nonzero.any() else float("nan"),
        "smape": float((2 * np.abs(error[valid]) / denominator[valid]).mean()) if valid.any() else float("nan"),
        "wape": float(np.abs(error).sum() / total) if total > 0 else float("nan"),
        "r2": float(1 - (error**2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
    }


def is_better(metric: str, candidate: float, reference: float, tolerance: float = 0.0) -> bool:
    """``True`` si ``candidate`` mejora a ``reference`` según el sentido de la métrica."""
    if LOWER_IS_BETTER[metric]:
        return candidate < reference - tolerance
    return candidate > reference + tolerance


class ModelEvaluator:
    """Evalúa un modelo sobre el tramo de prueba y lo compara con los baselines."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.target = config.data.columns.monthly_target
        self.groups = config.data.columns.group_columns
        self.primary = config.evaluation.primary_metric

    def baselines(self, history: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        """Agrega ``naive`` y ``seasonal_naive`` a las filas evaluadas usando la historia completa."""
        horizon = self.config.features.horizon
        ordered = history.sort_values([SERIES_COLUMN, PERIOD_COLUMN])
        grouped = ordered.groupby(SERIES_COLUMN)[self.target]
        lookup = ordered[[SERIES_COLUMN, PERIOD_COLUMN]].copy()
        lookup["naive"] = grouped.shift(horizon).to_numpy()
        lookup["seasonal_naive"] = grouped.shift(12).to_numpy()
        merged = rows.merge(lookup, on=[SERIES_COLUMN, PERIOD_COLUMN], how="left")
        merged["seasonal_naive"] = merged["seasonal_naive"].fillna(merged["naive"])
        merged["naive"] = merged["naive"].fillna(0.0)
        merged["seasonal_naive"] = merged["seasonal_naive"].fillna(0.0)
        return merged

    def evaluate(self, history: pd.DataFrame, test: pd.DataFrame, predictions: np.ndarray) -> dict[str, Any]:
        rows = test[[PERIOD_COLUMN, SERIES_COLUMN, *self.groups, self.target]].copy()
        rows[PREDICTION_COLUMN] = np.clip(predictions, 0, None)
        return self.summarize(self.baselines(history, rows))

    def summarize(self, rows: pd.DataFrame) -> dict[str, Any]:
        """Métricas del modelo y baselines desde filas con ``prediction``, ``naive`` y ``seasonal_naive``."""
        metrics = compute_metrics(rows[self.target], rows[PREDICTION_COLUMN])
        baselines = {name: compute_metrics(rows[self.target], rows[name]) for name in ("naive", "seasonal_naive")}
        best_baseline = min(
            baselines,
            key=lambda n: baselines[n][self.primary] if LOWER_IS_BETTER[self.primary] else -baselines[n][self.primary],
        )
        base_value = baselines[best_baseline][self.primary]
        improvement = (base_value - metrics[self.primary]) / abs(base_value) if base_value else float("nan")
        return {
            "primary_metric": self.primary,
            "model": metrics,
            "baselines": baselines,
            "best_baseline": best_baseline,
            "improvement_vs_best_baseline": float(improvement),
            "beats_baselines": is_better(self.primary, metrics[self.primary], base_value),
            "rows": rows,
        }

    def metrics_by_group(self, rows: pd.DataFrame) -> pd.DataFrame:
        records = []
        for series_id, group in rows.groupby(SERIES_COLUMN):
            metrics = compute_metrics(group[self.target], group[PREDICTION_COLUMN])
            records.append(
                {SERIES_COLUMN: series_id, "n": len(group), "actual_total": float(group[self.target].sum()), **metrics}
            )
        return pd.DataFrame(records).sort_values("actual_total", ascending=False)

    def save_report(
        self, result: dict[str, Any], out_dir: Path, feature_importance: pd.Series | None = None
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        rows: pd.DataFrame = result["rows"]
        by_group = self.metrics_by_group(rows)
        by_group.to_csv(out_dir / "metrics_by_group.csv", index=False)
        rows.to_parquet(out_dir / "holdout_predictions.parquet", index=False)

        monthly = rows.groupby(PERIOD_COLUMN)[[self.target, PREDICTION_COLUMN, "naive", "seasonal_naive"]].sum()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(monthly.index, monthly[self.target], "o-", color="black", label="real")
        ax.plot(monthly.index, monthly[PREDICTION_COLUMN], "s--", color="#2E5EAA", label="modelo")
        ax.plot(monthly.index, monthly["seasonal_naive"], ":", color="#E07B39", label="seasonal naive")
        ax.set(title="Real vs. predicho (tramo de prueba, total)", xlabel="mes", ylabel="atenciones")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / "real_vs_predicho.png", dpi=110)
        plt.close(fig)

        if feature_importance is not None and len(feature_importance):
            top = feature_importance.sort_values(ascending=False).head(20)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(top.index[::-1], top.values[::-1], color="#3A9D5D")
            ax.set(title="Importancia de variables")
            fig.tight_layout()
            fig.savefig(out_dir / "importancia_variables.png", dpi=110)
            plt.close(fig)

        summary = {k: v for k, v in result.items() if k != "rows"}
        (out_dir / "evaluation_report.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        return summary
