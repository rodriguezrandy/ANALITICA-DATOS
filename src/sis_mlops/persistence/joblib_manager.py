"""Persistencia de modelos: bundle Joblib (modelo + transformador + metadatos) y formato nativo."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sis_mlops import __version__
from sis_mlops.exceptions import ModelNotFoundError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.training.trainer import ModelStrategy, TrainResult

BUNDLE_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


@dataclass
class ModelBundle:
    """Todo lo necesario para predecir: modelo, transformador y metadatos."""

    strategy: ModelStrategy
    engineer: FeatureEngineer
    metadata: dict[str, Any]


def build_metadata(
    result: TrainResult, engineer: FeatureEngineer, history: pd.DataFrame, best_params: dict[str, Any] | None
) -> dict[str, Any]:
    import sklearn
    import xgboost

    primary = result.evaluation["primary_metric"]
    return {
        "package_version": __version__,
        "algorithm": result.strategy.name,
        "trained_at": datetime.now(UTC).isoformat(),
        "primary_metric": primary,
        "metrics": result.evaluation["model"],
        "baselines": result.evaluation["baselines"],
        "best_baseline": result.evaluation["best_baseline"],
        "improvement_vs_best_baseline": result.evaluation["improvement_vs_best_baseline"],
        "beats_baselines": result.evaluation["beats_baselines"],
        "params": {**result.strategy.params, **(best_params or {})},
        "best_n_estimators": result.best_n_estimators,
        "target_transform": result.strategy.target_transform,
        "feature_names": engineer.feature_names_,
        "split": result.split_description,
        "rows": {"train": result.n_train, "validation": result.n_validation, "test": result.n_test},
        "series": int(history["series_id"].nunique()),
        "history_end": f"{history['period'].max():%Y-%m}",
        "horizon": engineer.config.features.horizon,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "xgboost": xgboost.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


class JoblibManager:
    """Guarda y carga bundles en una carpeta."""

    def save(self, bundle: ModelBundle, directory: Path) -> dict[str, Path]:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"strategy": bundle.strategy, "engineer": bundle.engineer, "metadata": bundle.metadata},
            directory / BUNDLE_FILE,
        )
        native = bundle.strategy.save_native(directory / "model")
        (directory / METADATA_FILE).write_text(
            json.dumps(bundle.metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        return {"bundle": directory / BUNDLE_FILE, "native": native, "metadata": directory / METADATA_FILE}

    def load(self, directory: Path) -> ModelBundle:
        path = directory / BUNDLE_FILE
        if not path.exists():
            raise ModelNotFoundError(f"No existe {path}. Entrene primero: python main.py train")
        content = joblib.load(path)
        return ModelBundle(content["strategy"], content["engineer"], content["metadata"])
