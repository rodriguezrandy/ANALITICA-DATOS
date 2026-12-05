"""Envoltorio ``pyfunc`` para registrar el bundle en MLflow.

Entrada: un DataFrame con las variables del modelo (``feature_names``). Salida: predicciones.
"""

from __future__ import annotations

from typing import Any

import joblib
import mlflow.pyfunc
import pandas as pd


class SisForecastPyfunc(mlflow.pyfunc.PythonModel):
    """Modelo pyfunc que carga el bundle Joblib completo."""

    def load_context(self, context: Any) -> None:
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context: Any, model_input: pd.DataFrame, params: dict | None = None) -> list[float]:
        engineer = self.bundle["engineer"]
        features = model_input[engineer.feature_names_].copy()
        for column in engineer.categorical_features:
            features[column] = pd.Categorical(features[column].astype(str), categories=engineer.categories_[column])
        return [float(v) for v in self.bundle["strategy"].predict(features)]
