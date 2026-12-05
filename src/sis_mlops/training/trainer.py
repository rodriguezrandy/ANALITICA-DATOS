"""Entrenamiento: patrón Strategy (algoritmos intercambiables) + Factory.

``ModelStrategy`` define el contrato; ``XGBoostStrategy`` y ``RandomForestStrategy`` lo implementan.
El entrenamiento usa partición temporal, early stopping sobre validación y, al final, reentrena con
todo el histórico usando el número óptimo de árboles.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from sis_mlops.exceptions import ConfigurationError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import ModelEvaluator
from sis_mlops.training.split import TemporalSplit, temporal_split

logger = get_logger(__name__)


# =============================================================================
# Strategy
# =============================================================================
class ModelStrategy(ABC):
    """Contrato de un algoritmo de regresión intercambiable."""

    name: ClassVar[str]

    def __init__(
        self, params: dict[str, Any], random_state: int, target_transform: str = "none", early_stopping_rounds: int = 50
    ) -> None:
        self.params = dict(params)
        self.random_state = random_state
        self.target_transform = target_transform
        self.early_stopping_rounds = early_stopping_rounds
        self.model: Any = None
        self.best_n_estimators_: int | None = None

    # -- transformación del objetivo -----------------------------------------
    def _forward(self, y: pd.Series | np.ndarray) -> np.ndarray:
        values = np.asarray(y, dtype="float64")
        return np.log1p(values) if self.target_transform == "log1p" else values

    def _inverse(self, values: np.ndarray) -> np.ndarray:
        out = np.expm1(values) if self.target_transform == "log1p" else values
        return np.clip(out, 0, None)  # las atenciones no son negativas

    # -- API pública -----------------------------------------------------------
    @abstractmethod
    def fit(
        self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None
    ) -> ModelStrategy: ...

    @abstractmethod
    def refit(self, X: pd.DataFrame, y: pd.Series, n_estimators: int) -> ModelStrategy: ...

    @abstractmethod
    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._inverse(self._predict_raw(X))

    @abstractmethod
    def feature_importance(self, names: list[str]) -> pd.Series: ...

    @abstractmethod
    def save_native(self, path: Path) -> Path:
        """Guarda el modelo en el formato nativo del algoritmo."""


class XGBoostStrategy(ModelStrategy):
    name: ClassVar[str] = "xgboost"

    def _build(self, n_estimators: int | None = None, early_stopping: bool = False) -> Any:
        from xgboost import XGBRegressor

        params = dict(self.params)
        if n_estimators is not None:
            params["n_estimators"] = n_estimators
        return XGBRegressor(
            **params,
            enable_categorical=True,
            random_state=self.random_state,
            early_stopping_rounds=self.early_stopping_rounds if early_stopping else None,
        )

    def fit(
        self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None
    ) -> XGBoostStrategy:
        use_val = X_val is not None and y_val is not None and len(X_val) > 0
        self.model = self._build(early_stopping=use_val)
        if use_val:
            self.model.fit(X, self._forward(y), eval_set=[(X_val, self._forward(y_val))], verbose=False)
            self.best_n_estimators_ = int(self.model.best_iteration) + 1
        else:
            self.model.fit(X, self._forward(y), verbose=False)
            self.best_n_estimators_ = int(self.model.get_params()["n_estimators"])
        return self

    def refit(self, X: pd.DataFrame, y: pd.Series, n_estimators: int) -> XGBoostStrategy:
        self.model = self._build(n_estimators=n_estimators)
        self.model.fit(X, self._forward(y), verbose=False)
        self.best_n_estimators_ = n_estimators
        return self

    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype="float64")

    def feature_importance(self, names: list[str]) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=names)

    def save_native(self, path: Path) -> Path:
        target = path.with_suffix(".ubj")
        self.model.get_booster().save_model(str(target))  # UBJSON, formato nativo de XGBoost
        return target


class RandomForestStrategy(ModelStrategy):
    name: ClassVar[str] = "random_forest"

    @staticmethod
    def _prepare(X: pd.DataFrame) -> pd.DataFrame:
        """Random Forest no admite categorías ni NaN: se usan códigos y -1."""
        out = X.copy()
        for column in out.columns:
            if isinstance(out[column].dtype, pd.CategoricalDtype):
                out[column] = out[column].cat.codes
        return out.fillna(-1.0)

    def _build(self, n_estimators: int | None = None) -> Any:
        from sklearn.ensemble import RandomForestRegressor

        params = dict(self.params)
        if n_estimators is not None:
            params["n_estimators"] = n_estimators
        return RandomForestRegressor(**params, random_state=self.random_state)

    def fit(
        self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None
    ) -> RandomForestStrategy:
        self.model = self._build()
        self.model.fit(self._prepare(X), self._forward(y))
        self.best_n_estimators_ = int(self.model.n_estimators)
        return self

    def refit(self, X: pd.DataFrame, y: pd.Series, n_estimators: int) -> RandomForestStrategy:
        self.model = self._build(n_estimators=n_estimators)
        self.model.fit(self._prepare(X), self._forward(y))
        self.best_n_estimators_ = n_estimators
        return self

    def _predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._prepare(X)), dtype="float64")

    def feature_importance(self, names: list[str]) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=names)

    def save_native(self, path: Path) -> Path:
        import joblib

        target = path.with_suffix(".rf.joblib")
        joblib.dump(self.model, target)
        return target


# =============================================================================
# Factory
# =============================================================================
class ModelFactory:
    """Crea la estrategia según ``model.algorithm``."""

    _registry: ClassVar[dict[str, type[ModelStrategy]]] = {
        "xgboost": XGBoostStrategy,
        "random_forest": RandomForestStrategy,
    }

    @classmethod
    def create(
        cls, config: AppConfig, hyperparameters: HyperparametersConfig, overrides: dict[str, Any] | None = None
    ) -> ModelStrategy:
        algorithm = config.model.algorithm
        if algorithm not in cls._registry:
            raise ConfigurationError(f"Algoritmo no soportado: {algorithm}. Disponibles: {sorted(cls._registry)}")
        if algorithm not in hyperparameters.models:
            raise ConfigurationError(f"Faltan hiperparámetros para '{algorithm}' en config/hyperparameters.yaml")
        params = {**hyperparameters.models[algorithm].params, **(overrides or {})}
        return cls._registry[algorithm](
            params, config.project.random_state, config.model.target_transform, config.model.early_stopping_rounds
        )


# =============================================================================
# Entrenamiento
# =============================================================================
@dataclass
class TrainResult:
    """Todo lo que produce el entrenamiento."""

    strategy: ModelStrategy  # modelo final (reentrenado con todo el histórico si corresponde)
    holdout_strategy: ModelStrategy  # modelo evaluado sobre el tramo de prueba
    evaluation: dict[str, Any]
    split_description: dict[str, str]
    n_train: int
    n_validation: int
    n_test: int
    best_n_estimators: int
    feature_importance: pd.Series


class ModelTrainer:
    """Entrena, evalúa en el tramo de prueba y reentrena con todo el histórico."""

    def __init__(self, config: AppConfig, hyperparameters: HyperparametersConfig) -> None:
        self.config = config
        self.hyperparameters = hyperparameters
        self.evaluator = ModelEvaluator(config)

    def train(
        self,
        history: pd.DataFrame,
        features: pd.DataFrame,
        engineer: FeatureEngineer,
        best_params: dict[str, Any] | None = None,
    ) -> TrainResult:
        split: TemporalSplit = temporal_split(
            features, self.config.split.validation_months, self.config.split.test_months
        )
        logger.info("Partición temporal: %s", split.describe())
        X_tr, y_tr = engineer.split_xy(split.train)
        X_va, y_va = engineer.split_xy(split.validation)
        X_te, _ = engineer.split_xy(split.test)

        holdout = ModelFactory.create(self.config, self.hyperparameters, best_params)
        holdout.fit(X_tr, y_tr, X_va, y_va)
        evaluation = self.evaluator.evaluate(history, split.test, holdout.predict(X_te))
        primary = self.config.evaluation.primary_metric
        logger.info(
            "%s=%.4f (mejor baseline %s=%.4f, mejora %.1f %%)",
            primary,
            evaluation["model"][primary],
            evaluation["best_baseline"],
            evaluation["baselines"][evaluation["best_baseline"]][primary],
            100 * evaluation["improvement_vs_best_baseline"],
        )

        best_n = holdout.best_n_estimators_ or 1
        final = holdout
        if self.config.model.refit_on_full_data:
            final = ModelFactory.create(self.config, self.hyperparameters, best_params)
            X_all, y_all = engineer.split_xy(features)
            final.refit(X_all, y_all, best_n)
            logger.info("Reentrenado con todo el histórico (%d filas, %d árboles)", len(features), best_n)

        importance = final.feature_importance(engineer.feature_names_)
        return TrainResult(
            strategy=final,
            holdout_strategy=copy.copy(holdout),
            evaluation=evaluation,
            split_description=split.describe(),
            n_train=len(split.train),
            n_validation=len(split.validation),
            n_test=len(split.test),
            best_n_estimators=best_n,
            feature_importance=importance,
        )
