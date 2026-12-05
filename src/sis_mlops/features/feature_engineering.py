"""Ingeniería de variables SIN fuga de información.

Regla: la fila del periodo *t* usa únicamente datos hasta *t − horizonte*. Con horizonte ``h``,
``lag_k(t) = y(t − h − k + 1)``; las ventanas móviles, la EWM y la media expansiva se calculan sobre
``y`` desplazado ``h`` meses. El transformador (categorías incluidas) se ajusta con ``fit`` y se persiste
con el modelo (patrón *fit/transform* de scikit-learn).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN, SERIES_COLUMN
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.settings import AppConfig


class FeatureEngineer:
    """Construye las variables del modelo a partir de la serie mensual por grupo."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.target = config.data.columns.monthly_target
        self.groups = config.data.columns.group_columns
        self.categorical = config.data.columns.categorical_columns
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []
        self.fitted_ = False

    # -- ajuste ---------------------------------------------------------------
    def fit(self, frame: pd.DataFrame) -> FeatureEngineer:
        """Aprende las categorías y fija el orden de las columnas."""
        self.categories_ = {c: sorted(frame[c].astype(str).unique()) for c in self.categorical}
        self.feature_names_ = self._numeric_feature_names() + self._calendar_names() + self._group_feature_names()
        self.fitted_ = True
        return self

    def _numeric_feature_names(self) -> list[str]:
        f = self.config.features
        names = [f"lag_{k}" for k in f.lags]
        for window in f.rolling_windows:
            names += [f"roll_mean_{window}", f"roll_std_{window}"]
        return [*names, "ewm_mean", "expanding_mean", "momentum"]

    def _calendar_names(self) -> list[str]:
        return ["month", "quarter", "month_sin", "month_cos"] if self.config.features.calendar_features else []

    def _group_feature_names(self) -> list[str]:
        return list(self.categorical) if self.config.features.include_group_features else []

    @property
    def categorical_features(self) -> list[str]:
        return [c for c in self._group_feature_names() if c in self.feature_names_]

    # -- transformación -------------------------------------------------------
    def transform(self, frame: pd.DataFrame, drop_warmup: bool | None = None) -> pd.DataFrame:
        """Devuelve el marco con las variables. Las filas con objetivo NaN se conservan (son las que se pronostican)."""
        if not self.fitted_:
            raise SisMlopsError("El FeatureEngineer no está ajustado: llame a fit() primero")
        f = self.config.features
        horizon = f.horizon
        data = frame.sort_values([SERIES_COLUMN, PERIOD_COLUMN]).reset_index(drop=True).copy()
        by_series = data.groupby(SERIES_COLUMN, sort=False)[self.target]

        new: dict[str, pd.Series] = {}
        base = by_series.shift(horizon)  # último valor disponible al pronosticar el periodo t
        for k in f.lags:
            new[f"lag_{k}"] = by_series.shift(horizon + k - 1)
        base_by_series = base.groupby(data[SERIES_COLUMN], sort=False)
        for window in f.rolling_windows:
            new[f"roll_mean_{window}"] = base_by_series.transform(
                lambda s, w=window: s.rolling(w, min_periods=w).mean()
            )
            new[f"roll_std_{window}"] = base_by_series.transform(lambda s, w=window: s.rolling(w, min_periods=w).std())
        new["ewm_mean"] = base_by_series.transform(
            lambda s: s.ewm(alpha=f.ewm_alpha, adjust=False, ignore_na=True).mean()
        )
        new["expanding_mean"] = base_by_series.transform(lambda s: s.expanding(min_periods=1).mean())
        previous = base_by_series.shift(1)
        new["momentum"] = (base - previous) / (previous.abs() + 1.0)

        out = pd.concat([data, pd.DataFrame(new)], axis=1)
        if f.calendar_features:
            month = out[PERIOD_COLUMN].dt.month
            out["month"] = month
            out["quarter"] = out[PERIOD_COLUMN].dt.quarter
            out["month_sin"] = np.sin(2 * np.pi * month / 12)
            out["month_cos"] = np.cos(2 * np.pi * month / 12)
        for column in self._group_feature_names():
            out[column] = pd.Categorical(out[column].astype(str), categories=self.categories_[column])

        if f.drop_warmup if drop_warmup is None else drop_warmup:
            required = [c for c in self._numeric_feature_names() if c.startswith(("lag_", "roll_"))]
            out = out.dropna(subset=required)
        return out.reset_index(drop=True)

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def split_xy(self, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        return features[self.feature_names_], features[self.target]
