"""Inferencia: pronóstico recursivo multi-mes con el champion.

Cada predicción se agrega a la historia y alimenta los lags del mes siguiente (pronóstico recursivo).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sis_mlops.constants import FORECAST_COLUMN, PERIOD_COLUMN, PREDICTION_COLUMN, SERIES_COLUMN
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.persistence.joblib_manager import ModelBundle
from sis_mlops.settings import AppConfig


class Predictor:
    """Predice los próximos ``horizon`` meses para todas las series activas."""

    def __init__(self, bundle: ModelBundle, history: pd.DataFrame, config: AppConfig) -> None:
        self.bundle = bundle
        self.config = config
        self.history = history.sort_values([SERIES_COLUMN, PERIOD_COLUMN]).reset_index(drop=True)
        self.target = config.data.columns.monthly_target
        self.groups = config.data.columns.group_columns

    @property
    def last_period(self) -> pd.Timestamp:
        return pd.Timestamp(self.history[PERIOD_COLUMN].max())

    def forecast(self, horizon: int | None = None, filters: dict[str, list[str]] | None = None) -> pd.DataFrame:
        horizon = horizon or self.config.inference.default_horizon
        if not 1 <= horizon <= self.config.inference.max_horizon:
            raise SisMlopsError(
                f"El horizonte debe estar entre 1 y {self.config.inference.max_horizon} (recibido {horizon})"
            )

        last = self.last_period
        active = self.history[self.history[PERIOD_COLUMN] == last][[SERIES_COLUMN, *self.groups]].drop_duplicates()
        extended = self.history[[PERIOD_COLUMN, SERIES_COLUMN, *self.groups, self.target]].copy()
        engineer = self.bundle.engineer
        collected: list[pd.DataFrame] = []

        for step in range(1, horizon + 1):
            period = last + pd.DateOffset(months=step)
            new_rows = active.assign(**{PERIOD_COLUMN: period, self.target: np.nan})
            extended = pd.concat([extended, new_rows[extended.columns]], ignore_index=True)
            features = engineer.transform(extended, drop_warmup=False)
            current = features[features[PERIOD_COLUMN] == period]
            predictions = self.bundle.strategy.predict(current[engineer.feature_names_])
            step_frame = current[[PERIOD_COLUMN, SERIES_COLUMN, *self.groups]].copy()
            step_frame[PREDICTION_COLUMN] = predictions
            collected.append(step_frame)
            # la predicción pasa a ser "historia" para el siguiente mes
            fill = step_frame.set_index([SERIES_COLUMN, PERIOD_COLUMN])[PREDICTION_COLUMN]
            keys = pd.MultiIndex.from_frame(extended[[SERIES_COLUMN, PERIOD_COLUMN]])
            mask = extended[self.target].isna().to_numpy()
            extended.loc[mask, self.target] = fill.reindex(keys[mask]).to_numpy()

        result = pd.concat(collected, ignore_index=True).rename(columns={PERIOD_COLUMN: FORECAST_COLUMN})
        result[PREDICTION_COLUMN] = result[PREDICTION_COLUMN].round(1)
        return self._apply_filters(result, filters)

    def _apply_filters(self, frame: pd.DataFrame, filters: dict[str, list[str]] | None) -> pd.DataFrame:
        # series que se entrenan pero no se publican (inference.exclude_values)
        for column, values in self.config.inference.exclude_values.items():
            if column in frame.columns and values:
                frame = frame[~frame[column].isin([str(v).upper() for v in values])]
        for column, values in (filters or {}).items():
            if column in frame.columns and values:
                frame = frame[frame[column].isin([str(v).upper() for v in values])]
        return frame.sort_values([FORECAST_COLUMN, SERIES_COLUMN]).reset_index(drop=True)
