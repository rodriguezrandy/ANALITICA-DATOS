"""Partición temporal train / validación / test (nunca aleatoria) y folds de ventana expansiva."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.exceptions import SisMlopsError


@dataclass(frozen=True)
class TemporalSplit:
    """Particiones por periodo. Todos los periodos de train preceden a los de validación y test."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict[str, str]:
        def span(frame: pd.DataFrame) -> str:
            return f"{frame[PERIOD_COLUMN].min():%Y-%m} a {frame[PERIOD_COLUMN].max():%Y-%m}" if len(frame) else "vacío"

        return {"train": span(self.train), "validation": span(self.validation), "test": span(self.test)}


def temporal_split(frame: pd.DataFrame, validation_months: int, test_months: int) -> TemporalSplit:
    periods = sorted(frame[PERIOD_COLUMN].unique())
    needed = validation_months + test_months + 6
    if len(periods) < needed:
        raise SisMlopsError(
            f"Hay {len(periods)} meses con variables y se necesitan al menos {needed} "
            f"({validation_months} de validación + {test_months} de test + 6 de entrenamiento)"
        )
    test_start = periods[-test_months]
    validation_start = periods[-(test_months + validation_months)]
    period = frame[PERIOD_COLUMN]
    return TemporalSplit(
        train=frame[period < validation_start],
        validation=frame[(period >= validation_start) & (period < test_start)],
        test=frame[period >= test_start],
    )


def expanding_window_folds(
    frame: pd.DataFrame, n_folds: int, window_months: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Folds de ventana expansiva: cada validación es el bloque siguiente a todo lo anterior."""
    periods = sorted(frame[PERIOD_COLUMN].unique())
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_folds, 0, -1):
        end = len(periods) - (k - 1) * window_months
        start = end - window_months
        if start < 6:
            continue
        val_periods = periods[start:end]
        train = frame[frame[PERIOD_COLUMN] < val_periods[0]]
        validation = frame[frame[PERIOD_COLUMN].isin(val_periods)]
        folds.append((train, validation))
    if not folds:
        raise SisMlopsError("No hay historia suficiente para la validación cruzada de ventana expansiva")
    return folds
