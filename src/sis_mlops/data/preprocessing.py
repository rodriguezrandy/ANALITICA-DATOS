"""Preprocesamiento: normalizar texto, descartar inválidos, completar meses vacíos,
detectar el último mes incompleto y recortar outliers por serie.

Salida: una fila por (periodo, serie) con ``series_id`` = valores de ``group_columns`` unidos por ``|``.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN, SERIES_COLUMN, SERIES_SEPARATOR
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


@dataclass
class PreprocessingReport:
    """Qué se descartó o modificó, para auditar el preprocesamiento."""

    rows_in: int = 0
    rows_invalid_dropped: int = 0
    rows_excluded: int = 0
    rows_after_normalization: int = 0
    months_filled: int = 0
    incomplete_last_month: str | None = None
    outliers_clipped: int = 0
    series: int = 0
    rows_out: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


class Preprocessor:
    """Limpia la serie mensual agregada que produce la ingesta."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.rules = config.preprocessing
        self.cols = config.data.columns

    def run(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, PreprocessingReport]:
        report = PreprocessingReport(rows_in=len(frame))
        data = frame.copy()
        target = self.cols.monthly_target

        data = self._drop_invalid(data, report)
        data = self._normalize_text(data)
        data = self._exclude_values(data, report)
        data = self._aggregate(data)
        report.rows_after_normalization = len(data)
        data = self._add_series_id(data)
        if self.rules.fill_missing_months:
            data = self._fill_missing_months(data, report)
        if self.rules.drop_incomplete_last_month:
            data = self._drop_incomplete_last_month(data, report)
        if self.rules.outliers.method == "iqr":
            data = self._clip_outliers(data, report)

        data[target] = data[target].astype("float64")
        data = data.sort_values([SERIES_COLUMN, PERIOD_COLUMN]).reset_index(drop=True)
        report.series = int(data[SERIES_COLUMN].nunique())
        report.rows_out = len(data)
        logger.info(
            "Preprocesamiento: %d -> %d filas, %d series, %d meses completados, %d outliers recortados",
            report.rows_in,
            report.rows_out,
            report.series,
            report.months_filled,
            report.outliers_clipped,
        )
        return data, report

    # -- etapas ---------------------------------------------------------------
    def _drop_invalid(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        target = self.cols.monthly_target
        invalid = data[PERIOD_COLUMN].isna() | data[target].isna()
        if not self.config.data.validation.allow_negative_target:
            invalid |= data[target] < 0
        report.rows_invalid_dropped = int(invalid.sum())
        return data.loc[~invalid].copy()

    def _normalize_text(self, data: pd.DataFrame) -> pd.DataFrame:
        for column in self.cols.group_columns:
            text = data[column].astype("string").fillna("").str.strip()
            if self.rules.strip_accents:
                text = text.map(lambda value: strip_accents(value) if isinstance(value, str) else value)
            text = text.str.upper().str.replace(r"\s+", " ", regex=True)
            data[column] = text.where(text != "", self.rules.unknown_label).astype("object")
        return data

    def _exclude_values(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        for column, values in self.rules.exclude_values.items():
            if column in data.columns and values:
                mask = data[column].isin([str(v).upper() for v in values])
                report.rows_excluded += int(mask.sum())
                data = data.loc[~mask]
        return data

    def _aggregate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Tras normalizar (ÁNCASH = ANCASH) pueden aparecer duplicados: se suman."""
        keys = [PERIOD_COLUMN, *self.cols.group_columns]
        return data.groupby(keys, as_index=False, observed=True)[self.cols.monthly_target].sum()

    def _add_series_id(self, data: pd.DataFrame) -> pd.DataFrame:
        data[SERIES_COLUMN] = data[self.cols.group_columns].astype(str).agg(SERIES_SEPARATOR.join, axis=1)
        return data

    def _fill_missing_months(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        """Un mes sin atenciones es 0. Cada serie se completa desde su primer mes hasta el último global."""
        target = self.cols.monthly_target
        last = data[PERIOD_COLUMN].max()
        pieces: list[pd.DataFrame] = []
        for series_id, group in data.groupby(SERIES_COLUMN, sort=False):
            full = pd.date_range(group[PERIOD_COLUMN].min(), last, freq="MS")
            indexed = group.set_index(PERIOD_COLUMN).reindex(full)
            filled = int(indexed[target].isna().sum())
            report.months_filled += filled
            indexed[target] = indexed[target].fillna(0.0)
            indexed[SERIES_COLUMN] = series_id
            for column in self.cols.group_columns:
                indexed[column] = group[column].iloc[0]
            pieces.append(indexed.rename_axis(PERIOD_COLUMN).reset_index())
        return pd.concat(pieces, ignore_index=True)

    def _drop_incomplete_last_month(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        """El último mes puede estar cargado a medias; si es < 60 % de la mediana reciente se descarta."""
        totals = data.groupby(PERIOD_COLUMN)[self.cols.monthly_target].sum().sort_index()
        if len(totals) < 4:
            return data
        reference = float(totals.iloc[-13:-1].median())
        last_period = totals.index[-1]
        if reference > 0 and totals.iloc[-1] < self.rules.incomplete_month_ratio * reference:
            report.incomplete_last_month = last_period.strftime("%Y-%m")
            report.notes.append(
                f"Se descartó {report.incomplete_last_month}: {totals.iloc[-1]:,.0f} < "
                f"{self.rules.incomplete_month_ratio:.0%} de la mediana reciente ({reference:,.0f})"
            )
            logger.warning(report.notes[-1])
            return data.loc[data[PERIOD_COLUMN] != last_period].copy()
        return data

    def _clip_outliers(self, data: pd.DataFrame, report: PreprocessingReport) -> pd.DataFrame:
        """Recorte IQR por serie (no elimina filas: acota los valores extremos)."""
        target = self.cols.monthly_target
        factor = self.rules.outliers.factor
        q1 = data.groupby(SERIES_COLUMN)[target].transform(lambda s: s.quantile(0.25))
        q3 = data.groupby(SERIES_COLUMN)[target].transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        lower = np.maximum(q1 - factor * iqr, 0.0)
        upper = q3 + factor * iqr
        clipped = data[target].clip(lower=lower, upper=upper)
        report.outliers_clipped = int((clipped != data[target]).sum())
        data[target] = clipped
        return data
