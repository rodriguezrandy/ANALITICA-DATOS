"""Validación de calidad de datos con reporte JSON.

Reglas: columnas requeridas, tamaño mínimo, nulos, objetivo numérico y no negativo, duplicados,
cobertura y continuidad temporal. Si falla una regla de severidad ``error`` y
``fail_on_error`` está activo, se lanza ``DataValidationError`` con el reporte.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.exceptions import DataValidationError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Resultado serializable de la validación."""

    passed: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add(self, name: str, ok: bool, detail: str, severity: str = "error") -> None:
        self.checks.append({"check": name, "ok": ok, "severity": severity, "detail": detail})
        if not ok and severity == "error":
            self.passed = False

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": self.checks, "stats": self.stats}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


class DataValidator:
    """Aplica las reglas de calidad definidas en ``data.validation``."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.rules = config.data.validation
        self.cols = config.data.columns

    def validate(self, frame: pd.DataFrame) -> ValidationReport:
        report = ValidationReport()
        required = [PERIOD_COLUMN, *self.cols.group_columns, self.cols.monthly_target]
        missing = [c for c in required if c not in frame.columns]
        report.add("columnas_requeridas", not missing, f"faltan: {missing}" if missing else "todas presentes")
        if missing:
            self._finish(report)
            return report

        report.add(
            "filas_minimas", len(frame) >= self.rules.min_rows, f"{len(frame)} filas (mínimo {self.rules.min_rows})"
        )

        for column in (PERIOD_COLUMN, *self.cols.group_columns, self.cols.monthly_target):
            ratio = float(frame[column].isna().mean())
            report.add(
                f"nulos_{column}",
                ratio <= self.rules.max_null_ratio,
                f"{ratio:.2%} nulos (máximo {self.rules.max_null_ratio:.0%})",
            )

        target = frame[self.cols.monthly_target]
        numeric = pd.api.types.is_numeric_dtype(target)
        report.add("objetivo_numerico", numeric, f"tipo {target.dtype}")
        if numeric and not self.rules.allow_negative_target:
            negatives = int((target < 0).sum())
            report.add("objetivo_no_negativo", negatives == 0, f"{negatives} valores negativos")

        keys = [PERIOD_COLUMN, *self.cols.group_columns]
        duplicated_ratio = float(frame.duplicated(subset=keys).mean())
        report.add(
            "duplicados",
            duplicated_ratio <= self.rules.max_duplicate_ratio,
            f"{duplicated_ratio:.2%} duplicados por {keys}",
        )

        months = pd.DatetimeIndex(frame[PERIOD_COLUMN].dropna().unique()).sort_values()
        report.add(
            "cobertura_temporal",
            len(months) >= self.rules.min_months,
            f"{len(months)} meses (mínimo {self.rules.min_months})",
        )
        if len(months) > 1:
            expected = pd.date_range(months.min(), months.max(), freq="MS")
            gaps = expected.difference(months)
            report.add(
                "continuidad_temporal",
                len(gaps) == 0,
                f"{len(gaps)} meses faltantes: {[d.strftime('%Y-%m') for d in gaps][:12]}",
                severity="warning",
            )
            report.stats["period_min"] = months.min().strftime("%Y-%m")
            report.stats["period_max"] = months.max().strftime("%Y-%m")

        report.stats.update(
            rows=len(frame),
            series=int(frame.drop_duplicates(subset=self.cols.group_columns).shape[0]),
            months=len(months),
        )
        self._finish(report)
        return report

    def _finish(self, report: ValidationReport) -> None:
        failed = [c for c in report.checks if not c["ok"] and c["severity"] == "error"]
        warnings = [c for c in report.checks if not c["ok"] and c["severity"] == "warning"]
        for check in warnings:
            logger.warning("Validación (advertencia) %s: %s", check["check"], check["detail"])
        if failed:
            summary = "; ".join(f"{c['check']}: {c['detail']}" for c in failed)
            logger.error("Validación fallida: %s", summary)
            if self.rules.fail_on_error:
                raise DataValidationError(f"La validación de datos falló: {summary}", report.to_dict())
        else:
            logger.info("Validación de datos aprobada (%d reglas)", len(report.checks))
