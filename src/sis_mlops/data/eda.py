"""EDA reproducible: resumen JSON, reporte Markdown y gráficos PNG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN, SERIES_COLUMN
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig

logger = get_logger(__name__)


class EdaAnalyzer:
    """Genera el análisis exploratorio de la serie mensual."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.target = config.data.columns.monthly_target
        self.groups = config.data.columns.group_columns

    def run(self, frame: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = self._summary(frame)
        (out_dir / "eda_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        charts = self._charts(frame, out_dir)
        (out_dir / "eda_report.md").write_text(self._markdown(summary, charts), encoding="utf-8")
        logger.info("EDA guardado en %s (%d gráficos)", out_dir, len(charts))
        return summary

    def _summary(self, frame: pd.DataFrame) -> dict[str, Any]:
        monthly = frame.groupby(PERIOD_COLUMN)[self.target].sum().sort_index()
        by_group = {
            g: frame.groupby(g)[self.target].sum().sort_values(ascending=False).head(10).to_dict() for g in self.groups
        }
        return {
            "filas": len(frame),
            "series": int(frame[SERIES_COLUMN].nunique()) if SERIES_COLUMN in frame else None,
            "periodo": [monthly.index.min().strftime("%Y-%m"), monthly.index.max().strftime("%Y-%m")],
            "meses": len(monthly),
            "total_atenciones": float(frame[self.target].sum()),
            "promedio_mensual": float(monthly.mean()),
            "maximo_mensual": {"mes": monthly.idxmax().strftime("%Y-%m"), "valor": float(monthly.max())},
            "minimo_mensual": {"mes": monthly.idxmin().strftime("%Y-%m"), "valor": float(monthly.min())},
            "proporcion_ceros": float((frame[self.target] == 0).mean()),
            "top_por_grupo": by_group,
        }

    def _charts(self, frame: pd.DataFrame, out_dir: Path) -> list[str]:
        files: list[str] = []
        monthly = frame.groupby(PERIOD_COLUMN)[self.target].sum().sort_index()

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(monthly.index, monthly.values, color="#2E5EAA", lw=2)
        ax.set(title="Atenciones mensuales (total nacional)", xlabel="mes", ylabel="atenciones")
        ax.grid(alpha=0.25)
        files.append(self._save(fig, out_dir, "01_tendencia_mensual.png"))

        seasonal = frame.assign(month=frame[PERIOD_COLUMN].dt.month).groupby("month")[self.target].mean()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(seasonal.index, seasonal.values, color="#3A9D5D")
        ax.set(title="Estacionalidad: promedio por mes del año", xlabel="mes", ylabel="atenciones promedio por serie")
        files.append(self._save(fig, out_dir, "02_estacionalidad.png"))

        for number, group in enumerate(self.groups, start=3):
            totals = frame.groupby(group)[self.target].sum().sort_values(ascending=False).head(12)
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.barh(totals.index.astype(str)[::-1], totals.values[::-1], color="#E07B39")
            ax.set(title=f"Atenciones acumuladas por {group} (top 12)", xlabel="atenciones")
            files.append(self._save(fig, out_dir, f"{number:02d}_por_{group}.png"))
        return files

    @staticmethod
    def _save(fig: plt.Figure, out_dir: Path, name: str) -> str:
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=110)
        plt.close(fig)
        return name

    @staticmethod
    def _markdown(summary: dict[str, Any], charts: list[str]) -> str:
        lines = [
            "# Análisis exploratorio (EDA)",
            "",
            f"- Filas: **{summary['filas']:,}** · Series: **{summary['series']}** · Meses: **{summary['meses']}**",
            f"- Periodo: {summary['periodo'][0]} a {summary['periodo'][1]}",
            f"- Total de atenciones: {summary['total_atenciones']:,.0f}"
            f" · Promedio mensual: {summary['promedio_mensual']:,.0f}",
            f"- Máximo mensual: {summary['maximo_mensual']['mes']} ({summary['maximo_mensual']['valor']:,.0f})",
            f"- Proporción de ceros: {summary['proporcion_ceros']:.1%}",
            "",
        ]
        lines += [f"![{name}]({name})" for name in charts]
        return "\n".join(lines) + "\n"
