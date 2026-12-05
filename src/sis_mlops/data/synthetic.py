"""Generador de datos sintéticos con el MISMO esquema de la fuente real.

Permite desarrollar, probar y correr la CI sin acceso a MinIO. Produce:
- ``parquet``: capa Silver (21 columnas de texto, particionada ``anio=YYYY/...``) y un ``_SUCCESS.json``
  que la ingesta debe ignorar.
- ``csv-zip``: archivos ``OPENDATA_DS_01_<año>_<semestre>_ATENCIONES.zip`` con la cabecera real
  del SIS (``AÑO,MES,REGION,...,ATENCIONES``), igual que los zip de MinIO.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_REGIONS = ["LIMA", "ÁNCASH", "PIURA", "CUSCO", "LORETO", "AREQUIPA"]
LEVELS = {"0": 0.02, "I": 1.0, "II": 0.35, "III": 0.18}  # peso relativo del volumen por nivel
SERVICES = [("056", "CONSULTA EXTERNA"), ("119", "CONTROL DE CRECIMIENTO Y DESARROLLO"), ("060", "ATENCIÓN PRENATAL")]
SILVER_COLUMNS = [
    "ano",
    "mes",
    "region",
    "provincia",
    "ubigeo_distrito",
    "distrito",
    "cod_unidad_ejecutora",
    "desc_unidad_ejecutora",
    "cod_ipress",
    "ipress",
    "nivel_eess",
    "plan_seguro",
    "cod_servicio",
    "desc_servicio",
    "sexo",
    "grupo_edad",
    "atenciones",
    "_anio_origen",
    "_semestre_origen",
    "_archivo_origen",
    "_archivo_interno",
]
RAW_COLUMNS = [
    "AÑO",
    "MES",
    "REGION",
    "PROVINCIA",
    "UBIGEO_DISTRITO",
    "DISTRITO",
    "COD_UNIDAD_EJECUTORA",
    "DESC_UNIDAD_EJECUTORA",
    "COD_IPRESS",
    "IPRESS",
    "NIVEL_EESS",
    "PLAN_SEGURO",
    "COD_SERVICIO",
    "DESC_SERVICIO",
    "SEXO",
    "GRUPO_EDAD",
    "ATENCIONES",
]


def _monthly_totals(
    rng: np.random.Generator,
    regions: list[str],
    start_year: int,
    end_year: int,
    end_month: int,
    incomplete_last_month: bool,
) -> pd.DataFrame:
    rows = []
    base = {(r, n): rng.uniform(500, 9000) * w for r in regions for n, w in LEVELS.items()}
    for year in range(start_year, end_year + 1):
        last = end_month if year == end_year else 12
        for month in range(1, last + 1):
            seasonal = 1 + 0.18 * np.sin(2 * np.pi * (month - 3) / 12)
            trend = 1 + 0.05 * (year - start_year)
            for (region, level), volume in base.items():
                value = volume * seasonal * trend * rng.normal(1.0, 0.03)
                if incomplete_last_month and year == end_year and month == last:
                    value *= 0.25
                rows.append((year, month, region, level, max(int(value), 0)))
    return pd.DataFrame(rows, columns=["ano", "mes", "region", "nivel_eess", "total"])


def _expand_rows(totals: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Reparte cada total mensual en filas por servicio y sexo (como la fuente real)."""
    records = []
    for row in totals.itertuples(index=False):
        shares = rng.dirichlet(np.ones(len(SERVICES) * 2))
        parts = np.floor(shares * row.total).astype(int)
        parts[0] += row.total - parts.sum()
        index = 0
        for code, name in SERVICES:
            for sex in ("MASCULINO", "FEMENINO"):
                records.append((row.ano, row.mes, row.region, row.nivel_eess, code, name, sex, int(parts[index])))
                index += 1
    out = pd.DataFrame(
        records, columns=["ano", "mes", "region", "nivel_eess", "cod_servicio", "desc_servicio", "sexo", "atenciones"]
    )
    # inconsistencia de tildes: una parte de las filas de ÁNCASH llega sin tilde
    mask = (out["region"] == "ÁNCASH") & (rng.random(len(out)) < 0.3)
    out.loc[mask, "region"] = "ANCASH"
    return out


def _silver_frame(rows: pd.DataFrame, source_name: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "ano": rows["ano"].astype(str),
            "mes": rows["mes"].map("{:02d}".format),
            "region": rows["region"],
            "provincia": "PROVINCIA DEMO",
            "ubigeo_distrito": "010101",
            "distrito": "DISTRITO DEMO",
            "cod_unidad_ejecutora": "0725",
            "desc_unidad_ejecutora": "UNIDAD EJECUTORA DEMO",
            "cod_ipress": "0000007040",
            "ipress": "IPRESS DEMO",
            "nivel_eess": rows["nivel_eess"],
            "plan_seguro": "SIS GRATUITO",
            "cod_servicio": rows["cod_servicio"],
            "desc_servicio": rows["desc_servicio"],
            "sexo": rows["sexo"],
            "grupo_edad": "05 - 11 AÑOS",
            "atenciones": rows["atenciones"].astype(str),
            "_anio_origen": rows["ano"].astype(str),
            "_semestre_origen": np.where(rows["mes"] <= 6, "1", "2"),
            "_archivo_origen": source_name,
            "_archivo_interno": source_name,
        }
    )
    return out[SILVER_COLUMNS]


def generate_source(
    out_dir: Path,
    *,
    start_year: int = 2022,
    end_year: int = 2025,
    end_month: int = 12,
    regions: list[str] | None = None,
    seed: int = 42,
    fmt: str = "parquet",
    incomplete_last_month: bool = False,
) -> list[Path]:
    """Escribe la fuente sintética en ``out_dir`` y devuelve los archivos creados."""
    rng = np.random.default_rng(seed)
    regions = regions or DEFAULT_REGIONS
    out_dir.mkdir(parents=True, exist_ok=True)
    totals = _monthly_totals(rng, regions, start_year, end_year, end_month, incomplete_last_month)
    rows = _expand_rows(totals, rng)
    written: list[Path] = []

    if fmt == "parquet":
        for year, chunk in rows.groupby("ano"):
            folder = out_dir / f"anio={year}" / f"atenciones_sis_{year}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "part-001-00001.parquet"
            _silver_frame(chunk, path.name).to_parquet(path, index=False)
            written.append(path)
        success = out_dir / "_SUCCESS.json"
        success.write_text(json.dumps({"status": "ok", "files": len(written)}), encoding="utf-8")
    elif fmt == "csv-zip":
        for (year, half), chunk in rows.assign(half=np.where(rows["mes"] <= 6, "01_06", "07_12")).groupby(
            ["ano", "half"]
        ):
            name = f"OPENDATA_DS_01_{year}_{half}_ATENCIONES"
            silver = _silver_frame(chunk, name)
            raw = pd.DataFrame(
                {
                    "AÑO": silver["ano"],
                    "MES": silver["mes"],
                    "REGION": silver["region"],
                    "PROVINCIA": silver["provincia"],
                    "UBIGEO_DISTRITO": silver["ubigeo_distrito"],
                    "DISTRITO": silver["distrito"],
                    "COD_UNIDAD_EJECUTORA": silver["cod_unidad_ejecutora"],
                    "DESC_UNIDAD_EJECUTORA": silver["desc_unidad_ejecutora"],
                    "COD_IPRESS": silver["cod_ipress"],
                    "IPRESS": silver["ipress"],
                    "NIVEL_EESS": silver["nivel_eess"],
                    "PLAN_SEGURO": silver["plan_seguro"],
                    "COD_SERVICIO": silver["cod_servicio"],
                    "DESC_SERVICIO": silver["desc_servicio"],
                    "SEXO": silver["sexo"],
                    "GRUPO_EDAD": silver["grupo_edad"],
                    "ATENCIONES": silver["atenciones"],
                }
            )[RAW_COLUMNS]
            buffer = io.StringIO()
            raw.to_csv(buffer, index=False)
            path = out_dir / f"{name}.zip"
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(f"{name}.csv", buffer.getvalue().encode("utf-8"))
            written.append(path)
    else:
        raise ValueError(f"Formato no soportado: {fmt}. Use 'parquet' o 'csv-zip'")

    logger.info("Datos sintéticos (%s): %d archivos en %s", fmt, len(written), out_dir)
    return written
