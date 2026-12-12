"""Ingesta escalable con fuente intercambiable (patrón Repository).

Un mes de atenciones del SIS son millones de filas: el CSV de un semestre pesa ~630 MB. Por eso la
ingesta (1) lee solo las columnas necesarias, (2) procesa por bloques y (3) pre-agrega por mes al
leer. De ~75 M filas se pasa a ~80 mil, que sí caben en memoria.

Las "capas" de datos que se aceptan (en ``data.local.pattern`` o en MinIO):
``.parquet`` (capa Silver particionada ``anio=YYYY/...``), ``.csv`` y ``.zip`` con un CSV dentro
(archivos OPENDATA del SIS). Cualquier otro archivo (p. ej. ``_SUCCESS.json``) se ignora.
"""

from __future__ import annotations

import json
import time
import unicodedata
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import pandas as pd

from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.data.minio_client import MinioStorage
from sis_mlops.data.preprocessing import strip_accents
from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings, ProjectPaths

logger = get_logger(__name__)

SUPPORTED_SUFFIXES = (".parquet", ".csv", ".zip")
CUBE_ALIASES = {"desc_servicio": "servicio"}  # nombre amigable de la dimensión en el cubo


def normalize_column_name(name: str) -> str:
    """``AÑO`` -> ``ano``; ``Cod Ipress`` -> ``cod_ipress``."""
    text = unicodedata.normalize("NFKD", str(name).strip())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.lower().replace(" ", "_")


# =============================================================================
# Contrato y repositorios
# =============================================================================
@dataclass(frozen=True)
class SourceFile:
    """Archivo de la fuente (nombre lógico y tamaño en bytes)."""

    name: str
    size: int


class DataRepository(Protocol):
    """Contrato de la fuente de datos."""

    def list_files(self) -> list[SourceFile]: ...

    def fetch(self, file: SourceFile) -> Path:
        """Deja el archivo disponible en disco local y devuelve su ruta."""
        ...


class LocalParquetRepository:
    """Fuente local (carpeta ``datasets/source``). Acepta parquet, csv y zip."""

    def __init__(self, root: Path, pattern: str = "**/*") -> None:
        self.root = root
        self.pattern = pattern

    def list_files(self) -> list[SourceFile]:
        if not self.root.exists():
            raise DataSourceError(f"No existe la carpeta fuente {self.root}. Ejecute: python main.py seed")
        files = [
            p for p in sorted(self.root.glob(self.pattern)) if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        ]
        return [SourceFile(str(p.relative_to(self.root)).replace("\\", "/"), p.stat().st_size) for p in files]

    def fetch(self, file: SourceFile) -> Path:
        return self.root / file.name


class MinioParquetRepository:
    """Fuente en MinIO (bucket + prefijo). Descarga a ``datasets/raw/_downloads``."""

    def __init__(self, storage: MinioStorage, bucket: str, prefix: str, cache_dir: Path) -> None:
        self.storage = storage
        self.bucket = bucket
        self.prefix = prefix
        self.cache_dir = cache_dir

    def list_files(self) -> list[SourceFile]:
        objects = self.storage.list_objects(self.bucket, self.prefix)
        files = [SourceFile(o.key, o.size) for o in objects if o.key.lower().endswith(SUPPORTED_SUFFIXES)]
        if not files:
            raise DataSourceError(f"No hay archivos {SUPPORTED_SUFFIXES} en s3://{self.bucket}/{self.prefix}")
        return sorted(files, key=lambda f: f.name)

    def fetch(self, file: SourceFile) -> Path:
        return self.storage.download(self.bucket, file.name, self.cache_dir / Path(file.name).name)


def build_repository(config: AppConfig, settings: EnvSettings, paths: ProjectPaths) -> DataRepository:
    """Factory: crea el repositorio según ``data.source``."""
    if config.data.source == "minio":
        return MinioParquetRepository(
            MinioStorage.from_settings(settings),
            config.data.minio.bucket,
            config.data.minio.prefix,
            paths.raw / "_downloads",
        )
    return LocalParquetRepository(paths.source, config.data.local.pattern)


# =============================================================================
# Reporte
# =============================================================================
@dataclass
class IngestionReport:
    """Resultado serializable de la ingesta."""

    source: str = ""
    files_read: list[str] = field(default_factory=list)
    rows_read: int = 0
    rows_output: int = 0
    columns_found: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# =============================================================================
# Ingestor
# =============================================================================
class DataIngestor:
    """Lee la fuente, proyecta columnas y agrega por mes."""

    def __init__(self, config: AppConfig, repository: DataRepository) -> None:
        self.config = config
        self.repository = repository
        cols = config.data.columns
        self.key_columns = [cols.year_column, cols.month_column, *cols.group_columns]
        self.needed = [*self.key_columns, cols.target_column]
        self.cube_dims = list(config.data.ingestion.cube_dimensions)
        self._cube_parts: dict[str, list[pd.DataFrame]] = {}
        self.cube = pd.DataFrame()

    def run(self) -> tuple[pd.DataFrame, IngestionReport]:
        started = time.perf_counter()
        files = self.repository.list_files()
        if self.config.data.ingestion.max_files:
            files = files[: self.config.data.ingestion.max_files]
        report = IngestionReport(source=self.config.data.source)
        parts: list[pd.DataFrame] = []
        for index, file in enumerate(files, start=1):
            logger.info("Leyendo %d/%d: %s (%.1f MiB)", index, len(files), file.name, file.size / 2**20)
            path = self.repository.fetch(file)
            part, rows, columns = self._read_file(path)
            parts.append(part)
            self._reduce_cube()
            report.files_read.append(file.name)
            report.rows_read += rows
            report.columns_found = columns
        if not parts:
            raise DataSourceError("La fuente no contiene archivos de datos")
        monthly = self._aggregate(pd.concat(parts, ignore_index=True))
        out = self._with_period(monthly)
        self.cube = self._build_cube()
        report.rows_output = len(out)
        report.seconds = round(time.perf_counter() - started, 2)
        logger.info(
            "Ingesta: %d filas leídas -> %d filas mensuales en %.1f s", report.rows_read, len(out), report.seconds
        )
        return out, report

    # -- lectura por tipo de archivo ------------------------------------------
    def _read_file(self, path: Path) -> tuple[pd.DataFrame, int, list[str]]:
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return self._read_parquet(path)
        return self._read_csv(path)

    def _resolve_columns(self, available: list[str]) -> dict[str, str]:
        """Mapa nombre normalizado -> nombre original, solo de las columnas necesarias."""
        normalized = {normalize_column_name(c): c for c in available}
        missing = [c for c in self.needed if c not in normalized]
        dims = [d for d in self.cube_dims if d in normalized]
        for dim in sorted(set(self.cube_dims) - set(dims)):
            logger.warning("Dimensión '%s' no existe en la fuente: se omite del cubo", dim)
        if missing:
            raise DataSourceError(
                f"Faltan columnas {missing} en la fuente. Disponibles (normalizadas): {sorted(normalized)}. "
                "Ejecute `python main.py inspect-source` para ver el esquema."
            )
        return {c: normalized[c] for c in [*self.needed, *dims]}

    def _read_parquet(self, path: Path) -> tuple[pd.DataFrame, int, list[str]]:
        import pyarrow.parquet as pq

        schema_names = pq.read_schema(path).names
        mapping = self._resolve_columns(schema_names)
        frame = pd.read_parquet(path, columns=list(mapping.values()))
        frame.columns = [normalize_column_name(c) for c in frame.columns]
        rows = len(frame)
        cleaned = self._clean_chunk(frame)
        self._collect_cube(cleaned)
        return self._aggregate(cleaned), rows, sorted(mapping)

    def _read_csv(self, path: Path) -> tuple[pd.DataFrame, int, list[str]]:
        chunk_rows = self.config.data.ingestion.chunk_rows
        parts: list[pd.DataFrame] = []
        rows = 0
        columns: list[str] = []
        with _open_text(path) as handle:
            header = pd.read_csv(handle, nrows=0, dtype=str, encoding="utf-8-sig").columns.tolist()
        mapping = self._resolve_columns(header)
        usecols = list(mapping.values())
        with _open_text(path) as handle:
            reader = pd.read_csv(
                handle, usecols=usecols, dtype=str, chunksize=chunk_rows, encoding="utf-8-sig", low_memory=False
            )
            for chunk in reader:
                chunk.columns = [normalize_column_name(c) for c in chunk.columns]
                rows += len(chunk)
                cleaned = self._clean_chunk(chunk)
                self._collect_cube(cleaned)
                parts.append(self._aggregate(cleaned))
        columns = sorted(mapping)
        return self._aggregate(pd.concat(parts, ignore_index=True)), rows, columns

    # -- utilidades ----------------------------------------------------------
    def _clean_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        cols = self.config.data.columns
        extra = [d for d in self.cube_dims if d in chunk.columns]
        out = chunk[[*self.needed, *extra]].copy()
        out[cols.target_column] = pd.to_numeric(out[cols.target_column], errors="coerce")
        for column in [*self.key_columns, *extra]:
            out[column] = out[column].astype("string").str.strip()
        return out

    # -- cubo de dimensiones (análisis estadístico; no alimenta al modelo) ----------
    def _collect_cube(self, cleaned: pd.DataFrame) -> None:
        target = self.config.data.columns.target_column
        for dim in self.cube_dims:
            if dim not in cleaned.columns:
                continue
            keys = [*self.key_columns, dim]
            part = cleaned.groupby(keys, dropna=False, observed=True, sort=False)[target].sum(min_count=1).reset_index()
            self._cube_parts.setdefault(dim, []).append(part.rename(columns={dim: "valor"}))

    def _reduce_cube(self) -> None:
        """Tras cada archivo se colapsan los parciales para no acumular memoria."""
        target = self.config.data.columns.target_column
        keys = [*self.key_columns, "valor"]
        for dim, parts in self._cube_parts.items():
            merged = pd.concat(parts, ignore_index=True)
            self._cube_parts[dim] = [
                merged.groupby(keys, dropna=False, observed=True, sort=False)[target].sum().reset_index()
            ]

    def _normalize_text(self, series: pd.Series) -> pd.Series:
        rules = self.config.preprocessing
        text = (
            series.astype("string").fillna("").str.strip().map(lambda v: strip_accents(v) if rules.strip_accents else v)
        )
        text = text.str.upper().str.replace(r"\s+", " ", regex=True)
        return text.where(text != "", rules.unknown_label).astype("object")

    def _build_cube(self) -> pd.DataFrame:
        cols = self.config.data.columns
        frames = []
        for dim, parts in self._cube_parts.items():
            merged = pd.concat(parts, ignore_index=True)
            year = pd.to_numeric(merged[cols.year_column], errors="coerce")
            month = pd.to_numeric(merged[cols.month_column], errors="coerce")
            merged[PERIOD_COLUMN] = pd.to_datetime({"year": year, "month": month, "day": 1}, errors="coerce")
            merged = merged.rename(columns={cols.target_column: cols.monthly_target}).dropna(subset=[PERIOD_COLUMN])
            merged["dimension"] = CUBE_ALIASES.get(dim, dim)
            frames.append(merged[[PERIOD_COLUMN, *cols.group_columns, "dimension", "valor", cols.monthly_target]])
        if not frames:
            return pd.DataFrame()
        cube = pd.concat(frames, ignore_index=True)
        for column in [*cols.group_columns, "valor"]:
            cube[column] = self._normalize_text(cube[column])
        for column, values in self.config.preprocessing.exclude_values.items():
            if column in cube.columns and values:
                cube = cube[~cube[column].isin([str(v).upper() for v in values])]
        keys = [PERIOD_COLUMN, *cols.group_columns, "dimension", "valor"]
        out = cube.groupby(keys, observed=True, sort=True)[cols.monthly_target].sum().reset_index()
        logger.info("Cubo de dimensiones: %d filas, dimensiones %s", len(out), sorted(out["dimension"].unique()))
        return out

    def _aggregate(self, frame: pd.DataFrame) -> pd.DataFrame:
        cols = self.config.data.columns
        grouped = frame.groupby(self.key_columns, dropna=False, observed=True, sort=False)[cols.target_column].sum(
            min_count=1
        )
        return grouped.reset_index()

    def _with_period(self, frame: pd.DataFrame) -> pd.DataFrame:
        cols = self.config.data.columns
        out = frame.copy()
        year = pd.to_numeric(out[cols.year_column], errors="coerce")
        month = pd.to_numeric(out[cols.month_column], errors="coerce")
        out[PERIOD_COLUMN] = pd.to_datetime({"year": year, "month": month, "day": 1}, errors="coerce")
        out = out.rename(columns={cols.target_column: cols.monthly_target})
        ordered = [PERIOD_COLUMN, *cols.group_columns, cols.monthly_target]
        return out[ordered].sort_values([PERIOD_COLUMN, *cols.group_columns]).reset_index(drop=True)


def _open_text(path: Path):
    """Abre un CSV directo o el primer CSV dentro de un zip, como flujo binario."""
    if path.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(path)
        names = [n for n in archive.namelist() if n.lower().endswith((".csv", ".txt"))]
        if not names:
            raise DataSourceError(f"{path.name}: el zip no contiene un CSV")
        return archive.open(names[0])
    return path.open("rb")


def inspect_source(repository: DataRepository, rows: int = 5) -> dict:
    """Muestra el esquema del primer archivo de la fuente (columnas y primeras filas)."""
    files = repository.list_files()
    first = files[0]
    path = repository.fetch(first)
    if path.suffix.lower() == ".parquet":
        frame = pd.read_parquet(path).head(rows)
    else:
        with _open_text(path) as handle:
            frame = pd.read_csv(handle, nrows=rows, dtype=str, encoding="utf-8-sig")
    return {
        "archivos": len(files),
        "primer_archivo": first.name,
        "columnas": list(frame.columns),
        "columnas_normalizadas": [normalize_column_name(c) for c in frame.columns],
        "muestra": frame.to_dict(orient="records"),
    }
