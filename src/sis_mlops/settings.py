"""Configuración tipada: comportamiento en YAML versionado + secretos solo en ``.env``.

Patrón *Configuration*: cada sección del YAML es un modelo Pydantic con ``extra="forbid"``,
de modo que un error de tipeo en el YAML falla al cargar.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sis_mlops.constants import DEFAULT_CONFIG_FILE, DEFAULT_HYPERPARAMETERS_FILE
from sis_mlops.exceptions import ConfigurationError

Metric = Literal["mae", "rmse", "mape", "smape", "wape", "r2"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# =============================================================================
# Secciones de config/config.yaml
# =============================================================================
class ProjectConfig(_StrictModel):
    name: str = "sis-mlops"
    version: str = "0.1.0"
    random_state: int = 42


class PathsConfig(_StrictModel):
    source: str = "datasets/source"
    raw: str = "datasets/raw"
    interim: str = "datasets/interim"
    processed: str = "datasets/processed"
    models: str = "models"
    experiments: str = "experiments"
    reports: str = "reports"
    logs: str = "logs"


class MinioDataConfig(_StrictModel):
    bucket: str = "brayan"
    prefix: str = "Clase_28_11/"


class LocalDataConfig(_StrictModel):
    pattern: str = "**/*"  # se aceptan .parquet, .csv y .zip (con un CSV dentro)


class ColumnsConfig(_StrictModel):
    year_column: str = "ano"
    month_column: str = "mes"
    target_column: str = "atenciones"
    group_columns: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    categorical_columns: list[str] = Field(default_factory=lambda: ["region", "nivel_eess"])
    monthly_target: str = "atenciones_mensual"


class IngestionConfig(_StrictModel):
    select_columns: bool = True
    aggregate_on_read: bool = True
    chunk_rows: int = Field(default=500_000, gt=0)  # filas por bloque al leer CSV grandes
    max_files: int | None = Field(default=None, ge=1)  # útil para pruebas rápidas
    cube_dimensions: list[str] = Field(
        default_factory=list,
        description="Columnas extra para un cubo de análisis cruzado con periodo, región y nivel (no afecta al modelo)",
    )


class ValidationConfig(_StrictModel):
    min_rows: int = Field(default=100, ge=1)
    min_months: int = Field(default=24, ge=1)
    max_null_ratio: float = Field(default=0.05, ge=0, le=1)
    max_duplicate_ratio: float = Field(default=0.0, ge=0, le=1)
    allow_negative_target: bool = False
    fail_on_error: bool = True


class OutlierConfig(_StrictModel):
    method: Literal["iqr", "none"] = "iqr"
    factor: float = Field(default=3.0, gt=0)


class PreprocessingConfig(_StrictModel):
    unknown_label: str = "SIN DATO"
    strip_accents: bool = True
    drop_duplicates: bool = True
    fill_missing_months: bool = True
    drop_incomplete_last_month: bool = True
    incomplete_month_ratio: float = Field(default=0.6, gt=0, le=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)
    outliers: OutlierConfig = Field(default_factory=OutlierConfig)


class FeaturesConfig(_StrictModel):
    horizon: int = Field(default=1, ge=1)
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows: list[int] = Field(default_factory=lambda: [3, 6, 12])
    ewm_alpha: float = Field(default=0.3, gt=0, le=1)
    calendar_features: bool = True
    include_group_features: bool = True
    drop_warmup: bool = True

    @field_validator("lags", "rolling_windows")
    @classmethod
    def _positive(cls, values: list[int]) -> list[int]:
        if any(v < 1 for v in values):
            raise ValueError("Los lags y ventanas deben ser enteros >= 1")
        return sorted(set(values))


class SplitConfig(_StrictModel):
    validation_months: int = Field(default=6, ge=1)
    test_months: int = Field(default=6, ge=1)
    cv_folds: int = Field(default=3, ge=1)


class ModelConfig(_StrictModel):
    algorithm: Literal["xgboost", "random_forest"] = "xgboost"
    target_transform: Literal["none", "log1p"] = "none"  # log1p empeoró el WAPE en sis-mlops
    early_stopping_rounds: int = Field(default=50, ge=1)
    refit_on_full_data: bool = True


class EvaluationConfig(_StrictModel):
    primary_metric: Metric = "wape"
    promotion_tolerance: float = Field(default=0.0, ge=0)


class MlflowConfig(_StrictModel):
    enabled: bool = True
    required: bool = False
    experiment_name: str = "sis-atenciones-forecast"
    registered_model_name: str = "sis-xgb-atenciones"
    champion_alias: str = "champion"


class ArtifactsConfig(_StrictModel):
    upload_to_minio: bool = False
    bucket: str = "randy"
    prefix: str = "sis-mlops/"


class InferenceConfig(_StrictModel):
    default_horizon: int = Field(default=3, ge=1)
    max_horizon: int = Field(default=12, ge=1)
    exclude_values: dict[str, list[str]] = Field(default_factory=dict)


class MonitoringConfig(_StrictModel):
    current_window_months: int = Field(default=6, ge=1)
    psi_threshold: float = Field(default=0.2, gt=0)
    ks_pvalue_threshold: float = Field(default=0.05, gt=0, lt=1)
    drift_share_threshold: float = Field(default=0.3, gt=0, le=1)
    max_metric_degradation: float = Field(default=0.15, gt=0)


class ApiConfig(_StrictModel):
    title: str = "sis-mlops API"
    host: str = "127.0.0.1"
    port: int = Field(default=8010, ge=1, le=65535)


class AssistantConfig(_StrictModel):
    """RAG + optimización + agente (Claude con herramientas)."""

    corpus_dir: str = "docs"  # se indexan .md, .txt y .pdf de forma recursiva
    index_dir: str = "models/rag"
    chunk_chars: int = Field(default=900, ge=200)
    chunk_overlap: int = Field(default=150, ge=0)
    top_k: int = Field(default=4, ge=1, le=20)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    provider: Literal["anthropic", "openai_compatible"] = "anthropic"
    base_url: str | None = Field(default=None, description="Solo para openai_compatible (Groq, Gemini, Ollama...)")
    model: str = "claude-sonnet-5-5"
    max_tokens: int = Field(default=4096, ge=256)  # con Claude, el razonamiento cuenta dentro de este tope
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default="low", description="Solo Claude: esfuerzo de razonamiento. 'low' = más rápido y barato; null = omitir"
    )
    request_timeout_seconds: float = Field(default=20.0, gt=0, description="Tiempo máximo por llamada al LLM")
    retries: int = Field(default=2, ge=0, le=6, description="Reintentos ante saturación o timeout")
    backoff_seconds: float = Field(default=2.0, ge=0, description="Espera inicial entre reintentos (se duplica)")
    fallback_model: str | None = Field(
        default=None, description="Modelo de respaldo (mismo proveedor) si el principal cae"
    )
    cache_ttl_seconds: int = Field(
        default=600, ge=0, description="Respuestas repetidas se sirven de caché; 0 = sin caché"
    )
    audit_enabled: bool = True
    max_tool_rounds: int = Field(default=6, ge=1, le=15)
    productivity_per_professional: float = Field(default=600.0, gt=0, description="Atenciones/mes por profesional")
    level_weights: dict[str, float] = Field(default_factory=lambda: {"0": 1.0, "I": 1.5, "II": 1.2, "III": 1.0})


class DataConfig(_StrictModel):
    source: Literal["local", "minio"] = "local"
    minio: MinioDataConfig = Field(default_factory=MinioDataConfig)
    local: LocalDataConfig = Field(default_factory=LocalDataConfig)
    columns: ColumnsConfig = Field(default_factory=ColumnsConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)


class AppConfig(_StrictModel):
    """Contenido completo de ``config/config.yaml``."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)

    @model_validator(mode="after")
    def _check_consistency(self) -> AppConfig:
        cols = self.data.columns
        missing = [c for c in cols.categorical_columns if c not in cols.group_columns]
        if missing:
            raise ValueError(f"categorical_columns debe estar incluido en group_columns: {missing}")
        if self.inference.default_horizon > self.inference.max_horizon:
            raise ValueError("inference.default_horizon no puede superar inference.max_horizon")
        return self


# =============================================================================
# config/hyperparameters.yaml
# =============================================================================
class OptimizationConfig(_StrictModel):
    n_trials: int = Field(default=30, ge=1)
    timeout_seconds: int | None = Field(default=1800, ge=1)


class SearchSpaceParam(_StrictModel):
    type: Literal["int", "float"]
    low: float
    high: float
    log: bool = False


class AlgorithmHyperparameters(_StrictModel):
    params: dict[str, Any] = Field(default_factory=dict)
    search_space: dict[str, SearchSpaceParam] = Field(default_factory=dict)


class HyperparametersConfig(_StrictModel):
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    models: dict[str, AlgorithmHyperparameters] = Field(default_factory=dict)


# =============================================================================
# Variables de entorno (.env): secretos y conexión
# =============================================================================
class EnvSettings(BaseSettings):
    """Variables de entorno. Los secretos son ``SecretStr`` y nunca se registran en logs."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    sis_env: Literal["development", "test", "staging", "production"] = "development"
    sis_data_source: Literal["local", "minio"] | None = None
    sis_project_root: Path | None = None
    sis_config_path: Path | None = None
    log_level: str = "INFO"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: SecretStr = SecretStr("cambiar")
    minio_secret_key: SecretStr = SecretStr("cambiar")
    minio_secure: bool = False

    mlflow_tracking_uri: str = "sqlite:///mlruns.db"
    mlflow_bucket: str = "mlflow-artifacts"

    api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    llm_api_key: SecretStr | None = None  # clave del proveedor openai_compatible (Groq, Gemini...)
    api_bind: str = "127.0.0.1"
    api_port: int = 8010


# =============================================================================
# Utilidades de carga
# =============================================================================
def find_project_root(start: Path | None = None) -> Path:
    """Busca ``config/config.yaml`` hacia arriba o usa ``SIS_PROJECT_ROOT``."""
    env_root = os.environ.get("SIS_PROJECT_ROOT")
    if env_root:
        return Path(env_root).resolve()
    candidates = [start or Path.cwd(), Path(__file__).resolve()]
    for origin in candidates:
        for parent in [origin, *origin.parents]:
            if (parent / DEFAULT_CONFIG_FILE).exists():
                return parent
    raise ConfigurationError(
        f"No se encontró {DEFAULT_CONFIG_FILE}. Ejecute desde la raíz del proyecto o defina SIS_PROJECT_ROOT."
    )


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"No existe el archivo de configuración: {path}")
    with path.open(encoding="utf-8") as fh:
        content = yaml.safe_load(fh) or {}
    if not isinstance(content, dict):
        raise ConfigurationError(f"El YAML {path} debe ser un mapa de secciones")
    return content


@lru_cache(maxsize=1)
def get_settings() -> EnvSettings:
    return EnvSettings()


def load_config(path: Path | None = None, settings: EnvSettings | None = None) -> AppConfig:
    """Carga el YAML y aplica los overrides del entorno (p. ej. ``SIS_DATA_SOURCE``)."""
    settings = settings or get_settings()
    root = find_project_root()
    cfg_path = path or settings.sis_config_path or root / DEFAULT_CONFIG_FILE
    raw = load_yaml(cfg_path)
    if settings.sis_data_source:
        raw.setdefault("data", {})["source"] = settings.sis_data_source
    try:
        return AppConfig.model_validate(raw)
    except Exception as exc:  # pydantic.ValidationError
        raise ConfigurationError(f"Configuración inválida en {cfg_path}: {exc}") from exc


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()


@lru_cache(maxsize=1)
def get_hyperparameters() -> HyperparametersConfig:
    root = find_project_root()
    raw = load_yaml(root / DEFAULT_HYPERPARAMETERS_FILE)
    try:
        return HyperparametersConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigurationError(f"Hiperparámetros inválidos: {exc}") from exc


class ProjectPaths:
    """Rutas absolutas del proyecto, resueltas contra la raíz."""

    def __init__(self, config: AppConfig, root: Path | None = None) -> None:
        self.root = root or find_project_root()
        self.source = self._resolve(config.paths.source)
        self.raw = self._resolve(config.paths.raw)
        self.interim = self._resolve(config.paths.interim)
        self.processed = self._resolve(config.paths.processed)
        self.models = self._resolve(config.paths.models)
        self.experiments = self._resolve(config.paths.experiments)
        self.reports = self._resolve(config.paths.reports)
        self.logs = self._resolve(config.paths.logs)

    def _resolve(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else self.root / path

    def ensure(self) -> None:
        for folder in (self.raw, self.interim, self.processed, self.models, self.experiments, self.reports, self.logs):
            folder.mkdir(parents=True, exist_ok=True)
