"""Esquemas Pydantic de la API (``...Request`` / ``...Response``)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    horizon: int | None = Field(
        default=None, ge=1, le=60, description="Meses a pronosticar (por defecto, inference.default_horizon)"
    )
    regions: list[str] | None = Field(default=None, description="Filtrar por región (mayúsculas, sin tildes)")
    levels: list[str] | None = Field(default=None, description="Filtrar por nivel de establecimiento: 0, I, II, III")


class PredictionItem(BaseModel):
    forecast_period: str
    series_id: str
    groups: dict[str, str]
    prediction: float


class PredictResponse(BaseModel):
    model_version: int | None
    last_observed_period: str
    horizon: int
    predictions: list[PredictionItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: int | None = None


class ModelInfoResponse(BaseModel):
    version: int | None
    algorithm: str
    trained_at: str
    primary_metric: str
    metrics: dict[str, float]
    best_baseline: str
    improvement_vs_best_baseline: float
    split: dict[str, str]
    history_end: str
    series: int
    extra: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, description="Pregunta para el agente")


class AskResponse(BaseModel):
    answer: str
    tools_used: list[str]
    rounds: int
    seconds: float = 0.0
    cached: bool = False
    results: list[dict[str, object]] = Field(
        default_factory=list, description="Salida estructurada de cada herramienta"
    )
