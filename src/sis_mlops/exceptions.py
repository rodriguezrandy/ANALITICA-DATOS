"""Jerarquía de excepciones de dominio.

La CLI captura ``SisMlopsError``, registra el mensaje y sale con código 1, sin traza.
"""

from __future__ import annotations


class SisMlopsError(Exception):
    """Base de todas las excepciones del proyecto."""


class ConfigurationError(SisMlopsError):
    """Configuración inválida o incompleta."""


class DataSourceError(SisMlopsError):
    """No se pudo acceder a la fuente de datos (MinIO o disco local)."""


class DataValidationError(SisMlopsError):
    """Los datos no cumplen las reglas de calidad. Lleva el reporte de validación."""

    def __init__(self, message: str, report: dict | None = None) -> None:
        super().__init__(message)
        self.report = report or {}


class ModelNotFoundError(SisMlopsError):
    """No existe un modelo (champion) disponible."""


class LLMUnavailableError(SisMlopsError):
    """El proveedor del modelo de lenguaje no respondió (saturado, sin red o tiempo agotado)."""


class PipelineError(SisMlopsError):
    """Falló una etapa del pipeline. Lleva la etapa y la excepción original."""

    def __init__(self, stage: str, original: Exception) -> None:
        super().__init__(f"Falló la etapa '{stage}': {original}")
        self.stage = stage
        self.original = original
