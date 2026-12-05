"""Alias de las composiciones de inferencia y monitoreo (ver ``training_pipeline``)."""

from __future__ import annotations

from sis_mlops.pipelines.training_pipeline import build_inference_pipeline, build_monitoring_pipeline

__all__ = ["build_inference_pipeline", "build_monitoring_pipeline"]
