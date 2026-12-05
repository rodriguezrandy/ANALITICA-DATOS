"""Constantes compartidas por todo el paquete."""

from __future__ import annotations

PERIOD_COLUMN = "period"  # primer día del mes (datetime64) construido con ano + mes
SERIES_COLUMN = "series_id"  # identificador de la serie: region|nivel_eess
FORECAST_COLUMN = "forecast_period"
PREDICTION_COLUMN = "prediction"
DEFAULT_CONFIG_FILE = "config/config.yaml"
DEFAULT_HYPERPARAMETERS_FILE = "config/hyperparameters.yaml"
SERIES_SEPARATOR = "|"
