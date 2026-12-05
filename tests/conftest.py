"""Fixtures con configuración AISLADA en tmp_path: sin MLflow, sin MinIO, datos sintéticos."""

from __future__ import annotations

import pytest

from sis_mlops.data.synthetic import generate_source
from sis_mlops.pipelines.steps import PipelineContext
from sis_mlops.settings import AppConfig, EnvSettings, HyperparametersConfig, ProjectPaths

REGIONS = ["LIMA", "ÁNCASH", "PIURA"]


@pytest.fixture()
def settings() -> EnvSettings:
    return EnvSettings(_env_file=None, sis_env="test", sis_data_source="local")


@pytest.fixture()
def config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "data": {"source": "local"},
            "split": {"validation_months": 6, "test_months": 6, "cv_folds": 2},
            "mlflow": {"enabled": False},
            "artifacts": {"upload_to_minio": False},
        }
    )


@pytest.fixture()
def hyperparameters() -> HyperparametersConfig:
    return HyperparametersConfig.model_validate(
        {
            "optimization": {"n_trials": 2, "timeout_seconds": 120},
            "models": {
                "xgboost": {
                    "params": {
                        "n_estimators": 120,
                        "learning_rate": 0.1,
                        "max_depth": 4,
                        "objective": "reg:squarederror",
                        "tree_method": "hist",
                        "n_jobs": 1,
                    },
                    "search_space": {
                        "max_depth": {"type": "int", "low": 3, "high": 5},
                        "learning_rate": {"type": "float", "low": 0.05, "high": 0.2, "log": True},
                    },
                },
                "random_forest": {
                    "params": {"n_estimators": 60, "max_depth": 8, "n_jobs": 1},
                    "search_space": {"max_depth": {"type": "int", "low": 4, "high": 10}},
                },
            },
        }
    )


@pytest.fixture()
def paths(config: AppConfig, tmp_path):
    p = ProjectPaths(config, root=tmp_path)
    p.ensure()
    return p


@pytest.fixture()
def source_dir(paths: ProjectPaths):
    generate_source(paths.source, start_year=2018, end_year=2025, regions=REGIONS, seed=7)
    return paths.source


@pytest.fixture()
def context(config, hyperparameters, settings, paths, source_dir) -> PipelineContext:
    return PipelineContext(config, hyperparameters, settings, paths)
