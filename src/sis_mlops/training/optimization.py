"""Optimización de hiperparámetros con Optuna (TPE + pruning) y validación cruzada de ventana expansiva."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, HyperparametersConfig
from sis_mlops.training.evaluator import LOWER_IS_BETTER, compute_metrics
from sis_mlops.training.split import expanding_window_folds, temporal_split
from sis_mlops.training.trainer import ModelFactory

logger = get_logger(__name__)


class HyperparameterOptimizer:
    """Busca hiperparámetros sin tocar el tramo de prueba (la CV usa solo train + validación)."""

    def __init__(self, config: AppConfig, hyperparameters: HyperparametersConfig) -> None:
        self.config = config
        self.hyperparameters = hyperparameters

    def _suggest(self, trial: optuna.Trial) -> dict[str, Any]:
        space = self.hyperparameters.models[self.config.model.algorithm].search_space
        params: dict[str, Any] = {}
        for name, spec in space.items():
            if spec.type == "int":
                params[name] = trial.suggest_int(name, int(spec.low), int(spec.high), log=spec.log)
            else:
                params[name] = trial.suggest_float(name, spec.low, spec.high, log=spec.log)
        return params

    def optimize(
        self, features: pd.DataFrame, engineer: FeatureEngineer, n_trials: int | None = None, timeout: int | None = None
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        cfg = self.config
        split = temporal_split(features, cfg.split.validation_months, cfg.split.test_months)
        development = pd.concat([split.train, split.validation])  # el test no participa
        folds = expanding_window_folds(development, cfg.split.cv_folds, cfg.split.validation_months)
        primary = cfg.evaluation.primary_metric
        sign = 1.0 if LOWER_IS_BETTER[primary] else -1.0

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest(trial)
            scores: list[float] = []
            for step, (train, validation) in enumerate(folds):
                strategy = ModelFactory.create(cfg, self.hyperparameters, params)
                X_tr, y_tr = engineer.split_xy(train)
                X_va, y_va = engineer.split_xy(validation)
                strategy.fit(X_tr, y_tr, X_va, y_va)
                scores.append(sign * compute_metrics(y_va, strategy.predict(X_va))[primary])
                trial.report(sum(scores) / len(scores), step)
                if trial.should_prune():
                    raise optuna.TrialPruned
            return sum(scores) / len(scores)

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=cfg.project.random_state),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
        )
        opt = self.hyperparameters.optimization
        study.optimize(objective, n_trials=n_trials or opt.n_trials, timeout=timeout or opt.timeout_seconds)
        logger.info("Optuna: mejor %s=%.4f en %d pruebas", primary, sign * study.best_value, len(study.trials))
        return dict(study.best_params), study.trials_dataframe()

    @staticmethod
    def save(best_params: dict[str, Any], trials: pd.DataFrame, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "best_params.json").write_text(
            json.dumps(best_params, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        trials.to_csv(out_dir / "optuna_trials.csv", index=False)
