"""Pruebas de features, partición, métricas, estrategias, registro, drift y persistencia."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sis_mlops.constants import PERIOD_COLUMN, SERIES_COLUMN
from sis_mlops.data.ingestion import DataIngestor, LocalParquetRepository
from sis_mlops.data.preprocessing import Preprocessor
from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.features.feature_engineering import FeatureEngineer
from sis_mlops.monitoring.data_drift import population_stability_index
from sis_mlops.persistence.joblib_manager import JoblibManager, ModelBundle
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.settings import AppConfig
from sis_mlops.training.evaluator import compute_metrics, is_better
from sis_mlops.training.split import expanding_window_folds, temporal_split
from sis_mlops.training.trainer import ModelFactory, ModelTrainer, RandomForestStrategy, XGBoostStrategy


@pytest.fixture()
def history(config, source_dir):
    raw, _ = DataIngestor(config, LocalParquetRepository(source_dir)).run()
    return Preprocessor(config).run(raw)[0]


@pytest.fixture()
def engineer_and_features(config, history):
    engineer = FeatureEngineer(config).fit(history)
    return engineer, engineer.transform(history)


def test_features_sin_fuga_lag_es_el_valor_anterior(config, history, engineer_and_features):
    _, features = engineer_and_features
    series = history[history[SERIES_COLUMN] == "LIMA|I"].set_index(PERIOD_COLUMN)["atenciones_mensual"]
    row = features[features[SERIES_COLUMN] == "LIMA|I"].iloc[5]
    assert row["lag_1"] == series.loc[row[PERIOD_COLUMN] - pd.DateOffset(months=1)]
    assert row["lag_12"] == series.loc[row[PERIOD_COLUMN] - pd.DateOffset(months=12)]


def test_features_no_dependen_del_futuro(config, history, engineer_and_features):
    engineer, features = engineer_and_features
    altered = history.copy()
    last = altered[PERIOD_COLUMN].max()
    altered.loc[altered[PERIOD_COLUMN] == last, "atenciones_mensual"] *= 1000  # cambiar SOLO el último mes
    new = engineer.transform(altered)
    before = features[features[PERIOD_COLUMN] < last].reset_index(drop=True)
    after = new[new[PERIOD_COLUMN] < last].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)  # ningún periodo anterior se entera del cambio


def test_features_con_horizonte_3_usan_datos_hasta_t_menos_3(history):
    cfg = AppConfig.model_validate({"features": {"horizon": 3}})
    engineer = FeatureEngineer(cfg).fit(history)
    features = engineer.transform(history)
    series = history[history[SERIES_COLUMN] == "PIURA|II"].set_index(PERIOD_COLUMN)["atenciones_mensual"]
    row = features[features[SERIES_COLUMN] == "PIURA|II"].iloc[4]
    assert row["lag_1"] == series.loc[row[PERIOD_COLUMN] - pd.DateOffset(months=3)]


def test_feature_engineer_requiere_fit(config, history):
    with pytest.raises(SisMlopsError, match="ajustado"):
        FeatureEngineer(config).transform(history)


def test_particion_temporal_respeta_el_orden(config, engineer_and_features):
    _, features = engineer_and_features
    split = temporal_split(features, 6, 6)
    assert split.train[PERIOD_COLUMN].max() < split.validation[PERIOD_COLUMN].min()
    assert split.validation[PERIOD_COLUMN].max() < split.test[PERIOD_COLUMN].min()
    assert split.test[PERIOD_COLUMN].nunique() == 6


def test_folds_de_ventana_expansiva_crecen(engineer_and_features):
    _, features = engineer_and_features
    folds = expanding_window_folds(features, 3, 6)
    sizes = [len(train) for train, _ in folds]
    assert sizes == sorted(sizes) and all(t[PERIOD_COLUMN].max() < v[PERIOD_COLUMN].min() for t, v in folds)


def test_metricas_con_valores_conocidos():
    m = compute_metrics([100, 200, 0], [110, 180, 0])
    assert m["mae"] == pytest.approx(10.0)
    assert m["wape"] == pytest.approx(30 / 300)
    assert m["mape"] == pytest.approx((0.1 + 0.1) / 2)  # el 0 real se excluye del MAPE
    assert compute_metrics([1, 2, 3], [1, 2, 3])["r2"] == pytest.approx(1.0)
    assert is_better("wape", 0.04, 0.05) and is_better("r2", 0.9, 0.8) and not is_better("wape", 0.05, 0.05)


@pytest.mark.parametrize("strategy_cls", [XGBoostStrategy, RandomForestStrategy])
def test_estrategias_entrenan_y_no_predicen_negativos(config, hyperparameters, engineer_and_features, strategy_cls):
    engineer, features = engineer_and_features
    X, y = engineer.split_xy(features)
    params = hyperparameters.models[strategy_cls.name].params
    model = strategy_cls(params, 42, "none", 20).fit(X.iloc[:400], y.iloc[:400], X.iloc[400:550], y.iloc[400:550])
    predictions = model.predict(X.iloc[550:650])
    assert predictions.shape == (100,) and (predictions >= 0).all()
    assert len(model.feature_importance(engineer.feature_names_)) == len(engineer.feature_names_)


def test_transformacion_log1p_se_invierte(hyperparameters, engineer_and_features):
    engineer, features = engineer_and_features
    X, y = engineer.split_xy(features)
    model = XGBoostStrategy(hyperparameters.models["xgboost"].params, 1, "log1p", 20).fit(X.iloc[:500], y.iloc[:500])
    assert (model.predict(X.iloc[500:550]) >= 0).all()


def test_factory_crea_la_estrategia_configurada(config, hyperparameters):
    assert isinstance(ModelFactory.create(config, hyperparameters), XGBoostStrategy)
    rf_config = AppConfig.model_validate({"model": {"algorithm": "random_forest"}})
    assert isinstance(ModelFactory.create(rf_config, hyperparameters), RandomForestStrategy)


def test_el_modelo_supera_a_los_baselines(config, hyperparameters, history, engineer_and_features):
    engineer, features = engineer_and_features
    result = ModelTrainer(config, hyperparameters).train(history, features, engineer)
    ev = result.evaluation
    assert ev["beats_baselines"] and ev["model"]["wape"] < 0.10
    assert result.n_test == len(features[features[PERIOD_COLUMN] >= sorted(features[PERIOD_COLUMN].unique())[-6]])
    assert result.strategy is not result.holdout_strategy  # el modelo final se reentrenó aparte


def test_registro_local_promueve_solo_si_mejora(tmp_path):
    registry = LocalModelRegistry(tmp_path / "registry")
    source = tmp_path / "bundle"
    source.mkdir()
    (source / "model.joblib").write_text("x")
    first = registry.register(source, {"wape": 0.05}, "wape")
    worse = registry.register(source, {"wape": 0.08}, "wape")
    better = registry.register(source, {"wape": 0.03}, "wape")
    assert first.promoted and not worse.promoted and better.promoted
    assert registry.champion_version == 3
    assert [v["stage"] for v in registry.list_versions()] == ["archived", "challenger", "champion"]
    registry.promote(1)
    assert registry.champion_version == 1 and registry.champion_dir().name == "v0001"
    with pytest.raises(ModelNotFoundError):
        registry.promote(99)


def test_registro_vacio_no_tiene_champion(tmp_path):
    with pytest.raises(ModelNotFoundError):
        LocalModelRegistry(tmp_path / "vacio").champion_dir()


def test_psi_detecta_cambio_de_distribucion():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert population_stability_index(base, rng.normal(0, 1, 5000)) < 0.1
    assert population_stability_index(base, rng.normal(2, 1, 5000)) > 0.2


def test_bundle_joblib_ida_y_vuelta(tmp_path, config, hyperparameters, history, engineer_and_features):
    engineer, features = engineer_and_features
    result = ModelTrainer(config, hyperparameters).train(history, features, engineer)
    metadata = {"algorithm": "xgboost", "primary_metric": "wape"}
    saved = JoblibManager().save(ModelBundle(result.strategy, engineer, metadata), tmp_path)
    assert saved["native"].suffix == ".ubj" and saved["metadata"].exists()
    loaded = JoblibManager().load(tmp_path)
    X, _ = engineer.split_xy(features.head(20))
    np.testing.assert_allclose(loaded.strategy.predict(X), result.strategy.predict(X))
    with pytest.raises(ModelNotFoundError):
        JoblibManager().load(tmp_path / "no_existe")
