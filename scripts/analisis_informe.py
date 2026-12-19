"""Análisis reproducible para el informe técnico: EDA, regresión regularizada, ensembles, Optuna, SHAP y ARIMA.

Usa las variables reales de la última corrida (``features.parquet``) y el mismo corte temporal que el proyecto
(entrena hasta 2024-12, valida 2025-01 a 2025-06 y prueba 2025-07 a 2025-12). El tramo de prueba nunca se usa para
elegir hiperparámetros ni modelos: la selección se hace con validación y CV temporal.

Uso (desde la raíz del proyecto, con ``pip install -r requirements-informe.txt``)::

    python scripts/analisis_informe.py --features features.parquet --engineer engineer.joblib \
        --holdout holdout.parquet --out salida_informe

Escribe ``resultados.json`` y las figuras ``fig_*.png`` en la carpeta de salida.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor  # noqa: E402
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa.arima.model import ARIMA  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, pacf  # noqa: E402

from sis_mlops.settings import get_config, get_hyperparameters  # noqa: E402
from sis_mlops.training.evaluator import compute_metrics  # noqa: E402
from sis_mlops.training.optimization import HyperparameterOptimizer  # noqa: E402
from sis_mlops.training.split import temporal_split  # noqa: E402
from sis_mlops.training.trainer import ModelFactory  # noqa: E402

warnings.filterwarnings("ignore")

INK, TEAL, AMBER, GREY, RED, GREEN = "#1b2a41", "#0f7b8a", "#d98e04", "#8a94a6", "#c0392b", "#2e8b57"
PERIOD, TARGET, CATS = "period", "atenciones_mensual", ["region", "nivel_eess"]


def style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GREY,
            "axes.titleweight": "bold",
            "axes.titlesize": 10.5,
            "axes.grid": True,
            "grid.color": "#e3e7ee",
            "grid.linewidth": 0.7,
        }
    )


def thousands(x: float, _pos: int | None = None) -> str:
    return f"{x:,.0f}".replace(",", " ")


def fmt_axis(ax: Any, axis: str = "y") -> None:
    from matplotlib.ticker import FuncFormatter

    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(thousands))


def metrics(y: Any, p: Any) -> dict[str, float]:
    m = compute_metrics(y, p)
    return {k: round(float(v), 5) for k, v in m.items() if k in {"mae", "rmse", "wape", "r2", "smape"}}


def save(fig: Any, out: Path, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)
    print("  figura", name)


def eda(f: pd.DataFrame, split: Any, out: Path) -> dict[str, Any]:
    y = f[TARGET]
    q = y.quantile([0.25, 0.5, 0.75, 0.95]).to_dict()
    log_y = np.log1p(y)
    iqr = log_y.quantile(0.75) - log_y.quantile(0.25)
    outliers = int(((log_y < log_y.quantile(0.25) - 1.5 * iqr) | (log_y > log_y.quantile(0.75) + 1.5 * iqr)).sum())
    by_level = (
        f.groupby("nivel_eess", observed=True)
        .agg(series=("series_id", "nunique"), filas=(TARGET, "size"), media=(TARGET, "mean"), total=(TARGET, "sum"))
        .assign(participacion_pct=lambda d: d["total"] / d["total"].sum() * 100)
        .round(1)
    )
    numeric = [c for c in f.columns if c not in {PERIOD, "series_id", *CATS, TARGET}]
    corr = f[numeric + [TARGET]].corr(method="pearson")[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    res = {
        "filas": len(f),
        "series": int(f["series_id"].nunique()),
        "periodos": int(f[PERIOD].nunique()),
        "rango": f"{f[PERIOD].min():%Y-%m} a {f[PERIOD].max():%Y-%m}",
        "nulos_totales": int(f.isna().sum().sum()),
        "variables": len(numeric) + len(CATS),
        "descripcion": {
            "media": round(float(y.mean())),
            "desv": round(float(y.std())),
            "min": round(float(y.min())),
            "p25": round(q[0.25]),
            "mediana": round(q[0.5]),
            "p75": round(q[0.75]),
            "p95": round(q[0.95]),
            "max": round(float(y.max())),
            "asimetria": round(float(y.skew()), 2),
            "curtosis": round(float(y.kurt()), 2),
            "cv": round(float(y.std() / y.mean()), 2),
            "ceros": int((y == 0).sum()),
        },
        "atipicos_iqr_log": outliers,
        "atipicos_pct": round(outliers / len(f) * 100, 2),
        "por_nivel": by_level.reset_index().to_dict("records"),
        "correlacion_objetivo": {k: round(float(v), 3) for k, v in corr.head(12).items()},
        "particion": split.describe(),
        "filas_particion": {"train": len(split.train), "validation": len(split.validation), "test": len(split.test)},
    }
    # Figura: distribución y caja por nivel
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    axes[0].hist(log_y, bins=50, color=TEAL, edgecolor="white", linewidth=0.4)
    axes[0].set(title="Distribución de atenciones mensuales (log)", xlabel="log(1 + atenciones)", ylabel="series-mes")
    data = [np.log1p(g[TARGET].to_numpy()) for _, g in f.groupby("nivel_eess", observed=True)]
    labels = [str(k) for k, _ in f.groupby("nivel_eess", observed=True)]
    bp = axes[1].boxplot(data, tick_labels=labels, patch_artist=True, medianprops={"color": INK})
    for patch in bp["boxes"]:
        patch.set(facecolor=TEAL, alpha=0.5)
    axes[1].set(title="Atenciones por nivel de establecimiento (log)", xlabel="nivel", ylabel="log(1 + atenciones)")
    save(fig, out, "fig_eda_distribucion.png")
    # Figura: correlación con el objetivo
    top = corr.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.barh(top.index, top.values, color=[TEAL if v >= 0 else AMBER for v in top.values])
    ax.set(title="Correlación de Pearson con las atenciones del mes", xlabel="r")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_eda_correlacion.png")
    return res


def national_series(f: pd.DataFrame) -> tuple[pd.Series, int]:
    """Serie nacional con las series que existen en todos los meses (así no hay saltos por altas de series)."""
    n = f[PERIOD].nunique()
    full = f.groupby("series_id")[PERIOD].nunique()
    keep = full[full == n].index
    nat = f[f["series_id"].isin(keep)].groupby(PERIOD)[TARGET].sum().asfreq("MS")
    return nat, len(keep)


def linear_models(split: Any, feats: list[str], out: Path) -> dict[str, Any]:
    num = [c for c in feats if c not in CATS]
    train = split.train.sort_values(PERIOD)  # TimeSeriesSplit necesita filas en orden cronológico
    Xtr, ytr = train[feats], train[TARGET]

    def pipe(model: Any) -> TransformedTargetRegressor:
        prep = ColumnTransformer(
            [("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS)]
        )
        return TransformedTargetRegressor(
            regressor=Pipeline([("prep", prep), ("model", model)]), transformer=StandardScaler()
        )

    cv = TimeSeriesSplit(n_splits=4)
    alphas = np.logspace(-4, 2, 13)
    specs = {
        "Regresión lineal (OLS)": (LinearRegression(), {}),
        "Ridge (L2)": (Ridge(), {"regressor__model__alpha": alphas}),
        "Lasso (L1)": (Lasso(max_iter=50000), {"regressor__model__alpha": alphas}),
        "ElasticNet (L1+L2)": (
            ElasticNet(max_iter=50000),
            {"regressor__model__alpha": alphas, "regressor__model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
    }
    result: dict[str, Any] = {}
    curves: dict[str, Any] = {}
    names_out: list[str] = []
    for name, (model, grid) in specs.items():
        t0 = time.perf_counter()
        base = pipe(model)
        if grid:
            gs = GridSearchCV(base, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).fit(Xtr, ytr)
            best, params = gs.best_estimator_, {k.split("__")[-1]: round(float(v), 6) for k, v in gs.best_params_.items()}
            if name in {"Ridge (L2)", "Lasso (L1)"}:
                curves[name] = (
                    gs.cv_results_["param_regressor__model__alpha"].data.astype(float),
                    -gs.cv_results_["mean_test_score"],
                )
        else:
            best, params = base.fit(Xtr, ytr), {}
        secs = time.perf_counter() - t0
        item = {
            "params": params,
            "val": metrics(split.validation[TARGET], best.predict(split.validation[feats])),
            "test": metrics(split.test[TARGET], best.predict(split.test[feats])),
            "segundos": round(secs, 2),
        }
        inner = best.regressor_.named_steps["model"]
        coefs = pd.Series(inner.coef_, index=best.regressor_.named_steps["prep"].get_feature_names_out())
        item["coef_cero"] = int((coefs.abs() < 1e-9).sum())
        item["coef_total"] = int(len(coefs))
        item["coef_top"] = {k: round(float(v), 3) for k, v in coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(6).items()}
        result[name] = item
        names_out.append(name)
        print(f"  {name}: WAPE test {item['test']['wape']:.4f}  ({secs:.1f}s)")
    # Figura: curva de validación cruzada temporal por alpha
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for (name, (a, s)), color in zip(curves.items(), (TEAL, AMBER), strict=False):
        order = np.argsort(a)
        # con ElasticNet hay varios l1_ratio por alpha; en Ridge/Lasso cada alpha aparece una vez
        ax.plot(a[order], s[order], marker="o", ms=3.5, color=color, label=name)
    ax.set(xscale="log", title="Error de validación cruzada temporal según la penalización", xlabel="alpha", ylabel="MAE (objetivo estandarizado)")
    ax.legend(frameon=False)
    save(fig, out, "fig_regresion_alpha.png")
    return result


def tree_models(split: Any, feats: list[str], cfg: Any, hp: Any, trials: int, trials_rf: int, out: Path) -> dict[str, Any]:
    Xtr, ytr = split.train[feats], split.train[TARGET]
    Xva, yva = split.validation[feats], split.validation[TARGET]
    Xte, yte = split.test[feats], split.test[TARGET]
    res: dict[str, Any] = {}
    fitted: dict[str, Any] = {}

    def run(name: str, algorithm: str, overrides: dict[str, Any] | None) -> None:
        c = cfg.model_copy(update={"model": cfg.model.model_copy(update={"algorithm": algorithm})})
        t0 = time.perf_counter()
        strat = ModelFactory.create(c, hp, overrides)
        strat.fit(Xtr, ytr, Xva, yva)
        secs = time.perf_counter() - t0
        res[name] = {
            "val": metrics(yva, strat.predict(Xva)),
            "test": metrics(yte, strat.predict(Xte)),
            "segundos": round(secs, 2),
            "arboles": strat.best_n_estimators_,
            "params": overrides or "valores por defecto de hyperparameters.yaml",
        }
        fitted[name] = strat
        print(f"  {name}: WAPE val {res[name]['val']['wape']:.4f} | test {res[name]['test']['wape']:.4f} ({secs:.1f}s)")

    run("Random Forest", "random_forest", None)
    run("XGBoost", "xgboost", None)

    studies: dict[str, Any] = {}
    for label, algorithm, n in (("XGBoost + Optuna", "xgboost", trials), ("Random Forest + Optuna", "random_forest", trials_rf)):
        c = cfg.model_copy(update={"model": cfg.model.model_copy(update={"algorithm": algorithm})})
        engineer = joblib.load(ENGINEER_PATH)
        t0 = time.perf_counter()
        best, trials_df = HyperparameterOptimizer(c, hp).optimize(pd.concat([split.train, split.validation, split.test]), engineer, n_trials=n)
        opt_secs = time.perf_counter() - t0
        run(label, algorithm, best)
        res[label]["optuna_segundos"] = round(opt_secs, 1)
        res[label]["optuna_pruebas"] = int(len(trials_df))
        res[label]["optuna_mejor_cv_wape"] = round(float(trials_df["value"].min()), 5)
        studies[label] = trials_df
        base = "XGBoost" if "XGBoost" in label else "Random Forest"
        res[label]["optuna_param_defecto_val_wape"] = res[base]["val"]["wape"]
        print(f"  {label}: Optuna {opt_secs:.0f}s, {len(trials_df)} pruebas")

    # Figura: historial de Optuna (mejor valor acumulado)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for ax, (label, df), color in zip(axes, studies.items(), (TEAL, AMBER), strict=False):
        done = df[df["state"] == "COMPLETE"]
        ax.scatter(done["number"], done["value"], s=14, color=color, alpha=0.6, label="prueba")
        ax.plot(done["number"], done["value"].cummin(), color=INK, lw=1.6, label="mejor hasta ahora")
        ax.set(title=label, xlabel="prueba", ylabel="WAPE en validación cruzada temporal")
        ax.legend(frameon=False)
    save(fig, out, "fig_optuna_historial.png")
    # Figura: curva de aprendizaje (XGBoost, valores por defecto)
    p = dict(hp.models["xgboost"].params)
    p["n_estimators"] = int(p.get("n_estimators", 1000))
    model = xgb.XGBRegressor(**p, enable_categorical=True, random_state=cfg.project.random_state, early_stopping_rounds=cfg.model.early_stopping_rounds, eval_metric="rmse")
    model.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    ev = model.evals_result()
    res["curva_aprendizaje"] = {"mejor_iteracion": int(model.best_iteration) + 1, "rondas": len(ev["validation_0"]["rmse"])}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(ev["validation_0"]["rmse"], color=TEAL, label="entrenamiento")
    ax.plot(ev["validation_1"]["rmse"], color=AMBER, label="validación")
    ax.axvline(model.best_iteration, color=INK, ls="--", lw=1)
    ax.set(yscale="log", title="Curva de aprendizaje de XGBoost (parada temprana)", xlabel="árbol", ylabel="RMSE (escala log)")
    ax.legend(frameon=False)
    save(fig, out, "fig_curva_aprendizaje.png")
    res["_fitted"] = fitted
    return res


def explain(split: Any, feats: list[str], strat: Any, out: Path) -> dict[str, Any]:
    """Importancia por ganancia y valores SHAP exactos de árbol (``pred_contribs`` de XGBoost)."""
    Xte = split.test[feats]
    # Solo los árboles que usa el modelo tras la parada temprana (si no, SHAP no suma la predicción)
    booster = strat.model.get_booster()[: int(strat.best_n_estimators_)]
    contrib = booster.predict(xgb.DMatrix(Xte, enable_categorical=True), pred_contribs=True)
    shap_values, base = contrib[:, :-1], contrib[:, -1]
    diff = np.abs(shap_values.sum(axis=1) + base - strat.model.predict(Xte))
    additivity = float(diff.max())
    additivity_rel = float((diff / np.maximum(np.abs(strat.model.predict(Xte)), 1.0)).max())
    mean_abs = pd.Series(np.abs(shap_values).mean(axis=0), index=feats).sort_values(ascending=False)
    gain = pd.Series(booster.get_score(importance_type="gain")).reindex(feats).fillna(0.0)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    share = mean_abs / mean_abs.sum()
    res = {
        "aditividad_max_error": round(additivity, 4),
        "aditividad_media_error": round(float(diff.mean()), 2),
        "aditividad_max_rel": round(additivity_rel, 5),
        "shap_top": {k: round(float(v), 1) for k, v in mean_abs.head(10).items()},
        "shap_share_top": {k: round(float(v), 4) for k, v in share.head(10).items()},
        "shap_top3_pct": round(float(share.head(3).sum() * 100), 1),
        "shap_top5_pct": round(float(share.head(5).sum() * 100), 1),
        "ganancia_top": {k: round(float(v), 4) for k, v in gain.head(10).items()},
        "valor_base": round(float(base.mean())),
    }
    top = [c for c in mean_abs.index[:10]][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].barh(top, [gain.get(c, 0) * 100 for c in top], color=TEAL)
    axes[0].set(title="Importancia por ganancia (%)", xlabel="% de la ganancia total")
    axes[1].barh(top, [share[c] * 100 for c in top], color=AMBER)
    axes[1].set(title="Contribución SHAP media absoluta (%)", xlabel="% de la contribución total")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    save(fig, out, "fig_importancia_shap.png")
    # Dependencia SHAP de las 3 variables principales
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))
    for ax, col in zip(axes, mean_abs.index[:3], strict=False):
        j = feats.index(col)
        ax.scatter(Xte[col].astype(float), shap_values[:, j], s=8, alpha=0.5, color=TEAL)
        ax.set(title=f"SHAP de {col}", xlabel=col, ylabel="contribución (atenciones)")
        fmt_axis(ax, "x")
        fmt_axis(ax, "y")
        ax.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    save(fig, out, "fig_shap_dependencia.png")
    return res


def error_by_group(split: Any, feats: list[str], strat: Any) -> dict[str, Any]:
    te = split.test.copy()
    te["pred"] = strat.predict(te[feats])
    te["naive"] = te["lag_1"]
    rows = []
    for key, g in te.groupby("series_id"):
        rows.append(
            {
                "serie": key,
                "real_mensual": float(g[TARGET].mean()),
                "wape_modelo": float(np.abs(g[TARGET] - g["pred"]).sum() / g[TARGET].sum()),
                "wape_naive": float(np.abs(g[TARGET] - g["naive"]).sum() / g[TARGET].sum()),
            }
        )
    all_series = pd.DataFrame(rows).sort_values("real_mensual", ascending=False)
    sin_atenciones = all_series[all_series["real_mensual"] == 0]
    d = all_series[all_series["real_mensual"] > 0].copy()  # con ceros reales el WAPE no está definido
    d["gana_modelo"] = d["wape_modelo"] < d["wape_naive"]
    by_level = {}
    for lvl, g in te.groupby("nivel_eess", observed=True):
        by_level[str(lvl)] = {
            "series": int(g["series_id"].nunique()),
            "wape_modelo": round(float(np.abs(g[TARGET] - g["pred"]).sum() / g[TARGET].sum()), 4),
            "wape_naive": round(float(np.abs(g[TARGET] - g["naive"]).sum() / g[TARGET].sum()), 4),
        }
    return {
        "series_total": len(all_series),
        "series_sin_atenciones_en_test": int(len(sin_atenciones)),
        "series_evaluables": len(d),
        "series_donde_gana_modelo": int(d["gana_modelo"].sum()),
        "top5_grandes": d.head(5).round(4).to_dict("records"),
        "peor5_wape_modelo": d.sort_values("wape_modelo", ascending=False).head(5).round(4).to_dict("records"),
        "por_nivel": by_level,
    }


def time_series(f: pd.DataFrame, holdout: pd.DataFrame, out: Path) -> dict[str, Any]:
    nat, n_series = national_series(f)
    res: dict[str, Any] = {"series_completas": n_series, "meses": len(nat), "rango": f"{nat.index.min():%Y-%m} a {nat.index.max():%Y-%m}"}
    stl = STL(nat, period=12, robust=True).fit()
    var = lambda s: float(np.var(s))  # noqa: E731
    res["fuerza_tendencia"] = round(max(0.0, 1 - var(stl.resid) / var(stl.trend + stl.resid)), 3)
    res["fuerza_estacional"] = round(max(0.0, 1 - var(stl.resid) / var(stl.seasonal + stl.resid)), 3)
    seasonal = stl.seasonal.groupby(stl.seasonal.index.month).mean()
    index = (seasonal + nat.mean()) / nat.mean() * 100
    res["indice_estacional"] = {f"{m:02d}": round(float(v), 1) for m, v in index.items()}
    adf_level = adfuller(nat, autolag="AIC")
    adf_diff = adfuller(nat.diff().dropna(), autolag="AIC")
    res["adf_nivel_p"] = round(float(adf_level[1]), 4)
    res["adf_dif1_p"] = round(float(adf_diff[1]), 6)
    res["anual"] = {str(y): round(float(v)) for y, v in nat.groupby(nat.index.year).sum().items()}

    train, test = nat.iloc[:-6], nat.iloc[-6:]
    cands: list[tuple[str, float, Any, tuple]] = []
    for p in range(4):
        for q in range(4):
            try:
                m = ARIMA(train, order=(p, 1, q)).fit()
                cands.append((f"ARIMA({p},1,{q})", float(m.aic), m, (p, 1, q)))
            except Exception:  # noqa: BLE001, S112
                continue
    cands.sort(key=lambda t: t[1])
    best_arima = cands[0]
    res["arima_top5_aic"] = [{"modelo": n, "aic": round(a, 1)} for n, a, _, _ in cands[:5]]
    sarima: list[tuple[str, float, Any]] = []
    for p in range(3):
        for q in range(3):
            for P in range(2):  # noqa: N806
                for Q in range(2):  # noqa: N806
                    try:
                        m = SARIMAX(train, order=(p, 1, q), seasonal_order=(P, 1, Q, 12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                        sarima.append((f"SARIMA({p},1,{q})({P},1,{Q})[12]", float(m.aic), m))
                    except Exception:  # noqa: BLE001, S112
                        continue
    sarima.sort(key=lambda t: t[1])
    res["sarima_top3_aic"] = [{"modelo": n, "aic": round(a, 1)} for n, a, _ in sarima[:3]]

    fc_arima = best_arima[2].get_forecast(6)
    ci = fc_arima.conf_int(alpha=0.05)
    pred_arima = fc_arima.predicted_mean
    pred_sarima = sarima[0][2].get_forecast(6).predicted_mean
    naive = pd.Series(train.iloc[-1], index=test.index)
    snaive = pd.Series(nat.shift(12).loc[test.index].to_numpy(), index=test.index)
    hold = holdout[holdout["series_id"].isin(f.groupby("series_id")[PERIOD].nunique().loc[lambda s: s == f[PERIOD].nunique()].index)]
    xgb_sum = hold.groupby(PERIOD)["prediction"].sum().reindex(test.index)
    # A 1 mes: cada predicción usa el dato real del mes anterior (igual que XGBoost, cuyo rezago 1 es el mes previo)
    one_step: dict[str, pd.Series] = {"Naive (mes anterior)": nat.shift(1).loc[test.index]}
    for label, fitted in ((best_arima[0], best_arima[2]), (sarima[0][0], sarima[0][2])):
        extended = fitted.append(test, refit=False)
        one_step[label] = extended.get_prediction(start=len(train), end=len(nat) - 1, dynamic=False).predicted_mean
    one_step["XGBoost (suma de las series)"] = xgb_sum
    res["metricas_test_1_mes"] = {k: metrics(test, v.to_numpy()) for k, v in one_step.items()}
    models = {
        "Naive (último mes)": naive,
        "Naive estacional (12 meses atrás)": snaive,
        best_arima[0]: pred_arima,
        sarima[0][0]: pred_sarima,
    }
    res["metricas_test"] = {k: metrics(test, v.to_numpy()) for k, v in models.items()}
    res["modelo_arima"] = best_arima[0]
    res["modelo_sarima"] = sarima[0][0]
    res["arima_intervalo95"] = {f"{i:%Y-%m}": [round(float(lo)), round(float(hi))] for i, (lo, hi) in zip(test.index, ci.to_numpy(), strict=False)}
    lb = acorr_ljungbox(best_arima[2].resid.iloc[1:], lags=[12], return_df=True)
    res["ljung_box_p_arima"] = round(float(lb["lb_pvalue"].iloc[0]), 4)
    res["test_real"] = {f"{i:%Y-%m}": round(float(v)) for i, v in test.items()}
    res["test_pred"] = {k: {f"{i:%Y-%m}": round(float(x)) for i, x in v.items()} for k, v in models.items()}
    for k, v in res["metricas_test"].items():
        print(f"  6 meses | {k}: WAPE {v['wape']:.4f}  MAE {v['mae']:.0f}")
    for k, v in res["metricas_test_1_mes"].items():
        print(f"  1 mes   | {k}: WAPE {v['wape']:.4f}  MAE {v['mae']:.0f}")

    # Figuras
    fig, ax = plt.subplots(figsize=(9.2, 3.4))
    ax.plot(nat.index, nat.values, color=INK, lw=1.5)
    ax.axvspan(test.index.min(), test.index.max() + pd.offsets.MonthEnd(0), color=AMBER, alpha=0.18, label="prueba (6 meses)")
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-12-31"), color=RED, alpha=0.08, label="2020 (pandemia)")
    ax.set(title="Atenciones mensuales a nivel nacional (series completas)", ylabel="atenciones")
    fmt_axis(ax)
    ax.legend(frameon=False, loc="lower right")
    save(fig, out, "fig_serie_nacional.png")

    fig, axes = plt.subplots(4, 1, figsize=(8.6, 6.4), sharex=True)
    for ax, (label, s) in zip(axes, (("serie", nat), ("tendencia", stl.trend), ("estacionalidad", stl.seasonal), ("residuo", stl.resid)), strict=False):
        ax.plot(s.index, s.values, color=TEAL if label != "residuo" else GREY, lw=1.2)
        ax.set_ylabel(label)
        fmt_axis(ax)
    axes[0].set_title("Descomposición STL (periodo 12)")
    save(fig, out, "fig_stl.png")

    d1 = nat.diff().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3))
    for ax, vals, title in ((axes[0], acf(d1, nlags=24), "ACF de la serie diferenciada"), (axes[1], pacf(d1, nlags=24), "PACF de la serie diferenciada")):
        ax.bar(range(len(vals)), vals, color=TEAL, width=0.5)
        ax.axhline(1.96 / np.sqrt(len(d1)), color=GREY, ls="--", lw=0.8)
        ax.axhline(-1.96 / np.sqrt(len(d1)), color=GREY, ls="--", lw=0.8)
        ax.set(title=title, xlabel="rezago")
    save(fig, out, "fig_acf_pacf.png")

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    hist = nat.iloc[-18:-6]
    ax.plot(hist.index, hist.values, color=GREY, lw=1.4, label="histórico")
    ax.plot(test.index, test.values, color=INK, lw=2, marker="o", label="real")
    for (label, s), color, ls in zip(models.items(), (GREY, AMBER, RED, "#7b4bb3"), (":", "--", "-", "-."), strict=False):
        if label.startswith(("Naive (", "Naive estacional")):
            continue
        ax.plot(test.index, s.to_numpy(), color=color, ls=ls, marker="s", ms=3.5, label=label)
    ax.plot(test.index, naive.to_numpy(), color=GREY, ls=":", marker="x", ms=4, label="Naive (último mes)")
    ax.fill_between(test.index, ci.iloc[:, 0], ci.iloc[:, 1], color=RED, alpha=0.1, label="IC 95 % ARIMA")
    ax.set(title="Pronóstico a 6 meses frente a lo observado", ylabel="atenciones")
    fmt_axis(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, out, "fig_pronostico.png")
    return res


def comparison_figure(lin: dict[str, Any], trees: dict[str, Any], baselines: dict[str, Any], out: Path) -> None:
    rows = {"Naive (lag 1)": baselines["naive"]["wape"], "Naive estacional (lag 12)": baselines["seasonal_naive"]["wape"]}
    rows.update({k: v["test"]["wape"] for k, v in lin.items()})
    rows.update({k: v["test"]["wape"] for k, v in trees.items() if isinstance(v, dict) and "test" in v})
    series = pd.Series(rows).sort_values(ascending=False)
    colors = [GREY if "Naive" in k else (AMBER if any(t in k for t in ("Regresión", "Ridge", "Lasso", "Elastic")) else TEAL) for k in series.index]
    fig, ax = plt.subplots(figsize=(8.2, 4))
    ax.barh(series.index, series.values * 100, color=colors)
    for y, v in enumerate(series.values):
        ax.text(v * 100 + 0.15, y, f"{v * 100:.2f} %".replace(".", ","), va="center", fontsize=8.5)
    ax.set(title="Error en el tramo de prueba (WAPE, menor es mejor)", xlabel="WAPE (%)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig_comparacion_modelos.png")


ENGINEER_PATH = ""


def main() -> None:
    global ENGINEER_PATH  # noqa: PLW0603
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True)
    ap.add_argument("--engineer", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", default="salida_informe")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--trials-rf", type=int, default=12)
    args = ap.parse_args()
    ENGINEER_PATH = args.engineer
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()

    cfg, hp = get_config(), get_hyperparameters()
    f = pd.read_parquet(args.features)
    engineer = joblib.load(args.engineer)
    feats = list(engineer.feature_names_)
    holdout = pd.read_parquet(args.holdout)
    split = temporal_split(f, cfg.split.validation_months, cfg.split.test_months)
    results: dict[str, Any] = {"generado": f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", "variables": feats}

    print("EDA")
    results["eda"] = eda(f, split, out)
    yte = split.test[TARGET]
    results["baselines"] = {
        "naive": {"val": metrics(split.validation[TARGET], split.validation["lag_1"]), "test": metrics(yte, split.test["lag_1"]), "wape": metrics(yte, split.test["lag_1"])["wape"]},
        "seasonal_naive": {"val": metrics(split.validation[TARGET], split.validation["lag_12"]), "test": metrics(yte, split.test["lag_12"]), "wape": metrics(yte, split.test["lag_12"])["wape"]},
    }
    print("Regresión lineal y regularizada")
    results["lineales"] = linear_models(split, feats, out)
    print("Random Forest, XGBoost y Optuna")
    trees = tree_models(split, feats, cfg, hp, args.trials, args.trials_rf, out)
    fitted = trees.pop("_fitted")
    results["arboles"] = trees
    comparison_figure(results["lineales"], trees, results["baselines"], out)

    # Selección con VALIDACIÓN (el tramo de prueba no decide): menor WAPE de validación entre todos los candidatos
    candidates = {k: v["val"]["wape"] for k, v in {**results["lineales"], **{k: v for k, v in trees.items() if "val" in v}}.items()}
    winner = min(candidates, key=candidates.get)  # type: ignore[arg-type]
    results["seleccion"] = {"criterio": "menor WAPE en validación", "ganador": winner, "wape_validacion": candidates}
    print("Ganador por validación:", winner)

    print("Explicabilidad")
    results["explicabilidad"] = explain(split, feats, fitted["XGBoost"], out)
    results["error_por_grupo"] = error_by_group(split, feats, fitted["XGBoost"])
    print("Serie temporal")
    results["serie_temporal"] = time_series(f, holdout, out)

    def _json(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return str(o)

    (out / "resultados.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")
    print("Listo:", out / "resultados.json")


if __name__ == "__main__":
    main()
