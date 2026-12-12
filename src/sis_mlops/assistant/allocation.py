"""Optimización prescriptiva: reparto de profesionales entre series (región × nivel).

Modelo (MILP, ``scipy.optimize.milp``):
    variables   x_i  = profesionales asignados a la serie i (enteros >= 0)
                u_i  = demanda no cubierta de la serie i (continua >= 0)
    minimizar   sum_i w_i * u_i                 (w_i = prioridad del nivel de la serie)
    sujeto a    p * x_i + u_i >= d_i             (capacidad + déficit cubren la demanda mensual d_i)
                sum_i x_i <= N                   (profesionales disponibles)
                x_i >= piso_i                    (cobertura mínima opcional)
``p`` es la productividad (atenciones/mes por profesional) y ``d_i`` el pronóstico mensual del modelo.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from sis_mlops.exceptions import SisMlopsError


def proportional_split(demand: np.ndarray, professionals: int) -> np.ndarray:
    """Línea base: reparto proporcional a la demanda (método del resto mayor)."""
    total = demand.sum()
    if total <= 0 or professionals <= 0:
        return np.zeros(len(demand), dtype=int)
    raw = demand / total * professionals
    base = np.floor(raw).astype(int)
    for index in np.argsort(raw - base)[::-1][: professionals - int(base.sum())]:
        base[index] += 1
    return base


def _coverage(demand: np.ndarray, staff: np.ndarray, productivity: float, weights: np.ndarray | None = None) -> float:
    """Fracción de la demanda cubierta; con ``weights`` cada serie cuenta según su prioridad."""
    w = np.ones(len(demand)) if weights is None else weights
    total = float((w * demand).sum())
    unmet = float((w * np.clip(demand - staff * productivity, 0, None)).sum())
    return 1 - unmet / total if total > 0 else 1.0


def allocate_staff(
    demand: pd.DataFrame,
    professionals: int,
    productivity: float,
    level_weights: dict[str, float] | None = None,
    min_coverage: float = 0.0,
) -> dict[str, Any]:
    """``demand``: columnas ``series_id``, ``region``, ``nivel_eess``, ``demanda`` (atenciones/mes)."""
    if professionals < 1:
        raise SisMlopsError("Los profesionales disponibles deben ser >= 1")
    if productivity <= 0:
        raise SisMlopsError("La productividad debe ser > 0")
    frame = demand.reset_index(drop=True)
    d = frame["demanda"].to_numpy(dtype="float64")
    n = len(frame)
    if n == 0:
        raise SisMlopsError("No hay series para asignar (revise los filtros)")
    weights = frame["nivel_eess"].map(lambda lv: (level_weights or {}).get(str(lv), 1.0)).to_numpy(dtype="float64")

    floor = np.floor(min_coverage * d / productivity).astype(int)
    if floor.sum() > professionals:
        raise SisMlopsError(
            f"Inviable: cubrir el {min_coverage:.0%} mínimo exige {int(floor.sum())} profesionales "
            f"y hay {professionals}"
        )

    # variables: [x_0..x_{n-1}, u_0..u_{n-1}]
    cost = np.concatenate([np.zeros(n), weights])
    capacity = np.hstack([productivity * np.eye(n), np.eye(n)])  # p*x_i + u_i >= d_i
    budget = np.concatenate([np.ones(n), np.zeros(n)])[None, :]  # sum x <= N
    result = milp(
        cost,
        constraints=[LinearConstraint(capacity, lb=d, ub=np.inf), LinearConstraint(budget, ub=professionals)],
        integrality=np.concatenate([np.ones(n), np.zeros(n)]),
        bounds=Bounds(np.concatenate([floor, np.zeros(n)]), np.inf),
    )
    if not result.success:
        raise SisMlopsError(f"El solver no encontró solución: {result.message}")

    staff = np.rint(result.x[:n]).astype(int)
    baseline = proportional_split(d, professionals)
    table = frame.assign(
        profesionales=staff,
        capacidad=staff * productivity,
        no_cubierta=np.clip(d - staff * productivity, 0, None).round(0),
    )
    by_region = (
        table.groupby("region")[["demanda", "profesionales", "no_cubierta"]].sum().round(0).sort_values("demanda")
    )
    return {
        "profesionales_disponibles": professionals,
        "profesionales_usados": int(staff.sum()),
        "productividad": productivity,
        "demanda_mensual_total": round(float(d.sum())),
        "cobertura_optima": round(_coverage(d, staff, productivity), 4),
        "cobertura_reparto_proporcional": round(_coverage(d, baseline, productivity), 4),
        "cobertura_ponderada_optima": round(_coverage(d, staff, productivity, weights), 4),
        "cobertura_ponderada_proporcional": round(_coverage(d, baseline, productivity, weights), 4),
        "ganancia_ponderada_vs_proporcional": round(
            _coverage(d, staff, productivity, weights) - _coverage(d, baseline, productivity, weights), 4
        ),
        "nota": (
            "La cobertura simple coincide con el reparto proporcional cuando faltan profesionales; la mejora "
            "está en la cobertura ponderada por prioridad de nivel y en respetar la cobertura mínima."
        ),
        "demanda_no_cubierta": round(float(table["no_cubierta"].sum())),
        "asignacion": table.sort_values("profesionales", ascending=False).to_dict("records"),
        "por_region": by_region.reset_index().to_dict("records"),
    }


def required_staff(demand: float, productivity: float) -> int:
    return math.ceil(demand / productivity) if demand > 0 else 0
