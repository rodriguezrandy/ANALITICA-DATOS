"""Herramientas del agente: pronóstico, optimización de recursos y búsqueda en documentos (RAG).

Cada herramienta devuelve un ``dict`` pequeño y serializable (el LLM lee el JSON, así que se resume).
``run`` captura los errores de dominio y los devuelve como ``{"error": ...}`` para que el agente se corrija.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

import pandas as pd

from sis_mlops.assistant.allocation import allocate_staff
from sis_mlops.assistant.rag import RagIndex
from sis_mlops.constants import FORECAST_COLUMN, PERIOD_COLUMN, PREDICTION_COLUMN, SERIES_COLUMN
from sis_mlops.data.preprocessing import strip_accents
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.settings import AssistantConfig


class ForecastService(Protocol):
    history: pd.DataFrame | None

    def predict(
        self, horizon: int | None, filters: dict[str, list[str]] | None
    ) -> tuple[pd.DataFrame, pd.Timestamp]: ...


CUBE_DIMENSIONS = {"sexo", "grupo_edad", "servicio", "plan_seguro", "provincia"}
ALL_GROUPINGS = {"anio", "mes", "mes_del_anio", "region", "nivel", *CUBE_DIMENSIONS}
TABLE_ROWS = {"anio", "mes", "region", "nivel"}
ROW_LABELS = {"anio": "año", "mes": "mes", "region": "región", "nivel": "nivel de establecimiento"}
COLUMN_LABELS = {"grupo_edad": "grupo de edad", "plan_seguro": "plan de seguro"}
TABLE_MAX_ROWS = 30
TABLE_MAX_COLUMNS = 8


def _norm(value: str) -> str:
    return strip_accents(str(value)).upper().strip()


def resolve_names(requested: list[str] | None, known: list[str]) -> list[str] | None:
    """Convierte nombres dichos por una persona ("lima") en los de los datos ("LIMA METROPOLITANA")."""
    if not requested:
        return None
    resolved: list[str] = []
    for name in requested:
        wanted = _norm(name)
        matches = [k for k in known if k == wanted] or [k for k in known if wanted in k or k.startswith(wanted)]
        if not matches:
            raise SisMlopsError(f"No existe '{name}'. Opciones: {', '.join(sorted(known)[:30])}")
        resolved.extend(matches)
    return sorted(set(resolved))


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "pronosticar_atenciones",
        "description": (
            "Pronostica las atenciones mensuales del SIS con el modelo champion. Devuelve totales por mes y por "
            "región. Úsala para preguntas sobre cuántas atenciones habrá."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "regiones": {"type": "array", "items": {"type": "string"}, "description": "Regiones (opcional)"},
                "niveles": {"type": "array", "items": {"type": "string"}, "description": "Niveles 0, I, II, III"},
                "horizonte": {"type": "integer", "minimum": 1, "maximum": 12, "description": "Meses a pronosticar"},
            },
        },
    },
    {
        "name": "consultar_historico",
        "description": (
            "Consulta las atenciones HISTÓRICAS ya ocurridas (datos reales del SIS) y calcula estadísticos: "
            "totales, participación %, variación anual, crecimiento anual compuesto, concentración top 3 e "
            "índice estacional. Úsala para '¿cuántas atenciones hubo...?', comparaciones, rankings y perfiles "
            "por sexo, edad, servicio, plan de seguro o provincia."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "regiones": {"type": "array", "items": {"type": "string"}},
                "niveles": {"type": "array", "items": {"type": "string"}, "description": "0, I, II, III"},
                "anio": {"type": "integer", "description": "Filtrar un año (opcional)"},
                "agrupar_por": {
                    "type": "string",
                    "enum": sorted(ALL_GROUPINGS),
                    "description": "Dimensión del desglose. Defecto: anio. mes_del_anio devuelve el índice estacional.",
                },
            },
        },
    },
    {
        "name": "cuadro_estadistico",
        "description": (
            "Arma un CUADRO ESTADÍSTICO cruzado de atenciones históricas: filas por año, mes, región o nivel y "
            "columnas por una dimensión del cubo (sexo, grupo_edad, servicio, plan_seguro o provincia), con totales "
            "y porcentaje por fila. La pantalla lo muestra como tabla descargable. Úsala cuando pidan un cuadro, "
            "una tabla o un cruce entre dos variables; para un solo desglose usa consultar_historico."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filas": {"type": "string", "enum": sorted(TABLE_ROWS), "description": "Defecto: anio"},
                "columnas": {"type": "string", "enum": sorted(CUBE_DIMENSIONS), "description": "Defecto: sexo"},
                "regiones": {"type": "array", "items": {"type": "string"}},
                "niveles": {"type": "array", "items": {"type": "string"}, "description": "0, I, II, III"},
                "anio": {"type": "integer", "description": "Filtrar un año (opcional)"},
            },
        },
    },
    {
        "name": "optimizar_asignacion",
        "description": (
            "Reparte un número de profesionales entre regiones y niveles para minimizar la demanda no cubierta, "
            "según el pronóstico. Compara contra un reparto proporcional. Úsala para decisiones de asignación."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "profesionales": {"type": "integer", "minimum": 1, "description": "Profesionales disponibles"},
                "horizonte": {"type": "integer", "minimum": 1, "maximum": 12},
                "regiones": {"type": "array", "items": {"type": "string"}},
                "cobertura_minima": {"type": "number", "minimum": 0, "maximum": 1, "description": "Piso por serie"},
                "productividad": {"type": "number", "description": "Atenciones/mes por profesional (opcional)"},
            },
            "required": ["profesionales"],
        },
    },
    {
        "name": "buscar_documentos",
        "description": (
            "Busca en los documentos indexados (normativa, guías, documentación del proyecto) y devuelve "
            "fragmentos con su fuente. Úsala para preguntas normativas o sobre cómo funciona el sistema."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"consulta": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 8}},
            "required": ["consulta"],
        },
    },
]


class AssistantTools:
    def __init__(
        self,
        service: ForecastService,
        index: RagIndex | None,
        config: AssistantConfig,
        target_column: str = "atenciones_mensual",
        cube: pd.DataFrame | None = None,
    ) -> None:
        self.service = service
        self.index = index
        self.config = config
        self.target_column = target_column
        self.cube = cube

    # -- utilidades ---------------------------------------------------------------
    def _known(self, column: str) -> list[str]:
        history = self.service.history
        if history is None or column not in history.columns:
            return []
        return sorted(history[column].dropna().astype(str).unique())

    def _forecast_frame(self, horizon: int, regions: list[str] | None, levels: list[str] | None) -> pd.DataFrame:
        filters: dict[str, list[str]] = {}
        if (r := resolve_names(regions, self._known("region"))) is not None:
            filters["region"] = r
        if (lv := resolve_names(levels, self._known("nivel_eess"))) is not None:
            filters["nivel_eess"] = lv
        frame, _ = self.service.predict(horizon, filters or None)
        if frame.empty:
            raise SisMlopsError("El filtro no devolvió series")
        return frame

    # -- herramientas -------------------------------------------------------------
    def pronosticar_atenciones(
        self, regiones: list[str] | None = None, niveles: list[str] | None = None, horizonte: int = 3
    ) -> dict[str, Any]:
        frame = self._forecast_frame(horizonte, regiones, niveles)
        monthly = frame.groupby(frame[FORECAST_COLUMN].dt.strftime("%Y-%m"))[PREDICTION_COLUMN].sum().round(0)
        by_region = (
            frame.groupby("region")[PREDICTION_COLUMN].sum().div(horizonte).round(0).sort_values(ascending=False)
        )
        return {
            "horizonte_meses": horizonte,
            "series": int(frame[SERIES_COLUMN].nunique()),
            "total_por_mes": monthly.to_dict(),
            "promedio_mensual_por_region": by_region.head(12).to_dict(),
            "regiones_omitidas": max(len(by_region) - 12, 0),
        }

    def consultar_historico(
        self,
        regiones: list[str] | None = None,
        niveles: list[str] | None = None,
        anio: int | None = None,
        agrupar_por: str = "anio",
    ) -> dict[str, Any]:
        """Totales históricos con estadísticos: participación, variación anual, CAGR, concentración, estacionalidad."""
        if agrupar_por in CUBE_DIMENSIONS:
            if self.cube is None or self.cube.empty:
                raise SisMlopsError(
                    f"La dimensión '{agrupar_por}' requiere el cubo de análisis. Ejecute la ingesta con "
                    "data.ingestion.cube_dimensions configurado (python main.py ingest)"
                )
            data = self.cube[self.cube["dimension"] == agrupar_por]
        else:
            history = self.service.history
            if history is None or history.empty:
                raise SisMlopsError("No hay historia cargada")
            data = history
        if (r := resolve_names(regiones, self._known("region"))) is not None:
            data = data[data["region"].isin(r)]
        if (lv := resolve_names(niveles, self._known("nivel_eess"))) is not None:
            data = data[data["nivel_eess"].isin(lv)]
        if anio is not None:
            data = data[data[PERIOD_COLUMN].dt.year == int(anio)]
        if data.empty:
            raise SisMlopsError("No hay datos para ese filtro (revise región, nivel o año)")

        target, period = self.target_column, data[PERIOD_COLUMN]
        out: dict[str, Any] = {"agrupado_por": agrupar_por, "total": round(float(data[target].sum()))}
        if agrupar_por == "mes_del_anio":
            monthly = data.groupby(period)[target].sum()
            by_month = monthly.groupby(monthly.index.month).mean()
            out["filas"] = {f"{m:02d}": round(float(v / by_month.mean() * 100), 1) for m, v in by_month.items()}
            out["interpretacion"] = "Índice estacional: 100 = mes promedio; >100 mes de más demanda que el promedio."
        else:
            keys = {
                "anio": period.dt.year.astype(str),
                "mes": period.dt.strftime("%Y-%m"),
                "region": data["region"],
                "nivel": data["nivel_eess"],
            }.get(agrupar_por, data["valor"] if "valor" in data.columns else None)
            if keys is None:
                raise SisMlopsError(f"agrupar_por debe ser uno de {sorted(ALL_GROUPINGS)}")
            grouped = data.groupby(keys)[target].sum()
            if agrupar_por not in {"anio", "mes"}:
                grouped = grouped.sort_values(ascending=False)
            out["filas"] = {str(k): round(float(v)) for k, v in grouped.head(60).items()}
            total = float(grouped.sum())
            if agrupar_por not in {"anio", "mes"} and total > 0:
                out["participacion_pct"] = {
                    str(k): round(float(v / total * 100), 1) for k, v in grouped.head(15).items()
                }
                out["concentracion_top3_pct"] = round(float(grouped.head(3).sum() / total * 100), 1)
            if agrupar_por == "anio":
                out.update(self._yearly_stats(grouped, period))
        out["periodo_disponible"] = f"{period.min():%Y-%m} a {period.max():%Y-%m}"
        out["nota"] = (
            "Serie mensual preprocesada (meses vacíos en 0, valores atípicos recortados en la serie principal)."
        )
        return out

    def cuadro_estadistico(
        self,
        filas: str = "anio",
        columnas: str = "sexo",
        regiones: list[str] | None = None,
        niveles: list[str] | None = None,
        anio: int | None = None,
    ) -> dict[str, Any]:
        """Tabla cruzada filas x columnas (dimensión del cubo) con totales y porcentaje por fila."""
        if filas not in TABLE_ROWS:
            raise SisMlopsError(f"'filas' debe ser uno de {sorted(TABLE_ROWS)}")
        if columnas not in CUBE_DIMENSIONS:
            raise SisMlopsError(f"'columnas' debe ser una dimensión del cubo: {sorted(CUBE_DIMENSIONS)}")
        if self.cube is None or self.cube.empty:
            raise SisMlopsError("El cuadro requiere el cubo de análisis (data.ingestion.cube_dimensions)")
        data = self.cube[self.cube["dimension"] == columnas]
        if (r := resolve_names(regiones, self._known("region"))) is not None:
            data = data[data["region"].isin(r)]
        if (lv := resolve_names(niveles, self._known("nivel_eess"))) is not None:
            data = data[data["nivel_eess"].isin(lv)]
        if anio is not None:
            data = data[data[PERIOD_COLUMN].dt.year == int(anio)]
        if data.empty:
            raise SisMlopsError("No hay datos para ese filtro (revise región, nivel o año)")

        target, period = self.target_column, data[PERIOD_COLUMN]
        keys = {
            "anio": period.dt.year.astype(str),
            "mes": period.dt.strftime("%Y-%m"),
            "region": data["region"],
            "nivel": data["nivel_eess"],
        }[filas]
        pivot = data.assign(_fila=keys).pivot_table(
            index="_fila", columns="valor", values=target, aggfunc="sum", fill_value=0.0
        )
        order = pivot.sum().sort_values(ascending=False)
        top = list(order.index[:TABLE_MAX_COLUMNS])
        if len(order) > TABLE_MAX_COLUMNS:  # el resto se agrupa para que la tabla siga siendo legible
            pivot["OTROS"] = pivot[list(order.index[TABLE_MAX_COLUMNS:])].sum(axis=1)
            top.append("OTROS")
        pivot = pivot[top]
        pivot = (
            pivot.sort_index()
            if filas in {"anio", "mes"}
            else pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
        )
        omitted = max(len(pivot) - TABLE_MAX_ROWS, 0)
        pivot = pivot.head(TABLE_MAX_ROWS)

        grand = float(data[target].sum())
        rows = []
        for label, values in pivot.iterrows():
            total = float(values.sum())
            rows.append(
                {
                    "etiqueta": str(label),
                    "valores": {c: round(float(v)) for c, v in values.items()},
                    "total": round(total),
                    "pct_fila": {c: round(float(v / total * 100), 1) if total else 0.0 for c, v in values.items()},
                }
            )
        col_totals = pivot.sum()
        return {
            "cuadro": {
                "titulo": f"Atenciones por {ROW_LABELS[filas]} y {COLUMN_LABELS.get(columnas, columnas)}",
                "filas_por": filas,
                "columnas_por": columnas,
                "columnas": top,
                "filas": rows,
                "total_columnas": {c: round(float(v)) for c, v in col_totals.items()},
                "pct_columnas": {c: round(float(v / grand * 100), 1) if grand else 0.0 for c, v in col_totals.items()},
                "total_general": round(grand),
                "filas_omitidas": omitted,
            },
            "periodo_disponible": f"{period.min():%Y-%m} a {period.max():%Y-%m}",
        }

    def indicadores(self) -> dict[str, Any]:
        """Resumen de contexto para mostrar antes de preguntar: totales, tendencia y composición."""
        yearly = self.consultar_historico(agrupar_por="anio")
        regions = self.consultar_historico(agrupar_por="region")
        levels = self.consultar_historico(agrupar_por="nivel")
        out: dict[str, Any] = {
            "total": yearly["total"],
            "periodo": yearly["periodo_disponible"],
            "por_anio": yearly["filas"],
            "variacion_anual_pct": yearly.get("variacion_anual_pct", {}),
            "cagr_pct": yearly.get("cagr_pct"),
            "cagr_entre": yearly.get("cagr_entre"),
            "anios_incompletos": yearly.get("anios_con_meses_incompletos", {}),
            "n_regiones": len(self._known("region")),
            "n_series": int(self.service.history[SERIES_COLUMN].nunique())
            if self.service.history is not None and SERIES_COLUMN in self.service.history.columns
            else None,
            "top_regiones": {k: regions["filas"][k] for k in list(regions["filas"])[:6]},
            "participacion_regiones_pct": regions.get("participacion_pct", {}),
            "concentracion_top3_regiones_pct": regions.get("concentracion_top3_pct"),
            "niveles_pct": levels.get("participacion_pct", {}),
        }
        if self.cube is not None and not self.cube.empty:
            for key, dim in (("sexo_pct", "sexo"), ("servicios_pct", "servicio"), ("edad_pct", "grupo_edad")):
                if dim in set(self.cube["dimension"].unique()):
                    share = self.consultar_historico(agrupar_por=dim).get("participacion_pct", {})
                    out[key] = dict(list(share.items())[:6])
        return out

    @staticmethod
    def _yearly_stats(by_year: pd.Series, period: pd.Series) -> dict[str, Any]:
        months = period.groupby(period.dt.year).nunique()
        stats: dict[str, Any] = {}
        yoy = by_year.pct_change().dropna() * 100
        if not yoy.empty:
            stats["variacion_anual_pct"] = {str(k): round(float(v), 1) for k, v in yoy.items()}
        full = [str(y) for y, m in months.items() if m == 12 and str(y) in by_year.index]
        if len(full) >= 2 and by_year[full[0]] > 0:
            n = int(full[-1]) - int(full[0])
            stats["cagr_pct"] = round(float(((by_year[full[-1]] / by_year[full[0]]) ** (1 / n) - 1) * 100), 1)
            stats["cagr_entre"] = f"{full[0]} y {full[-1]}"
        partial = {str(y): int(m) for y, m in months.items() if m < 12}
        if partial:
            stats["anios_con_meses_incompletos"] = partial  # comparar con cautela: no son años completos
        return stats

    def optimizar_asignacion(
        self,
        profesionales: int,
        horizonte: int = 3,
        regiones: list[str] | None = None,
        cobertura_minima: float = 0.0,
        productividad: float | None = None,
    ) -> dict[str, Any]:
        frame = self._forecast_frame(horizonte, regiones, None)
        demand = (
            frame.groupby([SERIES_COLUMN, "region", "nivel_eess"], as_index=False)[PREDICTION_COLUMN]
            .mean()
            .rename(columns={PREDICTION_COLUMN: "demanda"})
        )
        result = allocate_staff(
            demand,
            profesionales,
            productividad or self.config.productivity_per_professional,
            self.config.level_weights,
            cobertura_minima,
        )
        rows = [
            {k: (round(v) if isinstance(v, float) else v) for k, v in r.items() if k != "series_id"}
            for r in result["asignacion"][:10]
        ]
        result["asignacion"] = rows  # solo las 10 con más profesionales (resumen para el LLM)
        result["por_region"] = result["por_region"][:12]
        return result

    def buscar_documentos(self, consulta: str, k: int | None = None) -> dict[str, Any]:
        if self.index is None:
            raise SisMlopsError("No hay índice RAG. Cree uno: python main.py rag-index")
        hits = self.index.search(consulta, k or self.config.top_k, self.config.min_score)
        return {"resultados": hits, "mensaje": None if hits else "Sin fragmentos relevantes en los documentos"}

    # -- despacho -----------------------------------------------------------------
    def run(self, name: str, arguments: dict[str, Any]) -> str:
        handlers = {
            "pronosticar_atenciones": self.pronosticar_atenciones,
            "consultar_historico": self.consultar_historico,
            "cuadro_estadistico": self.cuadro_estadistico,
            "optimizar_asignacion": self.optimizar_asignacion,
            "buscar_documentos": self.buscar_documentos,
        }
        if name not in handlers:
            return json.dumps({"error": f"Herramienta desconocida: {name}"})
        try:
            return json.dumps(handlers[name](**arguments), ensure_ascii=False, default=str)
        except (SisMlopsError, TypeError, ValueError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
