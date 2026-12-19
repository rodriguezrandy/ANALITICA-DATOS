"""Centro de control: estado del flujo, gobierno de datos y pruebas de humo, en un solo lugar.

Solo lee los informes que ya genera el pipeline (``reports/``) y el registro de modelos. No contiene secretos
y no modifica nada, salvo el sondeo opcional del LLM, que hace una llamada mínima.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sis_mlops.api.service import ModelService
from sis_mlops.assistant.audit import AuditLog
from sis_mlops.constants import PERIOD_COLUMN
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.pipelines.steps import CUBE_FILE
from sis_mlops.settings import AppConfig, ProjectPaths

# (clave, etiqueta, carpeta del informe, archivo)
STAGES = [
    ("ingest", "Ingesta", "ingestion", "ingestion_report.json"),
    ("validate", "Validación de datos", "validation", "validation_report.json"),
    ("preprocess", "Preprocesamiento", "preprocessing", "preprocessing_report.json"),
    ("features", "Variables", "features", "features_report.json"),
    ("train", "Entrenamiento", "training", "evaluation_report.json"),
    ("register", "Registro champion/challenger", "registry", "registration.json"),
    ("monitor", "Monitoreo (deriva)", "monitoring", "monitoring_report.json"),
]


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _mtime(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    except OSError:
        return None


def _detail_ingest(report: dict[str, Any]) -> tuple[str, str]:
    return "ok", (
        f"{len(report.get('files_read', []))} archivos, {report.get('rows_read', 0):,} filas leídas "
        f"→ {report.get('rows_output', 0):,} mensuales en {report.get('seconds', 0)} s"
    )


def _detail_validate(report: dict[str, Any]) -> tuple[str, str]:
    checks = report.get("checks", [])
    failed = [c["check"] for c in checks if not c.get("ok") and c.get("severity") == "error"]
    warns = [c["check"] for c in checks if not c.get("ok") and c.get("severity") != "error"]
    if failed:
        return "error", "Falló: " + ", ".join(failed)
    return ("warn" if warns else "ok"), f"{len(checks)} reglas; avisos: {', '.join(warns) or 'ninguno'}"


def _detail_register(report: dict[str, Any]) -> tuple[str, str]:
    return ("ok" if report.get("promoted") else "warn"), str(report.get("reason", ""))


def _detail_monitor(report: dict[str, Any]) -> tuple[str, str]:
    drift = report.get("drift", {})
    text = (
        f"deriva en {drift.get('drift_share', 0):.0%} de las variables (umbral {drift.get('threshold_share', 0):.0%})"
    )
    return ("warn" if drift.get("drift_detected") else "ok"), text


def _detail_train(report: dict[str, Any]) -> tuple[str, str]:
    wape = report.get("model", {}).get("wape")
    if wape is None:
        return "ok", "entrenado"
    gain = report.get("improvement_vs_best_baseline")
    beats = report.get("beats_baselines")
    text = f"WAPE {wape:.4f}"
    if gain is not None:
        text += f" ({gain:+.1%} vs {report.get('best_baseline', 'baseline')})"
    return ("ok" if beats else "warn"), text


_DETAILS = {
    "ingest": _detail_ingest,
    "validate": _detail_validate,
    "register": _detail_register,
    "monitor": _detail_monitor,
    "train": _detail_train,
}


def _stage_detail(key: str, report: dict[str, Any]) -> tuple[str, str]:
    """Devuelve (estado, detalle legible) de cada etapa según su informe."""
    handler = _DETAILS.get(key)
    return handler(report) if handler else ("ok", "completado")


def build_summary(config: AppConfig, paths: ProjectPaths, service: ModelService) -> dict[str, Any]:
    stages = []
    for key, label, folder, filename in STAGES:
        file = paths.reports / folder / filename
        report = _read_json(file)
        if report is None:
            stages.append(
                {"key": key, "label": label, "status": "missing", "detail": "sin informe", "updated_at": None}
            )
            continue
        status, detail = _stage_detail(key, report)
        stages.append({"key": key, "label": label, "status": status, "detail": detail, "updated_at": _mtime(file)})

    ingestion = _read_json(paths.reports / "ingestion" / "ingestion_report.json") or {}
    validation = _read_json(paths.reports / "validation" / "validation_report.json") or {}
    monitoring = _read_json(paths.reports / "monitoring" / "monitoring_report.json") or {}
    drift = monitoring.get("drift", {})
    features = sorted(drift.get("features", []), key=lambda f: f.get("psi", 0), reverse=True)[:6]

    versions = LocalModelRegistry(paths.models / "registry").list_versions()
    model_info = service.info() if service.loaded else None
    assistant = config.assistant
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "stages": stages,
        "model": {
            "loaded": service.loaded,
            "info": model_info,
            "versions": [
                {
                    "version": v["version"],
                    "stage": v.get("stage"),
                    "is_champion": v.get("is_champion", False),
                    "wape": v.get("metrics", {}).get("wape"),
                    "r2": v.get("metrics", {}).get("r2"),
                    "created_at": v.get("created_at") or v.get("trained_at"),
                    "reason": v.get("reason") or v.get("promotion_reason"),
                }
                for v in versions
            ],
            "promotion_rule": "Un challenger solo se promueve a champion si mejora el WAPE del champion actual.",
        },
        "governance": {
            "lineage": {
                "source": ingestion.get("source", config.data.source),
                "files_count": len(ingestion.get("files_read", [])),
                "files": ingestion.get("files_read", [])[:20],
                "rows_read": ingestion.get("rows_read"),
                "rows_output": ingestion.get("rows_output"),
                "columns_used": ingestion.get("columns_found", []),
                "cube_dimensions": config.data.ingestion.cube_dimensions,
            },
            "validation": {"passed": validation.get("passed"), "checks": validation.get("checks", [])},
            "drift": {
                "detected": drift.get("drift_detected"),
                "share": drift.get("drift_share"),
                "threshold": drift.get("threshold_share"),
                "reference_period": drift.get("reference_period"),
                "current_period": drift.get("current_period"),
                "top_features": [
                    {"feature": f["feature"], "psi": round(f.get("psi", 0), 3), "drift": f.get("drift")}
                    for f in features
                ],
            },
            "dictionary": "docs/DICCIONARIO_DATOS.md",
            "audit": AuditLog(paths.reports / "audit" / "agent_queries.jsonl").tail(15),
            "assistant": {
                "provider": assistant.provider,
                "model": assistant.model,
                "fallback_model": assistant.fallback_model,
                "timeout_seconds": assistant.request_timeout_seconds,
                "retries": assistant.retries,
                "cache_ttl_seconds": assistant.cache_ttl_seconds,
                "audit_enabled": assistant.audit_enabled,
            },
        },
    }


def _timed(name: str, fn: Callable[[], str], severity: str = "error") -> dict[str, Any]:
    started = time.perf_counter()
    try:
        detail, ok = fn(), True
    except (SisMlopsError, OSError, ValueError, KeyError, RuntimeError) as exc:
        detail, ok = f"{type(exc).__name__}: {exc}", False
    return {
        "name": name,
        "ok": ok,
        "severity": severity,
        "ms": round((time.perf_counter() - started) * 1000),
        "detail": detail,
    }


def run_smoke(
    config: AppConfig,
    paths: ProjectPaths,
    service: ModelService,
    search_docs: Callable[[], str] | None = None,
    llm_ping: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Pruebas de humo de punta a punta sobre lo que está desplegado (no sobre datos de prueba)."""

    def model() -> str:
        if not service.loaded:
            raise SisMlopsError("no hay modelo champion cargado")
        return f"champion v{service.version} cargado"

    def forecast() -> str:
        frame, last = service.predict(1, None)
        if frame.empty:
            raise SisMlopsError("el pronóstico salió vacío")
        return f"{len(frame)} series pronosticadas a partir de {last:%Y-%m}"

    def history() -> str:
        if service.history is None or service.history.empty:
            raise SisMlopsError("sin historia")
        period = service.history[PERIOD_COLUMN]
        return f"{len(service.history):,} filas, {period.min():%Y-%m} a {period.max():%Y-%m}"

    def cube() -> str:
        file = paths.raw / CUBE_FILE
        if not file.exists():
            raise SisMlopsError("no existe el cubo de dimensiones; reejecute la ingesta")
        return f"cubo presente ({file.stat().st_size / 1024:.0f} KiB)"

    def validation() -> str:
        report = _read_json(paths.reports / "validation" / "validation_report.json")
        if not report or not report.get("passed"):
            raise SisMlopsError("la última validación de datos no pasó o no existe")
        return "última validación de datos aprobada"

    def drift() -> str:
        report = _read_json(paths.reports / "monitoring" / "monitoring_report.json") or {}
        if report.get("drift", {}).get("drift_detected"):
            raise SisMlopsError("se detectó deriva de datos; considere reentrenar")
        return "sin deriva significativa"

    checks = [
        _timed("Modelo champion", model),
        _timed("Pronóstico de prueba", forecast),
        _timed("Historia disponible", history),
        _timed("Cubo de dimensiones", cube, "warn"),
        _timed("Validación de datos", validation),
        _timed("Deriva de datos", drift, "warn"),
    ]
    if search_docs:
        checks.append(_timed("RAG (búsqueda en documentos)", search_docs, "warn"))
    if llm_ping:
        checks.append(_timed("Modelo de lenguaje (LLM)", llm_ping, "warn"))
    failed = [c for c in checks if not c["ok"] and c["severity"] == "error"]
    return {
        "ok": not failed,
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "checks": checks,
    }
