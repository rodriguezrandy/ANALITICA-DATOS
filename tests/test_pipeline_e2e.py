"""Pruebas de extremo a extremo: pipeline completo, inferencia, monitoreo y API."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from sis_mlops.api.main import create_app
from sis_mlops.api.service import ModelService
from sis_mlops.exceptions import DataValidationError, SisMlopsError
from sis_mlops.persistence.model_registry import LocalModelRegistry
from sis_mlops.pipelines.steps import Pipeline, PredictStep
from sis_mlops.pipelines.training_pipeline import (
    build_inference_pipeline,
    build_monitoring_pipeline,
    build_training_pipeline,
)
from sis_mlops.settings import EnvSettings

pytestmark = pytest.mark.integration


@pytest.fixture()
def trained(context):
    build_training_pipeline(eda=True, optimize=True, register=True).run(context)
    return context


def test_pipeline_completo_genera_artefactos_y_registra(trained):
    paths = trained.paths
    for expected in (
        paths.raw / "atenciones_raw.parquet",
        paths.interim / "atenciones_mensual.parquet",
        paths.processed / "features.parquet",
        paths.processed / "feature_engineer.joblib",
        paths.experiments / "best_params.json",
        paths.models / "model.joblib",
        paths.models / "model.ubj",
        paths.models / "metadata.json",
        paths.models / "holdout_predictions.parquet",
        paths.reports / "validation" / "validation_report.json",
        paths.reports / "eda" / "eda_report.md",
        paths.reports / "evaluation" / "evaluation_report.json",
        paths.reports / "evaluation" / "metrics_by_group.csv",
    ):
        assert expected.exists(), expected
    assert (paths.reports / "evaluation" / "real_vs_predicho.png").stat().st_size > 1000
    registry = LocalModelRegistry(paths.models / "registry")
    assert registry.champion_version == 1 and (registry.root / "v0001" / "model.joblib").exists()
    assert not (registry.root / "v0001" / "registry").exists()  # el registro no se copia a sí mismo
    metadata = json.loads((paths.models / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["beats_baselines"] and metadata["metrics"]["wape"] < 0.10


def test_segundo_entrenamiento_no_destrona_a_un_champion_mejor(trained):
    registry = LocalModelRegistry(trained.paths.models / "registry")
    champion = registry.list_versions()[0]["metrics"]["wape"]
    trained.config.evaluation.promotion_tolerance = 1.0  # exige una mejora imposible
    build_training_pipeline(register=True).run(trained)
    versions = registry.list_versions()
    assert len(versions) == 2 and registry.champion_version == 1 and versions[1]["stage"] == "challenger"
    assert versions[0]["metrics"]["wape"] == pytest.approx(champion)


def test_las_etapas_se_ejecutan_por_separado_leyendo_de_disco(context):
    from sis_mlops.pipelines import steps

    for step in (
        steps.IngestStep(),
        steps.ValidateStep(),
        steps.PreprocessStep(),
        steps.FeaturesStep(),
        steps.TrainStep(),
        steps.EvaluateStep(),
    ):
        context.state.clear()  # cada etapa debe poder leer lo de la etapa anterior desde disco
        Pipeline([step]).run(context)
    assert (context.paths.models / "model.joblib").exists()


def test_etapa_sin_entrada_indica_el_comando_a_ejecutar(context):
    from sis_mlops.pipelines.steps import PreprocessStep

    with pytest.raises(SisMlopsError, match=r"python main\.py ingest"):
        Pipeline([PreprocessStep()]).run(context)


def test_validacion_fallida_detiene_el_pipeline_y_deja_reporte(context, paths):
    context.config.data.validation.min_months = 500
    with pytest.raises(DataValidationError):
        build_training_pipeline().run(context)
    assert (paths.reports / "validation" / "validation_report.json").exists()
    assert not (paths.models / "model.joblib").exists()


def test_prediccion_multi_mes(trained):
    trained.options["horizon"] = 4
    build_inference_pipeline().run(trained)
    forecast: pd.DataFrame = trained.state["forecast"]
    assert forecast["forecast_period"].nunique() == 4 and (forecast["prediction"] >= 0).all()
    assert forecast["series_id"].nunique() == 12  # 3 regiones x 4 niveles
    assert forecast["forecast_period"].min() == pd.Timestamp("2026-01-01")
    assert list((trained.paths.reports / "forecast").glob("forecast_202512_h4.*"))


def test_prediccion_respeta_exclude_values(trained):
    trained.config.inference.exclude_values = {"nivel_eess": ["0"]}
    build_inference_pipeline().run(trained)
    assert "0" not in set(trained.state["forecast"]["nivel_eess"])  # se entrena con nivel 0, pero no se publica


def test_horizonte_fuera_de_rango_falla(trained):
    trained.options["horizon"] = 99
    with pytest.raises(SisMlopsError, match="horizonte"):
        Pipeline([PredictStep()]).run(trained)


def test_monitoreo_genera_reporte(trained):
    build_monitoring_pipeline().run(trained)
    report = json.loads((trained.paths.reports / "monitoring" / "monitoring_report.json").read_text(encoding="utf-8"))
    assert {"drift", "performance", "retrain_recommended"} <= set(report)
    assert report["drift"]["features"] and "relative_degradation" in report["performance"]


def _client(trained, settings=None) -> TestClient:
    service = ModelService(trained.config, trained.paths)
    return TestClient(create_app(service, trained.config, settings or trained.settings))


def test_api_health_info_y_predict(trained):
    client = _client(trained)
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "model_version": 1}
    info = client.get("/model/info").json()
    assert info["algorithm"] == "xgboost" and info["primary_metric"] == "wape"
    response = client.post("/predict", json={"horizon": 2, "regions": ["LIMA"], "levels": ["I"]})
    body = response.json()
    assert response.status_code == 200 and body["last_observed_period"] == "2025-12" and len(body["predictions"]) == 2
    assert body["predictions"][0]["groups"] == {"region": "LIMA", "nivel_eess": "I"}
    assert client.post("/predict", json={"horizon": 500}).status_code == 422  # validación de esquema


def test_api_reload_exige_api_key_si_esta_configurada(trained):
    settings = EnvSettings(_env_file=None, sis_env="test", api_key=SecretStr("secreta"))
    client = _client(trained, settings)
    assert client.post("/model/reload").status_code == 401
    assert client.post("/model/reload", headers={"X-API-Key": "mala"}).status_code == 401
    ok = client.post("/model/reload", headers={"X-API-Key": "secreta"})
    assert ok.status_code == 200 and ok.json()["model_version"] == 1
    assert client.get("/health").status_code == 200  # los endpoints de lectura no exigen clave


def test_api_sin_modelo_responde_503_pero_health_ok(context):
    client = TestClient(create_app(ModelService(context.config, context.paths), context.config, context.settings))
    assert client.get("/health").json()["model_loaded"] is False
    assert client.get("/model/info").status_code == 503
    assert client.post("/predict", json={}).status_code == 503


# ---------------------------------------------------------------------------
# Centro de control, auditoría y resiliencia del agente (integración real)
# ---------------------------------------------------------------------------
def _ops_client(trained, backend):
    from sis_mlops.assistant.agent import SisAgent
    from sis_mlops.assistant.audit import AuditLog

    docs = trained.paths.root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "metricas.md").write_text(
        "El WAPE es el error absoluto ponderado: suma de errores dividida entre la suma de reales.", encoding="utf-8"
    )
    service = ModelService(trained.config, trained.paths)
    service.load()
    agent = SisAgent(
        _tools(trained, service),
        trained.config.assistant,
        backend,
        audit=AuditLog(trained.paths.reports / "audit" / "agent_queries.jsonl"),
    )
    app = create_app(service, trained.config, EnvSettings(_env_file=None, api_key=None))
    return TestClient(app), agent


def _tools(trained, service):
    from sis_mlops.assistant.factory import build_tools

    return build_tools(trained.config, trained.paths, service)


def test_ops_summary_refleja_el_flujo_real_del_pipeline(trained):
    client, _ = _ops_client(trained, backend=None)
    body = client.get("/ops/summary").json()
    stages = {s["key"]: s for s in body["stages"]}
    assert stages["ingest"]["status"] == "ok" and stages["validate"]["status"] == "ok"
    assert stages["register"]["status"] == "ok"  # primer modelo: se promueve a champion
    assert stages["train"]["detail"].startswith("WAPE 0.0")  # el detalle sale del informe real, no de un texto fijo
    assert body["model"]["info"]["version"] == 1
    assert [v["version"] for v in body["model"]["versions"]] == [1] and body["model"]["versions"][0]["is_champion"]
    assert "champion" in body["model"]["versions"][0]["reason"]  # la decisión de promoción queda registrada
    assert body["governance"]["validation"]["passed"] is True
    assert body["governance"]["lineage"]["rows_read"] > body["governance"]["lineage"]["rows_output"] > 0
    assert "secret" not in json.dumps(body).lower() and "api_key" not in json.dumps(body).lower()


def test_ops_smoke_pasa_de_punta_a_punta_y_detecta_fallos(trained):
    client, _ = _ops_client(trained, backend=None)
    ok = client.get("/ops/smoke").json()
    names = {c["name"]: c for c in ok["checks"]}
    assert names["Modelo champion"]["ok"] and names["Pronóstico de prueba"]["ok"] and names["Historia disponible"]["ok"]
    assert names["RAG (búsqueda en documentos)"]["ok"]

    (trained.paths.reports / "validation" / "validation_report.json").write_text('{"passed": false}', encoding="utf-8")
    broken = client.get("/ops/smoke").json()
    assert broken["ok"] is False  # una validación fallida es un error bloqueante, no un aviso
    assert {c["name"]: c for c in broken["checks"]}["Validación de datos"]["ok"] is False


def test_ops_exige_api_key_cuando_esta_configurada(trained):
    service = ModelService(trained.config, trained.paths)
    service.load()
    app = create_app(service, trained.config, EnvSettings(_env_file=None, api_key=SecretStr("s3creta")))
    client = TestClient(app)
    assert client.get("/ops/summary").status_code == 401
    assert client.get("/ops/summary", headers={"X-API-Key": "s3creta"}).status_code == 200
    assert client.get("/ops").status_code == 200  # la página estática no contiene datos


def test_agente_audita_cachea_y_se_recupera_con_el_modelo_de_respaldo(trained):
    from sis_mlops.assistant.llm import FallbackBackend, LLMResponse, ToolCall
    from sis_mlops.exceptions import LLMUnavailableError

    class Down:
        def complete(self, system, messages, tools):
            raise LLMUnavailableError("principal caído")

    class Backup:
        calls = 0

        def complete(self, system, messages, tools):
            Backup.calls += 1
            if len(messages) == 1:
                return LLMResponse("", [ToolCall("t1", "consultar_historico", {"agrupar_por": "anio"})])
            return LLMResponse("Resumen por año")

    client, agent = _ops_client(trained, FallbackBackend(Down(), Backup()))
    first = agent.ask("¿Cuántas atenciones por año?")
    assert first.answer == "Resumen por año" and not first.cached and first.tool_calls
    calls_after_first = Backup.calls
    second = agent.ask("  ¿cuántas atenciones por AÑO?  ")  # misma pregunta normalizada
    assert second.cached and Backup.calls == calls_after_first  # no vuelve a llamar al LLM

    audit = client.get("/ops/summary").json()["governance"]["audit"]
    assert [a["cached"] for a in audit] == [True, False] and audit[1]["tools"] == ["consultar_historico"]
    assert all("api_key" not in json.dumps(a).lower() for a in audit)


def test_agente_registra_el_error_en_la_auditoria_si_el_llm_cae(trained):
    from sis_mlops.exceptions import LLMUnavailableError

    class Down:
        def complete(self, system, messages, tools):
            raise LLMUnavailableError("sin servicio")

    client, agent = _ops_client(trained, Down())
    with pytest.raises(LLMUnavailableError):
        agent.ask("¿Hay servicio?")
    audit = client.get("/ops/summary").json()["governance"]["audit"]
    assert audit[0]["status"].startswith("error") and audit[0]["question"] == "¿Hay servicio?"
