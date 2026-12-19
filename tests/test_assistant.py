"""Pruebas del asistente: RAG, optimización y bucle del agente (sin red: cliente falso)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from sis_mlops.assistant.agent import SisAgent
from sis_mlops.assistant.allocation import allocate_staff, proportional_split
from sis_mlops.assistant.llm import AnthropicBackend, LLMResponse, OpenAICompatBackend, ToolCall
from sis_mlops.assistant.rag import RagIndex, chunk_text
from sis_mlops.assistant.tools import AssistantTools, resolve_names
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.settings import AssistantConfig


@pytest.fixture()
def corpus(tmp_path):
    (tmp_path / "vacunas.md").write_text(
        "# Vacunación infantil\n\nEl esquema de vacunación infantil incluye BCG, hepatitis B y pentavalente.\n\n"
        "Las vacunas se aplican en establecimientos de nivel I.",
        encoding="utf-8",
    )
    (tmp_path / "pagos.txt").write_text(
        "Tarifario de prestaciones. El pago por atención hospitalaria depende del nivel del establecimiento.\n\n"
        "Las liquidaciones se presentan cada mes.",
        encoding="utf-8",
    )
    return tmp_path


def test_chunk_text_respeta_tamano_y_no_pierde_texto():
    text = "\n\n".join(f"Párrafo número {i} con algo de contenido repetido para ocupar espacio." for i in range(30))
    chunks = chunk_text(text, size=300, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 340 for c in chunks)
    assert "Párrafo número 29" in " ".join(chunks)


def test_rag_recupera_el_documento_correcto(corpus, tmp_path):
    index = RagIndex.build(corpus, 400, 50)
    top = index.search("¿qué vacunas incluye el esquema infantil?", k=2)
    assert top and top[0]["source"] == "vacunas.md"
    assert index.search("pago hospitalario por nivel")[0]["source"] == "pagos.txt"
    assert index.search("xyzzy qwerty") == []  # sin relación: no inventa resultados

    saved = tmp_path / "idx"
    index.save(saved)
    assert RagIndex.load(saved).search("vacunas")[0]["source"] == "vacunas.md"


def test_rag_corpus_vacio_falla(tmp_path):
    with pytest.raises(SisMlopsError):
        RagIndex.build(tmp_path)


def _demand() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "series_id": ["A|I", "A|II", "B|I", "B|III"],
            "region": ["A", "A", "B", "B"],
            "nivel_eess": ["I", "II", "I", "III"],
            "demanda": [6000.0, 1200.0, 3000.0, 600.0],
        }
    )


def test_proporcional_suma_el_total():
    split = proportional_split(np.array([6000.0, 1200.0, 3000.0, 600.0]), 11)
    assert split.sum() == 11 and (split >= 0).all()


def test_optimizacion_respeta_presupuesto_y_no_empeora_al_proporcional():
    result = allocate_staff(_demand(), professionals=10, productivity=600, level_weights={"I": 2.0})
    assert result["profesionales_usados"] <= 10
    assert result["ganancia_ponderada_vs_proporcional"] >= -1e-9
    # faltan profesionales (18 necesarios): el óptimo usa toda la capacidad -> 10*600 / 10 800 = 55,6 %
    assert result["profesionales_usados"] == 10
    assert result["cobertura_optima"] == pytest.approx(10 * 600 / 10800, abs=1e-4)


def test_optimizacion_con_presupuesto_justo_cubre_todo():
    # demanda total 10 800 / 600 = 18 profesionales justos
    result = allocate_staff(_demand(), professionals=18, productivity=600)
    assert result["cobertura_optima"] == pytest.approx(1.0)
    assert result["demanda_no_cubierta"] == 0


def test_optimizacion_prioriza_nivel_con_mayor_peso():
    demand = pd.DataFrame(
        {
            "series_id": ["A|I", "A|III"],
            "region": ["A", "A"],
            "nivel_eess": ["I", "III"],
            "demanda": [1200.0, 1200.0],
        }
    )
    result = allocate_staff(demand, 2, 600, {"I": 3.0, "III": 1.0})
    staff = {r["nivel_eess"]: r["profesionales"] for r in result["asignacion"]}
    assert staff["I"] == 2 and staff["III"] == 0
    assert result["ganancia_ponderada_vs_proporcional"] > 0  # el proporcional reparte 1 y 1


def test_optimizacion_inviable_con_cobertura_minima_alta():
    with pytest.raises(SisMlopsError, match="Inviable"):
        allocate_staff(_demand(), professionals=2, productivity=600, min_coverage=1.0)


def test_resolve_names_acepta_minusculas_y_parciales():
    known = ["LIMA METROPOLITANA", "LIMA REGION", "PIURA"]
    assert resolve_names(["piura"], known) == ["PIURA"]
    assert resolve_names(["lima"], known) == ["LIMA METROPOLITANA", "LIMA REGION"]
    with pytest.raises(SisMlopsError):
        resolve_names(["narnia"], known)


class FakeService:
    """Sustituye al ModelService: devuelve un pronóstico fijo para 2 regiones × 2 niveles × h meses."""

    def __init__(self):
        rows = [(r, n) for r in ("LIMA METROPOLITANA", "PIURA") for n in ("I", "II")]
        self.history = pd.DataFrame(rows, columns=["region", "nivel_eess"])

    def predict(self, horizon, filters):
        out = []
        for region, level in zip(self.history["region"], self.history["nivel_eess"], strict=True):
            if filters and region not in filters.get("region", [region]):
                continue
            if filters and level not in filters.get("nivel_eess", [level]):
                continue
            base = 6000.0 if level == "I" else 1200.0
            for m in range(1, (horizon or 3) + 1):
                out.append((pd.Timestamp(2023, m, 1), f"{region}|{level}", region, level, base))
        cols = ["forecast_period", "series_id", "region", "nivel_eess", "prediction"]
        return pd.DataFrame(out, columns=cols), pd.Timestamp(2022, 12, 1)


@pytest.fixture()
def tools(corpus):
    return AssistantTools(FakeService(), RagIndex.build(corpus, 400, 50), AssistantConfig())


def test_herramienta_pronostico_filtra_por_region(tools):
    out = json.loads(tools.run("pronosticar_atenciones", {"regiones": ["piura"], "horizonte": 2}))
    assert out["series"] == 2 and set(out["promedio_mensual_por_region"]) == {"PIURA"}
    assert out["total_por_mes"]["2023-01"] == 7200


def test_herramienta_optimizar_devuelve_resumen(tools):
    out = json.loads(tools.run("optimizar_asignacion", {"profesionales": 12, "horizonte": 3}))
    assert out["profesionales_usados"] <= 12 and "cobertura_optima" in out and len(out["asignacion"]) <= 10


def test_herramienta_error_se_devuelve_como_json(tools):
    out = json.loads(tools.run("pronosticar_atenciones", {"regiones": ["narnia"]}))
    assert "error" in out
    assert "error" in json.loads(tools.run("no_existe", {}))
    assert "error" in json.loads(tools.run("optimizar_asignacion", {}))  # falta un argumento obligatorio


def test_herramienta_documentos(tools):
    out = json.loads(tools.run("buscar_documentos", {"consulta": "vacunas infantiles"}))
    assert out["resultados"][0]["source"] == "vacunas.md"


class FakeBackend:
    """Primera respuesta: pide una herramienta. Segunda: responde texto. Registra los mensajes recibidos."""

    def __init__(self, loop_forever: bool = False):
        self.calls: list[list] = []
        self.loop_forever = loop_forever

    def complete(self, system, messages, tools):
        self.calls.append(list(messages))
        if self.loop_forever or len(self.calls) == 1:
            return LLMResponse("", [ToolCall(f"t{len(self.calls)}", "buscar_documentos", {"consulta": "vacunas"})])
        return LLMResponse("Respuesta [vacunas.md]")


def test_agente_ejecuta_herramienta_y_responde(tools):
    backend = FakeBackend()
    result = SisAgent(tools, AssistantConfig(), backend).ask("¿Qué vacunas hay?")
    assert result.answer.startswith("Respuesta") and result.rounds == 2
    assert [c["tool"] for c in result.tool_calls] == ["buscar_documentos"]
    tool_message = backend.calls[1][-1]  # el resultado de la herramienta vuelve al modelo
    assert tool_message["role"] == "tool" and "vacunas.md" in tool_message["results"][0]["content"]


def test_agente_corta_el_bucle_infinito(tools):
    result = SisAgent(tools, AssistantConfig(max_tool_rounds=3), FakeBackend(loop_forever=True)).ask("hola")
    assert result.truncated and result.rounds == 3


def test_anthropic_sin_clave_falla_con_mensaje_claro():
    with pytest.raises(SisMlopsError, match="ANTHROPIC_API_KEY"):
        AnthropicBackend(None, "modelo", 100)


NEUTRAL = [
    {"role": "user", "content": "hola"},
    {
        "role": "assistant",
        "text": "",
        "tool_calls": [{"id": "c1", "name": "buscar_documentos", "input": {"consulta": "x"}}],
    },
    {"role": "tool", "results": [{"id": "c1", "content": '{"ok": true}'}]},
]


def test_adaptador_openai_compatible_traduce_y_parsea():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        message = {
            "content": None,
            "tool_calls": [
                {
                    "id": "x9",
                    "function": {"name": "optimizar_asignacion", "arguments": '{"profesionales": 7}'},
                    "extra_content": {"google": {"thought_signature": "SIG"}},
                }
            ],
        }
        return httpx.Response(200, json={"choices": [{"message": message}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    backend = OpenAICompatBackend("http://llm.test/v1/", "k123", "modelo-x", 200, http_client=http)
    from sis_mlops.assistant.tools import TOOL_SCHEMAS

    response = backend.complete("sistema", NEUTRAL, TOOL_SCHEMAS)

    sig = {"google": {"thought_signature": "SIG"}}
    assert response.tool_calls == [ToolCall("x9", "optimizar_asignacion", {"profesionales": 7}, sig)]
    # la firma debe volver intacta en el mensaje siguiente (Gemini 3 la exige)
    again = backend._convert(
        "s", [{"role": "assistant", "text": "", "tool_calls": [{"id": "x9", "name": "n", "input": {}, "extra": sig}]}]
    )
    assert again[1]["tool_calls"][0]["extra_content"] == sig
    body = seen["body"]
    assert seen["auth"] == "Bearer k123" and body["model"] == "modelo-x"
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"consulta": "x"}'
    assert body["messages"][3]["tool_call_id"] == "c1"
    assert body["tools"][0]["type"] == "function" and "parameters" in body["tools"][0]["function"]


def test_adaptador_openai_compatible_texto_y_error_http():
    ok = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"choices": [{"message": {"content": " Hola "}}]})
        )
    )
    assert OpenAICompatBackend("http://x/v1", None, "m", 10, ok).complete("s", NEUTRAL[:1], []).text == "Hola"

    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text="mala petición")))
    with pytest.raises(SisMlopsError, match="400"):
        OpenAICompatBackend("http://x/v1", None, "m", 10, bad).complete("s", NEUTRAL[:1], [])


def test_adaptador_reintenta_ante_saturacion_y_se_recupera():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(503, text="high demand")
        return httpx.Response(200, json={"choices": [{"message": {"content": "listo"}}]})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    backend = OpenAICompatBackend("http://x/v1", None, "m", 10, http, retries=4, backoff_seconds=0)
    assert backend.complete("s", NEUTRAL[:1], []).text == "listo" and len(attempts) == 3


def test_adaptador_agota_reintentos_y_falla_con_el_codigo():
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503, text="high demand")))
    backend = OpenAICompatBackend("http://x/v1", None, "m", 10, http, retries=2, backoff_seconds=0)
    with pytest.raises(SisMlopsError, match="503"):
        backend.complete("s", NEUTRAL[:1], [])


class Block(SimpleNamespace):
    """Imita un bloque del SDK de Anthropic (que es un modelo pydantic con ``model_dump``)."""

    def model_dump(self, **_):
        return dict(vars(self))


def test_adaptador_anthropic_convierte_mensajes_y_respuesta():
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        blocks = [
            Block(type="text", text="ok"),
            Block(type="tool_use", id="u1", name="t", input={"a": 1}),
        ]
        return SimpleNamespace(content=blocks)

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    response = AnthropicBackend(None, "m", 10, client=client).complete("sis", NEUTRAL, [])
    assert response.text == "ok" and response.tool_calls == [ToolCall("u1", "t", {"a": 1})]
    assert captured["messages"][1]["content"][0]["type"] == "tool_use"
    assert captured["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "c1",
        "content": '{"ok": true}',
    }


# ---------------------------------------------------------------------------
# Consulta histórica con estadísticos (valores calculables a mano)
# ---------------------------------------------------------------------------
def _history(last: str = "2022-12-01") -> pd.DataFrame:
    """LIMA I = 1000/mes en 2020, +10 % por año; PIURA I = 500/mes constante. Diciembre vale el doble."""
    rows = []
    for period in pd.date_range("2020-01-01", last, freq="MS"):
        factor = 2.0 if period.month == 12 else 1.0
        rows.append((period, "LIMA", "I", 1000 * 1.1 ** (period.year - 2020) * factor))
        rows.append((period, "PIURA", "I", 500.0 * factor))
    return pd.DataFrame(rows, columns=["period", "region", "nivel_eess", "atenciones_mensual"])


def _cube(history: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for sex, share in (("FEMENINO", 0.6), ("MASCULINO", 0.4)):
        parts.append(
            history.assign(dimension="sexo", valor=sex, atenciones_mensual=history["atenciones_mensual"] * share)
        )
    return pd.concat(parts, ignore_index=True)


class HistoryService(FakeService):
    def __init__(self, last: str = "2022-12-01"):
        super().__init__()
        self.history = _history(last)


@pytest.fixture()
def htools(corpus):
    service = HistoryService()
    return AssistantTools(service, RagIndex.build(corpus, 400, 50), AssistantConfig(), cube=_cube(service.history))


def _call(tools, **arguments):
    return json.loads(tools.run("consultar_historico", arguments))


def test_historico_total_por_anio_y_variacion_anual(htools):
    out = _call(htools, regiones=["lima"], agrupar_por="anio")
    # 11 meses a 1000*f + diciembre a 2000*f = 13 000*f por año
    assert out["filas"] == {"2020": 13000, "2021": 14300, "2022": 15730}
    assert out["variacion_anual_pct"] == {"2021": 10.0, "2022": 10.0}
    assert out["cagr_pct"] == 10.0 and out["cagr_entre"] == "2020 y 2022"
    assert "anios_con_meses_incompletos" not in out


def test_historico_un_solo_anio_responde_la_pregunta_directa(htools):
    out = _call(htools, regiones=["Lima"], anio=2019)
    assert "error" in out  # 2019 no existe en la serie
    assert _call(htools, regiones=["Lima"], anio=2021)["total"] == 14300


def test_historico_participacion_y_concentracion_por_region(htools):
    out = _call(htools, agrupar_por="region", anio=2020)
    # LIMA 13 000 y PIURA 6 500 en 2020
    assert out["filas"] == {"LIMA": 13000, "PIURA": 6500}
    assert out["participacion_pct"] == {"LIMA": 66.7, "PIURA": 33.3}
    assert out["concentracion_top3_pct"] == 100.0


def test_historico_indice_estacional_detecta_diciembre(htools):
    out = _call(htools, regiones=["piura"], agrupar_por="mes_del_anio")
    assert out["filas"]["12"] > 150 and out["filas"]["06"] < 100
    assert sum(out["filas"].values()) == pytest.approx(1200, abs=0.5)  # el índice promedia 100


def _cuadro(tools, **arguments):
    return json.loads(tools.run("cuadro_estadistico", arguments))


def test_cuadro_cruza_anio_por_sexo_con_totales_y_porcentaje_por_fila(htools):
    out = _cuadro(htools, filas="anio", columnas="sexo")["cuadro"]
    assert out["columnas"] == ["FEMENINO", "MASCULINO"]
    fila_2020 = out["filas"][0]
    # LIMA 13 000 + PIURA 6 500 = 19 500 en 2020, 60 % mujeres
    assert fila_2020["etiqueta"] == "2020" and fila_2020["total"] == 19500
    assert fila_2020["valores"] == {"FEMENINO": 11700, "MASCULINO": 7800}
    assert fila_2020["pct_fila"] == {"FEMENINO": 60.0, "MASCULINO": 40.0}
    assert out["total_general"] == sum(f["total"] for f in out["filas"])
    assert out["pct_columnas"] == {"FEMENINO": 60.0, "MASCULINO": 40.0}


def test_cuadro_respeta_filtros_y_ordena_regiones_por_total(htools):
    out = _cuadro(htools, filas="region", columnas="sexo", anio=2020)["cuadro"]
    assert [f["etiqueta"] for f in out["filas"]] == ["LIMA", "PIURA"]  # mayor a menor
    assert out["filas"][0]["total"] == 13000
    solo_lima = _cuadro(htools, filas="anio", regiones=["lima"])["cuadro"]
    assert solo_lima["filas"][0]["total"] == 13000


def test_cuadro_rechaza_dimensiones_invalidas_sin_caer(htools):
    assert "error" in _cuadro(htools, columnas="region")  # las columnas salen del cubo
    assert "error" in _cuadro(htools, filas="sexo")
    assert "error" in _cuadro(htools, anio=1999)


def test_cuadro_sin_cubo_explica_que_falta(htools):
    htools.cube = None
    assert "cubo" in _cuadro(htools)["error"]


def test_indicadores_resumen_contexto_para_mostrar_antes_de_preguntar(htools):
    out = htools.indicadores()
    assert out["por_anio"] == {"2020": 19500, "2021": 20800, "2022": 22230}
    assert out["total"] == 62530 and out["periodo"] == "2020-01 a 2022-12"
    assert out["n_regiones"] == 2 and list(out["top_regiones"]) == ["LIMA", "PIURA"]
    assert out["sexo_pct"] == {"FEMENINO": 60.0, "MASCULINO": 40.0}


def test_historico_dimension_del_cubo_usa_la_participacion(htools):
    out = _call(htools, agrupar_por="sexo", anio=2020)
    assert out["participacion_pct"] == {"FEMENINO": 60.0, "MASCULINO": 40.0}
    assert out["total"] == 19500  # el cubo conserva el total de la serie


def test_historico_dimension_sin_cubo_explica_que_hacer(corpus):
    tools = AssistantTools(HistoryService(), None, AssistantConfig(), cube=None)
    assert "cubo" in _call(tools, agrupar_por="sexo")["error"]


def test_historico_advierte_anios_incompletos():
    tools = AssistantTools(HistoryService(last="2022-06-01"), None, AssistantConfig())
    out = _call(tools, agrupar_por="anio")
    assert out["anios_con_meses_incompletos"] == {"2022": 6}
    assert out["cagr_entre"] == "2020 y 2021"  # el CAGR solo usa años completos


def test_historico_agrupacion_invalida_falla_con_mensaje(htools):
    assert "agrupar_por" in _call(htools, agrupar_por="color_favorito")["error"]


# ---------------------------------------------------------------------------
# API: página de chat y respuesta estructurada del agente
# ---------------------------------------------------------------------------
class StubService:
    paths = None
    loaded = False
    version = None

    def load(self):
        return None


def test_api_sirve_la_pagina_de_chat_y_devuelve_resultados(htools, monkeypatch):
    from fastapi.testclient import TestClient

    from sis_mlops.api.main import create_app
    from sis_mlops.settings import EnvSettings

    class ToolThenAnswer:
        def __init__(self):
            self.n = 0

        def complete(self, system, messages, tools):
            self.n += 1
            if self.n == 1:
                return LLMResponse("", [ToolCall("a", "consultar_historico", {"agrupar_por": "anio"})])
            return LLMResponse("Listo")

    agent = SisAgent(htools, AssistantConfig(), ToolThenAnswer())
    monkeypatch.setattr("sis_mlops.assistant.factory.build_agent", lambda *a, **k: agent)
    client = TestClient(create_app(service=StubService(), settings=EnvSettings(_env_file=None, api_key=None)))

    page = client.get("/chat")
    assert page.status_code == 200 and "Asistente de decisión del SIS" in page.text

    monkeypatch.setattr("sis_mlops.assistant.factory.build_tools", lambda *a, **k: htools)
    overview = client.get("/data/overview")
    assert overview.status_code == 200 and overview.json()["por_anio"]["2020"] == 19500

    flow = client.get("/flow")
    assert flow.status_code == 200 and 'id="v-chat"' in flow.text  # el visualizador trae el chat integrado

    body = client.post("/agent/ask", json={"question": "¿Cuántas atenciones por año?"}).json()
    assert body["answer"] == "Listo" and body["tools_used"] == ["consultar_historico"]
    assert body["results"][0]["tool"] == "consultar_historico" and "filas" in body["results"][0]["data"]


def test_api_agente_exige_api_key_si_esta_configurada(htools):
    from fastapi.testclient import TestClient

    from sis_mlops.api.main import create_app
    from sis_mlops.settings import EnvSettings

    app = create_app(service=StubService(), settings=EnvSettings(_env_file=None, api_key="secreta"))
    assert TestClient(app).post("/agent/ask", json={"question": "hola mundo"}).status_code == 401


def test_adaptador_reintenta_ante_timeout_y_se_recupera():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ReadTimeout("sin respuesta", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hola"}}]})

    backend = OpenAICompatBackend(
        "http://x/v1", None, "m", 10, httpx.Client(transport=httpx.MockTransport(handler)), retries=4, backoff_seconds=0
    )
    assert backend.complete("s", [{"role": "user", "content": "hi"}], []).text == "hola"
    assert calls["n"] == 3


def test_adaptador_con_proveedor_caido_lanza_error_claro():
    from sis_mlops.exceptions import LLMUnavailableError

    def handler(request):
        raise httpx.ConnectError("sin red", request=request)

    backend = OpenAICompatBackend(
        "http://x/v1", None, "m", 10, httpx.Client(transport=httpx.MockTransport(handler)), retries=2, backoff_seconds=0
    )
    with pytest.raises(LLMUnavailableError, match="no está disponible"):
        backend.complete("s", [{"role": "user", "content": "hi"}], [])


def test_api_responde_503_legible_si_el_llm_no_esta_disponible(htools, monkeypatch):
    from fastapi.testclient import TestClient

    from sis_mlops.api.main import create_app
    from sis_mlops.exceptions import LLMUnavailableError
    from sis_mlops.settings import EnvSettings

    class Down:
        def complete(self, system, messages, tools):
            raise LLMUnavailableError("El modelo de lenguaje no está disponible ahora (ReadTimeout).")

    agent = SisAgent(htools, AssistantConfig(), Down())
    monkeypatch.setattr("sis_mlops.assistant.factory.build_agent", lambda *a, **k: agent)
    client = TestClient(create_app(service=StubService(), settings=EnvSettings(_env_file=None, api_key=None)))
    response = client.post("/agent/ask", json={"question": "¿Cuántas atenciones hubo?"})
    assert response.status_code == 503 and "no está disponible" in response.json()["detail"]


def test_respaldo_se_usa_solo_si_el_principal_no_esta_disponible():
    from sis_mlops.assistant.llm import FallbackBackend
    from sis_mlops.exceptions import LLMUnavailableError

    class Primary:
        def complete(self, system, messages, tools):
            raise LLMUnavailableError("caído")

    class Secondary:
        def complete(self, system, messages, tools):
            return LLMResponse("respaldo")

    class Healthy:
        def complete(self, system, messages, tools):
            return LLMResponse("principal")

    assert FallbackBackend(Primary(), Secondary()).complete("s", [], []).text == "respaldo"
    assert FallbackBackend(Healthy(), Secondary()).complete("s", [], []).text == "principal"


def test_un_error_de_cliente_no_se_reintenta_ni_va_al_respaldo():
    from sis_mlops.assistant.llm import FallbackBackend

    seen = {"n": 0}

    def handler(request):
        seen["n"] += 1
        return httpx.Response(400, text="solicitud inválida")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    backend = OpenAICompatBackend("http://x/v1", None, "m", 10, http, retries=3, backoff_seconds=0)
    with pytest.raises(SisMlopsError, match="400"):
        FallbackBackend(backend, backend).complete("s", [{"role": "user", "content": "hi"}], [])
    assert seen["n"] == 1  # 4xx distintos de 429 son errores del llamador: reintentar no los arregla


def test_anthropic_conserva_el_razonamiento_entre_llamadas_y_pide_esfuerzo_bajo():
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        if len(sent) == 1:
            return SimpleNamespace(
                content=[
                    Block(type="thinking", thinking="", signature="firma-opaca"),
                    Block(type="tool_use", id="u1", name="consultar_historico", input={}),
                ]
            )
        return SimpleNamespace(content=[Block(type="text", text="listo")])

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    backend = AnthropicBackend(None, "claude-sonnet-5-5", 4096, client=client, effort="low")

    first = backend.complete("sis", [{"role": "user", "content": "hola"}], [])
    history = [
        {"role": "user", "content": "hola"},
        {"role": "assistant", "text": first.text, "raw": first.raw, "tool_calls": []},
        {"role": "tool", "results": [{"id": "u1", "content": "{}"}]},
    ]
    backend.complete("sis", history, [])

    assert sent[0]["output_config"] == {"effort": "low"} and sent[0]["max_tokens"] == 4096
    replayed = sent[1]["messages"][1]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "", "signature": "firma-opaca"}  # sin editar
    assert replayed[1]["type"] == "tool_use"


def test_anthropic_sin_esfuerzo_configurado_no_envia_output_config():
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(content=[Block(type="text", text="ok")])

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    AnthropicBackend(None, "m", 100, client=client).complete("s", [{"role": "user", "content": "x"}], [])
    assert "output_config" not in sent


def test_anthropic_distingue_saturacion_de_error_del_llamador():
    import anthropic
    import httpx2

    from sis_mlops.exceptions import LLMUnavailableError

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    def raising(exc):
        def create(**_):
            raise exc

        return AnthropicBackend(None, "m", 100, client=SimpleNamespace(messages=SimpleNamespace(create=create)))

    msgs = [{"role": "user", "content": "x"}]
    with pytest.raises(LLMUnavailableError):
        raising(anthropic.APIConnectionError(request=request)).complete("s", msgs, [])
    overloaded = httpx2.Response(429, request=request)
    with pytest.raises(LLMUnavailableError):
        raising(anthropic.RateLimitError("límite", response=overloaded, body=None)).complete("s", msgs, [])
    bad = httpx2.Response(400, request=request)
    with pytest.raises(SisMlopsError, match="400") as info:
        raising(anthropic.BadRequestError("mal pedido", response=bad, body=None)).complete("s", msgs, [])
    assert not isinstance(info.value, LLMUnavailableError)  # un 400 no se reintenta ni va al respaldo
