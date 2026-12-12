"""API FastAPI: /health, /model/info, /predict y /model/reload.

Nota: este módulo NO usa ``from __future__ import annotations`` porque FastAPI necesita evaluar las
anotaciones de las dependencias. Se levanta con: ``uvicorn sis_mlops.api.main:create_app --factory``.
"""

import json
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from sis_mlops import __version__
from sis_mlops.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from sis_mlops.api.service import ModelService
from sis_mlops.exceptions import LLMUnavailableError, ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings, ProjectPaths, get_config, get_settings

logger = get_logger(__name__)


def create_app(
    service: ModelService | None = None, config: AppConfig | None = None, settings: EnvSettings | None = None
) -> FastAPI:
    """Factory de la aplicación (permite inyectar un servicio en las pruebas)."""
    config = config or get_config()
    settings = settings or get_settings()
    if service is None:
        service = ModelService(config, ProjectPaths(config))
    app = FastAPI(
        title=config.api.title, version=__version__, description="Pronóstico de atenciones mensuales del SIS (Perú)"
    )

    try:
        service.load()
    except ModelNotFoundError as exc:
        logger.warning("La API arranca sin modelo: %s", exc)

    def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        """Si hay ``API_KEY`` configurada, los endpoints de escritura la exigen."""
        expected = settings.api_key.get_secret_value() if settings.api_key else None
        if expected and not secrets.compare_digest(x_api_key or "", expected):
            raise HTTPException(status_code=401, detail="API key inválida o ausente")

    @app.get("/health", response_model=HealthResponse, tags=["sistema"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok", model_loaded=service.loaded, model_version=service.version)

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["modelo"])
    def model_info() -> ModelInfoResponse:
        try:
            return ModelInfoResponse(**service.info())
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/predict", response_model=PredictResponse, tags=["modelo"])
    def predict(request: PredictRequest) -> PredictResponse:
        filters = {}
        if request.regions:
            filters["region"] = request.regions
        if request.levels:
            filters["nivel_eess"] = request.levels
        try:
            frame, last = service.predict(request.horizon, filters)
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SisMlopsError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        horizon = request.horizon or config.inference.default_horizon
        return PredictResponse(
            model_version=service.version,
            last_observed_period=f"{last:%Y-%m}",
            horizon=horizon,
            predictions=service.to_items(frame),
        )

    @app.post("/model/reload", tags=["modelo"], dependencies=[Depends(require_api_key)])
    def reload_model() -> dict[str, object]:
        try:
            service.load()
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"status": "recargado", "model_version": service.version}

    state: dict[str, object] = {}

    @app.post("/agent/ask", response_model=AskResponse, tags=["asistente"], dependencies=[Depends(require_api_key)])
    def agent_ask(request: AskRequest) -> AskResponse:
        """Agente con RAG + pronóstico + optimización. Exige X-API-Key si hay API_KEY configurada."""
        from sis_mlops.assistant.factory import build_agent

        try:
            if "agent" not in state:
                state["agent"] = build_agent(config, settings, ProjectPaths(config), service)
            result = state["agent"].ask(request.question)  # type: ignore[attr-defined]
        except (ModelNotFoundError, LLMUnavailableError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except SisMlopsError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        results: list[dict[str, object]] = []
        for call in result.tool_calls:
            try:
                results.append({"tool": call["tool"], "data": json.loads(call["output"])})
            except ValueError:
                continue
        return AskResponse(
            answer=result.answer,
            tools_used=[c["tool"] for c in result.tool_calls],
            rounds=result.rounds,
            results=results,
        )

    @app.get("/chat", response_class=HTMLResponse, include_in_schema=False)
    def chat_page() -> HTMLResponse:
        """Interfaz web de chat para el usuario final (la página en sí no contiene secretos)."""
        return HTMLResponse((Path(__file__).parent / "chat.html").read_text(encoding="utf-8"))

    return app
