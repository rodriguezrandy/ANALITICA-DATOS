"""Agente: bucle de uso de herramientas, independiente del proveedor de LLM.

El modelo decide qué herramientas llamar (pronóstico, optimización, RAG); el código las ejecuta, devuelve los
resultados y repite hasta que el modelo responde en texto o se agotan ``max_tool_rounds`` rondas.
Las claves se leen del entorno (.env) y nunca se registran en logs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

from sis_mlops.assistant.audit import AuditLog
from sis_mlops.assistant.llm import LLMBackend
from sis_mlops.assistant.tools import TOOL_SCHEMAS, AssistantTools
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AssistantConfig

logger = get_logger(__name__)

SYSTEM_PROMPT = """Eres un asistente de decisión para la gestión de atenciones del SIS (Seguro Integral de Salud, Perú).
Herramientas: consultar_historico (atenciones pasadas), pronosticar_atenciones (modelo XGBoost entrenado con
datos reales del SIS), optimizar_asignacion
(reparto óptimo de profesionales) y buscar_documentos (RAG sobre documentos indexados).
Reglas:
- Usa las herramientas para obtener cifras y datos; no inventes números, regiones ni normas.
- Si te piden algo que ninguna herramienta puede responder, dilo claramente y sugiere qué sí puedes consultar.
- Para análisis estadístico usa consultar_historico con agrupar_por (anio, mes_del_anio, region, nivel, sexo,
  grupo_edad, servicio, plan_seguro, provincia) e interpreta participación, variación anual, CAGR y concentración.
- Si piden un cuadro, tabla o cruce entre dos variables (p. ej. año por sexo), usa cuadro_estadistico: la
  pantalla ya lo dibuja como tabla descargable, así que resume en una o dos frases lo más relevante en vez de
  repetir todas las celdas.
- Si hay años con meses incompletos, adviértelo antes de comparar variaciones.
- Para decisiones de asignación, primero pronostica o directamente optimiza, y explica el resultado.
- Cuando uses buscar_documentos, cita la fuente entre corchetes, p. ej. [archivo.md]. Si no hay fragmentos
  relevantes, dilo claramente en vez de suponer.
- Aclara los supuestos (productividad por profesional, horizonte) y que el pronóstico tiene error (WAPE).
- Responde en español, breve y con la recomendación al inicio."""


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    rounds: int = 0
    truncated: bool = False
    seconds: float = 0.0
    cached: bool = False


class SisAgent:
    def __init__(
        self,
        tools: AssistantTools,
        config: AssistantConfig,
        backend: LLMBackend,
        audit: AuditLog | None = None,
    ) -> None:
        self.tools = tools
        self.config = config
        self.backend = backend
        self.audit = audit
        self._cache: dict[str, tuple[float, AgentResult]] = {}

    @staticmethod
    def _key(question: str) -> str:
        return " ".join(question.lower().split())

    def ask(self, question: str) -> AgentResult:
        """Responde con caché de respuestas repetidas y deja traza de auditoría (también si falla)."""
        started = time.monotonic()
        key = self._key(question)
        hit = self._cache.get(key)
        if hit and self.config.cache_ttl_seconds and time.monotonic() - hit[0] < self.config.cache_ttl_seconds:
            result = replace(hit[1], cached=True, seconds=round(time.monotonic() - started, 3))
            self._audit(question, result, "ok")
            return result
        try:
            result = self._run(question)
        except Exception as exc:
            self._audit(
                question,
                AgentResult(answer="", seconds=round(time.monotonic() - started, 2)),
                f"error: {type(exc).__name__}",
            )
            raise
        result.seconds = round(time.monotonic() - started, 2)
        if self.config.cache_ttl_seconds and not result.truncated:
            self._cache[key] = (time.monotonic(), result)
        self._audit(question, result, "truncado" if result.truncated else "ok")
        return result

    def _audit(self, question: str, result: AgentResult, status: str) -> None:
        if self.audit:
            self.audit.record(
                question=question,
                status=status,
                tools=[c["tool"] for c in result.tool_calls],
                rounds=result.rounds,
                seconds=result.seconds,
                cached=result.cached,
            )

    def _run(self, question: str) -> AgentResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        result = AgentResult(answer="")
        for round_number in range(1, self.config.max_tool_rounds + 1):
            response = self.backend.complete(SYSTEM_PROMPT, messages, TOOL_SCHEMAS)
            result.rounds = round_number
            if not response.tool_calls:
                result.answer = response.text
                return result
            messages.append(
                {
                    "role": "assistant",
                    "text": response.text,
                    "raw": response.raw,
                    "tool_calls": [
                        {"id": c.id, "name": c.name, "input": c.input, "extra": c.extra} for c in response.tool_calls
                    ],
                }
            )
            outputs = []
            for call in response.tool_calls:
                logger.info("Agente -> %s(%s)", call.name, call.input)
                output = self.tools.run(call.name, call.input)
                result.tool_calls.append({"tool": call.name, "input": call.input, "output": output})
                outputs.append({"id": call.id, "content": output})
            messages.append({"role": "tool", "results": outputs})
        result.truncated = True
        result.answer = "No pude completar la consulta en el número máximo de pasos. Reformula con más precisión."
        return result
