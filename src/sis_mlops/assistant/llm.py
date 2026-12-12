"""Proveedores de LLM intercambiables (patrón Strategy/Adapter) con formato de mensajes neutral.

Mensajes neutrales que usa el agente:
    {"role": "user", "content": str}
    {"role": "assistant", "text": str, "tool_calls": [{"id", "name", "input"}]}
    {"role": "tool", "results": [{"id", "content"}]}

- ``AnthropicBackend``: SDK oficial de Anthropic (Claude).
- ``OpenAICompatBackend``: cualquier API tipo OpenAI ``/chat/completions`` con herramientas: Groq, Gemini
  (endpoint OpenAI-compatible), OpenRouter, Ollama local, vLLM, etc. Solo cambian ``base_url``, ``model`` y la clave.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from sis_mlops.exceptions import LLMUnavailableError, SisMlopsError
from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]
    extra: dict[str, Any] | None = None  # datos del proveedor que hay que devolver tal cual (p. ej. Gemini)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMBackend(Protocol):
    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


class AnthropicBackend:
    def __init__(self, api_key: str | None, model: str, max_tokens: int, client: Any = None) -> None:
        if client is None:
            if not api_key:
                raise SisMlopsError("Falta ANTHROPIC_API_KEY (defínala en .env o como variable de entorno)")
            import anthropic

            client = anthropic.Anthropic(api_key=api_key)
        self.client, self.model, self.max_tokens = client, model, max_tokens

    @staticmethod
    def _convert(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m["text"]}] if m.get("text") else []
                blocks += [
                    {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]}
                    for c in m.get("tool_calls", [])
                ]
                out.append({"role": "assistant", "content": blocks})
            else:
                results = [
                    {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"]} for r in m["results"]
                ]
                out.append({"role": "user", "content": results})
        return out

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=tools,
            messages=self._convert(messages),
        )
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == "tool_use"]
        return LLMResponse(text, calls)


RETRY_STATUS = {429, 500, 502, 503, 504}  # saturación o error temporal del proveedor


class OpenAICompatBackend:
    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        model: str,
        max_tokens: int,
        http_client: Any = None,
        retries: int = 4,
        backoff_seconds: float = 3.0,
    ) -> None:
        self.retries, self.backoff = retries, backoff_seconds
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens = model, max_tokens
        self.headers = {"Authorization": f"Bearer {api_key or 'none'}", "Content-Type": "application/json"}
        self.http = http_client or httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0))

    @staticmethod
    def _convert(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": json.dumps(c["input"], ensure_ascii=False)},
                            **({"extra_content": c["extra"]} if c.get("extra") else {}),
                        }
                        for c in m["tool_calls"]
                    ]
                out.append(entry)
            else:
                out += [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in m["results"]]
        return out

    def _post_with_retries(self, payload: dict[str, Any]) -> httpx.Response:
        """POST con reintentos ante saturación (429/5xx) y ante tiempos agotados o fallos de red."""
        last = "sin respuesta"
        for attempt in range(self.retries + 1):
            try:
                response = self.http.post(self.url, headers=self.headers, json=payload)
            except httpx.TransportError as exc:  # incluye ReadTimeout, ConnectError, ConnectTimeout
                last = type(exc).__name__
            else:
                if response.status_code not in RETRY_STATUS:
                    return response
                last = f"HTTP {response.status_code}"
            if attempt == self.retries:
                break
            wait = self.backoff * (2**attempt)
            logger.warning("LLM: %s; reintento %d/%d en %.0f s", last, attempt + 1, self.retries, wait)
            time.sleep(wait)
        raise LLMUnavailableError(
            f"El modelo de lenguaje no está disponible ahora ({last}). Suele ser saturación temporal del "
            "proveedor: intente de nuevo en un minuto o cambie assistant.model en config.yaml."
        )

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._convert(system, messages),
            "tools": [
                {
                    "type": "function",
                    "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]},
                }
                for t in tools
            ],
        }
        response = self._post_with_retries(payload)
        if response.status_code >= 400:
            raise SisMlopsError(f"El proveedor LLM respondió {response.status_code}: {response.text[:300]}")
        message = response.json()["choices"][0]["message"]
        calls = []
        for index, call in enumerate(message.get("tool_calls") or []):
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append(
                ToolCall(
                    call.get("id") or f"call_{index}", call["function"]["name"], arguments, call.get("extra_content")
                )
            )
        return LLMResponse((message.get("content") or "").strip(), calls)
