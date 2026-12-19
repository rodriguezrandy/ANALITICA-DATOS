"""Registro de auditoría de las consultas al agente (gobierno y trazabilidad).

Cada pregunta deja una línea JSON: cuándo, qué se preguntó, qué herramientas se usaron, cuánto tardó y si falló.
No se guardan claves ni cabeceras. Las preguntas pueden contener datos del usuario: defina una política de retención.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)
MAX_QUESTION_CHARS = 300


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def record(self, **fields: Any) -> None:
        entry = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
        if isinstance(entry.get("question"), str):
            entry["question"] = entry["question"][:MAX_QUESTION_CHARS]
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:  # la auditoría nunca debe tumbar una respuesta
            logger.warning("No se pudo escribir la auditoría: %s", exc)

    def tail(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines()[-limit:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows[::-1]
