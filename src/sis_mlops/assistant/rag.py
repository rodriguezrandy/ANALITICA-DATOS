"""RAG: carga de documentos, fragmentación, indexado TF-IDF y búsqueda por similitud coseno.

Se usa TF-IDF (scikit-learn) como representación: no descarga modelos ni requiere GPU, funciona bien con
texto normativo en español y el índice se guarda en un solo archivo. Para pasar a embeddings neuronales
basta sustituir ``RagIndex._vectorize`` (patrón Strategy) manteniendo ``build/search/save/load``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from sis_mlops.exceptions import SisMlopsError
from sis_mlops.logging_config import get_logger

logger = get_logger(__name__)
SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    position: int  # número de fragmento dentro del documento


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise SisMlopsError("Para leer PDF instale pypdf: pip install pypdf") from exc
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(corpus_dir: Path) -> list[tuple[str, str]]:
    """Devuelve ``(nombre_relativo, texto)`` de cada documento soportado, ordenados."""
    if not corpus_dir.exists():
        raise SisMlopsError(f"No existe la carpeta del corpus: {corpus_dir}")
    docs = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED and path.name.upper() != "LEEME.MD":
            text = read_document(path).strip()
            if text:
                docs.append((path.relative_to(corpus_dir).as_posix(), text))
    return docs


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Agrupa párrafos hasta ~``size`` caracteres; los fragmentos consecutivos comparten ``overlap``."""
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for original in paragraphs:
        paragraph = original
        while len(paragraph) > size:  # párrafo gigante: se corta por caracteres
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:size])
            paragraph = paragraph[size - overlap :]
        if len(current) + len(paragraph) + 1 <= size:
            current = f"{current} {paragraph}".strip()
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail} {paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


class RagIndex:
    """Índice vectorial en memoria con persistencia en disco."""

    def __init__(self, chunks: list[Chunk], vectorizer: TfidfVectorizer, matrix: Any) -> None:
        self.chunks = chunks
        self.vectorizer = vectorizer
        self.matrix = matrix

    @staticmethod
    def _new_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2), sublinear_tf=True)

    @classmethod
    def build(cls, corpus_dir: Path, chunk_chars: int = 900, overlap: int = 150) -> RagIndex:
        chunks = [
            Chunk(piece, source, i)
            for source, text in load_documents(corpus_dir)
            for i, piece in enumerate(chunk_text(text, chunk_chars, overlap))
        ]
        if not chunks:
            raise SisMlopsError(f"El corpus {corpus_dir} no tiene documentos .md/.txt/.pdf con texto")
        vectorizer = cls._new_vectorizer()
        matrix = vectorizer.fit_transform([c.text for c in chunks])
        logger.info("Índice RAG: %d fragmentos de %d documentos", len(chunks), len({c.source for c in chunks}))
        return cls(chunks, vectorizer, matrix)

    def search(self, query: str, k: int = 4, min_score: float = 0.05) -> list[dict[str, Any]]:
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [
            {"score": round(float(scores[i]), 3), "source": self.chunks[i].source, "text": self.chunks[i].text}
            for i in order
            if scores[i] >= min_score
        ]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "index.joblib"
        joblib.dump({"chunks": self.chunks, "vectorizer": self.vectorizer, "matrix": self.matrix}, path)
        return path

    @classmethod
    def load(cls, directory: Path) -> RagIndex:
        path = directory / "index.joblib"
        if not path.exists():
            raise SisMlopsError(f"No existe el índice {path}. Cree uno: python main.py rag-index")
        data = joblib.load(path)
        return cls(data["chunks"], data["vectorizer"], data["matrix"])

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})
