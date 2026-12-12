"""Construcción del índice RAG, las herramientas y el agente a partir de la configuración."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sis_mlops.api.service import ModelService
from sis_mlops.assistant.agent import SisAgent
from sis_mlops.assistant.llm import AnthropicBackend, LLMBackend, OpenAICompatBackend
from sis_mlops.assistant.rag import RagIndex
from sis_mlops.assistant.tools import AssistantTools
from sis_mlops.exceptions import SisMlopsError
from sis_mlops.pipelines.steps import CUBE_FILE
from sis_mlops.settings import AppConfig, EnvSettings, ProjectPaths


def _resolve(paths: ProjectPaths, relative: str) -> Path:
    path = Path(relative)
    return path if path.is_absolute() else paths.root / path


def build_index(config: AppConfig, paths: ProjectPaths) -> RagIndex:
    cfg = config.assistant
    index = RagIndex.build(_resolve(paths, cfg.corpus_dir), cfg.chunk_chars, cfg.chunk_overlap)
    index.save(_resolve(paths, cfg.index_dir))
    return index


def load_or_build_index(config: AppConfig, paths: ProjectPaths) -> RagIndex:
    """Usa el índice guardado; si no existe lo construye desde el corpus."""
    try:
        return RagIndex.load(_resolve(paths, config.assistant.index_dir))
    except SisMlopsError:
        return build_index(config, paths)


def build_tools(config: AppConfig, paths: ProjectPaths, service: ModelService | None = None) -> AssistantTools:
    if service is None:
        service = ModelService(config, paths)
        service.load()
    cube_path = paths.raw / CUBE_FILE
    cube = pd.read_parquet(cube_path) if cube_path.exists() else None
    return AssistantTools(
        service, load_or_build_index(config, paths), config.assistant, config.data.columns.monthly_target, cube
    )


def build_backend(config: AppConfig, settings: EnvSettings) -> LLMBackend:
    cfg = config.assistant
    if cfg.provider == "anthropic":
        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        return AnthropicBackend(key, cfg.model, cfg.max_tokens)
    if not cfg.base_url:
        raise SisMlopsError("assistant.base_url es obligatorio con provider: openai_compatible")
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    return OpenAICompatBackend(cfg.base_url, key, cfg.model, cfg.max_tokens)


def build_agent(
    config: AppConfig, settings: EnvSettings, paths: ProjectPaths, service: ModelService | None = None
) -> SisAgent:
    return SisAgent(build_tools(config, paths, service), config.assistant, build_backend(config, settings))
