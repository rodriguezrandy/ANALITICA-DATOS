# sis-mlops

Pronóstico mensual de **atenciones del SIS (Perú)** por región × nivel de establecimiento.
Monolito modular (`src/sis_mlops`), CLI con Typer, XGBoost/Random Forest + Optuna, registro
champion/challenger, API FastAPI, monitoreo de drift y despliegue por CI/CD hacia la VPS.

## Flujo de trabajo (producción)

```
VS Code -> git push (main) -> CI: ruff + mypy + pytest -> SSH a la VPS -> docker compose
        -> job "trainer" (python main.py pipeline) lee MinIO brayan/Clase_28_11/ -> registra modelo
        -> reinicia la API -> check_deploy.sh
```

## Inicio rápido (local, datos sintéticos)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt; pip install --no-deps -e .
python main.py seed                 # datos sintéticos con el esquema real
python main.py pipeline --eda       # ingest -> ... -> register
python main.py predict --horizon 3
python main.py serve                # API en http://127.0.0.1:8010/docs
pytest -q
```

## Datos reales (MinIO)

1. `copy .env.example .env` y complete `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` (no se versiona).
2. `$env:SIS_DATA_SOURCE="minio"; python main.py inspect-source` (revisa el esquema).
3. Primera corrida corta: ponga `data.ingestion.max_files: 1` en `config/config.yaml`, luego `python main.py pipeline`.
   Cada zip pesa ~630 MB de CSV: la ingesta lee por bloques, proyecta columnas y agrega por mes.

## Secretos del CI (GitHub: Settings > Secrets and variables > Actions)

`VPS_HOST`, `VPS_USER`, `VPS_PATH`, `VPS_SSH_KEY`. En la VPS, un `.env` junto al compose con
`MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `API_KEY`. El repositorio es público: nunca subir `.env`.

## Asistente (RAG + agente)

`python main.py serve` y abrir `http://127.0.0.1:8010/chat`: chat con gráficos que consulta el histórico,
pronostica, optimiza la asignación de profesionales y busca en los documentos de `docs/`. El LLM se configura en
`config/config.yaml` (`assistant.provider`) y la clave va en `.env`. Ver `docs/ASISTENTE_LLM.md`.

## Comandos

`seed, inspect-source, ingest, validate, eda, preprocess, features, optimize, train, evaluate,
register, models, promote, predict, monitor, pipeline, serve, info` (`python main.py --help`).

Arquitectura y decisiones: [docs/PROMPT_Y_ARQUITECTURA.md](docs/PROMPT_Y_ARQUITECTURA.md).
