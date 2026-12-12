FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install -r requirements.txt && pip install --no-deps -e .
COPY config ./config
COPY docs ./docs
COPY main.py ./
RUN useradd -m app && mkdir -p datasets models reports experiments logs && chown -R app /app
USER app
EXPOSE 8010
# Por defecto sirve la API; el job de entrenamiento sobrescribe el comando
CMD ["python", "main.py", "serve", "--host", "0.0.0.0"]
