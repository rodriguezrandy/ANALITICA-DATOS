#!/usr/bin/env sh
# Verifica el despliegue en la VPS: contenedor sano y API respondiendo.
set -eu
URL="${1:-http://127.0.0.1:8010}"
docker ps --filter name=sis_mlops_api --format '{{.Names}} {{.Status}}'
curl -fsS "$URL/health" && echo
curl -fsS "$URL/model/info" -H "X-API-Key: ${API_KEY:-}" && echo
