#!/usr/bin/env sh
# Verifica el despliegue en la VPS: contenedor arriba y API respondiendo (con reintentos).
set -eu
URL="${1:-http://127.0.0.1:8010}"
TRIES="${2:-30}"

docker ps --filter name=sis_mlops_api --format '{{.Names}} {{.Status}}'

i=1
until curl -fsS "$URL/health" 2>/dev/null | grep -q '"model_loaded":true'; do
  if [ "$i" -ge "$TRIES" ]; then
    echo "La API no cargo el modelo tras $TRIES intentos" >&2
    docker logs --tail 40 sis_mlops_api >&2 || true
    exit 1
  fi
  i=$((i + 1))
  sleep 3
done

curl -fsS "$URL/health" && echo
curl -fsS "$URL/model/info" && echo
