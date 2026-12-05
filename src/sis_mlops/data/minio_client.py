"""Adapter de MinIO (API S3). Envuelve el SDK ``minio`` detrás de una interfaz mínima.

La API S3 escucha en el puerto 9000 (la consola web usa el 9001).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sis_mlops.exceptions import DataSourceError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import EnvSettings

logger = get_logger(__name__)


@dataclass(frozen=True)
class RemoteObject:
    """Objeto almacenado en MinIO."""

    key: str
    size: int


class MinioStorage:
    """Adapter sobre el SDK de MinIO."""

    def __init__(self, endpoint: str, access_key: str, secret_key: str, secure: bool = False) -> None:
        from minio import Minio

        self.endpoint = endpoint
        self._client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)

    @classmethod
    def from_settings(cls, settings: EnvSettings) -> MinioStorage:
        return cls(
            settings.minio_endpoint,
            settings.minio_access_key.get_secret_value(),
            settings.minio_secret_key.get_secret_value(),
            settings.minio_secure,
        )

    def list_objects(self, bucket: str, prefix: str = "") -> list[RemoteObject]:
        try:
            return [
                RemoteObject(o.object_name, int(o.size or 0))
                for o in self._client.list_objects(bucket, prefix=prefix, recursive=True)
                if o.object_name and not o.object_name.endswith("/")
            ]
        except Exception as exc:
            raise DataSourceError(f"No se pudo listar s3://{bucket}/{prefix} en {self.endpoint}: {exc}") from exc

    def download(self, bucket: str, key: str, destination: Path) -> Path:
        """Descarga un objeto (si ya existe con el mismo tamaño se reutiliza)."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            stat = self._client.stat_object(bucket, key)
            if destination.exists() and destination.stat().st_size == stat.size:
                logger.info("Reutilizando descarga previa: %s", destination.name)
                return destination
            self._client.fget_object(bucket, key, str(destination))
        except Exception as exc:
            raise DataSourceError(f"No se pudo descargar s3://{bucket}/{key}: {exc}") from exc
        return destination

    def upload(self, bucket: str, key: str, path: Path) -> None:
        try:
            if not self._client.bucket_exists(bucket):
                self._client.make_bucket(bucket)
            self._client.fput_object(bucket, key, str(path))
        except Exception as exc:
            raise DataSourceError(f"No se pudo subir {path.name} a s3://{bucket}/{key}: {exc}") from exc
