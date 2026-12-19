"""Registro de modelos champion/challenger: local (``models/registry``) + MLflow (opcional).

Regla de gobierno: un challenger solo se promueve a champion si mejora la métrica principal
(``evaluation.promotion_tolerance``). El registro local es la fuente de verdad que lee la API;
MLflow guarda además el historial de experimentos y las versiones del modelo.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sis_mlops.exceptions import ModelNotFoundError, SisMlopsError
from sis_mlops.logging_config import get_logger
from sis_mlops.settings import AppConfig, EnvSettings
from sis_mlops.training.evaluator import is_better

logger = get_logger(__name__)

REGISTRY_FILE = "registry.json"


@dataclass
class RegistrationResult:
    """Resultado de registrar una versión."""

    version: int
    promoted: bool
    reason: str
    mlflow_version: str | None = None


# =============================================================================
# Registro local
# =============================================================================
class LocalModelRegistry:
    """Versiones ``v0001``, ``v0002``... con ``registry.json`` como índice."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.index_path = root / REGISTRY_FILE

    # -- índice ----------------------------------------------------------------
    def _read(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"champion": None, "versions": []}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _write(self, index: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    @staticmethod
    def version_dir_name(version: int) -> str:
        return f"v{version:04d}"

    # -- operaciones -------------------------------------------------------------
    def list_versions(self) -> list[dict[str, Any]]:
        index = self._read()
        return [{**v, "is_champion": v["version"] == index["champion"]} for v in index["versions"]]

    @property
    def champion_version(self) -> int | None:
        return self._read()["champion"]

    def champion_dir(self) -> Path:
        version = self.champion_version
        if version is None:
            raise ModelNotFoundError("No hay un modelo champion. Entrene y registre: python main.py pipeline")
        return self.root / self.version_dir_name(version)

    def register(
        self, source: Path, metrics: dict[str, float], primary: str, tolerance: float = 0.0
    ) -> RegistrationResult:
        """Copia el modelo como nueva versión y decide si pasa a champion."""
        index = self._read()
        version = max((v["version"] for v in index["versions"]), default=0) + 1
        target = self.root / self.version_dir_name(version)
        if target.exists():
            raise SisMlopsError(f"La versión {target.name} ya existe en el registro")
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("registry"))  # no copiarse a sí mismo

        champion = next((v for v in index["versions"] if v["version"] == index["champion"]), None)
        if champion is None:
            promoted, reason = True, "primer modelo: se promueve a champion"
        elif is_better(primary, metrics[primary], champion["metrics"][primary], tolerance):
            promoted = True
            reason = (
                f"mejora {primary}: {metrics[primary]:.4f} < champion v{champion['version']} "
                f"({champion['metrics'][primary]:.4f})"
            )
            if primary == "r2":
                reason = f"mejora r2: {metrics[primary]:.4f} > champion ({champion['metrics'][primary]:.4f})"
        else:
            promoted = False
            reason = (
                f"no mejora al champion v{champion['version']} "
                f"({primary}: {metrics[primary]:.4f} vs {champion['metrics'][primary]:.4f})"
            )

        index["versions"].append(
            {
                "version": version,
                "path": target.name,
                "metrics": metrics,
                "primary_metric": primary,
                "created_at": datetime.now(UTC).isoformat(),
                "stage": "champion" if promoted else "challenger",
                "reason": reason,  # trazabilidad: por qué se promovió o se rechazó
            }
        )
        if promoted:
            index["champion"] = version
            for v in index["versions"]:
                if v["version"] != version and v["stage"] == "champion":
                    v["stage"] = "archived"
        self._write(index)
        logger.info("Registrada %s: %s", target.name, reason)
        return RegistrationResult(version, promoted, reason)

    def promote(self, version: int) -> None:
        """Promoción manual de una versión existente."""
        index = self._read()
        if not any(v["version"] == version for v in index["versions"]):
            raise ModelNotFoundError(
                f"No existe la versión {version}. Versiones: {[v['version'] for v in index['versions']]}"
            )
        for v in index["versions"]:
            v["stage"] = (
                "champion" if v["version"] == version else ("archived" if v["stage"] == "champion" else v["stage"])
            )
        index["champion"] = version
        self._write(index)
        logger.info("Versión %d promovida a champion", version)


# =============================================================================
# Adapter MLflow
# =============================================================================
class MLflowModelRegistry:
    """Adapter de MLflow: experimento, métricas, artefactos y registro de versiones con alias ``champion``."""

    def __init__(self, config: AppConfig, settings: EnvSettings) -> None:
        self.config = config
        self.settings = settings

    def _configure(self) -> Any:
        import mlflow

        # Los artefactos viven en MinIO (s3://mlflow-artifacts): el cliente necesita el endpoint y las claves.
        scheme = "https" if self.settings.minio_secure else "http"
        os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", f"{scheme}://{self.settings.minio_endpoint}")
        os.environ.setdefault("AWS_ACCESS_KEY_ID", self.settings.minio_access_key.get_secret_value())
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY", self.settings.minio_secret_key.get_secret_value())
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
        mlflow.set_experiment(self.config.mlflow.experiment_name)
        return mlflow

    def log_and_register(
        self, bundle_dir: Path, metadata: dict[str, Any], promoted: bool, reports_dir: Path | None = None
    ) -> str | None:
        """Registra la corrida. Devuelve la versión en MLflow. Si ``required`` es falso, un fallo solo advierte."""
        cfg = self.config.mlflow
        try:
            from mlflow import MlflowClient
            from mlflow.pyfunc import log_model

            from sis_mlops.persistence.mlflow_pyfunc import SisForecastPyfunc

            mlflow = self._configure()
            with mlflow.start_run(run_name=f"{metadata['algorithm']}-{metadata['history_end']}") as run:
                mlflow.log_params({k: v for k, v in metadata["params"].items() if not isinstance(v, dict | list)})
                mlflow.log_param("best_n_estimators", metadata["best_n_estimators"])
                mlflow.log_param("target_transform", metadata["target_transform"])
                mlflow.log_metrics({f"test_{k}": v for k, v in metadata["metrics"].items() if not math.isnan(v)})
                mlflow.log_metrics(
                    {
                        f"baseline_{name}_{k}": v
                        for name, m in metadata["baselines"].items()
                        for k, v in m.items()
                        if not math.isnan(v)
                    }
                )
                mlflow.set_tags(
                    {
                        "algorithm": metadata["algorithm"],
                        "package_version": metadata["package_version"],
                        "beats_baselines": str(metadata["beats_baselines"]),
                        "git_sha": os.environ.get("CI_COMMIT_SHA", "local"),
                    }
                )
                if reports_dir is not None and reports_dir.exists():
                    mlflow.log_artifacts(str(reports_dir), artifact_path="reports")
                info = log_model(
                    artifact_path="model",
                    python_model=SisForecastPyfunc(),
                    artifacts={"bundle": str(bundle_dir / "model.joblib")},
                    registered_model_name=cfg.registered_model_name,
                    extra_pip_requirements=["xgboost", "scikit-learn", "pandas", "joblib"],
                )
            client = MlflowClient()
            versions = client.search_model_versions(f"name='{cfg.registered_model_name}'")
            version = str(max(int(v.version) for v in versions)) if versions else None
            if promoted and version is not None:
                client.set_registered_model_alias(cfg.registered_model_name, cfg.champion_alias, version)
            logger.info(
                "MLflow: run %s, versión %s (alias %s: %s)", run.info.run_id, version, cfg.champion_alias, promoted
            )
            del info
            return version
        except Exception as exc:
            if cfg.required:
                raise SisMlopsError(f"MLflow es obligatorio (mlflow.required=true) y falló: {exc}") from exc
            logger.warning("MLflow no disponible (%s). Se continúa solo con el registro local.", exc)
            return None


# =============================================================================
# Fachada
# =============================================================================
class ModelRegistryService:
    """Facade: registro local + MLflow + (opcional) copia de artefactos a MinIO."""

    def __init__(self, config: AppConfig, settings: EnvSettings, models_dir: Path) -> None:
        self.config = config
        self.settings = settings
        self.local = LocalModelRegistry(models_dir / "registry")

    def register(
        self, bundle_dir: Path, metadata: dict[str, Any], reports_dir: Path | None = None
    ) -> RegistrationResult:
        primary = metadata["primary_metric"]
        result = self.local.register(
            bundle_dir, metadata["metrics"], primary, self.config.evaluation.promotion_tolerance
        )
        if self.config.mlflow.enabled:
            result.mlflow_version = MLflowModelRegistry(self.config, self.settings).log_and_register(
                bundle_dir, metadata, result.promoted, reports_dir
            )
        if self.config.artifacts.upload_to_minio:
            self._upload(bundle_dir, result.version)
        return result

    def _upload(self, bundle_dir: Path, version: int) -> None:
        from sis_mlops.data.minio_client import MinioStorage

        storage = MinioStorage.from_settings(self.settings)
        art = self.config.artifacts
        for file in sorted(bundle_dir.glob("*")):
            if file.is_file():
                storage.upload(art.bucket, f"{art.prefix}v{version:04d}/{file.name}", file)
        logger.info("Artefactos subidos a s3://%s/%sv%04d/", art.bucket, art.prefix, version)
