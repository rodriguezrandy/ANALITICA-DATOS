# Arquitectura y decisiones

## Problema
Pronosticar atenciones mensuales del SIS por serie (región × nivel_eess), horizonte multi-mes recursivo.
Fuente: 14 zip `OPENDATA_DS_01_<año>_<sem>_ATENCIONES` (2017–2025) en MinIO `brayan/Clase_28_11/`.

## Patrones
Pipeline (pasos encadenados sobre `PipelineContext`), Strategy (XGBoost/Random Forest), Factory
(`ModelFactory`), Repository (`LocalParquetRepository`/`MinioParquetRepository`), Adapter (MLflow),
Facade (CLI/API), Configuración tipada (Pydantic `extra="forbid"` + `.env` para secretos).

## Decisiones clave
- **Sin fuga**: `lag_k = y(t-h-k+1)`; partición temporal train/val/test; CV de ventana expansiva en Optuna.
- **Métrica principal WAPE**, comparada contra baselines naive y seasonal naive.
- **Ingesta por bloques** con proyección de columnas y pre-agregación mensual (CSV de ~630 MB por semestre).
- **Registro**: `models/registry/vNNNN` + `registry.json`; un challenger solo pasa a champion si mejora la métrica.
  MLflow opcional (`mlflow.required: false`); el cliente debe coincidir con la versión del servidor.
- **VPS**: ya hay MLflow (:5000) y MinIO (:9000); el compose no los duplica y los alcanza vía `host.docker.internal`.
- **Monitoreo**: drift PSI + KS y degradación del champion; `monitor` puede disparar reentrenamiento.

## Limitaciones conocidas
- Validado con datos sintéticos (40 tests). No probado todavía contra el MinIO/VPS reales.
- Meses incompletos al final de la serie se descartan por regla (`incomplete_month_ratio`).
