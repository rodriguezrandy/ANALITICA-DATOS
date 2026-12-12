# Flujo CI/CD y MLOps de sis-mlops

Pronóstico mensual de atenciones del SIS (Perú) por región × nivel de establecimiento.
Todo el camino, desde el código hasta la API, se ejecuta automáticamente con cada `git push` a `main`.

## 1. Flujo de despliegue (orquestación)

```mermaid
flowchart LR
    A[VS Code<br/>código + tests] -->|git push main| B[GitHub]
    B --> C{GitHub Actions}
    C --> D[quality<br/>ruff · mypy · 40 tests]
    D -->|verde| E[deploy]
    E -->|SSH + rsync| F[VPS Contabo]
    F --> G[docker compose build]
    G --> H[trainer<br/>pipeline de entrenamiento]
    H --> I[(volúmenes<br/>modelos · datos)]
    I --> J[API FastAPI :8010]
    J --> K[check_deploy.sh<br/>espera model_loaded=true]
```

## 2. Pipeline de entrenamiento (dentro del contenedor `trainer`)

```mermaid
flowchart LR
    M[(MinIO<br/>bucket brayan<br/>zips 2017-2025)] --> I1[ingest<br/>lectura por bloques<br/>+ agregación mensual]
    I1 --> V[validate<br/>11 reglas de calidad]
    V --> P[preprocess<br/>normaliza · completa meses<br/>recorta outliers]
    P --> F[features<br/>lags 1,2,3,6,12<br/>sin fuga de información]
    F --> T[train<br/>XGBoost · partición temporal]
    T --> E[evaluate<br/>WAPE vs baselines]
    E --> R{register}
    R -->|mejora| CH[champion]
    R -->|no mejora| CL[challenger]
    R -.-> ML[MLflow<br/>opcional]
```

## 3. Arquitectura en la VPS

| Componente | Rol | Puerto |
|---|---|---|
| MinIO | Datos crudos (14 zips con CSV) | 9000 |
| MLflow (existente) | Tracking de experimentos | 5000 (solo 127.0.0.1) |
| `sis_mlops_trainer` | Job de entrenamiento (perfil `train`) | — |
| `sis_mlops_api` | API FastAPI: `/health`, `/model/info`, `/predict` | 8010 (solo 127.0.0.1) |

## 4. Decisiones de diseño

- **Sin fuga de información:** `lag_k = y(t-h-k+1)`; partición temporal train/validación/prueba.
- **Métrica WAPE** comparada contra baselines `naive` y `seasonal_naive`.
- **Champion/challenger:** un modelo nuevo solo pasa a producción si mejora al actual.
- **Ingesta por bloques:** ~43 millones de filas se reducen a miles de filas mensuales sin agotar memoria.
- **Secretos fuera del repositorio:** credenciales en secretos de GitHub y en `.env` de la VPS.
- **Servicios opcionales no bloquean:** si MLflow cae, se sigue con el registro local.

## 5. Problemas resueltos durante el despliegue

| Síntoma | Causa | Solución |
|---|---|---|
| Validación falló (12 < 24 meses) | Un solo zip = un año | `max_files: 8` |
| `Connection reset` en check | Se consultó la API antes de arrancar | Reintentos en `check_deploy.sh` |
| `model_loaded: false` | La API no montaba `sis_datasets` | Volumen compartido de solo lectura |
| 4 min perdidos en MLflow | Reintentos a un host inalcanzable | Red interna + 1 reintento |

## 6. Cómo operarlo

```
git push                              # entrena y despliega
curl http://127.0.0.1:8010/health     # estado de la API (en la VPS)
python main.py pipeline --eda         # entrenamiento local
python main.py monitor                # drift y degradación
```
