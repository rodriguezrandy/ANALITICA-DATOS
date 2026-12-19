# Propuesta de producción: qué cubre el proyecto y dónde se ve

Este documento responde a los criterios de una propuesta real en producción. Para cada uno indica qué se
implementó, dónde está el código y cómo comprobarlo. También dice con honestidad qué queda fuera.

## Una sola pantalla: el centro de control
La API sirve dos páginas, sin añadir servicios ni dependencias:

- `/chat`: asistente para el usuario final (consulta histórica, pronóstico, optimización y documentos).
- `/ops`: centro de control con cinco pestañas: Flujo, Modelo, Gobierno de datos, Pruebas y salud, Auditoría.

En la VPS la API escucha solo en `127.0.0.1`, así que se abre con un túnel SSH:
`ssh -L 8011:127.0.0.1:8010 root@<vps>` y luego `http://127.0.0.1:8011/ops`.

Se eligió una página propia y no Streamlit porque no añade un contenedor, un puerto ni otra dependencia, y
reutiliza la misma API y su clave. MLflow queda como complemento opcional para comparar experimentos.

## Criterios
| Criterio | Qué se implementó | Dónde | Cómo comprobarlo |
|---|---|---|---|
| Reintento | Reintentos con espera creciente ante 429, 5xx, timeout y caída de red; tope de tiempo por llamada; modelo de respaldo; caché de respuestas repetidas | `assistant/llm.py`, `assistant/agent.py` | Pestaña Gobierno; pruebas `test_adaptador_*`, `test_respaldo_*` |
| Manejo de errores | Jerarquía de excepciones propias; errores de herramientas devueltos al agente como JSON y no como caída; la API traduce a 401, 422 y 503 con mensaje legible; la página nunca se queda colgada | `exceptions.py`, `api/main.py`, `assistant/tools.py` | `test_api_responde_503_legible_*` |
| Gobierno de datos | 11 reglas de validación que bloquean el pipeline; linaje (fuente, archivos, filas, columnas); diccionario de datos; detección de deriva (PSI y KS); registro champion/challenger con el motivo de cada decisión; auditoría de cada consulta al agente | `data/validation.py`, `monitoring/`, `persistence/model_registry.py`, `assistant/audit.py` | Pestañas Gobierno y Auditoría |
| Pruebas integrales | Suite de pruebas unitarias y de integración (pipeline completo, API, agente, centro de control) en cada push; pruebas de humo en vivo contra lo desplegado | `tests/`, `.github/workflows/`, `api/ops.py` | CI en verde; botón "Ejecutar pruebas" |
| Despliegue continuo | Lint, tipos y pruebas; si pasan, sincroniza a la VPS, entrena, reinicia la API y verifica que cargó el modelo | `.github/workflows/sis-mlops-deploy.yml`, `check_deploy.sh` | Pestaña Actions de GitHub |
| Observabilidad | Registros por etapa, informes JSON por etapa, tiempos por consulta | `reports/`, `api/ops.py` | Pestaña Flujo |

## Reglas de gobierno que conviene saber
- **Promoción de modelos:** un challenger solo pasa a champion si mejora el WAPE del champion actual. Cada
  decisión guarda su motivo en `registry.json`. Las versiones anteriores a este cambio no tienen motivo.
- **Validación:** una regla de severidad "error" detiene el pipeline. Las de severidad "aviso" se registran sin detener.
- **Auditoría:** `reports/audit/agent_queries.jsonl` guarda fecha, pregunta (hasta 300 caracteres), herramientas,
  tiempo y estado. No guarda claves. Las preguntas pueden contener datos del usuario: defina una política de
  retención antes de usarlo con usuarios reales.
- **Secretos:** las claves viven en `.env` y en los secretos de GitHub; nunca en el repositorio ni en la configuración.

## Límites conocidos
- **Streaming de respuestas:** el chat espera la respuesta completa. Con el tope de 20 s por llamada y 2 reintentos,
  el peor caso es de alrededor de un minuto, no de cinco. No hay respuesta parcial en pantalla.
- **MLflow:** el registro activo es el local. La conexión del entrenamiento al servidor MLflow de la VPS no está verificada.
- **Deriva:** se detecta y se informa, pero el reentrenamiento no se dispara solo; el DAG de Airflow queda como propuesta.
- **Autenticación:** una sola clave compartida (`API_KEY`), sin usuarios ni roles. Suficiente para una demo detrás de un túnel SSH,
  insuficiente para exponer la API a internet.
- **Pruebas de carga:** no se hicieron.
- **Historial del chat:** el agente no recuerda preguntas anteriores; cada pregunta es independiente.
