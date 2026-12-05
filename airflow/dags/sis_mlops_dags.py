"""DAGs de orquestación: entrenamiento mensual y monitoreo semanal (llaman a la CLI de sis-mlops)."""

from __future__ import annotations

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

COMMON = {"owner": "mlops", "retries": 1}
START = pendulum.datetime(2025, 1, 1, tz="America/Lima")
CLI = "cd /app && python main.py"

with DAG("sis_mlops_training", schedule="0 3 5 * *", start_date=START, catchup=False, default_args=COMMON,
         tags=["sis", "training"]) as training:
    ingest = BashOperator(task_id="ingest", bash_command=f"{CLI} ingest")
    validate = BashOperator(task_id="validate", bash_command=f"{CLI} validate")
    train = BashOperator(task_id="pipeline", bash_command=f"{CLI} pipeline")
    ingest >> validate >> train

with DAG("sis_mlops_monitoring", schedule="0 6 * * 1", start_date=START, catchup=False, default_args=COMMON,
         tags=["sis", "monitoring"]) as monitoring:
    BashOperator(task_id="monitor", bash_command=f"{CLI} monitor")
