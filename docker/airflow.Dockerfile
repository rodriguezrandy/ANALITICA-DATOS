FROM apache/airflow:2.10.2-python3.12
USER root
COPY . /app
RUN chown -R airflow /app
USER airflow
WORKDIR /app
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir --no-deps -e .
ENV SIS_PROJECT_ROOT=/app
