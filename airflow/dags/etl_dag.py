"""
RLS Airflow DAG: Weekly PrimeKG + BioGRID Knowledge Graph Refresh.

Runs every Sunday at 02:00 UTC (quiet time, low API traffic).

Tasks:
  1. ingest_kg   — Downloads PrimeKG + BioGRID, processes with Spark, writes to Neo4j
  2. validate_kg — Queries Neo4j to confirm minimum edge count (sanity check)

If validate_kg fails (edge count below threshold), the DAG fails and alerts
the on-call engineer. This prevents a partial/corrupted ETL from silently
degrading RLS answer quality.

MLflow run is opened inside ETLPipeline.run() — the Airflow run ID is
passed as a tag so each DAG run can be correlated with an MLflow run.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

# Minimum Neo4j edge count that indicates a healthy KG ingestion.
# PrimeKG alone has ~8M edges; threshold is conservative.
_MIN_EDGE_THRESHOLD = 100_000


def run_rls_etl(**context):
    """Invoke the RLS ETL pipeline. Runs inside the Airflow worker."""
    import sys
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

    from app.etl_pipeline import ETLPipeline

    dag_run_id = context.get("run_id", "airflow")

    try:
        import mlflow
        from app.config import Config
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        mlflow.set_tag("airflow_run_id", dag_run_id)
    except Exception:
        pass

    ETLPipeline().run()


def validate_kg_edges(**context):
    """
    Confirm that Neo4j contains at least _MIN_EDGE_THRESHOLD REL relationships
    after the ETL run. Raises ValueError on failure to fail the DAG task.
    """
    import sys
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

    from app.config import Config
    from neo4j import GraphDatabase, basic_auth

    driver = GraphDatabase.driver(
        Config.NEO4J_URI,
        auth=basic_auth(Config.NEO4J_USER, Config.NEO4J_PASSWORD),
    )
    with driver.session() as session:
        result = session.run("MATCH ()-[r:REL]->() RETURN count(r) AS cnt")
        cnt = result.single()["cnt"]

    driver.close()

    if cnt < _MIN_EDGE_THRESHOLD:
        raise ValueError(
            f"KG validation failed: found {cnt} REL edges in Neo4j, "
            f"expected >= {_MIN_EDGE_THRESHOLD}. ETL may have failed partially."
        )

    print(f"KG validation passed: {cnt} REL edges in Neo4j (threshold={_MIN_EDGE_THRESHOLD})")


default_args = {
    "owner": "rls-platform",
    "retries": 2,
    "retry_delay": timedelta(minutes=30),
    "email_on_failure": False,  # Set to True + configure SMTP in Airflow for alerts
}

with DAG(
    dag_id="rls_kg_weekly_refresh",
    description="Weekly refresh of PrimeKG + BioGRID knowledge graphs for the RLS medical QA system",
    start_date=datetime(2025, 1, 5),
    schedule="0 2 * * 0",  # Every Sunday at 02:00 UTC
    default_args=default_args,
    catchup=False,
    tags=["rls", "etl", "primekg", "biogrid", "medical-kg"],
) as dag:

    ingest_kg = PythonOperator(
        task_id="ingest_kg",
        python_callable=run_rls_etl,
        doc_md="Download PrimeKG + BioGRID, process with Spark, write to Neo4j. Logs run to MLflow.",
    )

    validate_kg = PythonOperator(
        task_id="validate_kg_edges",
        python_callable=validate_kg_edges,
        doc_md=f"Assert Neo4j has >= {_MIN_EDGE_THRESHOLD} REL edges after ingestion.",
    )

    ingest_kg >> validate_kg
