from __future__ import annotations
import logging
import os
import sys
import tarfile
import pathlib
import requests
from datetime import datetime

from pyspark.sql.functions import col, lit
from pyspark.sql import SparkSession

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Config
from neo4j import GraphDatabase, basic_auth

logger = logging.getLogger(__name__)


class ETLPipeline:
    """
    ETL pipeline that downloads PrimeKG + BioGRID,
    processes them with Spark, and loads into Neo4j.

    MLflow tracks each run: edge counts, data sources, duration.
    """

    PRIMEKG_URL = "https://dataverse.harvard.edu/api/access/datafile/6180620"
    BIOGRID_URL = "https://thebiogrid.org/downloads/Archive/BIOGRID-ALL-Latest.tar.gz"

    def __init__(self):
        self.spark = (
            SparkSession.builder
            .master(Config.SPARK_MASTER)
            .appName("RLS_EvoKG_ETL_PublicKGs")
            .getOrCreate()
        )
        self.RAW = Config.RAW_DATA_PATH
        self.PROC = Config.PROCESSED_DATA_PATH
        os.makedirs(self.RAW, exist_ok=True)
        os.makedirs(self.PROC, exist_ok=True)

        self.driver = GraphDatabase.driver(
            Config.NEO4J_URI,
            auth=basic_auth(Config.NEO4J_USER, Config.NEO4J_PASSWORD)
        )
        self.driver.verify_connectivity()

    # ============================================================
    # Downloaders
    # ============================================================

    def download_primekg(self) -> str:
        dest = os.path.join(self.RAW, "primekg.csv")
        logger.info("Fetching PrimeKG from %s", self.PRIMEKG_URL)
        resp = requests.get(self.PRIMEKG_URL, stream=True, timeout=300)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        logger.info("PrimeKG saved → %s", dest)
        return dest

    def download_biogrid(self) -> str:
        dest = os.path.join(self.RAW, "biogrid_latest.tar.gz")
        logger.info("Fetching BioGRID from %s", self.BIOGRID_URL)
        resp = requests.get(self.BIOGRID_URL, stream=True, timeout=600)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        logger.info("BioGRID archive saved → %s", dest)
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(path=self.RAW)
        return self.RAW

    # ============================================================
    # Loaders
    # ============================================================

    def load_primekg(self):
        """PrimeKG CSV: x_id (source), relation, y_id (target)."""
        path = os.path.join(self.RAW, "primekg.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"PrimeKG CSV missing: {path}")
        df = (
            self.spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(path)
        )
        return df.select(
            col("x_id").alias("source"),
            col("relation").alias("rel"),
            col("y_id").alias("target"),
        )

    def load_biogrid(self):
        """BioGRID: protein-protein interaction tab files."""
        logger.info("Searching for BioGRID tab/tsv files in %s", self.RAW)
        files = [
            os.path.join(self.RAW, f)
            for f in os.listdir(self.RAW)
            if f.lower().endswith((".tab2.txt", ".tab", ".tsv"))
        ]
        if not files:
            raise FileNotFoundError("No BioGRID .tab/.tsv files after extraction")
        file_path = files[0]
        logger.info("Using BioGRID file: %s", file_path)
        df = (
            self.spark.read
            .option("header", True)
            .option("sep", "\t")
            .csv(file_path)
        )
        return df.select(
            col("Official Symbol Interactor A").alias("source"),
            col("Experimental System").alias("rel"),
            col("Official Symbol Interactor B").alias("target"),
        )

    # ============================================================
    # Neo4j Writer
    # ============================================================

    @staticmethod
    def _write_partition(partition):
        """Partition-wise Neo4j write (runs inside Spark executor)."""
        driver = GraphDatabase.driver(
            Config.NEO4J_URI,
            auth=basic_auth(Config.NEO4J_USER, Config.NEO4J_PASSWORD)
        )
        cypher = """
        MERGE (s:Entity {id: $source})
        MERGE (t:Entity {id: $target})
        MERGE (s)-[r:REL {type: $rel}]->(t)
        SET r.timestamp = $ts, r.confidence = toFloat($conf)
        """
        with driver.session() as sess:
            for row in partition:
                sess.run(cypher, source=row.source, target=row.target,
                         rel=row.rel, ts=row.ts, conf=row.conf)
        driver.close()

    # ============================================================
    # Main ETL with MLflow tracking
    # ============================================================

    def run(self):
        """
        Run the full ETL pipeline and track the run in MLflow.

        Metrics logged to MLflow:
          - primekg_rows: edges loaded from PrimeKG
          - biogrid_rows: edges loaded from BioGRID (0 if unavailable)
          - total_edges: combined edges written to Neo4j
          - duration_seconds: total pipeline wall time
        """
        run_start = datetime.utcnow()
        logger.info("=== RLS ETL: PrimeKG + BioGRID Ingestion Starting ===")

        # MLflow tracking — graceful if server unavailable
        mlflow_run = None
        try:
            import mlflow
            mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment("rls_kg_ingestion")
            mlflow_run = mlflow.start_run(
                run_name=f"etl_{run_start.strftime('%Y%m%d_%H%M%S')}"
            )
            mlflow.set_tags({
                "pipeline": "PrimeKG+BioGRID",
                "env": Config.RLS_ENV,
                "neo4j_uri": Config.NEO4J_URI,
            })
        except Exception as e:
            logger.warning("MLflow tracking unavailable (%s) — continuing without tracking", e)

        primekg_count = 0
        biogrid_count = 0

        try:
            # --- PrimeKG ---
            logger.info("[1] Downloading PrimeKG...")
            self.download_primekg()
            logger.info("[2] Loading PrimeKG...")
            pk = self.load_primekg()
            pk = pk.withColumn("conf", lit(1.0))
            pk = pk.withColumn("ts", lit(run_start.isoformat()))
            primekg_count = pk.count()
            logger.info("PrimeKG: %d edges loaded", primekg_count)

            # --- BioGRID ---
            bg = None
            logger.info("[3] Downloading BioGRID...")
            try:
                self.download_biogrid()
                logger.info("[4] Loading BioGRID...")
                bg = self.load_biogrid()
                bg = bg.withColumn("conf", lit(1.0))
                bg = bg.withColumn("ts", lit(run_start.isoformat()))
                biogrid_count = bg.count()
                logger.info("BioGRID: %d edges loaded", biogrid_count)
            except Exception as e:
                logger.warning("BioGRID load failed: %s — continuing with PrimeKG only", e)

            # --- Combine ---
            logger.info("[5] Combining knowledge graphs...")
            all_edges = pk.unionByName(bg, allowMissingColumns=True) if bg is not None else pk
            total_edges = primekg_count + biogrid_count

            # --- Write to Neo4j ---
            logger.info("[6] Writing %d edges to Neo4j...", total_edges)
            all_edges.foreachPartition(self._write_partition)

            # --- Done marker ---
            done_file = os.path.join(self.PROC, "kg_ingestion_done.txt")
            duration = (datetime.utcnow() - run_start).total_seconds()
            with open(done_file, "w") as f:
                f.write(
                    f"Completed at {datetime.utcnow().isoformat()}\n"
                    f"PrimeKG edges: {primekg_count}\n"
                    f"BioGRID edges: {biogrid_count}\n"
                    f"Total: {total_edges}\n"
                    f"Duration: {duration:.1f}s\n"
                )

            # --- MLflow metrics ---
            if mlflow_run:
                import mlflow
                mlflow.log_metrics({
                    "primekg_rows": primekg_count,
                    "biogrid_rows": biogrid_count,
                    "total_edges": total_edges,
                    "duration_seconds": duration,
                })
                mlflow.log_artifact(done_file)
                mlflow.end_run(status="FINISHED")

            logger.info("=== RLS ETL Completed: %d edges in %.1fs ===", total_edges, duration)

        except Exception as e:
            logger.error("RLS ETL failed: %s", e, exc_info=True)
            if mlflow_run:
                import mlflow
                mlflow.end_run(status="FAILED")
            raise


if __name__ == "__main__":
    ETLPipeline().run()
