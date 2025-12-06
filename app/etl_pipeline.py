from __future__ import annotations
import os
import sys
import io
import tarfile
import pathlib
import requests
from datetime import datetime

from pyspark.sql.functions import col, lit
from pyspark.sql import SparkSession

# --- ensure project root is on sys.path ---
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Config
from neo4j import GraphDatabase, basic_auth


class ETLPipeline:
    """
    ETL pipeline that downloads PrimeKG + BioGRID,
    processes them with Spark, and loads into Neo4j.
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
    # Downloader utilities
    # ============================================================

    def download_primekg(self) -> str:
        dest = os.path.join(self.RAW, "primekg.csv")
        print(f"[Download] Fetching PrimeKG from {self.PRIMEKG_URL} ...")

        resp = requests.get(self.PRIMEKG_URL, stream=True)
        resp.raise_for_status()

        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print(f"[Download] Saved → {dest}")
        return dest

    def download_biogrid(self) -> str:
        dest = os.path.join(self.RAW, "biogrid_latest.tar.gz")
        print(f"[Download] Fetching BioGRID from {self.BIOGRID_URL} ...")

        resp = requests.get(self.BIOGRID_URL, stream=True)
        resp.raise_for_status()

        # Save tar.gz to disk
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        print(f"[Download] Saved → {dest}")

        # Extract in RAW directory
        print("[Extract] Extracting BioGRID archive...")
        with tarfile.open(dest, "r:gz") as tar:
            tar.extractall(path=self.RAW)

        return self.RAW

    # ============================================================
    # Loaders
    # ============================================================

    def load_primekg(self):
        """
        PrimeKG CSV contains columns: relation, x_id, y_id, etc.
        Spark schema from real dataset:
        relation, x_id, x_name, x_type, ..., y_id, y_name, y_type, ...
        """
        path = os.path.join(self.RAW, "primekg.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"PrimeKG CSV missing: {path}")

        df = (
            self.spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(path)
        )

        # Standardize the output schema for KG edges
        return df.select(
            col("x_id").alias("source"),
            col("relation").alias("rel"),
            col("y_id").alias("target")
        )

    def load_biogrid(self):
        """
        BioGRID is a tar.gz with many tab files.
        We select the first .tab/.tsv that includes protein interaction data.
        """
        print("[Load] Searching for BioGRID tab/tsv files...")

        files = [
            os.path.join(self.RAW, f)
            for f in os.listdir(self.RAW)
            if f.lower().endswith((".tab2.txt", ".tab", ".tsv"))
        ]

        if not files:
            raise FileNotFoundError("No BioGRID .tab / .tsv files found after extraction")

        file_path = files[0]
        print(f"[Load] Using BioGRID: {file_path}")

        df = (
            self.spark.read
            .option("header", True)
            .option("sep", "\t")
            .csv(file_path)
        )

        # Standardize schema
        return df.select(
            col("Official Symbol Interactor A").alias("source"),
            col("Experimental System").alias("rel"),
            col("Official Symbol Interactor B").alias("target")
        )

    # ============================================================
    # Helpers
    # ============================================================

    @staticmethod
    def confidence() -> float:
        return 1.0

    # ============================================================
    # Main ETL
    # ============================================================

    def run(self):
        print("\n=== RLS ETL: Public KG Ingestion Starting ===")

        # ---------------- PrimeKG ----------------
        print("[1] Downloading PrimeKG...")
        self.download_primekg()

        print("[2] Loading PrimeKG...")
        pk = self.load_primekg()
        pk = pk.withColumn("conf", lit(self.confidence()))
        pk = pk.withColumn("ts", lit(datetime.utcnow().isoformat()))

        # ---------------- BioGRID ----------------
        print("[3] Downloading BioGRID...")
        try:
            self.download_biogrid()
            print("[4] Loading BioGRID...")
            bg = self.load_biogrid()
            bg = bg.withColumn("conf", lit(self.confidence()))
            bg = bg.withColumn("ts", lit(datetime.utcnow().isoformat()))
        except Exception as e:
            print(f"[BioGRID Warning] {e}")
            bg = None

        # ---------------- Combine ----------------
        print("[5] Combining KGs...")
        if bg is not None:
            all_edges = pk.unionByName(bg, allowMissingColumns=True)
        else:
            all_edges = pk

        # ---------------- Neo4j Write ----------------
        print("[6] Writing to Neo4j...")

        def write_part(partition):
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
                    sess.run(
                        cypher,
                        source=row.source,
                        target=row.target,
                        rel=row.rel,
                        ts=row.ts,
                        conf=row.conf
                    )
            driver.close()

        all_edges.foreachPartition(write_part)

        # ---------------- Done marker ----------------
        done_file = os.path.join(self.PROC, "kg_ingestion_done.txt")
        with open(done_file, "w") as f:
            f.write(f"Completed KG ingestion at {datetime.utcnow().isoformat()}\n")

        print("\n=== RLS ETL Completed ===\n")


if __name__ == "__main__":
    ETLPipeline().run()
