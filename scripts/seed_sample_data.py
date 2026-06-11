"""
RLS Sample Data Seeder — for local dev / smoke testing.

Inserts ~50 realistic PrimeKG-style edges (metformin, T2DM, AMPK, insulin pathway)
and indexes 10 evidence documents into ChromaDB, so /v1/answer returns valid: true
without running the full multi-hour ETL pipeline.

Run:
    .venv312/bin/python scripts/seed_sample_data.py
"""
from __future__ import annotations

import logging
import os
import sys
import pathlib
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Load .env
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from app.config import Config
from neo4j import GraphDatabase, basic_auth

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("seed")

# ---------------------------------------------------------------------------
# Sample PrimeKG-style edges (disease–drug–gene–protein relationships)
# Source: public knowledge from PrimeKG paper (Chandak et al., 2022)
# ---------------------------------------------------------------------------

SAMPLE_EDGES = [
    # Metformin drug-disease & mechanism
    ("metformin",          "treats",              "type_2_diabetes",             "2000-01-01", 0.98),
    ("metformin",          "activates",           "AMPK",                        "2001-06-15", 0.92),
    ("metformin",          "inhibits",            "mitochondrial_complex_I",     "2004-03-20", 0.87),
    ("metformin",          "reduces",             "hepatic_glucose_production",  "2002-09-10", 0.90),
    ("metformin",          "improves",            "insulin_sensitivity",         "1998-01-01", 0.95),
    ("metformin",          "decreases",           "gluconeogenesis",             "2003-05-01", 0.85),
    ("metformin",          "lowers",              "HBA1C",                       "1999-11-01", 0.96),
    ("metformin",          "associated_with",     "lactic_acidosis",             "1995-01-01", 0.60),
    ("metformin",          "contraindicated_in",  "renal_impairment",            "2000-01-01", 0.88),

    # AMPK pathway
    ("AMPK",               "inhibits",            "mTOR",                        "2005-06-15", 0.89),
    ("AMPK",               "activates",           "GLUT4",                       "2006-02-01", 0.84),
    ("AMPK",               "phosphorylates",      "ACC",                         "2004-08-01", 0.82),
    ("AMPK",               "inhibits",            "SREBP1C",                     "2007-03-01", 0.79),
    ("AMPK",               "reduces",             "lipid_synthesis",             "2007-03-01", 0.78),
    ("AMPK",               "key_regulator_of",    "energy_homeostasis",          "2003-01-01", 0.93),

    # Insulin pathway
    ("insulin",            "binds",               "insulin_receptor",            "1970-01-01", 0.99),
    ("insulin_receptor",   "activates",           "IRS1",                        "1985-01-01", 0.95),
    ("IRS1",               "activates",           "PI3K",                        "1990-01-01", 0.91),
    ("PI3K",               "activates",           "AKT",                         "1992-01-01", 0.93),
    ("AKT",                "phosphorylates",      "GLUT4",                       "1995-01-01", 0.88),
    ("GLUT4",              "mediates",            "glucose_uptake",              "1989-01-01", 0.94),
    ("insulin_resistance", "impairs",             "GLUT4_translocation",         "2001-01-01", 0.86),

    # Type 2 diabetes pathophysiology
    ("type_2_diabetes",    "characterized_by",    "insulin_resistance",          "1980-01-01", 0.97),
    ("type_2_diabetes",    "characterized_by",    "beta_cell_dysfunction",       "1985-01-01", 0.94),
    ("type_2_diabetes",    "associated_with",     "hyperglycemia",               "1980-01-01", 0.99),
    ("type_2_diabetes",    "risk_factor",         "obesity",                     "1990-01-01", 0.88),
    ("type_2_diabetes",    "complications",       "diabetic_nephropathy",        "1985-01-01", 0.85),
    ("type_2_diabetes",    "complications",       "diabetic_retinopathy",        "1985-01-01", 0.83),
    ("beta_cell_dysfunction", "leads_to",         "reduced_insulin_secretion",   "1995-01-01", 0.90),
    ("hyperglycemia",      "causes",              "oxidative_stress",            "2000-01-01", 0.82),

    # GLP-1 pathway (for comparative questions)
    ("GLP1",               "stimulates",          "insulin_secretion",           "1993-01-01", 0.91),
    ("GLP1",               "inhibits",            "glucagon_secretion",          "1993-01-01", 0.88),
    ("semaglutide",        "mimics",              "GLP1",                        "2012-01-01", 0.95),
    ("semaglutide",        "treats",              "type_2_diabetes",             "2017-01-01", 0.93),

    # SGLT2 inhibitors
    ("empagliflozin",      "inhibits",            "SGLT2",                       "2010-01-01", 0.94),
    ("SGLT2",              "mediates",            "renal_glucose_reabsorption",  "2000-01-01", 0.90),
    ("empagliflozin",      "treats",              "type_2_diabetes",             "2014-01-01", 0.92),
    ("empagliflozin",      "reduces",             "cardiovascular_mortality",    "2015-01-01", 0.85),

    # BioGRID-style PPI (protein-protein interactions)
    ("TP53",               "interacts_with",      "MDM2",                        "1992-01-01", 0.97),
    ("BRCA1",              "interacts_with",      "BARD1",                       "1996-01-01", 0.95),
    ("EGFR",               "activates",           "RAS",                         "1988-01-01", 0.91),
    ("RAS",                "activates",           "RAF",                         "1990-01-01", 0.89),
    ("RAF",                "phosphorylates",      "MEK",                         "1993-01-01", 0.88),
    ("MEK",                "phosphorylates",      "ERK",                         "1994-01-01", 0.90),
    ("TNF",                "activates",           "NFKB",                        "1991-01-01", 0.86),
    ("NFKB",               "promotes",            "inflammation",                "1991-01-01", 0.82),
    ("inflammation",       "worsens",             "insulin_resistance",          "2003-01-01", 0.79),
]

# ---------------------------------------------------------------------------
# Sample ChromaDB evidence documents
# ---------------------------------------------------------------------------

SAMPLE_DOCUMENTS = [
    "Metformin reduces hepatic glucose output via AMPK activation and inhibition of mitochondrial complex I. [TEMPORAL] First-line therapy since 1998 UKPDS trial. [CAUSAL] AMPK activation inhibits SREBP1c, reducing lipid synthesis.",
    "Type 2 diabetes is characterized by insulin resistance and progressive beta-cell dysfunction. [TEMPORAL] Prevalence has increased dramatically since the 1980s. [CAUSAL] Chronic hyperglycemia leads to oxidative stress and further beta-cell apoptosis.",
    "Metformin lowers HbA1c by 1-2% as monotherapy. The UK Prospective Diabetes Study (UKPDS, 1998) demonstrated cardiovascular benefit in overweight patients with T2DM.",
    "AMPK is a key cellular energy sensor. [CAUSAL] Metformin activates AMPK by increasing the AMP:ATP ratio following mitochondrial complex I inhibition. Activated AMPK phosphorylates ACC, reducing lipid synthesis.",
    "GLP-1 receptor agonists (e.g., semaglutide) mimic incretin hormones. [CAUSAL] GLP-1 stimulates glucose-dependent insulin secretion and inhibits glucagon, leading to lower fasting and postprandial glucose.",
    "SGLT2 inhibitors (e.g., empagliflozin) block renal glucose reabsorption. [TEMPORAL] Approved for T2DM in 2014, cardiovascular benefit shown in EMPA-REG OUTCOME trial (2015). [CAUSAL] Glycosuria reduces plasma glucose independent of insulin.",
    "Insulin resistance occurs when target tissues fail to respond normally to insulin. [CAUSAL] Impaired PI3K-AKT signaling reduces GLUT4 translocation, decreasing glucose uptake in skeletal muscle.",
    "Beta-cell dysfunction in T2DM involves progressive loss of insulin secretory capacity. [TEMPORAL] Loss accelerates over time, eventually requiring insulin therapy in many patients. [CAUSAL] Chronic glucolipotoxicity and ER stress contribute to beta-cell apoptosis.",
    "Metformin is contraindicated in patients with renal impairment (eGFR < 30 mL/min/1.73m²) due to risk of lactic acidosis from drug accumulation.",
    "ADA 2023 guidelines recommend metformin as first-line pharmacotherapy for T2DM absent contraindications. [TEMPORAL] GLP-1 agonists or SGLT2 inhibitors preferred when cardiovascular or renal benefit is needed.",
]


def seed_neo4j():
    log.info("Connecting to Neo4j at %s ...", Config.NEO4J_URI)
    driver = GraphDatabase.driver(
        Config.NEO4J_URI,
        auth=basic_auth(Config.NEO4J_USER, Config.NEO4J_PASSWORD)
    )
    driver.verify_connectivity()

    cypher = """
    MERGE (s:Entity {id: $source})
    MERGE (t:Entity {id: $target})
    MERGE (s)-[r:REL {type: $rel}]->(t)
    SET r.timestamp = $ts, r.confidence = toFloat($conf)
    """
    with driver.session() as sess:
        for source, rel, target, ts, conf in SAMPLE_EDGES:
            sess.run(cypher, source=source, target=target, rel=rel, ts=ts, conf=conf)

    # Verify
    with driver.session() as sess:
        count = sess.run("MATCH ()-[r:REL]->() RETURN count(r) AS n").single()["n"]

    driver.close()
    log.info("Neo4j: %d REL edges written (%d sample edges inserted)", count, len(SAMPLE_EDGES))
    return count


def seed_chromadb():
    import chromadb
    log.info("Connecting to ChromaDB at %s:%s ...", Config.CHROMA_HOST, Config.CHROMA_PORT)
    client = chromadb.HttpClient(host=Config.CHROMA_HOST, port=int(Config.CHROMA_PORT))
    collection = client.get_or_create_collection("rls_documents")

    from sentence_transformers import SentenceTransformer
    log.info("Loading sentence-transformers embedder...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = embedder.encode(SAMPLE_DOCUMENTS).tolist()
    ids = [f"doc_{i}" for i in range(len(SAMPLE_DOCUMENTS))]

    # Upsert so re-running doesn't duplicate
    collection.upsert(ids=ids, documents=SAMPLE_DOCUMENTS, embeddings=embeddings)
    log.info("ChromaDB: %d documents indexed into 'rls_documents'", len(SAMPLE_DOCUMENTS))
    return len(SAMPLE_DOCUMENTS)


if __name__ == "__main__":
    log.info("=== RLS Sample Data Seeder ===")
    neo4j_edges = seed_neo4j()
    chroma_docs = seed_chromadb()
    log.info("=== Done: %d Neo4j edges, %d ChromaDB docs ===", neo4j_edges, chroma_docs)
