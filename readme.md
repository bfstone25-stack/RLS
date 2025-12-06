# RLS-EvoKG Project Scaffold

This project scaffold sets up a baseline biomedical Knowledge Graph ingestion + processing pipeline, using public resources, containerized via Docker + Docker Compose.

## 🚀 What you get

- A **PrimeKG** + **BioGRID** based Knowledge Graph (KG), ingested into **Neo4j** (bolt endpoint at `neo4j://localhost:7687`)  
- A **Spark-based ETL pipeline** (in `app/etl_pipeline.py`) that downloads the public KGs, processes them, and loads them into Neo4j  
- Persistent storage: raw data and processed data under `/data/`, Neo4j data under a Docker volume  
- Easy local launch with `docker-compose up`  

## 📥 Requirements

- Docker & Docker Compose (version 3.8 or newer)  
- On host: set environment variables (or edit `.env`):

```text
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
SPARK_MASTER=spark://spark:7077  # or another master url
