"""PubMed incremental knowledge index — persistent, resumable, single-box.

Scales the RLS Stage-1 Text-RAG (validated at 20k abstracts, exp019: MedQA +20) toward the
full corpus by indexing a fixed batch of abstracts per run into a persistent SQLite FTS5 store
(BM25 ranking built in — the paper's Text-RAG main channel). Designed to run nightly as a
minikube CronJob: each run advances a cursor across the ~1296 PubMed baseline shards, so the
index grows monotonically and a crash resumes from the last committed shard/offset.

State (in the DB itself, table `_cursor`): last fully-consumed shard index + intra-shard offset.
Query path is bm25()-ranked FTS5, a drop-in for PubMedKB.retrieve() at corpus scale.

Usage:
  python3 pubmed_incremental.py --shards-dir ~/data/pubmed_baseline --db ~/data/pubmed_fts.db \
      --batch 50000
  python3 pubmed_incremental.py --db ~/data/pubmed_fts.db --query "metformin lactic acidosis" --k 3
"""
from __future__ import annotations
import argparse
import glob
import gzip
import os
import re
import sqlite3
import time

ABSTRACT_RE = re.compile(r"<AbstractText[^>]*>(.*?)</AbstractText>", re.S)
WS_RE = re.compile(r"\s+")


def _iter_abstracts(path: str, min_len: int = 80):
    with gzip.open(path, "rb") as fh:
        raw = fh.read().decode("utf-8", "ignore")
    for a in ABSTRACT_RE.findall(raw):
        a = WS_RE.sub(" ", a).strip()
        if len(a) >= min_len:
            yield a


def _connect(db: str) -> sqlite3.Connection:
    c = sqlite3.connect(db)
    c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS abstracts USING fts5(body)")
    c.execute("CREATE TABLE IF NOT EXISTS _cursor (id INTEGER PRIMARY KEY CHECK (id=0), "
              "shard INTEGER NOT NULL, offset INTEGER NOT NULL, total INTEGER NOT NULL)")
    c.execute("INSERT OR IGNORE INTO _cursor VALUES (0, 0, 0, 0)")
    c.commit()
    return c


def index_batch(db: str, shards_dir: str, batch: int) -> dict:
    c = _connect(db)
    shard, offset, total = c.execute("SELECT shard, offset, total FROM _cursor").fetchone()
    shards = sorted(glob.glob(os.path.join(os.path.expanduser(shards_dir), "*.xml.gz")))
    if not shards:
        # Fail loud: an empty dir usually means a broken mount, NOT a finished corpus.
        # Silently returning would let the cursor/index look "done" and skip the real data.
        raise SystemExit(f"[pubmed-inc] FATAL: no *.xml.gz in {shards_dir} "
                         f"(broken mount?). Refusing to advance cursor.")
    if shard >= len(shards):
        print(f"[pubmed-inc] all {len(shards)} shards consumed; index total={total}", flush=True)
        return {"added": 0, "total": total, "done": True}

    added = 0
    t0 = time.time()
    cur_shard, cur_off = shard, offset
    while added < batch and cur_shard < len(shards):
        abstracts = list(_iter_abstracts(shards[cur_shard]))
        take = abstracts[cur_off:]
        room = batch - added
        chunk = take[:room]
        c.executemany("INSERT INTO abstracts (body) VALUES (?)", ((a,) for a in chunk))
        added += len(chunk)
        cur_off += len(chunk)
        if cur_off >= len(abstracts):   # shard exhausted -> advance
            cur_shard += 1
            cur_off = 0
        # commit progress after each shard boundary so a crash resumes cleanly
        c.execute("UPDATE _cursor SET shard=?, offset=?, total=? WHERE id=0",
                  (cur_shard, cur_off, total + added))
        c.commit()
    total += added
    dt = time.time() - t0
    print(f"[pubmed-inc] +{added} abstracts in {dt/60:.1f}min "
          f"(shard {shard}->{cur_shard}/{len(shards)}, index total={total})", flush=True)
    return {"added": added, "total": total, "shard": cur_shard,
            "n_shards": len(shards), "done": cur_shard >= len(shards)}


def query(db: str, q: str, k: int = 3, max_chars: int = 300) -> list[str]:
    c = _connect(db)
    # FTS5 MATCH needs a bare-term query; strip punctuation to OR-of-terms
    terms = " OR ".join(re.findall(r"[A-Za-z0-9]+", q)) or q
    rows = c.execute(
        "SELECT substr(body,1,?) FROM abstracts WHERE abstracts MATCH ? "
        "ORDER BY bm25(abstracts) LIMIT ?", (max_chars, terms, k)).fetchall()
    return [r[0] for r in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.expanduser("~/data/pubmed_fts.db"))
    ap.add_argument("--shards-dir", default=os.path.expanduser("~/data/pubmed_baseline"))
    ap.add_argument("--batch", type=int, default=50000)
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    if args.query:
        for i, doc in enumerate(query(args.db, args.query, args.k), 1):
            print(f"[{i}] {doc}")
    else:
        index_batch(args.db, args.shards_dir, args.batch)
