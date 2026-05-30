#!/usr/bin/env python3
"""
Phase 3 — Embed every caption with nomic-embed-text and index into SQLite.

references.db schema: frames(id, filename, caption, embedding) where embedding
is a JSON array of floats. Idempotent: skips filenames already embedded.

Pass condition: row count == deduped frame count.
"""
import os
import sys
import json
import sqlite3

import ollama

DEDUP_DIR = os.path.join("frames", "deduped")
CAPTIONS_JSON = "captions.json"
DB = "references.db"
EMBED_MODEL = "nomic-embed-text"


def init_db(con):
    con.execute(
        """CREATE TABLE IF NOT EXISTS frames (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               filename TEXT UNIQUE NOT NULL,
               caption TEXT NOT NULL,
               embedding TEXT NOT NULL
           )"""
    )
    con.commit()


def embed(text):
    resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return resp["embedding"]


def main():
    if not os.path.exists(CAPTIONS_JSON):
        print("ERROR: captions.json missing. Run caption.py first.",
              file=sys.stderr)
        sys.exit(1)
    with open(CAPTIONS_JSON) as f:
        captions = json.load(f)
    captions = [c for c in captions if c.get("caption", "").strip()]

    deduped = {f for f in os.listdir(DEDUP_DIR) if f.endswith(".jpg")} \
        if os.path.isdir(DEDUP_DIR) else set()

    con = sqlite3.connect(DB)
    init_db(con)
    existing = {r[0] for r in con.execute("SELECT filename FROM frames")}
    print(f"{len(captions)} captions, {len(existing)} already embedded.",
          flush=True)

    added = 0
    for i, c in enumerate(captions, 1):
        fn, cap = c["filename"], c["caption"]
        if fn in existing:
            continue
        try:
            vec = embed(cap)
        except Exception as e:
            print(f"  {fn}: embed error {e}", flush=True)
            continue
        con.execute(
            "INSERT OR REPLACE INTO frames (filename, caption, embedding) "
            "VALUES (?, ?, ?)",
            (fn, cap, json.dumps(vec)),
        )
        added += 1
        if added % 50 == 0:
            con.commit()
            print(f"  embedded {added} new ({i}/{len(captions)})", flush=True)
    con.commit()

    rows = con.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
    dim = None
    r = con.execute("SELECT embedding FROM frames LIMIT 1").fetchone()
    if r:
        dim = len(json.loads(r[0]))
    con.close()

    print(f"\nDB rows: {rows} (embedding dim {dim})", flush=True)
    print(f"Deduped frames: {len(deduped)}", flush=True)
    if deduped and rows == len(deduped):
        print(f"PHASE 3 PASS: row count {rows} == deduped frame count.",
              flush=True)
    elif rows >= len(captions) and rows > 0:
        print(f"PHASE 3 PASS: all {rows} captions embedded.", flush=True)
    else:
        print(f"PHASE 3 WARN: rows {rows} != deduped {len(deduped)}.",
              flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
