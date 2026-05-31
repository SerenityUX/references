#!/usr/bin/env python3
"""
Phase 3 (v2) — Embed captions with nomic-embed-text and index into SQLite with
film metadata.

references.db schema: frames(id, filename, caption, embedding, film) where
filename is "<slug>/<frame>.jpg", film is the slug, embedding is a JSON float
array.

Migrates v1 rows in place: flat "frame_*.jpg" filenames become
"spirited-away/frame_*.jpg" with film="spirited-away" (existing embeddings kept).
Resume-safe: only new captions are embedded.

Pass: every row has non-null film; row count == total deduped frames.
"""
import os
import sys
import json
import glob
import sqlite3

import ollama

DEDUP = os.path.join("frames", "deduped")
CAPTIONS_JSON = "captions.json"
DB = "references.db"
EMBED_MODEL = "nomic-embed-text"


def ensure_schema(con):
    con.execute(
        """CREATE TABLE IF NOT EXISTS frames (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               filename TEXT UNIQUE NOT NULL,
               caption TEXT NOT NULL,
               embedding TEXT NOT NULL,
               film TEXT
           )"""
    )
    cols = {r[1] for r in con.execute("PRAGMA table_info(frames)")}
    if "film" not in cols:
        con.execute("ALTER TABLE frames ADD COLUMN film TEXT")
    con.commit()


def migrate_legacy(con):
    # flat v1 filenames -> namespaced spirited-away
    con.execute(
        "UPDATE frames SET filename = 'spirited-away/' || filename, "
        "film = 'spirited-away' "
        "WHERE filename NOT LIKE '%/%'"
    )
    # backfill film from filename prefix wherever missing
    con.execute(
        "UPDATE frames SET film = substr(filename, 1, instr(filename, '/') - 1) "
        "WHERE film IS NULL OR film = ''"
    )
    con.commit()


def embed(text):
    return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]


def main():
    if not os.path.exists(CAPTIONS_JSON):
        print("ERROR: captions.json missing.", file=sys.stderr)
        sys.exit(1)
    captions = [c for c in json.load(open(CAPTIONS_JSON))
                if c.get("caption", "").strip()]

    total_deduped = len(glob.glob(os.path.join(DEDUP, "*", "*.jpg")))

    con = sqlite3.connect(DB)
    ensure_schema(con)
    migrate_legacy(con)
    existing = {r[0] for r in con.execute("SELECT filename FROM frames")}
    print(f"{len(captions)} captions | {len(existing)} already embedded | "
          f"{total_deduped} deduped frames on disk.", flush=True)

    added = 0
    for i, c in enumerate(captions, 1):
        fn = c["filename"]
        if fn in existing:
            continue
        film = fn.split("/")[0]
        try:
            vec = embed(c["caption"])
        except Exception as e:
            print(f"  {fn}: embed error {e}", flush=True)
            continue
        con.execute(
            "INSERT OR REPLACE INTO frames (filename, caption, embedding, film) "
            "VALUES (?, ?, ?, ?)", (fn, c["caption"], json.dumps(vec), film))
        added += 1
        if added % 100 == 0:
            con.commit()
            print(f"  embedded {added} new ({i}/{len(captions)})", flush=True)
    con.commit()

    rows = con.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
    null_film = con.execute(
        "SELECT COUNT(*) FROM frames WHERE film IS NULL OR film = ''").fetchone()[0]
    per_film = con.execute(
        "SELECT film, COUNT(*) FROM frames GROUP BY film ORDER BY 2 DESC").fetchall()
    con.close()

    print(f"\nDB rows: {rows} | null film: {null_film} | "
          f"deduped on disk: {total_deduped}", flush=True)
    for f, c in per_film:
        print(f"  {f:42s} {c}", flush=True)
    ok = null_film == 0 and rows == total_deduped
    print(f"PHASE 3 {'PASS' if ok else 'WARN'}: "
          f"null_film={null_film}, rows({rows})==deduped({total_deduped}).",
          flush=True)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
