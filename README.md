# Spirited Away Reference Engine

A local reference-retrieval backend for a storytelling app. Creators tap **"get
references"**, type something like `"forest path at dusk"`, and get back ranked
frame grabs from *Spirited Away* — chosen by meaning, not keywords.

The engine scrapes ~1.8k screen caps, deduplicates them, captions every frame
with a local vision model, embeds those captions semantically, and serves a
search API plus an interactive `/map` of the film's entire visual space,
clustered by scene similarity.

**Everything runs locally via [Ollama](https://ollama.com). No external APIs.**

---

## Pipeline

| Phase | Script | What it does | Output |
|------|--------|--------------|--------|
| 1 | `scrape.py` | Scrape every gallery page, download a diversity-sampled spread, phash-dedup (Hamming ≤ 8) | `frames/raw/`, `frames/deduped/` |
| 2 | `caption.py` | Caption each frame with a local vision model | `captions.json` |
| 3 | `embed.py` | Embed captions with `nomic-embed-text`, index into SQLite | `references.db` |
| 4 | `server.js` | Express API: `/search`, `/map`, `/health` | — |
| 5 | `eval.py` | 100-prompt self-eval judged by a local LLM | `eval_failures.json` |

Each phase is **idempotent / resume-safe** — re-running skips completed work.

---

## Models

The spec names `llava` / `llama3`; this build uses whatever capable local model
is available (overridable via env vars), since the machine was disk-constrained:

| Role | Default | Override |
|------|---------|----------|
| Vision captioning | `llava` (falls back to `qwen3-vl`) | `CAPTION_MODEL` |
| Embeddings | `nomic-embed-text` | — |
| Map cluster labels | `gpt-oss:20b` | `LABEL_MODEL` |
| Eval judge | `gpt-oss:20b` | `JUDGE_MODEL` |

---

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install requests Pillow imagehash ollama numpy scikit-learn umap-learn
npm install

# pull models (or use already-installed equivalents)
ollama pull llava
ollama pull nomic-embed-text
```

## Run the pipeline

```bash
.venv/bin/python scrape.py      # Phase 1  -> frames/deduped/  (>=500 unique)
.venv/bin/python caption.py     # Phase 2  -> captions.json
.venv/bin/python embed.py       # Phase 3  -> references.db
node server.js                  # Phase 4  -> http://localhost:3000
.venv/bin/python eval.py        # Phase 5  -> Eval result: X/100 passed.
```

## API

### `GET /search?q=<query>&n=<int>`
Semantic search. `n` defaults to 12, capped at 50.
```bash
curl "http://localhost:3000/search?q=forest%20path%20at%20dusk&n=5"
# [{ "filename": "frame_00123.jpg", "caption": "...", "score": 0.71 }, ...]
```
Frames are served statically at `/frames/<filename>`.

### `GET /map`
Interactive scatter of every frame: UMAP 2D projection (PCA fallback) → KMeans
(elbow method, max k=20) → dots colored by cluster, each cluster labeled with a
3-word LLM theme. Hover a dot for its caption + thumbnail. Dark, dependency-free
(vanilla Canvas — no CDN). Open `http://localhost:3000/map`.

### `GET /health`
```json
{ "status": "ok", "frame_count": 600, "model_versions": { "...": "..." } }
```

---

## Notes

- `frames/_held/` holds the deduped frames not used in the active index (the set
  is trimmed to a bounded size so captioning stays within a few hours); the index
  is a diversity-sampled spread across the whole film.
- The map is cached to `map_data.json`; force a rebuild with `/map.json?rebuild=1`.
- Extend to another film by pointing `scrape.py` at its gallery and re-running
  the pipeline.
