#!/usr/bin/env python3
"""
Build data for GET /map (v2 — topographic terrain).

references.db -> UMAP 2D projection (PCA fallback; embeddings ONLY, film does
not influence the projection) -> KMeans region clustering (elbow, max k=20) ->
2-3 word grey label per cluster placed at its 2D centroid.

Writes map_data.json:
  { method, k, points:[{x,y,filename,caption,film,cluster}],
    clusters:[{id,label,cx,cy,size}], films:[...] }
"""
import os
import sys
import json
import sqlite3
import numpy as np

DB = "references.db"
OUT = "map_data.json"
MAX_K = 20
LABEL_MODEL = os.environ.get("LABEL_MODEL", "llava")


def load():
    con = sqlite3.connect(DB)
    rows = con.execute(
        "SELECT filename, caption, embedding, film FROM frames").fetchall()
    con.close()
    files = [r[0] for r in rows]
    caps = [r[1] for r in rows]
    embs = np.array([json.loads(r[2]) for r in rows], dtype=np.float32)
    films = [r[3] or r[0].split("/")[0] for r in rows]
    return files, caps, embs, films


def project(embs):
    n = len(embs)
    try:
        import umap
        nn = max(2, min(15, n - 1))
        xy = umap.UMAP(n_components=2, n_neighbors=nn, min_dist=0.12,
                       metric="cosine", random_state=42).fit_transform(embs)
        return np.asarray(xy), "umap"
    except Exception as e:
        print(f"  UMAP failed ({e}); PCA fallback", flush=True)
        from sklearn.decomposition import PCA
        return np.asarray(PCA(n_components=2, random_state=42).fit_transform(embs)), "pca"


def choose_k(embs):
    from sklearn.cluster import KMeans
    n = len(embs)
    kmax = min(MAX_K, max(2, n // 200))
    ks = list(range(2, kmax + 1))
    inertias, models = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=4, random_state=42).fit(embs)
        inertias.append(km.inertia_); models[k] = km
    x = np.array(ks, float); y = np.array(inertias, float)
    p1, p2 = np.array([x[0], y[0]]), np.array([x[-1], y[-1]])
    line = (p2 - p1) / (np.linalg.norm(p2 - p1) + 1e-9)
    d = []
    for i in range(len(x)):
        v = np.array([x[i], y[i]]) - p1
        d.append(np.linalg.norm(np.array([x[i], y[i]]) - (p1 + np.dot(v, line) * line)))
    best = ks[int(np.argmax(d))]
    return models[best], best


_STOP = set("""a an the of in on at to and or for with from into over under is are was
were be been being this that these those it its as by we see image images scene scenes
animated animation frame frames film movie show shows depicts depicting featuring features
appears appear setting features character characters person people young girl boy man woman
foreground background mood lighting color colors palette composition there their his her
they them around while which what where light dark blue red green warm cool soft style
captures captured still anime suggesting seems likely visible standing sitting wearing
visual depth hair looking room atmosphere large small towards behind front side area space
white black brown holding seated stands stand sits expression face eyes eye hand hands head
clothing shirt dress wall floor view distance overall central focal point creating conveys
evokes serene calm peaceful tranquil suggests indicate indicates surrounded various several
appearing seen depicted shown long short main right left upper lower middle near tone tones
sense feeling adds add giving gives part within above below across along""".split())


def keyword_labels(km, caps, k):
    import re
    from collections import Counter
    labels = {}
    for c in range(k):
        idx = [i for i in range(len(caps)) if km.labels_[i] == c]
        words = []
        for i in idx[:60]:
            words += [w for w in re.findall(r"[a-z]{4,}", caps[i].lower())
                      if w not in _STOP]
        common = [w for w, _ in Counter(words).most_common(3)]
        labels[c] = " ".join(common).title() if common else f"Region {c}"
        print(f"  cluster {c} ({len(idx)}): {labels[c]}", flush=True)
    return labels


def label_clusters(km, embs, caps, k):
    if LABEL_MODEL == "keyword":
        return keyword_labels(km, caps, k)
    import ollama
    labels = {}
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        if len(idx) == 0:
            labels[c] = f"region {c}"; continue
        dist = np.linalg.norm(embs[idx] - km.cluster_centers_[c], axis=1)
        central = idx[np.argsort(dist)[:10]]
        sample = "\n".join(f"- {caps[j]}" for j in central)
        prompt = ("Captions from one visual cluster of Studio Ghibli frames:\n" +
                  sample + "\n\nGive a SHORT 2-3 word theme label (Title Case, no "
                  "punctuation or quotes). Respond with only the label.")
        try:
            r = ollama.chat(model=LABEL_MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            options={"temperature": 0.3, "num_predict": 16})
            txt = (r.get("message", {}).get("content") or "").strip()
            line = [l for l in txt.splitlines() if l.strip()]
            words = (line[-1] if line else "").replace('"', '').replace("'", "").split()
            labels[c] = " ".join(words[:3]).title() if words else f"region {c}"
        except Exception as e:
            print(f"  label {c} failed: {e}", flush=True); labels[c] = f"region {c}"
        print(f"  cluster {c} ({len(idx)}): {labels[c]}", flush=True)
    return labels


def main():
    if not os.path.exists(DB):
        print("ERROR: references.db missing", file=sys.stderr); sys.exit(1)
    files, caps, embs, films = load()
    n = len(files)
    print(f"Loaded {n} frames, {len(set(films))} films.", flush=True)
    if n < 4:
        print("ERROR: too few frames", file=sys.stderr); sys.exit(1)

    xy, method = project(embs)
    print(f"Projection: {method}", flush=True)
    km, k = choose_k(embs)
    print(f"KMeans k={k}", flush=True)
    labels = label_clusters(km, embs, caps, k)

    mn, mx = xy.min(0), xy.max(0)
    span = np.where((mx - mn) == 0, 1, mx - mn)
    norm = (xy - mn) / span

    points = [{"x": round(float(norm[i, 0]), 5), "y": round(float(norm[i, 1]), 5),
               "filename": files[i], "caption": caps[i], "film": films[i],
               "cluster": int(km.labels_[i])} for i in range(n)]
    clusters = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        cx = float(norm[idx, 0].mean()); cy = float(norm[idx, 1].mean())
        clusters.append({"id": c, "label": labels[c],
                         "cx": round(cx, 5), "cy": round(cy, 5), "size": int(len(idx))})

    json.dump({"method": method, "k": k, "points": points, "clusters": clusters,
               "films": sorted(set(films))}, open(OUT, "w"))
    print(f"Wrote {OUT}: {n} points, {k} clusters, {len(set(films))} films "
          f"({method}).", flush=True)


if __name__ == "__main__":
    main()
