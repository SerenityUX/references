#!/usr/bin/env python3
"""
Phase 5 (v2) — Self-eval. The AGENT reads the results and judges relevance.

Run modes:
  python eval.py            run 100 prompts through /search?n=12, print readable
                            results, auto-evaluate DIVERSITY (>=3 films, <=3 per
                            film), save eval_results.json. Diversity is objective.
  python eval.py --finalize read eval_results.json + relevance_verdicts.json
                            (the agent's per-prompt relevance PASS/FAIL) and print
                            the combined tally:  Relevance: X/100 | Diversity: Y/100
                            then DONE. if both >= 90.

Relevance is assessed by the agent reading the printed captions — not by an LLM.
"""
import os
import sys
import json
import urllib.parse
import urllib.request

SERVER = os.environ.get("SERVER", "http://localhost:3000")
RESULTS = "eval_results.json"
VERDICTS = "relevance_verdicts.json"

PROMPTS = {
    "setting": [
        "foggy cliff", "rice fields at dawn", "cramped workshop", "open ocean",
        "forest canopy", "mountain village", "grand castle interior",
        "seaside town", "windswept grassland", "river valley",
        "snowy landscape", "underground cavern", "flower meadow",
        "ruined building", "busy street market", "quiet bedroom",
        "airship or flying machine", "rainy courtyard", "golden wheat field",
        "lakeside dock",
    ],
    "action": [
        "two figures talking", "creature sleeping", "running through rain",
        "hands at work", "crowd watching", "flying over the land",
        "cooking a meal", "riding a bicycle", "climbing a steep hill",
        "reading a letter", "a tense fight", "washing or cleaning",
        "carrying a heavy load", "two characters embracing", "waving goodbye",
        "falling through the air", "rowing a boat", "digging or planting",
        "chasing or being chased", "sitting quietly alone",
    ],
    "mood": [
        "peaceful solitude", "quiet dread", "childlike wonder",
        "exhausted determination", "warm reunion", "lonely melancholy",
        "playful joy", "tense standoff", "serene calm", "eerie unease",
        "bittersweet farewell", "cozy comfort", "awe and grandeur",
        "nervous anticipation", "grief and loss", "hopeful new dawn",
        "mysterious stillness", "chaotic panic", "tender affection",
        "solemn ritual",
    ],
    "light": [
        "late afternoon gold", "flat overcast light", "firelight",
        "underwater glow", "pre-dawn blue", "harsh noon sun", "candle glow",
        "moonlit night", "dappled forest light", "stormy grey light",
        "sunset silhouette", "warm lamplight", "cold blue shadow",
        "golden hour haze", "glowing neon", "backlit figure",
        "soft dawn light", "lantern light", "bright snow glare",
        "dim shadowy interior",
    ],
    "composition": [
        "tiny figure in vast landscape", "symmetrical interior", "motion blur",
        "reflection in water", "tight two-shot", "extreme wide shot",
        "overhead bird's eye view", "close-up of hands",
        "silhouette against the sky", "deep perspective corridor",
        "foreground framing", "low angle looking up", "diagonal composition",
        "centered single subject", "layered depth", "empty negative space",
        "crowded busy frame", "profile portrait", "over-the-shoulder view",
        "high vantage over a town",
    ],
}


def search(query, n=12, diversity=0.5):
    url = (f"{SERVER}/search?q={urllib.parse.quote(query)}"
           f"&n={n}&diversity={diversity}")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == 4:
                raise
            import time
            time.sleep(1.5)


def diversity_ok(results):
    films = [r.get("film") for r in results]
    distinct = set(films)
    maxc = max((films.count(f) for f in distinct), default=0)
    return (len(distinct) >= 3 and maxc <= 3), len(distinct), maxc


def run():
    try:
        with urllib.request.urlopen(f"{SERVER}/health", timeout=10) as r:
            h = json.loads(r.read().decode())
        print(f"Server: {h.get('status')} | {h.get('frame_count')} frames | "
              f"{len(h.get('films', {}))} films\n", flush=True)
    except Exception as e:
        print(f"ERROR: server unreachable: {e}", file=sys.stderr); sys.exit(1)

    out = []
    div_pass = 0
    n_total = 0
    for cat, qs in PROMPTS.items():
        for q in qs:
            n_total += 1
            results = search(q, 12, 0.5)
            ok, ndist, maxc = diversity_ok(results)
            div_pass += ok
            out.append({"category": cat, "query": q,
                        "diversity_pass": ok, "n_films": ndist, "max_per_film": maxc,
                        "results": results})
            print(f"\n{'='*78}\n[{n_total:3d}] {cat.upper()} :: \"{q}\"   "
                  f"[films={ndist} maxPerFilm={maxc} diversity={'PASS' if ok else 'FAIL'}]")
            for j, r in enumerate(results, 1):
                cap = " ".join(r.get("caption", "").split())
                print(f"   {j:2d}. ({r.get('film')}) {cap[:120]}")
    json.dump(out, open(RESULTS, "w"), indent=1, ensure_ascii=False)
    print(f"\n{'#'*78}")
    print(f"Diversity (auto): {div_pass}/{n_total}")
    print(f"Saved {RESULTS}. Agent must now read results and write {VERDICTS}, "
          f"then run: python eval.py --finalize", flush=True)


def finalize():
    results = json.load(open(RESULTS))
    if not os.path.exists(VERDICTS):
        print(f"ERROR: {VERDICTS} not found — agent relevance verdicts required.",
              file=sys.stderr)
        sys.exit(1)
    verdicts = json.load(open(VERDICTS))  # {query: {pass: bool, reason: str}}
    rel_pass = div_pass = 0
    total = len(results)
    for item in results:
        q = item["query"]
        v = verdicts.get(q, {})
        rp = bool(v.get("pass"))
        dp = bool(item["diversity_pass"])
        rel_pass += rp; div_pass += dp
        mark_r = "PASS" if rp else "FAIL"
        mark_d = "PASS" if dp else "FAIL"
        print(f"[{q[:38]:38s}] REL {mark_r} | DIV {mark_d} | {v.get('reason','')[:60]}")
    print(f"\n{'='*60}")
    print(f"Relevance: {rel_pass}/{total} | Diversity: {div_pass}/{total}")
    if rel_pass >= 90 and div_pass >= 90:
        print("DONE.")
    else:
        print(f"NOT DONE — need >=90 on both (rel={rel_pass}, div={div_pass}).")
        sys.exit(1)


if __name__ == "__main__":
    if "--finalize" in sys.argv:
        finalize()
    else:
        run()
