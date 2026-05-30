#!/usr/bin/env python3
"""
Phase 5 — Self-evaluation.

Runs 100 natural-language prompts (20 each across environment, action, mood,
lighting/color, composition) through the live /search endpoint, then asks a
local LLM judge whether the top-5 returned captions are meaningfully relevant.

Spec names llama3 as judge; this machine has gpt-oss:20b pulled (disk-constrained,
no llama3), so we judge with that. Override with JUDGE_MODEL env var.

Exit/pass: >= 90/100 YES. Prints `Eval result: X/100 passed. DONE.`
"""
import os
import sys
import json
import time
import urllib.parse
import urllib.request

import ollama

SERVER = os.environ.get("SERVER", "http://localhost:3000")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-oss:20b")
FAIL_LOG = "eval_failures.json"

PROMPTS = {
    "environment": [
        "dark tunnel", "bathhouse exterior at night", "outdoor food market",
        "muddy riverbank", "overcast cloudy sky", "train moving across water",
        "grassy green field", "forest path among trees",
        "flooded railway over the sea", "red arched bridge",
        "boiler room interior", "traditional Japanese garden",
        "empty abandoned street", "wide ocean horizon", "stone stairway",
        "interior wooden hallway", "lantern-lit street at dusk",
        "a small cottage in the countryside", "rooftop of a large building",
        "rocky shoreline by the water",
    ],
    "action": [
        "character running", "cooking food", "flying through the air",
        "crowded hallway of people", "a figure standing alone",
        "eating a meal", "scrubbing or cleaning the floor", "climbing stairs",
        "two characters talking", "someone crying", "a character bowing",
        "riding a train", "swimming or moving through water", "holding hands",
        "working at a counter", "a crowd gathering", "serving or pouring",
        "walking down a path", "reaching out a hand", "sleeping or resting",
    ],
    "mood": [
        "melancholy and still", "tense confrontation", "wonder and awe",
        "cozy interior", "eerie and quiet", "joyful and bright",
        "lonely and isolated", "chaotic and busy", "peaceful and calm",
        "mysterious atmosphere", "frightening and dark", "warm and inviting",
        "a sad farewell", "magical and dreamlike", "nervous and uncertain",
        "serene quiet moment", "overwhelming and crowded",
        "tender emotional moment", "ominous foreboding", "playful and light",
    ],
    "lighting_color": [
        "warm golden light", "foggy grey morning", "deep shadow",
        "bright water reflections", "candlelit room", "blue twilight",
        "vivid red and orange tones", "soft sunset glow", "glowing neon signs",
        "dim moonlight", "pale dawn light", "lush green palette",
        "glowing paper lanterns", "dark silhouettes against light",
        "cool blue night scene", "steam and mist catching light",
        "high contrast lighting", "muted earthy colors", "bright daylight",
        "warm firelight glow",
    ],
    "composition": [
        "wide establishing shot", "close-up of a face",
        "silhouette against the sky", "overhead view from above",
        "layered foreground and background", "symmetrical framing",
        "a lone figure in a vast space", "looking down a long corridor",
        "reflection in water", "extreme long shot of a landscape",
        "tight group of characters", "diagonal leading lines",
        "framed through a doorway", "low angle looking up",
        "character centered in the frame", "deep perspective into the distance",
        "crowded busy composition", "negative space around the subject",
        "profile view of a character", "high vantage point over a town",
    ],
}

JUDGE_TEMPLATE = (
    'Query: "{query}"\n'
    "Top 5 results (captions of film frames):\n{caps}\n\n"
    "Are these results meaningfully relevant to the query? "
    "Reply on the FIRST line with exactly YES or NO, then one sentence why."
)


def search(query, n=5):
    url = f"{SERVER}/search?q={urllib.parse.quote(query)}&n={n}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(1.5)


def parse_verdict(text):
    t = text.strip()
    for line in t.splitlines():
        s = line.strip().upper()
        if not s:
            continue
        # strip leading markdown/punctuation
        s2 = s.lstrip("*#-> ").replace("**", "")
        if s2.startswith("YES"):
            return True
        if s2.startswith("NO"):
            return False
    up = t.upper()
    yi, ni = up.find("YES"), up.find("NO")
    if yi == -1:
        return False
    if ni == -1:
        return True
    return yi < ni


def judge(query, results):
    caps = "\n".join(
        f"{i+1}. {r.get('caption','')}" for i, r in enumerate(results[:5])
    )
    prompt = JUDGE_TEMPLATE.format(query=query, caps=caps)
    msg = {"role": "user", "content": prompt}
    opts = {"temperature": 0.0, "num_predict": 80}
    # Disable reasoning preamble for cleaner YES/NO (gpt-oss is a thinking model).
    try:
        resp = ollama.chat(model=JUDGE_MODEL, messages=[msg],
                           options=opts, think=False)
    except TypeError:
        resp = ollama.chat(model=JUDGE_MODEL, messages=[msg], options=opts)
    txt = (resp.get("message", {}).get("content") or "").strip()
    return parse_verdict(txt), txt


def main():
    # confirm server is up
    try:
        with urllib.request.urlopen(f"{SERVER}/health", timeout=10) as r:
            h = json.loads(r.read().decode())
        print(f"Server health: {h.get('status')} "
              f"({h.get('frame_count')} frames)", flush=True)
    except Exception as e:
        print(f"ERROR: server not reachable at {SERVER}: {e}", file=sys.stderr)
        sys.exit(1)

    passed = 0
    total = 0
    failures = []
    for category, queries in PROMPTS.items():
        for q in queries:
            total += 1
            try:
                results = search(q, n=5)
            except Exception as e:
                print(f"  [{total:3d}] {category:14s} '{q}' -> SEARCH ERROR {e}",
                      flush=True)
                failures.append({"category": category, "query": q,
                                 "error": str(e)})
                continue
            ok, reason = False, ""
            for jattempt in range(3):
                try:
                    ok, reason = judge(q, results)
                    break
                except Exception as e:
                    reason = f"judge error: {e}"
                    time.sleep(2)
            passed += ok
            mark = "YES" if ok else "NO "
            print(f"  [{total:3d}] {mark} | {category:14s} | {q}", flush=True)
            if not ok:
                failures.append({
                    "category": category, "query": q,
                    "judge": reason[:200],
                    "top": [{"filename": r.get("filename"),
                             "score": r.get("score"),
                             "caption": r.get("caption", "")[:160]}
                            for r in results[:5]],
                })

    with open(FAIL_LOG, "w") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}", flush=True)
    print(f"Passed {passed}/{total}. Failures logged to {FAIL_LOG} "
          f"({len(failures)}).", flush=True)
    if passed >= 90:
        print(f"Eval result: {passed}/100 passed. DONE.", flush=True)
        sys.exit(0)
    else:
        print(f"Eval result: {passed}/100 passed. NOT DONE "
              "(need >= 90). Inspect eval_failures.json.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
