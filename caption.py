#!/usr/bin/env python3
"""
Phase 2 — Caption every deduped frame with a local vision model via Ollama.

Spec calls for `llava`; this machine ships `qwen3-vl` (a stronger local
vision-language model) already pulled, and the environment is disk-constrained,
so we use it. Override with CAPTION_MODEL env var (e.g. CAPTION_MODEL=llava).

Writes captions.json incrementally as [{"filename","caption"}]. Resume-safe:
frames already captioned with >= MIN_WORDS words are skipped.

Pass condition: every deduped frame has a caption >= 20 words.
"""
import os
import sys
import json
import time

import ollama

DEDUP_DIR = os.path.join("frames", "deduped")
CAPTIONS_JSON = "captions.json"
MODEL = os.environ.get("CAPTION_MODEL", "qwen3-vl")
MIN_WORDS = 20

_NO_TITLE = (
    " Describe only what is literally visible. Do NOT name or guess the film, "
    "studio, or franchise, and do NOT use character proper names — refer to "
    "people generically (e.g. 'a young girl', 'a tall masked figure', 'an old "
    "woman')."
)

PROMPT = (
    "Describe this animation frame in detail: what is happening, the setting / "
    "where we are, which characters are present, the mood, the lighting, the "
    "color palette, and the visual composition (framing, perspective, depth). "
    "Be specific and concrete. Answer in 2-4 sentences." + _NO_TITLE
)

RETRY_PROMPT = (
    "Describe this single animation frame in vivid, specific detail across at "
    "least four full sentences. Cover: (1) the action or what is happening, "
    "(2) the setting and location, (3) any characters present and what they are "
    "doing, (4) the mood, lighting, color palette, and how the shot is composed "
    "(framing, perspective, foreground/background). Be concrete." + _NO_TITLE
)


def load_captions():
    if os.path.exists(CAPTIONS_JSON):
        try:
            with open(CAPTIONS_JSON) as f:
                data = json.load(f)
            return {d["filename"]: d["caption"] for d in data
                    if isinstance(d, dict) and d.get("caption")}
        except (json.JSONDecodeError, KeyError):
            print("  warning: captions.json unreadable, starting fresh", flush=True)
    return {}


def save_captions(caps):
    items = [{"filename": fn, "caption": caps[fn]} for fn in sorted(caps)]
    tmp = CAPTIONS_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    os.replace(tmp, CAPTIONS_JSON)


def caption_image(path, prompt):
    resp = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt, "images": [path]}],
        options={"temperature": 0.4},
    )
    return (resp.get("message", {}).get("content") or "").strip()


def clean(text):
    # collapse whitespace/newlines into clean sentences
    return " ".join(text.split())


def main():
    if not os.path.isdir(DEDUP_DIR):
        print(f"ERROR: {DEDUP_DIR} missing. Run scrape.py first.", file=sys.stderr)
        sys.exit(1)
    frames = sorted(f for f in os.listdir(DEDUP_DIR) if f.endswith(".jpg"))
    if not frames:
        print(f"ERROR: no frames in {DEDUP_DIR}.", file=sys.stderr)
        sys.exit(1)

    caps = load_captions()
    print(f"Captioning {len(frames)} frames with '{MODEL}' "
          f"({len(caps)} already done).", flush=True)

    done = 0
    t0 = time.time()
    for i, fn in enumerate(frames, 1):
        existing = caps.get(fn, "")
        if existing and len(existing.split()) >= MIN_WORDS:
            done += 1
            continue
        path = os.path.join(DEDUP_DIR, fn)
        cap = ""
        for attempt in range(4):
            prompt = PROMPT if attempt == 0 else RETRY_PROMPT
            try:
                cap = clean(caption_image(path, prompt))
            except Exception as e:
                print(f"  {fn}: error {e} (attempt {attempt+1})", flush=True)
                time.sleep(2)
                continue
            if len(cap.split()) >= MIN_WORDS:
                break
        if len(cap.split()) < MIN_WORDS:
            print(f"  WARN {fn}: only {len(cap.split())} words after retries",
                  flush=True)
        caps[fn] = cap
        done += 1
        if i % 10 == 0:
            rate = i / (time.time() - t0)
            eta = (len(frames) - i) / rate / 60 if rate else 0
            print(f"  {i}/{len(frames)} captioned "
                  f"({rate:.2f}/s, ~{eta:.0f}m left)", flush=True)
            save_captions(caps)
    save_captions(caps)

    # verify pass condition
    short = [fn for fn in frames
             if len(caps.get(fn, "").split()) < MIN_WORDS]
    print(f"\nCaptioned {len(frames)} frames. "
          f"{len(short)} below {MIN_WORDS} words.", flush=True)
    if short:
        print("PHASE 2 INCOMPLETE: short/missing captions for "
              f"{len(short)} frames: {short[:10]}...", flush=True)
        sys.exit(2)
    print(f"PHASE 2 PASS: all {len(frames)} frames captioned "
          f">= {MIN_WORDS} words.", flush=True)


if __name__ == "__main__":
    main()
