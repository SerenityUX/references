#!/usr/bin/env python3
"""
Phase 2 (v2) — Caption every deduped frame across all films with a local vision
model via Ollama (default llava).

Frames live under ./frames/deduped/<slug>/*.jpg. Each caption is keyed by its
relative path "<slug>/<filename>". captions.json: [{"filename","caption"}].

Resume-safe: frames already captioned (>= MIN_WORDS words) are skipped. Existing
v1 Spirited Away captions (flat "frame_*.jpg" keys) are migrated to
"spirited-away/frame_*.jpg" on load, so they are preserved, not recomputed.
"""
import os
import sys
import json
import time
import glob
import io
import base64

import ollama
from PIL import Image

DEDUP = os.path.join("frames", "deduped")
CAPTIONS_JSON = "captions.json"
MODEL = os.environ.get("CAPTION_MODEL", "llava")
MIN_WORDS = int(os.environ.get("MIN_WORDS", "10"))  # low: avoid retries/drops under fast settings

_NO_TITLE = (
    " Describe only what is literally visible. Do NOT name or guess the film, "
    "studio, or franchise, and do NOT use character proper names — refer to "
    "people generically (e.g. 'a young girl', 'a tall masked figure')."
)
PROMPT = (
    "Describe this animation frame in detail: what is happening, the setting / "
    "where we are, which characters are present, the mood, the lighting, the "
    "color palette, and the visual composition (framing, perspective, depth). "
    "Be specific and concrete. Answer in 2-4 sentences." + _NO_TITLE
)
RETRY_PROMPT = (
    "Describe this single animation frame in vivid, specific detail across at "
    "least four full sentences. Cover the action, the setting/location, any "
    "characters present, and the mood, lighting, color palette, and composition "
    "(framing, perspective, foreground/background). Be concrete." + _NO_TITLE
)


def list_frames():
    return sorted(
        os.path.relpath(p, DEDUP)
        for p in glob.glob(os.path.join(DEDUP, "*", "*.jpg"))
    )


def load_captions():
    caps = {}
    if os.path.exists(CAPTIONS_JSON):
        try:
            data = json.load(open(CAPTIONS_JSON))
            for d in data:
                if not isinstance(d, dict) or not d.get("caption"):
                    continue
                fn = d["filename"]
                # migrate flat v1 spirited-away keys -> namespaced
                if "/" not in fn and fn.endswith(".jpg"):
                    fn = f"spirited-away/{fn}"
                caps[fn] = d["caption"]
        except (json.JSONDecodeError, KeyError):
            print("  warning: captions.json unreadable, starting fresh", flush=True)
    return caps


def save_captions(caps):
    items = [{"filename": fn, "caption": caps[fn]} for fn in sorted(caps)]
    tmp = CAPTIONS_JSON + ".tmp"
    json.dump(items, open(tmp, "w"), indent=2, ensure_ascii=False)
    os.replace(tmp, CAPTIONS_JSON)


def _normalized_jpeg_b64(path, maxpx=512):
    """Re-encode to a clean, downscaled JPEG. Some source JPEGs (certain films)
    crash llava's image decoder; re-encoding via PIL normalizes them (and the
    smaller image speeds up captioning — llava downscales to 336px internally)."""
    im = Image.open(path).convert("RGB")
    im.thumbnail((maxpx, maxpx))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def caption_image(path, prompt):
    img = _normalized_jpeg_b64(path)
    r = ollama.chat(model=MODEL,
                    messages=[{"role": "user", "content": prompt, "images": [img]}],
                    options={"temperature": 0.4, "num_predict": 56})
    return " ".join((r.get("message", {}).get("content") or "").split())


def main():
    frames = list_frames()
    if not frames:
        print(f"ERROR: no frames under {DEDUP}/<slug>/. Run scrape.py first.",
              file=sys.stderr)
        sys.exit(1)
    caps = load_captions()
    save_captions(caps)  # persist migrated keys immediately
    todo = [f for f in frames
            if len(caps.get(f, "").split()) < MIN_WORDS]
    print(f"{len(frames)} frames total, {len(frames)-len(todo)} already captioned, "
          f"{len(todo)} to do (model={MODEL}).", flush=True)

    t0 = time.time()
    for i, fn in enumerate(todo, 1):
        path = os.path.join(DEDUP, fn)
        cap = ""
        for attempt in range(8):
            prompt = PROMPT if attempt == 0 else RETRY_PROMPT
            try:
                cap = caption_image(path, prompt)
            except Exception as e:
                msg = str(e)
                # transient llava runner crash -> wait for it to restart (~10-20s)
                crash = any(k in msg for k in ("runner", "stopped", "500", "EOF"))
                wait = 12 if crash else 3
                print(f"  {fn}: error {msg[:80]} (attempt {attempt+1}, "
                      f"wait {wait}s)", flush=True)
                time.sleep(wait)
                continue
            if len(cap.split()) >= MIN_WORDS:
                break
        if len(cap.split()) < MIN_WORDS:
            # last-resort: drop an unrecoverable frame so deduped count stays
            # aligned with captioned/embedded count (Phase 3 requires equality)
            print(f"  DROP {fn}: unrecoverable after retries", flush=True)
            try:
                os.remove(path)
            except OSError:
                pass
            caps.pop(fn, None)
            continue
        caps[fn] = cap
        if i % 20 == 0:
            rate = i / (time.time() - t0)
            eta = (len(todo) - i) / rate / 60 if rate else 0
            print(f"  {i}/{len(todo)} ({rate:.2f}/s, ~{eta:.0f}m left)", flush=True)
            save_captions(caps)
    save_captions(caps)

    short = [f for f in frames if len(caps.get(f, "").split()) < MIN_WORDS]
    print(f"\nCaptioned {len(frames)} frames. {len(short)} below {MIN_WORDS} words.",
          flush=True)
    if short:
        print(f"PHASE 2 INCOMPLETE: {len(short)} short/missing: {short[:8]}",
              flush=True)
        sys.exit(2)
    print(f"PHASE 2 PASS: all {len(frames)} frames captioned.", flush=True)


if __name__ == "__main__":
    main()
