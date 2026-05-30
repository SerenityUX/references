#!/usr/bin/env python3
"""
Phase 1 — Scrape & Deduplicate.

Scrapes every paginated gallery page of the Spirited Away screencaps gallery,
collects the full-resolution frame URLs, downloads a diversity-sampled spread
across the whole film into ./frames/raw/, then deduplicates with imagehash.phash
(drop any frame with Hamming distance <= 8 to a previously kept frame) into
./frames/deduped/.

Idempotent: re-running skips already-downloaded raw frames and rebuilds the
deduped set from scratch (cheap, deterministic).

Pass condition: >= 500 unique frames retained.
"""
import os
import re
import sys
import time
import concurrent.futures as cf

import requests
from PIL import Image
import imagehash

BASE = "https://animationscreencaps.com/spirited-away-2001-2/"
RAW_DIR = os.path.join("frames", "raw")
DEDUP_DIR = os.path.join("frames", "deduped")

# How many raw frames to download (spread evenly across the film). Consecutive
# frames are near-identical, so we oversample relative to the >=500 target to
# leave comfortable margin after phash dedup.
TARGET_RAW = 1800
PHASH_THRESHOLD = 8
DL_WORKERS = 16
MAX_PAGES = 120  # safety bound; loop stops earlier when pages run out

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": BASE,
}

# Matches the CDN full-frame URLs and captures the sequential frame number.
FRAME_RE = re.compile(
    r"https://caps2\.b-cdn\.net/200/1-spirited-awaybr/full/"
    r"spirited-awaybr-disneyscreencaps\.com-(\d+)\.jpg"
)


def session():
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def collect_frame_urls(s):
    """Walk every gallery page, return {frame_number: url} for all frames found."""
    frames = {}
    empty_streak = 0
    for page in range(1, MAX_PAGES + 1):
        url = BASE if page == 1 else f"{BASE}page/{page}/"
        try:
            r = s.get(url, timeout=30)
        except requests.RequestException as e:
            print(f"  page {page}: request error {e}", flush=True)
            empty_streak += 1
            if empty_streak >= 3:
                break
            continue
        if r.status_code != 200:
            print(f"  page {page}: HTTP {r.status_code}", flush=True)
            empty_streak += 1
            if empty_streak >= 3:
                break
            continue
        found = {int(n): m.group(0) for m in FRAME_RE.finditer(r.text)
                 for n in [m.group(1)]}
        new = set(found) - set(frames)
        frames.update(found)
        print(f"  page {page}: {len(found)} frame URLs ({len(new)} new), "
              f"total {len(frames)}", flush=True)
        if not new:
            empty_streak += 1
            if empty_streak >= 2:
                break
        else:
            empty_streak = 0
        time.sleep(0.2)
    return frames


def select_spread(frame_nums, target):
    """Evenly sample `target` frame numbers across the sorted range for diversity."""
    nums = sorted(frame_nums)
    if len(nums) <= target:
        return nums
    stride = len(nums) / target
    return [nums[int(i * stride)] for i in range(target)]


def download_one(s, num, url):
    dst = os.path.join(RAW_DIR, f"frame_{num:05d}.jpg")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return ("skip", dst)
    for attempt in range(3):
        try:
            r = s.get(url, timeout=40)
            if r.status_code == 200 and len(r.content) > 1000:
                tmp = dst + ".part"
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, dst)
                return ("ok", dst)
        except requests.RequestException:
            time.sleep(0.5 * (attempt + 1))
    return ("fail", url)


def download_all(frames, selected):
    os.makedirs(RAW_DIR, exist_ok=True)
    s = session()
    ok = skip = fail = 0
    with cf.ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        futs = {ex.submit(download_one, s, n, frames[n]): n for n in selected}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            status, _ = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
            if i % 100 == 0:
                print(f"  downloaded {i}/{len(selected)} "
                      f"(ok={ok} skip={skip} fail={fail})", flush=True)
    print(f"Download complete: ok={ok} skip={skip} fail={fail}", flush=True)


def deduplicate():
    """phash dedup: keep a frame only if min Hamming dist to all kept > threshold."""
    os.makedirs(DEDUP_DIR, exist_ok=True)
    # clean deduped dir for deterministic rebuild
    for f in os.listdir(DEDUP_DIR):
        os.remove(os.path.join(DEDUP_DIR, f))

    raw_files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".jpg"))
    kept = []  # list of (filename, phash)
    import shutil
    for idx, fn in enumerate(raw_files):
        path = os.path.join(RAW_DIR, fn)
        try:
            with Image.open(path) as im:
                h = imagehash.phash(im)
        except Exception as e:
            print(f"  skip unreadable {fn}: {e}", flush=True)
            continue
        dup = any((h - kh) <= PHASH_THRESHOLD for _, kh in kept)
        if not dup:
            kept.append((fn, h))
            shutil.copy2(path, os.path.join(DEDUP_DIR, fn))
        if (idx + 1) % 200 == 0:
            print(f"  dedup scanned {idx+1}/{len(raw_files)}, kept {len(kept)}",
                  flush=True)
    return len(kept), len(raw_files)


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    print("== Collecting frame URLs across all gallery pages ==", flush=True)
    s = session()
    frames = collect_frame_urls(s)
    if not frames:
        print("ERROR: no frame URLs found.", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(frames)} total frame URLs "
          f"(range {min(frames)}..{max(frames)})", flush=True)

    selected = select_spread(set(frames), TARGET_RAW)
    print(f"Selected {len(selected)} frames (even spread) to download", flush=True)
    print("== Downloading ==", flush=True)
    download_all(frames, selected)

    print("== Deduplicating (phash, threshold "
          f"<= {PHASH_THRESHOLD}) ==", flush=True)
    kept, total = deduplicate()
    print(f"\nRaw frames: {total}", flush=True)
    print(f"Unique frames retained: {kept}", flush=True)
    if kept >= 500:
        print(f"PHASE 1 PASS: {kept} >= 500 unique frames.", flush=True)
    else:
        print(f"PHASE 1 FAIL: {kept} < 500 unique frames. "
              "Increase TARGET_RAW and re-run.", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
