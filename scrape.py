#!/usr/bin/env python3
"""
Phase 1 (v2) — Scrape the full Studio Ghibli catalog.

For each Ghibli film: walk every paginated gallery page, collect full-resolution
frame URLs, download a diversity-sampled spread into ./frames/raw/<slug>/, then
deduplicate with imagehash.phash. Dedup is BOTH within-film and cross-film: a
single global list of kept hashes is grown as films are processed in order, so a
frame is kept only if its min Hamming distance to every previously kept frame
(any film, earlier or same) is > 8. Survivors go to ./frames/deduped/<slug>/.

The existing flat Spirited Away deduped frames are migrated into
./frames/deduped/spirited-away/ first and seed the global hash set, so it counts
as "already seen" for cross-film dedup.

Idempotent: re-running skips already-downloaded raw frames and rebuilds deduped
sets deterministically.

Pass: >= 10 films, >= 5000 unique frames total. Prints per-film counts.
"""
import os
import re
import sys
import time
import shutil
import concurrent.futures as cf

import requests
from PIL import Image
import imagehash

# Films processed in catalog order. Spirited Away is migrated from v1, not re-scraped.
FILMS = [
    "castle-sky-1986",
    "nausicaa-of-the-valley-of-the-wind-1984",
    "my-neighbor-totoro-1988",
    "kikis-delivery-service-1989",
    "only-yesterday-1991",
    "whisper-of-the-heart-1995",
    "princess-mononoke-1997",
    "howls-moving-castle-2004",
    "tales-earthsea-2006",
    "ponyo-2008",
    "the-secret-world-of-arrietty-2010",
    "from-up-on-poppy-hill-2011",
]
EXISTING_FILM = "spirited-away"  # already captioned/embedded in v1

RAW = os.path.join("frames", "raw")
DEDUP = os.path.join("frames", "deduped")
TARGET_RAW_PER_FILM = 480
PHASH_THRESHOLD = 8
DL_WORKERS = 3          # gentle: the CDN rate-limits aggressive bursts
REQ_DELAY = 0.25        # polite pause between downloads per worker
MAX_PAGES = 120

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://animationscreencaps.com/",
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
FRAME_RE = re.compile(
    r"https://caps2\.b-cdn\.net/[0-9]+/[^/\"']+/full/[^\"' ]+?-([0-9]+)\.jpg"
)


def session():
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def collect_frame_urls(s, slug):
    frames = {}
    empty = 0
    base = f"https://animationscreencaps.com/{slug}/"
    for page in range(1, MAX_PAGES + 1):
        url = base if page == 1 else f"{base}page/{page}/"
        try:
            r = s.get(url, timeout=30)
        except requests.RequestException:
            empty += 1
            if empty >= 3:
                break
            continue
        if r.status_code != 200:
            empty += 1
            if empty >= 3:
                break
            continue
        found = {int(m.group(1)): m.group(0) for m in FRAME_RE.finditer(r.text)}
        new = set(found) - set(frames)
        frames.update(found)
        if not new:
            empty += 1
            if empty >= 2:
                break
        else:
            empty = 0
        time.sleep(0.15)
    return frames


def select_spread(nums, target):
    nums = sorted(nums)
    if len(nums) <= target:
        return nums
    stride = len(nums) / target
    return [nums[int(i * stride)] for i in range(target)]


def download_one(s, slug, num, url):
    dst = os.path.join(RAW, slug, f"frame_{num:05d}.jpg")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return "skip"
    referer = f"https://animationscreencaps.com/{slug}/"
    # thread/attempt-unique temp file so concurrent writers never collide
    import threading
    tmp = f"{dst}.{os.getpid()}.{threading.get_ident()}.part"
    for attempt in range(6):
        try:
            r = s.get(url, timeout=40, headers={"Referer": referer})
            if r.status_code == 200 and len(r.content) > 1000:
                with open(tmp, "wb") as f:
                    f.write(r.content)
                os.replace(tmp, dst)
                time.sleep(REQ_DELAY)
                return "ok"
            time.sleep(1.0 + attempt)  # non-200: back off
        except Exception:
            time.sleep(1.5 * (attempt + 1))  # reset/timeout/io: longer backoff
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return "fail"


def download_film(slug):
    s = session()
    print(f"[{slug}] collecting frame URLs...", flush=True)
    frames = collect_frame_urls(s, slug)
    if not frames:
        print(f"[{slug}] WARNING: no frames found", flush=True)
        return
    selected = select_spread(set(frames), TARGET_RAW_PER_FILM)
    os.makedirs(os.path.join(RAW, slug), exist_ok=True)
    print(f"[{slug}] {len(frames)} urls -> downloading {len(selected)}", flush=True)
    ok = skip = fail = 0
    with cf.ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
        futs = [ex.submit(download_one, s, slug, n, frames[n]) for n in selected]
        for fut in cf.as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:
                r = "fail"
                print(f"[{slug}] download error: {e}", flush=True)
            ok += r == "ok"; skip += r == "skip"; fail += r == "fail"
    print(f"[{slug}] downloaded ok={ok} skip={skip} fail={fail}", flush=True)


def migrate_spirited_away():
    """Move existing flat deduped frames into deduped/spirited-away/."""
    dst = os.path.join(DEDUP, EXISTING_FILM)
    flat = [f for f in os.listdir(DEDUP)
            if f.endswith(".jpg") and os.path.isfile(os.path.join(DEDUP, f))]
    if flat:
        os.makedirs(dst, exist_ok=True)
        for f in flat:
            shutil.move(os.path.join(DEDUP, f), os.path.join(dst, f))
        print(f"migrated {len(flat)} spirited-away frames -> {dst}", flush=True)


def phash_of(path):
    try:
        with Image.open(path) as im:
            return imagehash.phash(im)
    except Exception:
        return None


def dedup_all():
    """Grow one global kept-hash list across films, in order. Spirited Away seeds it."""
    kept_hashes = []  # global list of imagehash objects
    counts = {}

    # seed with already-kept spirited-away frames
    sa_dir = os.path.join(DEDUP, EXISTING_FILM)
    if os.path.isdir(sa_dir):
        sa = sorted(f for f in os.listdir(sa_dir) if f.endswith(".jpg"))
        for f in sa:
            h = phash_of(os.path.join(sa_dir, f))
            if h is not None:
                kept_hashes.append(h)
        counts[EXISTING_FILM] = len(sa)
        print(f"[{EXISTING_FILM}] seeded {len(sa)} (kept, pre-existing)", flush=True)

    for slug in FILMS:
        src = os.path.join(RAW, slug)
        if not os.path.isdir(src):
            counts[slug] = 0
            continue
        out = os.path.join(DEDUP, slug)
        os.makedirs(out, exist_ok=True)
        for f in os.listdir(out):
            os.remove(os.path.join(out, f))
        raw_files = sorted(f for f in os.listdir(src) if f.endswith(".jpg"))
        kept = 0
        for fn in raw_files:
            h = phash_of(os.path.join(src, fn))
            if h is None:
                continue
            if any((h - kh) <= PHASH_THRESHOLD for kh in kept_hashes):
                continue
            kept_hashes.append(h)
            shutil.copy2(os.path.join(src, fn), os.path.join(out, fn))
            kept += 1
        counts[slug] = kept
        print(f"[{slug}] kept {kept}/{len(raw_files)} (global pool now "
              f"{len(kept_hashes)})", flush=True)
    return counts


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(DEDUP, exist_ok=True)
    migrate_spirited_away()

    print("== Downloading films ==", flush=True)
    for slug in FILMS:
        download_film(slug)

    print("\n== Deduplicating (within + cross-film, phash <= "
          f"{PHASH_THRESHOLD}) ==", flush=True)
    counts = dedup_all()

    total = sum(counts.values())
    print("\n==== PER-FILM UNIQUE COUNTS ====", flush=True)
    for slug, c in counts.items():
        print(f"  {slug:42s} {c}", flush=True)
    n_films = len([c for c in counts.values() if c > 0])
    print(f"\nFilms with frames: {n_films}", flush=True)
    print(f"Total unique frames: {total}", flush=True)
    ok = n_films >= 10 and total >= 5000
    print(f"PHASE 1 {'PASS' if ok else 'FAIL'}: "
          f"{n_films} films (>=10), {total} unique frames (>=5000).", flush=True)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
