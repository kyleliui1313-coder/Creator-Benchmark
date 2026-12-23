"""Download or verify the 80 frozen T3 real-world 640x640 benchmark images.

By default, compact 640x640 WebP images live in `assets/t3_real_world/`.
This script verifies every image's SHA-256 against `splits/splits_lock.json`
and can re-fetch any missing file from its recorded Wikimedia Commons URL.

Usage:
    python3 scripts/fetch_t3_images.py --verify-only
    python3 scripts/fetch_t3_images.py --out assets/t3_real_world
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
UA = "Creator-Benchmark/1.0 (https://github.com/kyleliui1313-coder/Creator-Benchmark)"


def pad_resize_640(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (244, 245, 247))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((640, 640), Image.Resampling.LANCZOS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or fetch CreatorBench T3 real-world images")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "splits" / "t3_real_world_manifest.json")
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / "splits" / "splits_lock.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "assets" / "t3_real_world")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    locked_hashes = set(lock["zero_leakage_exclusions"]["heldout_real_world_image_hashes"])

    args.out.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    missing = 0
    mismatched = 0

    for item in manifest["items"]:
        target = REPO_ROOT / item["file"]
        if not target.exists():
            if args.verify_only:
                print(f"MISSING: {target}")
                missing += 1
                continue
            url = item.get("thumb_url") or item["source_url"]
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            tmp = args.out / f".{item['id']}.tmp.jpg"
            tmp.write_bytes(raw)
            try:
                with Image.open(tmp) as im:
                    pad_resize_640(im).save(target, format="WEBP", quality=85, method=4)
            finally:
                tmp.unlink(missing_ok=True)

        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != item["sha256"] or digest not in locked_hashes:
            print(f"HASH MISMATCH: {item['id']} got={digest[:12]} expected={item['sha256'][:12]}")
            mismatched += 1
        else:
            ok_count += 1

    print(f"T3 Real-World Images: verified={ok_count}/{len(manifest['items'])}, missing={missing}, mismatched={mismatched}")
    return 0 if (missing == 0 and mismatched == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
