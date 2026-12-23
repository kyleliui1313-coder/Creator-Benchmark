"""Render canonical 640x640 multi-view images for T1/T2/T6 held-out OMR .mpd models.

Supports two deterministic modes:
  1. `--backend ldview`: Uses official LDView CLI with real LDraw library meshes to
     render 4 standard isometric views (T1/T2-Easy) + 1 canonical front-3/4 view
     (T1/T2-Hard) at exact 640x640 resolution.
  2. `--backend rebrickable`: Downloads the official Rebrickable studio reference
     photo (`img_url` recorded in `splits_lock.json`) standardized to 640x640 WebP
     as an immediate single-view reference baseline before local LDView rendering.

Usage:
    python3 scripts/render_t1_t2_views.py --backend ldview --ldraw-dir /path/to/ldraw --omr-dir data/omr_heldout --out data/t1_t2_renders
    python3 scripts/render_t1_t2_views.py --backend rebrickable --lock splits/splits_lock.json --out data/t1_t2_rebrickable
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
UA = "Creator-Benchmark/1.0 (https://github.com/kyleliui1313-coder/Creator-Benchmark)"

# 4 canonical views (latitude_deg, longitude_deg) for T1/T2-Easy; view_0 is T1/T2-Hard
CANONICAL_4VIEWS: Tuple[Tuple[str, int, int], ...] = (
    ("view0_front_iso", 25, 45),
    ("view1_right_iso", 25, 135),
    ("view2_rear_iso", 25, 225),
    ("view3_left_iso", 25, 315),
)


def pad_resize_640(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (244, 245, 247, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        img = img.convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (244, 245, 247))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((640, 640), Image.Resampling.LANCZOS)


def render_with_ldview(omr_dir: Path, ldraw_dir: Path, out_dir: Path) -> int:
    ldview_bin = shutil.which("ldview") or shutil.which("LDView")
    if not ldview_bin:
        print("ERROR: LDView CLI not found on PATH. Install ldview or use --backend rebrickable.")
        return 1

    mpd_files = sorted(omr_dir.rglob("*.mpd"))
    if not mpd_files:
        print(f"ERROR: No .mpd files found in {omr_dir}. Run scripts/fetch_benchmark_cases.py first.")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for mpd in mpd_files:
        set_out = out_dir / mpd.stem
        set_out.mkdir(parents=True, exist_ok=True)
        for view_name, lat, lon in CANONICAL_4VIEWS:
            png_path = set_out / f"{view_name}.png"
            cmd = [
                ldview_bin,
                str(mpd),
                f"-LDrawDir={ldraw_dir}",
                f"-SaveSnapshot={png_path}",
                "-SaveWidth=640",
                "-SaveHeight=640",
                "-SaveZoomToFit=1",
                f"-DefaultLatLong={lat},{lon}",
                "-BackgroundColor3=0xf4f5f7",
                "-ShowHighlightLines=1",
                "-EdgeThickness=1",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rendered += 1
    print(f"Rendered {rendered} OMR models x 4 canonical 640x640 views -> {out_dir}")
    return 0


def fetch_rebrickable_previews(lock_path: Path, out_dir: Path) -> int:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    catalog = lock["zero_leakage_exclusions"]["heldout_omr_set_catalog"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    failed = 0
    for bucket, items in catalog.items():
        b_dir = out_dir / bucket
        b_dir.mkdir(parents=True, exist_ok=True)
        for it in items:
            url = it.get("img_url")
            if not url:
                failed += 1
                continue
            target = b_dir / f"{it['set_num']}.webp"
            if target.exists():
                ok += 1
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw = resp.read()
                tmp = b_dir / f".{it['set_num']}.tmp"
                tmp.write_bytes(raw)
                try:
                    with Image.open(tmp) as im:
                        pad_resize_640(im).save(target, format="WEBP", quality=85, method=4)
                finally:
                    tmp.unlink(missing_ok=True)
                ok += 1
            except Exception as e:
                print(f"WARN: failed {it['set_num']}: {e}")
                failed += 1

    print(f"Rebrickable 640x640 reference photos: ok={ok}, failed={failed} -> {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Render or fetch 640x640 T1/T2 benchmark views")
    parser.add_argument("--backend", choices=("ldview", "rebrickable"), required=True)
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / "splits" / "splits_lock.json")
    parser.add_argument("--omr-dir", type=Path, default=REPO_ROOT / "data" / "omr_heldout")
    parser.add_argument("--ldraw-dir", type=Path, default=Path("/usr/share/ldraw"))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "t1_t2_views")
    args = parser.parse_args()

    if args.backend == "ldview":
        return render_with_ldview(args.omr_dir, args.ldraw_dir, args.out)
    return fetch_rebrickable_previews(args.lock, args.out)


if __name__ == "__main__":
    sys.exit(main())
