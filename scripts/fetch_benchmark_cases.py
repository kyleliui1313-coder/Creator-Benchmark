"""Materialize the 120 frozen held-out OMR benchmark models and T4/T5 test cases locally.

Streams `DylanRiden/sets_lego_omr_full` over HTTPS, saves ONLY the 120 locked
held-out `.mpd` sets (into gitignored `data/omr_heldout/`), exports the 40 T4
Set-X `.stl` meshes, and generates deterministic T5-A (fragmented) & T5-B
(localized defect) `.ldr` benchmark pairs.

Usage:
    python3 scripts/fetch_benchmark_cases.py --lock splits/splits_lock.json --out data/
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from creator_bench.generators.t4_external_meshes import generate_t4_external_mesh_suite
from creator_bench.generators.t5_generators import (
    generate_t5a_fragmentation_case,
    generate_t5b_defect_case,
)
from creator_bench.ldraw import export_assembly_to_ldr, parse_mpd_text
from creator_bench.scorecard import validate_splits_lock

HF_JSONL_URL = (
    "https://huggingface.co/datasets/DylanRiden/sets_lego_omr_full"
    "/resolve/main/sets_lego_omr_full.jsonl"
)


def materialize_benchmark(lock_path: Path, out_dir: Path, seed: int = 20261223) -> None:
    ok, errors, digest = validate_splits_lock(lock_path)
    if not ok:
        raise RuntimeError(f"Invalid splits_lock.json: {errors}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    excl = lock["zero_leakage_exclusions"]

    bucket_by_set: Dict[str, str] = {}
    for bucket, set_ids in excl["heldout_omr_set_ids"].items():
        for sid in set_ids:
            bucket_by_set[str(sid)] = bucket

    omr_dir = out_dir / "omr_heldout"
    t5a_dir = out_dir / "t5a_simplification"
    t5b_dir = out_dir / "t5b_local_edit"
    t4x_dir = out_dir / "t4_external_stl"
    for d in (omr_dir, t5a_dir, t5b_dir, t4x_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export all 40 procedural T4 Set-X external STL meshes and verify SHA-256
    locked_stl_hashes: Set[str] = set(excl["excluded_external_mesh_hashes"])
    assets = generate_t4_external_mesh_suite(out_dir=t4x_dir)
    if {a.sha256 for a in assets} != locked_stl_hashes:
        raise RuntimeError("T4 Set-X STL hashes do not match frozen splits_lock.json!")
    print(f"[T4 Set-X] Exported & verified {len(assets)} .stl meshes -> {t4x_dir}")

    # 2. Stream held-out OMR sets and derive T5-A / T5-B cases
    found: Set[str] = set()
    t5a_manifest = []
    t5b_manifest = []
    defect_cycle = ("floating_offset", "collision_shift", "missing_part", "rotation_misalignment")

    req = urllib.request.Request(HF_JSONL_URL, headers={"User-Agent": "Creator-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            row = json.loads(raw_line.decode("utf-8"))
            sn = str(row.get("set_num") or "")
            if sn not in bucket_by_set or sn in found:
                continue
            found.add(sn)
            bucket = bucket_by_set[sn]
            mpd_text = row.get("mpd_content") or ""

            b_dir = omr_dir / bucket
            b_dir.mkdir(parents=True, exist_ok=True)
            (b_dir / f"{sn}.mpd").write_text(mpd_text, encoding="utf-8")

            # Generate multi-seed T5-A (2x) and multi-defect T5-B (3x) cases from compact 32-set pool
            if bucket != "large_scale_600_plus":
                asm = parse_mpd_text(mpd_text, assembly_id=sn)
                if asm.num_parts >= 10:
                    for variant_idx, frac in enumerate((0.5, 0.85)):
                        t5a = generate_t5a_fragmentation_case(asm, split_fraction=frac, seed=seed + variant_idx)
                        if t5a.reducible_parts > 0:
                            (t5a_dir / f"{sn}_v{variant_idx}_frag.ldr").write_text(
                                export_assembly_to_ldr(t5a.fragmented_input), encoding="utf-8"
                            )
                            (t5a_dir / f"{sn}_v{variant_idx}_opt.ldr").write_text(
                                export_assembly_to_ldr(t5a.optimal_reference), encoding="utf-8"
                            )
                            t5a_manifest.append(
                                {
                                    "case_id": t5a.case_id,
                                    "set_num": sn,
                                    "bucket": bucket,
                                    "variant": variant_idx,
                                    "n_frag": t5a.fragmented_input.num_parts,
                                    "n_opt": t5a.optimal_reference.num_parts,
                                    "reducible_parts": t5a.reducible_parts,
                                }
                            )

                    for d_idx in range(3):
                        defect = defect_cycle[(len(t5b_manifest) + d_idx) % len(defect_cycle)]
                        t5b = generate_t5b_defect_case(asm, defect_type=defect, seed=seed + d_idx)
                        (t5b_dir / f"{sn}_d{d_idx}_{defect}_broken.ldr").write_text(
                            export_assembly_to_ldr(t5b.broken_assembly), encoding="utf-8"
                        )
                        (t5b_dir / f"{sn}_d{d_idx}_{defect}_clean.ldr").write_text(
                            export_assembly_to_ldr(t5b.clean_reference), encoding="utf-8"
                        )
                        t5b_manifest.append(
                            {
                                "case_id": t5b.case_id,
                                "set_num": sn,
                                "bucket": bucket,
                                "defect_type": defect,
                                "target_instance_ids": list(t5b.target_instance_ids),
                                "untouched_count": len(t5b.untouched_instance_ids),
                            }
                        )

            if len(found) == len(bucket_by_set):
                break

    (t5a_dir / "manifest.json").write_text(json.dumps(t5a_manifest, indent=2) + "\n", encoding="utf-8")
    (t5b_dir / "manifest.json").write_text(json.dumps(t5b_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[OMR Held-out] Materialized {len(found)}/{len(bucket_by_set)} sets (lock {digest[:12]}...)")
    print(f"[T5-A] Generated {len(t5a_manifest)} lossless simplification cases -> {t5a_dir}")
    print(f"[T5-B] Generated {len(t5b_manifest)} localized defect cases -> {t5b_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize frozen CreatorBench datasets locally")
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / "splits" / "splits_lock.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    materialize_benchmark(args.lock, args.out, seed=args.seed)


if __name__ == "__main__":
    main()
