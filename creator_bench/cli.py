"""CLI entrypoint for Creator-Benchmark (CreatorBench v1.0)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from creator_bench.generators.t4_external_meshes import generate_t4_external_mesh_suite
from creator_bench.geometry import rot_y
from creator_bench.ldraw import parse_mpd_file
from creator_bench.leakage import ZeroLeakageGuard
from creator_bench.metrics import (
    evaluate_t1_case,
    evaluate_t2_case,
    evaluate_t3_case,
    evaluate_t4a_probe,
    evaluate_t4b_assembly,
    evaluate_t5a_simplification,
    evaluate_t5b_local_edit,
    evaluate_t6a_free_generation,
    evaluate_t6b_scale_stress,
)
from creator_bench.schemas import (
    AnchorPoint,
    Assembly,
    PartInstance,
    Scorecard,
    SurfaceSample,
)
from creator_bench.scorecard import (
    build_scorecard,
    diff_scorecards_markdown,
    format_scorecard_markdown,
    validate_splits_lock,
)


def _run_self_test() -> int:
    """Run a deterministic synthetic self-test covering T1-T6."""
    surf = SurfaceSample(
        points_mm=((-8.0, 4.8, 0.0), (8.0, 4.8, 0.0), (0.0, 9.6, 0.0)),
        normals=((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    )
    gt_asm = Assembly(
        assembly_id="demo_gt",
        parts=[
            PartInstance(
                instance_id="p1",
                part_id="3001.dat",
                translation_mm=(0.0, 4.8, 0.0),
                symmetry_group="c2_y",
                aabb_min_mm=(-16.0, 0.0, -8.0),
                aabb_max_mm=(16.0, 9.6, 8.0),
            ),
            PartInstance(
                instance_id="p2",
                part_id="unseen_hinge.glb",
                translation_mm=(0.0, 14.4, 0.0),
                is_unseen_part=True,
                aabb_min_mm=(-8.0, 9.6, -8.0),
                aabb_max_mm=(8.0, 19.2, 8.0),
            ),
        ],
        surface=surf,
        num_action_steps=2,
        step_latency_ms=12.0,
    )
    pred_asm = Assembly(
        assembly_id="demo_pred",
        parts=[
            PartInstance(
                instance_id="p1",
                part_id="3001.dat",
                translation_mm=(0.0, 4.8, 0.0),
                rotation=rot_y(180.0),
                symmetry_group="c2_y",
                aabb_min_mm=(-16.0, 0.0, -8.0),
                aabb_max_mm=(16.0, 9.6, 8.0),
            ),
            PartInstance(
                instance_id="p2",
                part_id="unseen_hinge.glb",
                translation_mm=(0.5, 14.4, 0.0),
                is_unseen_part=True,
                aabb_min_mm=(-7.5, 9.6, -8.0),
                aabb_max_mm=(8.5, 19.2, 8.0),
            ),
        ],
        surface=surf,
        num_action_steps=2,
        step_latency_ms=13.2,
    )

    t1 = evaluate_t1_case(pred_asm, gt_asm)
    t2 = evaluate_t2_case(
        pred_asm, gt_asm, pred_fg_rgb=[(200, 30, 30)], gt_fg_rgb=[(205, 32, 30)]
    )
    t3 = evaluate_t3_case(
        pred_asm,
        input_mask=[1, 1, 1, 0],
        rendered_view_masks=[[1, 1, 1, 0], [1, 0, 0, 0]],
        input_depth_fg=[1.0, 2.0, 3.0],
        best_view_depth_fg=[1.1, 2.1, 3.2],
        input_dino_emb=[1.0, 0.0, 0.0],
        rendered_view_dino_embs=[[0.98, 0.2, 0.0], [0.95, 0.3, 0.0]],
        skin_ratio=0.85,
        anti_step=0.90,
        part_compactness=0.80,
    )
    t4a = evaluate_t4a_probe(
        pred_occ_grid=[1, 1, 0, 0],
        gt_occ_grid=[1, 1, 0, 0],
        pred_surface=surf,
        gt_surface=surf,
        pred_contact_probs=[0.9, 0.1, 0.8, 0.2],
        gt_contact_labels=[1, 0, 1, 0],
        pred_anchors=[AnchorPoint((0.0, 9.6, 0.0), (0.0, 1.0, 0.0))],
        gt_anchors=[AnchorPoint((0.2, 9.6, 0.0), (0.0, 1.0, 0.0))],
    )
    t4b = evaluate_t4b_assembly(
        pred_asm, gt_asm, unseen_part_ids=["unseen_hinge.glb"], t1_reference_pa2mm=t1["PA@2mm"]
    )
    frag_asm = Assembly(
        assembly_id="frag",
        parts=gt_asm.parts + [
            PartInstance("p3", "3024.dat", (8.0, 14.4, 0.0), aabb_min_mm=(8.0, 9.6, -4.0), aabb_max_mm=(16.0, 19.2, 4.0)),
            PartInstance("p4", "3024.dat", (-8.0, 14.4, 0.0), aabb_min_mm=(-16.0, 9.6, -4.0), aabb_max_mm=(-8.0, 19.2, 4.0)),
        ],
        surface=surf,
    )
    t5a = evaluate_t5a_simplification(pred_asm, frag_asm, gt_asm)
    t5b = evaluate_t5b_local_edit(
        gt_asm, pred_asm, untouched_instance_ids=["p1"], defect_resolved=True, min_expected_edit_steps=2
    )
    t6a = evaluate_t6a_free_generation([gt_asm, pred_asm], craft_scores=[0.85, 0.88])
    t6b = evaluate_t6b_scale_stress([gt_asm], [gt_asm], [pred_asm])

    card = build_scorecard(
        model_id="synthetic-self-test",
        tracks={
            "T1": {"PhysValid": t1["PhysValid"], "PA@2mm": t1["PA@2mm"], "PartMM_mm": t1["PartMM_mm"]},
            "T2": {"PhysValid": t2["PhysValid"], "F-Score@2mm": t2["F-Score@2mm"], "ColorΔE": t2["ColorΔE"]},
            "T3": {"PhysValid": t3["PhysValid"], "Sil-IoU": t3["Sil-IoU"], "CraftScore": t3["CraftScore"]},
            "T4": {"Occ-IoU": t4a["Occ-IoU"], "UnseenUsage%": t4b["UnseenUsage%"], "DropRatio": t4b["DropRatio"]},
            "T5": {"OptRecovery%": t5a["OptRecovery%"], "DefectFixed%": t5b["DefectFixed%"], "PreservRate%": t5b["PreservRate%"]},
            "T6": {"Free-PhysValid": t6a["Free-PhysValid"], "ScaleRetention": t6b["ScaleRetention"], "LatencyRatio": t6b["LatencyRatio"]},
        },
    )
    print(format_scorecard_markdown(card))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="creator-bench", description="CreatorBench v1.0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("validate-lock", help="Validate splits_lock.json integrity")
    p_lock.add_argument("lock_path", type=Path)

    p_diff = sub.add_parser("diff", help="Diff two Scorecard JSON files")
    p_diff.add_argument("baseline", type=Path)
    p_diff.add_argument("candidate", type=Path)

    p_stl = sub.add_parser("export-t4-stl", help="Export 40 procedural T4 Set-X .stl parts + GT anchors")
    p_stl.add_argument("out_dir", type=Path)

    p_audit = sub.add_parser("audit-leakage", help="Audit a training manifest JSON against splits_lock.json")
    p_audit.add_argument("--lock", type=Path, required=True)
    p_audit.add_argument("--manifest", type=Path, required=True)

    p_t1 = sub.add_parser("eval-ldr-t1", help="Evaluate a predicted .ldr/.mpd against GT .ldr/.mpd on T1")
    p_t1.add_argument("--pred", type=Path, required=True)
    p_t1.add_argument("--gt", type=Path, required=True)

    sub.add_parser("self-test", help="Run built-in T1-T6 synthetic self-test")

    args = parser.parse_args(argv)

    if args.command == "validate-lock":
        ok, errors, digest = validate_splits_lock(args.lock_path)
        print(f"Lock file: {args.lock_path}")
        print(f"Canonical SHA-256: {digest}")
        if ok:
            print("Status: VALID")
            return 0
        print("Status: INVALID")
        for err in errors:
            print(f"  - {err}")
        return 1

    if args.command == "diff":
        base = Scorecard.from_dict(json.loads(args.baseline.read_text(encoding="utf-8")))
        cand = Scorecard.from_dict(json.loads(args.candidate.read_text(encoding="utf-8")))
        print(diff_scorecards_markdown(base, cand))
        return 0

    if args.command == "export-t4-stl":
        assets = generate_t4_external_mesh_suite(out_dir=args.out_dir)
        meta = [
            {
                "asset_id": a.asset_id,
                "family": a.family,
                "sha256": a.sha256,
                "dims_mm": list(a.dims_mm),
                "gt_anchors": [
                    {
                        "position_mm": list(an.position_mm),
                        "normal": list(an.normal),
                        "anchor_type": an.anchor_type,
                    }
                    for an in a.gt_anchors
                ],
            }
            for a in assets
        ]
        (args.out_dir / "anchors_manifest.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Exported {len(assets)} T4 Set-X .stl meshes + anchors_manifest.json to {args.out_dir}")
        return 0

    if args.command == "audit-leakage":
        guard = ZeroLeakageGuard.from_lockfile(args.lock)
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        violations = guard.audit_manifest(
            training_sets=manifest.get("training_sets", {}),
            external_mesh_hashes=manifest.get("external_mesh_hashes", []),
            image_hashes=manifest.get("image_hashes", []),
        )
        if not violations:
            print(f"CLEAN: 0 leakage violations against lock {guard.lock_sha256[:12]}...")
            return 0
        print(f"LEAKAGE DETECTED: {len(violations)} violation(s)!")
        for v in violations[:20]:
            print(f"  [{v.kind}] {v.item_id}: {v.detail}")
        return 1

    if args.command == "eval-ldr-t1":
        pred_asm = parse_mpd_file(args.pred)
        gt_asm = parse_mpd_file(args.gt)
        res = evaluate_t1_case(pred_asm, gt_asm)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "self-test":
        return _run_self_test()

    return 1


if __name__ == "__main__":
    sys.exit(main())
