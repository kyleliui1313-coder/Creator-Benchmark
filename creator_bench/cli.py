"""CLI entrypoint for Creator-Benchmark (CreatorBench v1.0)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from creator_bench.generators.t4_external_meshes import generate_t4_external_mesh_suite
from creator_bench.geometry import rot_y
from creator_bench.ldraw import parse_mpd_file
from creator_bench.leakage import ZeroLeakageGuard
from creator_bench.llm_eval import (
    OpenAICompatClient,
    evaluate_llm_tracks,
    export_manual_prompt_pack,
    score_manual_ldr_directory,
)
from creator_bench.mesh_backend import ensure_surface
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

    p_llm = sub.add_parser(
        "eval-llm",
        help="Evaluate any OpenAI-compatible LLM/VLM on CreatorBench tracks (T5A, T5B, T6A, T3)",
    )
    p_llm.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    p_llm.add_argument("--model", type=str, required=True)
    p_llm.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    p_llm.add_argument("--tracks", type=str, default="T5A,T5B,T6A", help="Comma-separated: T5A,T5B,T6A,T3")
    p_llm.add_argument("--limit", type=int, default=4, help="Max cases per track")
    p_llm.add_argument("--temperature", type=float, default=0.2)
    p_llm.add_argument("--max-tokens", type=int, default=4096)
    p_llm.add_argument("--out", type=Path, required=True, help="Output directory for responses & scorecard.json")

    p_exp = sub.add_parser(
        "export-llm-prompts",
        help="Export standalone Markdown prompts for manual web-chat testing (ChatGPT/Gemini/Claude/DeepSeek)",
    )
    p_exp.add_argument("--tracks", type=str, default="T5A,T5B,T6A,T3")
    p_exp.add_argument("--limit", type=int, default=4)
    p_exp.add_argument("--out", type=Path, required=True)

    p_score = sub.add_parser(
        "score-llm-dir",
        help="Score a directory of manual LLM outputs against an exported prompt pack",
    )
    p_score.add_argument("--pack", type=Path, required=True, help="Directory created by export-llm-prompts")
    p_score.add_argument("--responses", type=Path, required=True, help="Directory containing <case_id>.txt/.ldr")
    p_score.add_argument("--model-id", type=str, required=True)
    p_score.add_argument("--out", type=Path, required=True, help="Output scorecard JSON path")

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
        pred_asm = ensure_surface(parse_mpd_file(args.pred))
        gt_asm = ensure_surface(parse_mpd_file(args.gt))
        res = evaluate_t1_case(pred_asm, gt_asm)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "eval-llm":
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            print(f"ERROR: Environment variable {args.api_key_env} is not set.", file=sys.stderr)
            return 1
        tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
        client = OpenAICompatClient(
            base_url=args.base_url,
            model=args.model,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        card = evaluate_llm_tracks(client, tracks=tracks, out_dir=args.out, limit_per_track=args.limit)
        print(format_scorecard_markdown(card))
        return 0

    if args.command == "export-llm-prompts":
        tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
        manifest_path = export_manual_prompt_pack(args.out, tracks=tracks, limit_per_track=args.limit)
        print(f"Exported manual prompt pack -> {args.out}")
        print(f"Manifest: {manifest_path}")
        print(f"Drop LLM replies as <case_id>.txt into {args.out / 'responses'}, then run score-llm-dir.")
        return 0

    if args.command == "score-llm-dir":
        card = score_manual_ldr_directory(
            pack_dir=args.pack,
            responses_dir=args.responses,
            model_id=args.model_id,
            out_json=args.out,
        )
        print(format_scorecard_markdown(card))
        return 0

    if args.command == "self-test":
        return _run_self_test()

    return 1


if __name__ == "__main__":
    sys.exit(main())
