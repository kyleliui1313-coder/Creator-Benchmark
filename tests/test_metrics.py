"""Unit tests for CreatorBench v1.0 deterministic evaluators & anti-hacking gates."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from creator_bench.geometry import (
    delta_e_lab,
    part_entropy_bits,
    rot_y,
    spearman_corr,
    symmetric_rotation_error_deg,
)
from creator_bench.matching import linear_sum_assignment_min_cost
from creator_bench.metrics import (
    compute_craft_score,
    compute_t2_minus_t1_delta,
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
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import (
    AnchorPoint,
    Assembly,
    PartInstance,
    PhysicsReport,
    SurfaceSample,
)
from creator_bench.scorecard import (
    build_scorecard,
    diff_scorecards_markdown,
    validate_splits_lock,
)


def _stacked_two_bricks(penetration_mm: float = 0.0, gap_mm: float = 0.0) -> Assembly:
    y2_min = 9.6 - penetration_mm + gap_mm
    y2_max = y2_min + 9.6
    return Assembly(
        assembly_id="two_bricks",
        parts=[
            PartInstance(
                instance_id="b1",
                part_id="3001.dat",
                translation_mm=(0.0, 4.8, 0.0),
                symmetry_group="c2_y",
                aabb_min_mm=(-16.0, 0.0, -8.0),
                aabb_max_mm=(16.0, 9.6, 8.0),
            ),
            PartInstance(
                instance_id="b2",
                part_id="3003.dat",
                translation_mm=(0.0, 0.5 * (y2_min + y2_max), 0.0),
                symmetry_group="c4_y",
                aabb_min_mm=(-8.0, y2_min, -8.0),
                aabb_max_mm=(8.0, y2_max, 8.0),
            ),
        ],
        surface=SurfaceSample(
            points_mm=((-8.0, 4.8, 0.0), (8.0, 4.8, 0.0), (0.0, y2_max, 0.0)),
            normals=((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ),
    )


class TestCreatorBenchmark(unittest.TestCase):
    def test_physics_gate_005mm_and_floating(self) -> None:
        ok = evaluate_physics_gate(_stacked_two_bricks(penetration_mm=0.04))
        self.assertTrue(ok.phys_valid)

        pen_fail = evaluate_physics_gate(_stacked_two_bricks(penetration_mm=0.08))
        self.assertFalse(pen_fail.phys_valid)
        self.assertIn("penetration", pen_fail.reason)

        float_fail = evaluate_physics_gate(_stacked_two_bricks(gap_mm=5.0))
        self.assertFalse(float_fail.phys_valid)
        self.assertEqual(float_fail.connected_components, 2)

    def test_symmetry_and_hungarian(self) -> None:
        self.assertAlmostEqual(
            symmetric_rotation_error_deg(rot_y(180.0), rot_y(0.0), "c2_y"), 0.0, places=5
        )
        self.assertAlmostEqual(
            symmetric_rotation_error_deg(rot_y(90.0), rot_y(0.0), "c4_y"), 0.0, places=5
        )
        self.assertAlmostEqual(
            symmetric_rotation_error_deg(rot_y(90.0), rot_y(0.0), "identity"), 90.0, places=5
        )
        assign = linear_sum_assignment_min_cost([[9.0, 1.0], [2.0, 8.0]])
        self.assertEqual(assign, [(0, 1), (1, 0)])

    def test_t1_constrained_inventory_gate(self) -> None:
        gt = _stacked_two_bricks()
        # Symmetric 180-deg rotation on c2_y brick should still get 0 deg error and PA@2mm = 1.0
        pred_ok = Assembly(
            assembly_id="pred_ok",
            parts=[
                PartInstance(
                    "b1", "3001.dat", (0.0, 4.8, 0.0), rotation=rot_y(180.0),
                    symmetry_group="c2_y", aabb_min_mm=(-16.0, 0.0, -8.0), aabb_max_mm=(16.0, 9.6, 8.0),
                ),
                PartInstance(
                    "b2", "3003.dat", (0.0, 14.4, 0.0), rotation=rot_y(90.0),
                    symmetry_group="c4_y", aabb_min_mm=(-8.0, 9.6, -8.0), aabb_max_mm=(8.0, 19.2, 8.0),
                ),
            ],
            surface=gt.surface,
        )
        res = evaluate_t1_case(pred_ok, gt)
        self.assertEqual(res["PhysValid"], 1.0)
        self.assertEqual(res["InvCompliant"], 1.0)
        self.assertAlmostEqual(res["RotErr_deg"], 0.0, places=5)
        self.assertAlmostEqual(res["PA@2mm"], 1.0, places=5)

        # Exceeding inventory count must zero out gated PA@2mm
        pred_cheat = Assembly(
            assembly_id="pred_cheat",
            parts=pred_ok.parts + [
                PartInstance(
                    "extra", "3003.dat", (0.0, 24.0, 0.0),
                    aabb_min_mm=(-8.0, 19.2, -8.0), aabb_max_mm=(8.0, 28.8, 8.0),
                )
            ],
        )
        res_cheat = evaluate_t1_case(pred_cheat, gt)
        self.assertEqual(res_cheat["InvCompliant"], 0.0)
        self.assertEqual(res_cheat["PA@2mm"], 0.0)

    def test_t2_open_vocab_and_delta(self) -> None:
        gt = _stacked_two_bricks()
        pred = _stacked_two_bricks()
        r2 = evaluate_t2_case(
            pred, gt, pred_fg_rgb=[(255, 0, 0)], gt_fg_rgb=[(255, 0, 0)]
        )
        self.assertEqual(r2["PhysValid"], 1.0)
        self.assertAlmostEqual(r2["F-Score@2mm"], 1.0, places=5)
        self.assertAlmostEqual(r2["NormalCons"], 1.0, places=5)
        self.assertAlmostEqual(r2["ColorΔE"], 0.0, places=5)
        self.assertGreater(delta_e_lab((255, 0, 0), (0, 0, 255)), 50.0)

        delta = compute_t2_minus_t1_delta({"PhysValid": 0.9, "CD_mm": 1.0}, {"PhysValid": 0.8, "CD_mm": 1.5})
        self.assertAlmostEqual(delta["Delta_PhysValid"], -0.1, places=5)
        self.assertAlmostEqual(delta["Delta_CD_mm"], 0.5, places=5)

    def test_t3_real_world_and_craft_score(self) -> None:
        self.assertAlmostEqual(compute_craft_score(1.0, 1.0, 1.0, 1.0), 1.0, places=5)
        self.assertAlmostEqual(spearman_corr([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]), 1.0, places=5)
        pred = _stacked_two_bricks()
        res = evaluate_t3_case(
            pred,
            input_mask=[1, 1, 0, 0],
            rendered_view_masks=[[0, 0, 1, 1], [1, 1, 0, 0]],
            input_depth_fg=[1.0, 2.0, 3.0],
            best_view_depth_fg=[2.0, 4.0, 6.0],
            input_dino_emb=[1.0, 0.0],
            rendered_view_dino_embs=[[0.0, 1.0], [1.0, 0.0]],
            skin_ratio=0.8,
            anti_step=0.9,
            part_compactness=0.7,
        )
        self.assertAlmostEqual(res["Sil-IoU"], 1.0, places=5)
        self.assertAlmostEqual(res["Depth-Corr"], 1.0, places=5)
        self.assertAlmostEqual(res["VisSim"], 1.0, places=5)
        self.assertGreater(res["CraftScore"], 0.8)

    def test_t4_unseen_parts_usage_gate(self) -> None:
        surf = _stacked_two_bricks().surface
        assert surf is not None
        t4a = evaluate_t4a_probe(
            pred_occ_grid=[1, 1, 0],
            gt_occ_grid=[1, 1, 0],
            pred_surface=surf,
            gt_surface=surf,
            pred_contact_probs=[0.95, 0.85, 0.05],
            gt_contact_labels=[1, 1, 0],
            pred_anchors=[AnchorPoint((0.0, 0.0, 0.0), (0.0, 1.0, 0.0))],
            gt_anchors=[AnchorPoint((0.5, 0.0, 0.0), (0.0, 1.0, 0.0))],
        )
        self.assertAlmostEqual(t4a["Occ-IoU"], 1.0, places=5)
        self.assertAlmostEqual(t4a["Contact-AP"], 1.0, places=5)
        self.assertAlmostEqual(t4a["AnchorRecall@(1.5mm,10deg)"], 1.0, places=5)

        gt = Assembly(
            assembly_id="t4_gt",
            parts=[
                PartInstance("p1", "3001.dat", (0.0, 4.8, 0.0), aabb_min_mm=(-16, 0, -8), aabb_max_mm=(16, 9.6, 8)),
                PartInstance("p2", "custom_clip.stl", (0.0, 14.4, 0.0), is_unseen_part=True, aabb_min_mm=(-8, 9.6, -8), aabb_max_mm=(8, 19.2, 8)),
            ],
        )
        # Model avoids the unseen part by substituting a known brick -> UnseenUsage% = 0 -> gate fails
        pred_avoid = Assembly(
            assembly_id="t4_avoid",
            parts=[
                PartInstance("p1", "3001.dat", (0.0, 4.8, 0.0), aabb_min_mm=(-16, 0, -8), aabb_max_mm=(16, 9.6, 8)),
                PartInstance("p2", "3003.dat", (0.0, 14.4, 0.0), aabb_min_mm=(-8, 9.6, -8), aabb_max_mm=(8, 19.2, 8)),
            ],
        )
        res_avoid = evaluate_t4b_assembly(pred_avoid, gt, unseen_part_ids=["custom_clip.stl"], t1_reference_pa2mm=0.9)
        self.assertEqual(res_avoid["UnseenUsage%"], 0.0)
        self.assertEqual(res_avoid["UsageGatePass"], 0.0)
        self.assertEqual(res_avoid["PA@2mm"], 0.0)
        self.assertEqual(res_avoid["DropRatio"], 0.0)

    def test_t5_simplification_fidelity_gate_and_local_edit(self) -> None:
        opt = _stacked_two_bricks()
        frag = Assembly(
            assembly_id="frag",
            parts=opt.parts + [
                PartInstance("b3", "3024.dat", (0.0, 24.0, 0.0), aabb_min_mm=(-4, 19.2, -4), aabb_max_mm=(4, 28.8, 4)),
                PartInstance("b4", "3024.dat", (0.0, 33.6, 0.0), aabb_min_mm=(-4, 28.8, -4), aabb_max_mm=(4, 38.4, 4)),
            ],
            surface=opt.surface,
        )
        # Valid lossless simplification recovers 100% of optimal count
        res_ok = evaluate_t5a_simplification(opt, frag, opt)
        self.assertEqual(res_ok["FidelityGate"], 1.0)
        self.assertAlmostEqual(res_ok["OptRecovery%"], 1.0, places=5)

        # Destructive deletion breaks outer surface -> FidelityGate = 0 -> ValidReduct% = 0
        bad_surf = Assembly(
            assembly_id="bad_del",
            parts=[opt.parts[0]],
            surface=SurfaceSample(
                points_mm=((50.0, 50.0, 50.0),),
                normals=((0.0, 0.0, 1.0),),
            ),
        )
        res_bad = evaluate_t5a_simplification(bad_surf, frag, opt)
        self.assertEqual(res_bad["FidelityGate"], 0.0)
        self.assertEqual(res_bad["ValidReduct%"], 0.0)

        # T5-B localized edit: moving untouched part fails preservation gate
        after_moved = Assembly(
            assembly_id="moved",
            parts=[
                PartInstance("b1", "3001.dat", (5.0, 4.8, 0.0), aabb_min_mm=(-11, 0, -8), aabb_max_mm=(21, 9.6, 8)),
                opt.parts[1],
            ],
        )
        res_edit = evaluate_t5b_local_edit(
            opt, after_moved, untouched_instance_ids=["b1"], defect_resolved=True
        )
        self.assertEqual(res_edit["PreservRate%"], 0.0)
        self.assertEqual(res_edit["DefectFixed%"], 0.0)

    def test_t6_free_and_scale_stress(self) -> None:
        s1 = _stacked_two_bricks()
        s1.step_latency_ms = 10.0
        s2 = Assembly(
            assembly_id="large_folded",
            parts=[
                PartInstance(
                    "g1", "sub_wing", (0.0, 4.8, 0.0),
                    is_folded_group=True, folded_children_count=50,
                    aabb_min_mm=(-16, 0, -8), aabb_max_mm=(16, 9.6, 8),
                ),
                PartInstance(
                    "g2", "3001.dat", (0.0, 14.4, 0.0),
                    aabb_min_mm=(-8, 9.6, -8), aabb_max_mm=(8, 19.2, 8),
                ),
            ],
            surface=s1.surface,
            num_action_steps=20,
            step_latency_ms=11.5,
            physics_override=PhysicsReport(True, 0.01, 1, True),
        )
        r6a = evaluate_t6a_free_generation([s1, s2], craft_scores=[0.8, 0.9])
        self.assertEqual(r6a["Free-PhysValid"], 1.0)
        self.assertGreater(r6a["DivParts"], 0.0)
        self.assertAlmostEqual(r6a["CraftScore"], 0.85, places=5)

        r6b = evaluate_t6b_scale_stress([s1], [s1], [s2])
        self.assertAlmostEqual(r6b["ScaleRetention"], 1.0, places=5)
        self.assertAlmostEqual(r6b["LatencyRatio"], 1.15, places=5)
        self.assertGreater(r6b["FoldCoverage%"], 0.9)
        self.assertGreater(r6b["StepSaved%"], 0.5)
        self.assertAlmostEqual(part_entropy_bits({"a": 2, "b": 2}), 1.0, places=5)

    def test_lockfile_and_scorecard_diff(self) -> None:
        lock_path = Path(__file__).resolve().parent.parent / "splits" / "splits_lock.json"
        ok, errors, digest = validate_splits_lock(lock_path)
        self.assertTrue(ok, msg=f"Lock validation errors: {errors}")
        self.assertEqual(len(digest), 64)

        b = build_scorecard("v1.1", {"T1": {"PA@2mm": 0.60, "CD_mm": 2.40}})
        c = build_scorecard("creator-base", {"T1": {"PA@2mm": 0.80, "CD_mm": 1.20}})
        md = diff_scorecards_markdown(b, c)
        self.assertIn("BETTER", md)
        self.assertNotIn("REGRESSION", md)


if __name__ == "__main__":
    unittest.main()
