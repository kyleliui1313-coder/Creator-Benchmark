"""Unit tests for LDraw parser/exporter, ZeroLeakageGuard, and T4/T5 generators."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from creator_bench.generators import (
    generate_t4_external_mesh_suite,
    generate_t5a_fragmentation_case,
    generate_t5b_defect_case,
)
from creator_bench.geometry import geodesic_rotation_error_deg, rot_y
from creator_bench.ldraw import (
    export_assembly_to_ldr,
    infer_symmetry_group,
    ldraw_color_to_rgb,
    parse_mpd_text,
)
from creator_bench.leakage import ZeroLeakageGuard
from creator_bench.metrics import evaluate_t5a_simplification, evaluate_t5b_local_edit
from creator_bench.schemas import Assembly, PartInstance, SurfaceSample

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = REPO_ROOT / "splits" / "splits_lock.json"


class TestPipelinesAndLock(unittest.TestCase):
    def test_mpd_parser_preserves_colors_inheritance_and_arbitrary_angle(self) -> None:
        # 37-degree rotation around Y in LDraw
        ang = math.radians(37.0)
        c, s = math.cos(ang), math.sin(ang)
        mpd = f"""0 FILE main.ldr
1 4 0 0 0 1 0 0 0 1 0 0 0 1 sub_arm.ldr
1 1 20 -24 0 {c:.6f} 0 {s:.6f} 0 1 0 {-s:.6f} 0 {c:.6f} 3001.dat
0 STEP
0 FILE sub_arm.ldr
1 16 0 0 0 1 0 0 0 1 0 0 0 1 3003.dat
"""
        asm = parse_mpd_text(mpd, assembly_id="test_mpd")
        self.assertEqual(asm.num_parts, 2)
        # First part inherited color 4 (Red) via color 16 in sub_arm.ldr!
        self.assertEqual(asm.parts[0].part_id, "3003.dat")
        self.assertEqual(asm.parts[0].color_id, 4)
        self.assertEqual(ldraw_color_to_rgb(4), (201, 26, 9))
        self.assertEqual(infer_symmetry_group("3003.dat"), "c4_y")

        # Second part has exact mm translation (20*0.4=8.0, -(-24)*0.4=9.6, 0.0) & color 1 (Blue)
        self.assertEqual(asm.parts[1].part_id, "3001.dat")
        self.assertEqual(asm.parts[1].color_id, 1)
        self.assertAlmostEqual(asm.parts[1].translation_mm[0], 8.0, places=4)
        self.assertAlmostEqual(asm.parts[1].translation_mm[1], 9.6, places=4)

        # Round-trip export -> re-parse preserves exact continuous rotation and translation
        ldr_out = export_assembly_to_ldr(asm)
        re_asm = parse_mpd_text(ldr_out, assembly_id="roundtrip")
        self.assertEqual(re_asm.num_parts, 2)
        self.assertEqual(re_asm.parts[1].color_id, 1)
        self.assertAlmostEqual(
            geodesic_rotation_error_deg(re_asm.parts[1].rotation, asm.parts[1].rotation),
            0.0,
            places=3,
        )

    def test_t5a_fragmentation_and_t5b_defect_generators(self) -> None:
        surf = SurfaceSample(
            points_mm=((-16.0, 4.8, 0.0), (16.0, 4.8, 0.0), (0.0, 9.6, 0.0)),
            normals=((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        )
        base = Assembly(
            assembly_id="car_chassis",
            parts=[
                PartInstance(
                    "p1", "3001.dat", (0.0, 4.8, 0.0), rotation=rot_y(30.0),
                    symmetry_group="c2_y", aabb_min_mm=(-16, 0, -8), aabb_max_mm=(16, 9.6, 8),
                ),
                PartInstance(
                    "p2", "3020.dat", (0.0, 11.2, 0.0), rotation=rot_y(30.0),
                    symmetry_group="c2_y", aabb_min_mm=(-16, 9.6, -8), aabb_max_mm=(16, 12.8, 8),
                ),
            ],
            surface=surf,
        )
        t5a_case = generate_t5a_fragmentation_case(base, split_fraction=1.0, seed=7)
        self.assertEqual(t5a_case.num_split_parents, 2)
        self.assertEqual(t5a_case.fragmented_input.num_parts, 4)
        self.assertEqual(t5a_case.reducible_parts, 2)

        # Recovering the clean assembly yields 100% OptRecovery%
        t5a_res = evaluate_t5a_simplification(base, t5a_case.fragmented_input, t5a_case.optimal_reference)
        self.assertEqual(t5a_res["FidelityGate"], 1.0)
        self.assertAlmostEqual(t5a_res["OptRecovery%"], 1.0, places=5)

        # T5-B floating offset breaks connectivity; restoring clean assembly passes PreservRate%=1.0
        t5b_case = generate_t5b_defect_case(base, defect_type="floating_offset", target_index=1, seed=7)
        self.assertEqual(t5b_case.untouched_instance_ids, ("p1",))
        t5b_res = evaluate_t5b_local_edit(
            t5b_case.broken_assembly,
            t5b_case.clean_reference,
            untouched_instance_ids=t5b_case.untouched_instance_ids,
            defect_resolved=True,
        )
        self.assertEqual(t5b_res["DefectFixed%"], 1.0)
        self.assertEqual(t5b_res["PreservRate%"], 1.0)

    def test_t4_external_stl_hashes_match_frozen_lock(self) -> None:
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(lock["status"], "frozen_v1.0")
        assets = generate_t4_external_mesh_suite()
        self.assertEqual(len(assets), 40)
        computed_hashes = [a.sha256 for a in assets]
        self.assertEqual(
            computed_hashes,
            lock["zero_leakage_exclusions"]["excluded_external_mesh_hashes"],
        )
        for asset in assets:
            self.assertTrue(asset.stl_text.startswith(f"solid {asset.asset_id}"))
            self.assertGreaterEqual(len(asset.gt_anchors), 3)

    def test_zero_leakage_guard_on_frozen_lock(self) -> None:
        guard = ZeroLeakageGuard.from_lockfile(LOCK_PATH)
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        excl = lock["zero_leakage_exclusions"]

        sample_heldout_set = excl["heldout_omr_set_ids"]["vehicles"][0]
        sample_unseen_part = excl["excluded_ldraw_part_ids"][0]

        self.assertFalse(guard.check_part_id(sample_unseen_part))
        self.assertTrue(guard.check_part_id("3001.dat"))

        v_set = guard.check_omr_set(sample_heldout_set, ["3001.dat"])
        self.assertTrue(any(v.kind == "heldout_omr_set" for v in v_set))

        v_part = guard.check_omr_set("99999-1", ["3001.dat", sample_unseen_part])
        self.assertTrue(any(v.kind == "excluded_unseen_part" for v in v_part))

        v_clean = guard.check_omr_set("99999-1", ["3001.dat", "3023.dat"])
        self.assertEqual(v_clean, [])

    def test_t3_real_world_80_images_match_frozen_lock(self) -> None:
        import hashlib

        manifest_path = REPO_ROOT / "splits" / "t3_real_world_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

        items = manifest["items"]
        self.assertEqual(len(items), 80)
        self.assertEqual(sum(1 for it in items if it["is_human_calibration"]), 20)

        locked_hashes = lock["zero_leakage_exclusions"]["heldout_real_world_image_hashes"]
        self.assertEqual(len(locked_hashes), 80)

        actual_hashes = []
        for it in items:
            img_path = REPO_ROOT / it["file"]
            self.assertTrue(img_path.exists(), msg=f"Missing T3 image: {img_path}")
            h = hashlib.sha256(img_path.read_bytes()).hexdigest()
            self.assertEqual(h, it["sha256"])
            actual_hashes.append(h)

        self.assertEqual(actual_hashes, locked_hashes)
        guard = ZeroLeakageGuard.from_lockfile(LOCK_PATH)
        violations = guard.audit_manifest({}, image_hashes=[actual_hashes[0]])
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].kind, "heldout_real_world_image")


if __name__ == "__main__":
    unittest.main()
