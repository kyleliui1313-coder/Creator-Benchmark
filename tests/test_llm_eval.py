"""Unit tests for outer-surface sampler and LLM/VLM evaluation harness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from creator_bench.geometry import surface_geometry_metrics
from creator_bench.llm_eval import (
    extract_ldraw_from_response,
    export_manual_prompt_pack,
    score_manual_ldr_directory,
)
from creator_bench.mesh_backend import sample_assembly_outer_surface
from creator_bench.schemas import Assembly, PartInstance


class TestLLMEvalHarness(unittest.TestCase):
    def test_outer_surface_culls_internal_touching_seam(self) -> None:
        # 1x (2x4 brick 3001.dat) vs 2x (2x2 bricks 3003.dat) side-by-side along X
        single = Assembly(
            assembly_id="single_2x4",
            parts=[
                PartInstance(
                    "p1", "3001.dat", (0.0, 4.8, 0.0),
                    aabb_min_mm=(-16, 0, -8), aabb_max_mm=(16, 9.6, 8),
                )
            ],
        )
        split = Assembly(
            assembly_id="two_2x2",
            parts=[
                PartInstance(
                    "s1", "3003.dat", (-8.0, 4.8, 0.0),
                    aabb_min_mm=(-16, 0, -8), aabb_max_mm=(0, 9.6, 8),
                ),
                PartInstance(
                    "s2", "3003.dat", (8.0, 4.8, 0.0),
                    aabb_min_mm=(0, 0, -8), aabb_max_mm=(16, 9.6, 8),
                ),
            ],
        )
        surf_single = sample_assembly_outer_surface(single, grid_step_mm=4.0)
        surf_split = sample_assembly_outer_surface(split, grid_step_mm=4.0)
        geom = surface_geometry_metrics(surf_split, surf_single, tau_mm=1.0)
        # Internal touching face at X=0 is culled -> outer surfaces match identically!
        self.assertAlmostEqual(geom["CD_mm"], 0.0, places=4)
        self.assertAlmostEqual(geom["NormalCons"], 1.0, places=4)
        self.assertAlmostEqual(geom["F-Score"], 1.0, places=4)

    def test_extract_ldraw_strips_think_and_picks_last_block(self) -> None:
        resp = """<think>
Let me draft a broken attempt first:
```ldraw
1 4 0 0 0 1 0 0 0 1 0 0 0 1 3005.dat
```
Now let me refine it to two stacked bricks.
</think>
Here is the final assembly:
```ldraw
0 Final Model
1 4 0 -12 0 1 0 0 0 1 0 0 0 1 3001.dat
1 1 0 -36 0 1 0 0 0 1 0 0 0 1 3003.dat
```
"""
        ext = extract_ldraw_from_response(resp, assembly_id="think_test")
        self.assertTrue(ext.parse_valid)
        self.assertEqual(ext.assembly.num_parts, 2)
        self.assertEqual(ext.assembly.parts[0].part_id, "3001.dat")
        self.assertEqual(ext.assembly.parts[1].color_id, 1)

        bad = extract_ldraw_from_response("Sorry, I cannot build 3D models.")
        self.assertFalse(bad.parse_valid)
        self.assertEqual(bad.error, "no_valid_ldraw_type1_lines")

    def test_manual_prompt_pack_and_scoring_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp) / "pack"
            manifest_path = export_manual_prompt_pack(
                pack_dir, tracks=("T5A", "T5B", "T6A", "T3"), limit_per_track=2
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cases = manifest["cases"]
            self.assertEqual(len(cases), 8)  # 2 per track x 4 tracks

            resp_dir = pack_dir / "responses"
            for case in cases:
                cid = case["case_id"]
                track = case["track"]
                if track == "T5A":
                    # Oracle response returns optimal reference
                    ans = f"```ldraw\n{case['meta']['opt_ldr']}```"
                elif track == "T5B":
                    # Oracle response returns clean reference
                    ans = f"```ldraw\n{case['meta']['clean_ldr']}```"
                else:
                    # Simple valid 2-brick stack for T6A & T3
                    ans = (
                        "```ldraw\n"
                        "1 4 0 -12 0 1 0 0 0 1 0 0 0 1 3001.dat\n"
                        "1 15 0 -36 0 1 0 0 0 1 0 0 0 1 3003.dat\n"
                        "```"
                    )
                (resp_dir / f"{cid}.txt").write_text(ans, encoding="utf-8")

            out_json = Path(tmp) / "scorecard.json"
            card = score_manual_ldr_directory(
                pack_dir=pack_dir,
                responses_dir=resp_dir,
                model_id="mock-frontier-llm",
                out_json=out_json,
            )
            self.assertTrue(out_json.exists())
            self.assertEqual(card.tracks["T5A"]["OptRecovery%"], 1.0)
            self.assertEqual(card.tracks["T5A"]["FidelityGate"], 1.0)
            self.assertEqual(card.tracks["T5B"]["DefectFixed%"], 1.0)
            self.assertEqual(card.tracks["T5B"]["PreservRate%"], 1.0)
            self.assertEqual(card.tracks["T6A"]["Free-PhysValid"], 1.0)
            self.assertEqual(card.tracks["T3_GeomGate"]["PhysValid"], 1.0)


if __name__ == "__main__":
    unittest.main()
