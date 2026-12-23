"""Standardized, fair benchmark prompts for evaluating LLMs / VLMs on CreatorBench v1.0."""

from __future__ import annotations

from typing import Dict, List, Optional

from creator_bench.ldraw import LDRAW_STANDARD_DIMS_MM, export_assembly_to_ldr
from creator_bench.schemas import Assembly

SYSTEM_PROMPT_LDRAW = """You are an expert 3D modular assembly engineer evaluated on CreatorBench v1.0.
You must output physically valid LEGO/LDraw assemblies in strict LDraw `.ldr` format.

LDraw Coordinate & Physics Rules:
1. Unit: 1 LDU = 0.4 mm. 1 stud pitch = 20 LDU (8.0 mm).
   - Standard brick height = 24 LDU (9.6 mm).
   - Standard plate / tile height = 8 LDU (3.2 mm).
2. Coordinate system: Right-handed, Y-axis points DOWNWARD (more negative Y = higher up).
3. Each placed part is a Type-1 line:
   `1 <color_id> <x> <y> <z> <a_00> <a_01> <a_02> <a_10> <a_11> <a_12> <a_20> <a_21> <a_22> <part_id.dat>`
   where the 9 numbers form a valid 3x3 orthogonal rotation matrix (det = +1). Arbitrary continuous angles are allowed.
4. Hard Physics Gate (Zero Tolerance):
   - Maximum mesh penetration between any two parts <= 0.05 mm (0.125 LDU).
   - Single connected component (no floating disconnected parts).
   - Statically stable on the ground plane.
5. Output Format:
   Wrap ONLY the final `.ldr` lines inside a single fenced code block:
   ```ldraw
   1 4 0 0 0 1 0 0 0 1 0 0 0 1 3001.dat
   ```
"""

STANDARD_PART_CHEATSHEET = """Common LDraw Part Reference (width_X x height_Y x depth_Z in LDU):
- Bricks (H=24): 3005.dat (1x1: 20x24x20), 3004.dat (1x2: 40x24x20), 3622.dat (1x3: 60x24x20),
  3010.dat (1x4: 80x24x20), 3009.dat (1x6: 120x24x20), 3008.dat (1x8: 160x24x20),
  3003.dat (2x2: 40x24x40), 3002.dat (2x3: 60x24x40), 3001.dat (2x4: 80x24x40), 2456.dat (2x6: 120x24x40)
- Plates (H=8): 3024.dat (1x1), 3023.dat (1x2), 3623.dat (1x3), 3710.dat (1x4),
  3666.dat (1x6), 3460.dat (1x8), 3022.dat (2x2), 3021.dat (2x3), 3020.dat (2x4), 3795.dat (2x6), 3034.dat (2x8)
- Smooth Tiles (H=8): 3070b.dat (1x1), 3069b.dat (1x2), 63864.dat (1x3), 2431.dat (1x4), 6636.dat (1x6), 3068b.dat (2x2)
- Colors: 0=Black, 1=Blue, 2=Green, 4=Red, 14=Yellow, 15=White, 25=Orange, 71=Light Bluish Gray, 72=Dark Bluish Gray
"""


def _format_inventory(inventory: Dict[str, int]) -> str:
    lines: List[str] = []
    for pid, cnt in sorted(inventory.items()):
        stem = pid.removesuffix(".dat")
        dims = LDRAW_STANDARD_DIMS_MM.get(stem)
        dim_str = f" ({dims[0]/0.4:.0f}x{dims[1]/0.4:.0f}x{dims[2]/0.4:.0f} LDU)" if dims else ""
        lines.append(f"- {pid}: {cnt}{dim_str}")
    return "\n".join(lines)


def build_t1_prompt(inventory: Dict[str, int], case_id: str, view_mode: str = "4-view") -> str:
    """Build T1 constrained-inventory reconstruction prompt (paired with image(s))."""
    return (
        f"Task: CreatorBench T1 — Constrained-Inventory 3D Reconstruction ({view_mode})\n"
        f"Case ID: {case_id}\n\n"
        "Reconstruct the 3D LDraw model shown in the attached 640x640 image(s).\n"
        "STRICT CONSTRAINT: You may ONLY use parts from the exact inventory below, "
        "and you must NOT exceed the listed quantity for any part.\n\n"
        f"Allowed Inventory (total {sum(inventory.values())} parts):\n"
        f"{_format_inventory(inventory)}\n\n"
        "Return the complete, physically valid assembly inside one ```ldraw``` code block."
    )


def build_t2_prompt(case_id: str, view_mode: str = "4-view") -> str:
    """Build T2 open-vocabulary reconstruction prompt (paired with identical T1 image(s))."""
    return (
        f"Task: CreatorBench T2 — Open-Vocabulary 3D Reconstruction ({view_mode})\n"
        f"Case ID: {case_id}\n\n"
        "Reconstruct the 3D model shown in the attached 640x640 image(s) using any valid LDraw parts.\n"
        "Optimize for accurate outer geometry, smooth surface normals, accurate colors, "
        "economical part count, and 100% physical validity (<=0.05 mm penetration, connected, stable).\n\n"
        f"{STANDARD_PART_CHEATSHEET}\n"
        "Return the complete assembly inside one ```ldraw``` code block."
    )


def build_t3_prompt(case_id: str, category: str, target_parts_hint: str = "40-150") -> str:
    """Build T3 real-world photo reconstruction prompt (paired with 640x640 real photo)."""
    return (
        f"Task: CreatorBench T3 — Real-World Object to 3D Modular Assembly\n"
        f"Case ID: {case_id} | Category: {category}\n\n"
        "Design a physically valid, visually recognizable LDraw 3D brick model inspired by the "
        "real-world object shown in the attached 640x640 photograph.\n"
        f"Target scale: ~{target_parts_hint} parts. Prioritize clean silhouette, smooth outer finish "
        "(tiles/slopes/curves), bilateral symmetry where appropriate, and zero collisions/floating parts.\n\n"
        f"{STANDARD_PART_CHEATSHEET}\n"
        "Return the complete assembly inside one ```ldraw``` code block."
    )


def build_t5a_prompt(fragmented_assembly: Assembly, case_id: str) -> str:
    """Build T5-A lossless structural simplification prompt (pure text, no vision required)."""
    ldr_text = export_assembly_to_ldr(fragmented_assembly)
    return (
        f"Task: CreatorBench T5-A — Lossless Structural Simplification\n"
        f"Case ID: {case_id}\n\n"
        f"The following LDraw model ({fragmented_assembly.num_parts} parts) contains redundant "
        "fragmented bricks/plates/tiles (e.g. adjacent 1x2 or 2x2 parts that can be merged into "
        "larger 1x4, 1x6, 2x4, or 2x6 parts).\n\n"
        "Goal: Simplify the structure to use FEWER parts while STRICTLY preserving:\n"
        "1. Identical outer geometry (surface Chamfer <= 1.0 mm, NormalCons >= 0.95).\n"
        "2. Zero collisions (<= 0.05 mm) and single connected component.\n"
        "3. Equal or better seam interlocking strength (do not delete exterior parts to cheat).\n\n"
        f"{STANDARD_PART_CHEATSHEET}\n"
        "Input Fragmented `.ldr`:\n"
        f"```ldraw\n{ldr_text}```\n\n"
        "Return ONLY the simplified `.ldr` inside one ```ldraw``` code block."
    )


def build_t5b_prompt(
    broken_assembly: Assembly,
    case_id: str,
    defect_hint: Optional[str] = None,
) -> str:
    """Build T5-B localized defect repair prompt (pure text, no vision required)."""
    ldr_text = export_assembly_to_ldr(broken_assembly)
    hint_line = f"Defect hint: {defect_hint}\n" if defect_hint else ""
    return (
        f"Task: CreatorBench T5-B — Localized Structural Repair\n"
        f"Case ID: {case_id}\n"
        f"{hint_line}\n"
        "The following LDraw assembly has a localized physical or geometric defect "
        "(e.g. a floating part, a colliding part, a misaligned part, or a missing part).\n\n"
        "STRICT RULES:\n"
        "1. Fix the defect so the entire model passes the 0.05 mm physics gate (zero collision, single component, stable).\n"
        "2. Preserve >= 95% of all untouched parts in their EXACT original coordinates, rotations, colors, and part IDs.\n"
        "   Do NOT rebuild the whole model from scratch.\n\n"
        "Input Defective `.ldr`:\n"
        f"```ldraw\n{ldr_text}```\n\n"
        "Return the repaired `.ldr` inside one ```ldraw``` code block."
    )


def build_t6a_prompt(
    seed_idx: int,
    style_hint: str = "sports car",
    target_parts_range: str = "40-100",
) -> str:
    """Build T6-A unconditional / style-conditioned free generation prompt."""
    return (
        f"Task: CreatorBench T6-A — Free 3D Structural Creation (Seed #{seed_idx})\n"
        f"Style / Theme: {style_hint} | Target part count: {target_parts_range}\n\n"
        "Create an original, physically valid, aesthetically polished LDraw 3D model from scratch.\n"
        "Requirements:\n"
        "- Zero penetration (<= 0.05 mm), single connected component, statically stable.\n"
        "- Rich part diversity (avoid repeating a single brick), clean symmetry, smooth outer finish.\n\n"
        f"{STANDARD_PART_CHEATSHEET}\n"
        "Return the complete `.ldr` assembly inside one ```ldraw``` code block."
    )
