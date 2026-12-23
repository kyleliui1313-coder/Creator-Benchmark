"""LDraw (.ldr / .mpd) recursive parser, color resolver, and exporter.

Coordinate convention matches Creator-base & ToyCreator:
  - 1 LDU = 0.4 mm
  - LDraw (Y-down, Z-forward) -> Evaluation Y-up (X, -Y, -Z) via C = diag(1, -1, -1)
  - Preserves exact LDraw color_id (tokens[1]) with proper color-16 inheritance
    across nested .mpd submodels, and exact arbitrary continuous 3x3 rotations.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from creator_bench.geometry import mat_mul, vec_norm
from creator_bench.schemas import Assembly, IDENTITY_MAT3, Mat3, PartInstance, Vec3

LDU_TO_MM = 0.4

# C = diag(1, -1, -1) converts LDraw Y-down/Z-fwd to right-handed Y-up/Z-back
_FLIP_MAT: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, -1.0),
)

# Standard LDraw color_id -> sRGB (official LDConfig subset for deterministic ColorΔE)
LDRAW_COLOR_RGB: Dict[int, Tuple[int, int, int]] = {
    0: (27, 42, 52),     # Black
    1: (0, 85, 191),     # Blue
    2: (35, 120, 65),    # Green
    3: (0, 143, 155),    # Dark Turquoise
    4: (201, 26, 9),     # Red
    5: (200, 112, 160),  # Dark Pink
    6: (88, 57, 39),     # Brown
    7: (155, 161, 157),  # Light Gray
    8: (109, 110, 92),   # Dark Gray
    9: (180, 210, 227),  # Light Blue
    10: (75, 159, 74),   # Bright Green
    11: (85, 165, 175),  # Light Turquoise
    12: (242, 112, 94),  # Salmon
    13: (252, 151, 172), # Pink
    14: (242, 205, 55),  # Yellow
    15: (255, 255, 255), # White
    16: (124, 133, 145), # Main Color fallback
    17: (194, 218, 184), # Light Green
    18: (251, 230, 150), # Light Yellow
    19: (228, 205, 158), # Tan
    20: (201, 202, 226), # Light Violet
    22: (129, 0, 123),   # Purple
    23: (32, 50, 176),   # Dark Blue-Violet
    25: (254, 138, 24),  # Orange
    26: (146, 57, 120),  # Magenta
    27: (187, 233, 11),  # Lime
    28: (149, 138, 115), # Dark Tan
    29: (228, 173, 200), # Bright Pink
    70: (88, 42, 18),    # Reddish Brown
    71: (160, 165, 169), # Light Bluish Gray
    72: (108, 110, 104), # Dark Bluish Gray
    73: (90, 147, 219),  # Medium Blue
    74: (115, 220, 161), # Medium Green
    84: (204, 112, 42),  # Medium Dark Flesh
    85: (63, 54, 145),   # Dark Purple
    191: (248, 187, 61), # Bright Light Orange
    212: (159, 195, 233),# Bright Light Blue
    226: (255, 240, 58), # Bright Light Yellow
    272: (10, 52, 99),   # Dark Blue
    288: (24, 70, 50),   # Dark Green
    308: (53, 33, 0),    # Dark Brown
    320: (114, 14, 15),  # Dark Red
    321: (7, 139, 201),  # Dark Azure
    322: (54, 174, 191), # Medium Azure
    323: (173, 195, 192),# Light Aqua
    326: (223, 238, 165),# Yellowish Green
    378: (160, 188, 172),# Sand Green
    379: (96, 116, 161), # Sand Blue
    484: (169, 85, 0),   # Dark Orange
}

# Canonical symmetry groups for common LDraw structural parts
_LDRAW_SYMMETRY_BY_STEM: Dict[str, str] = {
    # 1x1 round / square bricks, plates, tiles, cones
    "3005": "c4_y", "3024": "c4_y", "3070": "c4_y", "3070b": "c4_y",
    "3003": "c4_y", "3022": "c4_y", "3068": "c4_y", "3068b": "c4_y",
    "3062": "c_inf_y", "3062b": "c_inf_y", "4073": "c_inf_y", "6141": "c_inf_y",
    "98138": "c_inf_y", "3941": "c_inf_y", "4032": "c_inf_y", "4589": "c_inf_y",
    "4589b": "c_inf_y", "85861": "c_inf_y",
    # Rectangular bricks, plates, tiles (C2 around vertical Y)
    "3004": "c2_y", "3010": "c2_y", "3009": "c2_y", "3008": "c2_y",
    "3001": "c2_y", "3002": "c2_y", "3006": "c2_y", "3007": "c2_y", "2456": "c2_y",
    "3023": "c2_y", "3023b": "c2_y", "3623": "c2_y", "3710": "c2_y",
    "3666": "c2_y", "3460": "c2_y", "3021": "c2_y", "3020": "c2_y",
    "3795": "c2_y", "3034": "c2_y", "3031": "c4_y", "3032": "c2_y",
    "3069": "c2_y", "3069b": "c2_y", "63864": "c2_y", "2431": "c2_y",
    "6636": "c2_y", "4162": "c2_y", "2412": "c2_y", "2412b": "c2_y",
    "3794": "c2_y", "3794a": "c2_y", "3794b": "c2_y", "15573": "c2_y",
}

# Approximate standard LDraw brick/plate/tile footprints (width_x, height_y, depth_z) in mm
# Used as deterministic AABB fallback when triangle meshes are not loaded.
LDRAW_STANDARD_DIMS_MM: Dict[str, Tuple[float, float, float]] = {
    "3005": (8.0, 9.6, 8.0),   # 1x1 brick
    "3004": (16.0, 9.6, 8.0),  # 1x2 brick
    "3622": (24.0, 9.6, 8.0),  # 1x3 brick
    "3010": (32.0, 9.6, 8.0),  # 1x4 brick
    "3009": (48.0, 9.6, 8.0),  # 1x6 brick
    "3008": (64.0, 9.6, 8.0),  # 1x8 brick
    "3003": (16.0, 9.6, 16.0), # 2x2 brick
    "3002": (24.0, 9.6, 16.0), # 2x3 brick
    "3001": (32.0, 9.6, 16.0), # 2x4 brick
    "2456": (48.0, 9.6, 16.0), # 2x6 brick
    "3024": (8.0, 3.2, 8.0),   # 1x1 plate
    "3023": (16.0, 3.2, 8.0),  # 1x2 plate
    "3023b": (16.0, 3.2, 8.0),
    "3623": (24.0, 3.2, 8.0),  # 1x3 plate
    "3710": (32.0, 3.2, 8.0),  # 1x4 plate
    "3666": (48.0, 3.2, 8.0),  # 1x6 plate
    "3460": (64.0, 3.2, 8.0),  # 1x8 plate
    "3022": (16.0, 3.2, 16.0), # 2x2 plate
    "3021": (24.0, 3.2, 16.0), # 2x3 plate
    "3020": (32.0, 3.2, 16.0), # 2x4 plate
    "3795": (48.0, 3.2, 16.0), # 2x6 plate
    "3034": (64.0, 3.2, 16.0), # 2x8 plate
    "3070": (8.0, 3.2, 8.0),   # 1x1 tile
    "3070b": (8.0, 3.2, 8.0),
    "3069": (16.0, 3.2, 8.0),  # 1x2 tile
    "3069b": (16.0, 3.2, 8.0),
    "63864": (24.0, 3.2, 8.0), # 1x3 tile
    "2431": (32.0, 3.2, 8.0),  # 1x4 tile
    "6636": (48.0, 3.2, 8.0),  # 1x6 tile
    "3068": (16.0, 3.2, 16.0), # 2x2 tile
    "3068b": (16.0, 3.2, 16.0),
}


def canonical_ldraw_part_id(ref: str) -> str:
    """Normalize an LDraw reference into lowercase canonical .dat filename."""
    clean = ref.strip().lower().replace("\\", "/")
    name = clean.split("/")[-1]
    if not name.endswith(".dat"):
        name = f"{name}.dat"
    return name


def infer_symmetry_group(part_id: str) -> str:
    """Infer geometric rotational symmetry group from an LDraw part ID."""
    stem = canonical_ldraw_part_id(part_id).removesuffix(".dat")
    if stem in _LDRAW_SYMMETRY_BY_STEM:
        return _LDRAW_SYMMETRY_BY_STEM[stem]
    base = re.sub(r"[abc]$", "", stem)
    return _LDRAW_SYMMETRY_BY_STEM.get(base, "identity")


def ldraw_color_to_rgb(color_id: int) -> Tuple[int, int, int]:
    """Map an LDraw integer color code to sRGB (0..255)."""
    return LDRAW_COLOR_RGB.get(color_id, LDRAW_COLOR_RGB[16])


def _mat_vec_mul(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _orthonormalize_so3(m: Mat3) -> Mat3:
    """Gram-Schmidt orthonormalization ensuring det(R) = +1 without external deps."""
    c0 = (m[0][0], m[1][0], m[2][0])
    c1 = (m[0][1], m[1][1], m[2][1])
    n0 = vec_norm(c0)
    if n0 < 1e-12:
        return IDENTITY_MAT3
    u0 = (c0[0] / n0, c0[1] / n0, c0[2] / n0)

    proj = u0[0] * c1[0] + u0[1] * c1[1] + u0[2] * c1[2]
    v1 = (c1[0] - proj * u0[0], c1[1] - proj * u0[1], c1[2] - proj * u0[2])
    n1 = vec_norm(v1)
    if n1 < 1e-12:
        return IDENTITY_MAT3
    u1 = (v1[0] / n1, v1[1] / n1, v1[2] / n1)

    # Right-handed cross product u2 = u0 x u1 guarantees det = +1
    u2 = (
        u0[1] * u1[2] - u0[2] * u1[1],
        u0[2] * u1[0] - u0[0] * u1[2],
        u0[0] * u1[1] - u0[1] * u1[0],
    )
    return (
        (u0[0], u1[0], u2[0]),
        (u0[1], u1[1], u2[1]),
        (u0[2], u1[2], u2[2]),
    )


def _rotated_aabb(center: Vec3, rot: Mat3, dims: Tuple[float, float, float]) -> Tuple[Vec3, Vec3]:
    hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
    ex = abs(rot[0][0]) * hx + abs(rot[0][1]) * hy + abs(rot[0][2]) * hz
    ey = abs(rot[1][0]) * hx + abs(rot[1][1]) * hy + abs(rot[1][2]) * hz
    ez = abs(rot[2][0]) * hx + abs(rot[2][1]) * hy + abs(rot[2][2]) * hz
    # Note: In LDraw Y-down, part origin is at top stud base (y=0 down to +height);
    # in Y-up mm, center is offset downward by hy from origin if using exact LDraw origins,
    # here we compute oriented box centered at `center`.
    return (
        (center[0] - ex, center[1] - ey, center[2] - ez),
        (center[0] + ex, center[1] + ey, center[2] + ez),
    )


def parse_mpd_text(
    mpd_text: str,
    assembly_id: str = "unnamed_ldraw",
    skip_stickers: bool = True,
) -> Assembly:
    """Recursively parse an LDraw .ldr/.mpd text buffer into a CreatorBench Assembly."""
    submodels: Dict[str, List[str]] = {}
    order: List[str] = []
    cur_name: Optional[str] = None

    for raw in mpd_text.splitlines():
        s = raw.strip()
        if s.upper().startswith("0 FILE "):
            cur_name = s[7:].strip().lower().replace("\\", "/")
            if cur_name not in submodels:
                submodels[cur_name] = []
                order.append(cur_name)
        else:
            if cur_name is None:
                cur_name = f"{assembly_id}.ldr".lower()
                submodels[cur_name] = []
                order.append(cur_name)
            submodels[cur_name].append(s)

    if not order:
        return Assembly(assembly_id=assembly_id, parts=[])

    root_name = order[0]
    parts: List[PartInstance] = []
    step_count = 0
    submodel_ref_counts: Dict[str, int] = {}

    def _walk(
        model_name: str,
        parent_r: Mat3,
        parent_t: Vec3,
        inherited_color: int,
        is_root: bool,
        depth: int,
    ) -> None:
        nonlocal step_count
        if depth > 32:
            return
        for s in submodels.get(model_name, []):
            if not s:
                continue
            if s.upper() == "0 STEP":
                if is_root:
                    step_count += 1
                continue
            if not s.startswith("1 "):
                continue
            toks = s.split()
            if len(toks) < 15:
                continue
            try:
                raw_color = int(toks[1])
                eff_color = inherited_color if raw_color == 16 else raw_color
                t_local: Vec3 = (float(toks[2]), float(toks[3]), float(toks[4]))
                r_local: Mat3 = (
                    (float(toks[5]), float(toks[6]), float(toks[7])),
                    (float(toks[8]), float(toks[9]), float(toks[10])),
                    (float(toks[11]), float(toks[12]), float(toks[13])),
                )
            except ValueError:
                continue

            ref = " ".join(toks[14:]).strip().lower().replace("\\", "/")
            world_t = _vec_add(_mat_vec_mul(parent_r, t_local), parent_t)
            world_r = mat_mul(parent_r, r_local)

            if ref in submodels:
                if skip_stickers and ("stkr" in ref or "sticker" in ref):
                    continue
                sub_lines = submodels[ref]
                has_line1 = any(line.startswith("1 ") for line in sub_lines)
                has_polys = any(line.startswith(("3 ", "4 ")) for line in sub_lines)
                if not (ref.endswith(".dat") and has_polys) and has_line1:
                    submodel_ref_counts[ref] = submodel_ref_counts.get(ref, 0) + 1
                    _walk(ref, world_r, world_t, eff_color, is_root=False, depth=depth + 1)
                    continue

            if skip_stickers and ("stkr" in ref or "sticker" in ref):
                continue

            part_id = canonical_ldraw_part_id(ref)
            pos_mm: Vec3 = (
                round(world_t[0] * LDU_TO_MM, 6),
                round(-world_t[1] * LDU_TO_MM, 6),
                round(-world_t[2] * LDU_TO_MM, 6),
            )
            r_yup = _orthonormalize_so3(mat_mul(mat_mul(_FLIP_MAT, world_r), _FLIP_MAT))

            stem = part_id.removesuffix(".dat")
            aabb_min: Optional[Vec3] = None
            aabb_max: Optional[Vec3] = None
            if stem in LDRAW_STANDARD_DIMS_MM:
                aabb_min, aabb_max = _rotated_aabb(pos_mm, r_yup, LDRAW_STANDARD_DIMS_MM[stem])

            idx = len(parts) + 1
            parts.append(
                PartInstance(
                    instance_id=f"p{idx:05d}",
                    part_id=part_id,
                    translation_mm=pos_mm,
                    rotation=r_yup,
                    color_id=eff_color,
                    symmetry_group=infer_symmetry_group(part_id),
                    aabb_min_mm=aabb_min,
                    aabb_max_mm=aabb_max,
                )
            )

    _walk(root_name, IDENTITY_MAT3, (0.0, 0.0, 0.0), 16, is_root=True, depth=0)
    return Assembly(
        assembly_id=assembly_id,
        parts=parts,
        coordinate_frame="y_up_mm",
        num_action_steps=len(parts),
        metadata={
            "root_model": root_name,
            "ldraw_steps": step_count,
            "submodel_ref_counts": submodel_ref_counts,
        },
    )


def parse_mpd_file(path: Path, skip_stickers: bool = True) -> Assembly:
    """Load and parse an LDraw .ldr or .mpd file from disk."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return parse_mpd_text(text, assembly_id=path.stem, skip_stickers=skip_stickers)


def export_assembly_to_ldr(assembly: Assembly, title: Optional[str] = None) -> str:
    """Export a CreatorBench Y-up mm Assembly back to valid LDraw .ldr format."""
    lines = [
        f"0 {title or assembly.assembly_id}",
        f"0 Name: {assembly.assembly_id}.ldr",
        "0 Author: Creator-Benchmark",
    ]
    inv_scale = 1.0 / LDU_TO_MM
    for part in assembly.parts:
        tx = part.translation_mm[0] * inv_scale
        ty = -part.translation_mm[1] * inv_scale
        tz = -part.translation_mm[2] * inv_scale
        r_ldraw = mat_mul(mat_mul(_FLIP_MAT, part.rotation), _FLIP_MAT)
        part_ref = part.part_id if part.part_id.endswith(".dat") else f"{part.part_id}.dat"
        lines.append(
            f"1 {part.color_id} {tx:.4f} {ty:.4f} {tz:.4f} "
            f"{r_ldraw[0][0]:.6f} {r_ldraw[0][1]:.6f} {r_ldraw[0][2]:.6f} "
            f"{r_ldraw[1][0]:.6f} {r_ldraw[1][1]:.6f} {r_ldraw[1][2]:.6f} "
            f"{r_ldraw[2][0]:.6f} {r_ldraw[2][1]:.6f} {r_ldraw[2][2]:.6f} "
            f"{part_ref}"
        )
    return "\n".join(lines) + "\n"
