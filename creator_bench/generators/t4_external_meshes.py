"""Procedural non-LDraw external .stl mesh suite for T4 Set-X (zero-shot open vocab).

Generates 40 deterministic, copyright-free parametric mechanical & interlocking
3D parts in real millimeter coordinates with exact ground-truth functional
contact anchors and SHA-256 hashes (locked in `splits/splits_lock.json`).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from creator_bench.schemas import AnchorPoint, Vec3

Triangle = Tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class ExternalMeshAsset:
    asset_id: str
    family: str
    stl_text: str
    sha256: str
    gt_anchors: Tuple[AnchorPoint, ...]
    dims_mm: Vec3


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _unit(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else (0.0, 1.0, 0.0)


def _triangles_to_ascii_stl(name: str, triangles: Sequence[Triangle]) -> str:
    lines = [f"solid {name}"]
    for v0, v1, v2 in triangles:
        n = _unit(_cross(_sub(v1, v0), _sub(v2, v0)))
        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}")
        lines.append(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}")
        lines.append(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}\n")
    return "\n".join(lines)


def _extrude_polygon_y(poly_xz: Sequence[Tuple[float, float]], y0: float, y1: float) -> List[Triangle]:
    """Create a watertight right prism by extruding a CCW XZ polygon from y0 to y1."""
    tris: List[Triangle] = []
    n = len(poly_xz)
    cx = sum(p[0] for p in poly_xz) / n
    cz = sum(p[1] for p in poly_xz) / n
    bot_c: Vec3 = (cx, y0, cz)
    top_c: Vec3 = (cx, y1, cz)

    for i in range(n):
        x0, z0 = poly_xz[i]
        x1, z1 = poly_xz[(i + 1) % n]
        b0: Vec3 = (x0, y0, z0)
        b1: Vec3 = (x1, y0, z1)
        t0: Vec3 = (x0, y1, z0)
        t1: Vec3 = (x1, y1, z1)
        # Bottom cap (-Y), Top cap (+Y), Side quad
        tris.append((bot_c, b0, b1))
        tris.append((top_c, t1, t0))
        tris.append((b0, t0, t1))
        tris.append((b0, t1, b1))
    return tris


def _box_tris(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> List[Triangle]:
    hx, hz = sx * 0.5, sz * 0.5
    poly = [
        (cx - hx, cz - hz),
        (cx + hx, cz - hz),
        (cx + hx, cz + hz),
        (cx - hx, cz + hz),
    ]
    return _extrude_polygon_y(poly, cy - sy * 0.5, cy + sy * 0.5)


def _regular_prism(radius_mm: float, height_mm: float, sides: int) -> List[Triangle]:
    poly = [
        (radius_mm * math.cos(2.0 * math.pi * i / sides), radius_mm * math.sin(2.0 * math.pi * i / sides))
        for i in range(sides)
    ]
    return _extrude_polygon_y(poly, 0.0, height_mm)


def _build_asset(asset_id: str, family: str, tris: Sequence[Triangle], anchors: Sequence[AnchorPoint], dims_mm: Vec3) -> ExternalMeshAsset:
    stl_text = _triangles_to_ascii_stl(asset_id, tris)
    digest = hashlib.sha256(stl_text.encode("utf-8")).hexdigest()
    return ExternalMeshAsset(
        asset_id=asset_id,
        family=family,
        stl_text=stl_text,
        sha256=digest,
        gt_anchors=tuple(anchors),
        dims_mm=dims_mm,
    )


def generate_t4_external_mesh_suite(out_dir: Optional[Path] = None) -> List[ExternalMeshAsset]:
    """Deterministically generate 40 non-LDraw .stl benchmark parts (5 families x 8 variants)."""
    assets: List[ExternalMeshAsset] = []

    # 1. Polygonal couplers (hex / oct / decagon hubs, 8 variants)
    for idx, (sides, rad, h) in enumerate(
        [
            (6, 6.0, 8.0), (6, 8.0, 10.0), (6, 10.0, 6.0), (6, 12.0, 12.0),
            (8, 7.0, 8.0), (8, 9.0, 12.0), (10, 8.0, 10.0), (12, 11.0, 9.0),
        ],
        start=1,
    ):
        tris = _regular_prism(rad, h, sides)
        anchors = [
            AnchorPoint((0.0, h, 0.0), (0.0, 1.0, 0.0), "axial_top"),
            AnchorPoint((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), "axial_bottom"),
            AnchorPoint((rad, h * 0.5, 0.0), (1.0, 0.0, 0.0), "radial_face"),
        ]
        assets.append(
            _build_asset(f"ext_coupler_{idx:02d}", "polygonal_coupler", tris, anchors, (2 * rad, h, 2 * rad))
        )

    # 2. Dovetail slide blocks (8 variants)
    for idx, (w, h, d, flare) in enumerate(
        [
            (16.0, 8.0, 12.0, 2.5), (20.0, 8.0, 12.0, 3.0), (24.0, 10.0, 14.0, 3.0), (28.0, 10.0, 16.0, 3.5),
            (18.0, 12.0, 10.0, 2.0), (22.0, 12.0, 18.0, 3.0), (30.0, 9.0, 12.0, 4.0), (14.0, 7.0, 14.0, 2.0),
        ],
        start=1,
    ):
        # Trapezoidal XZ cross-section (dovetail rail profile)
        poly = [
            (-w * 0.5, -d * 0.5),
            (w * 0.5, -d * 0.5),
            (w * 0.5 - flare, d * 0.5),
            (-w * 0.5 + flare, d * 0.5),
        ]
        tris = _extrude_polygon_y(poly, 0.0, h)
        anchors = [
            AnchorPoint((0.0, h, 0.0), (0.0, 1.0, 0.0), "planar_top"),
            AnchorPoint((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), "planar_bottom"),
            AnchorPoint((0.0, h * 0.5, -d * 0.5), (0.0, 0.0, -1.0), "dovetail_base"),
            AnchorPoint((0.0, h * 0.5, d * 0.5), (0.0, 0.0, 1.0), "dovetail_crest"),
        ]
        assets.append(
            _build_asset(f"ext_dovetail_{idx:02d}", "dovetail_block", tris, anchors, (w, h, d))
        )

    # 3. Chamfered bevel wedges (8 variants)
    for idx, (w, h, d) in enumerate(
        [
            (16.0, 8.0, 16.0), (24.0, 10.0, 16.0), (20.0, 12.0, 12.0), (32.0, 8.0, 16.0),
            (16.0, 16.0, 16.0), (24.0, 14.0, 20.0), (12.0, 9.0, 24.0), (28.0, 11.0, 14.0),
        ],
        start=1,
    ):
        poly = [
            (-w * 0.5, -d * 0.5),
            (w * 0.5, -d * 0.5),
            (w * 0.5, d * 0.15),
            (0.0, d * 0.5),
            (-w * 0.5, d * 0.15),
        ]
        tris = _extrude_polygon_y(poly, 0.0, h)
        anchors = [
            AnchorPoint((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), "base_mount"),
            AnchorPoint((0.0, h, 0.0), (0.0, 1.0, 0.0), "top_face"),
            AnchorPoint((0.0, h * 0.5, -d * 0.5), (0.0, 0.0, -1.0), "rear_wall"),
        ]
        assets.append(
            _build_asset(f"ext_wedge_{idx:02d}", "chamfer_wedge", tris, anchors, (w, h, d))
        )

    # 4. L-Bracket structural gussets (8 variants)
    for idx, (arm_x, arm_y, thick, depth) in enumerate(
        [
            (20.0, 20.0, 4.0, 10.0), (24.0, 16.0, 4.0, 12.0), (16.0, 24.0, 5.0, 10.0), (28.0, 20.0, 5.0, 14.0),
            (18.0, 18.0, 3.5, 8.0), (30.0, 24.0, 6.0, 12.0), (22.0, 14.0, 4.0, 16.0), (26.0, 26.0, 5.0, 12.0),
        ],
        start=1,
    ):
        tris = _box_tris(arm_x * 0.5, thick * 0.5, 0.0, arm_x, thick, depth) + _box_tris(
            thick * 0.5, arm_y * 0.5, 0.0, thick, arm_y, depth
        )
        anchors = [
            AnchorPoint((arm_x * 0.5, 0.0, 0.0), (0.0, -1.0, 0.0), "bottom_flange"),
            AnchorPoint((0.0, arm_y * 0.5, 0.0), (-1.0, 0.0, 0.0), "side_flange"),
            AnchorPoint((arm_x * 0.6, thick, 0.0), (0.0, 1.0, 0.0), "inner_shelf"),
        ]
        assets.append(
            _build_asset(f"ext_lbracket_{idx:02d}", "l_bracket", tris, anchors, (arm_x, arm_y, depth))
        )

    # 5. Stepped T-slot interlocking blocks (8 variants)
    for idx, (base_w, neck_w, h_base, h_top, depth) in enumerate(
        [
            (20.0, 8.0, 4.0, 6.0, 12.0), (24.0, 10.0, 5.0, 6.0, 14.0), (16.0, 6.0, 4.0, 5.0, 10.0),
            (28.0, 12.0, 5.0, 7.0, 16.0), (22.0, 8.0, 6.0, 6.0, 12.0), (18.0, 8.0, 4.0, 8.0, 14.0),
            (30.0, 10.0, 5.0, 8.0, 12.0), (26.0, 10.0, 4.0, 6.0, 18.0),
        ],
        start=1,
    ):
        tris = _box_tris(0.0, h_base * 0.5, 0.0, base_w, h_base, depth) + _box_tris(
            0.0, h_base + h_top * 0.5, 0.0, neck_w, h_top, depth
        )
        anchors = [
            AnchorPoint((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), "tslot_base"),
            AnchorPoint((0.0, h_base + h_top, 0.0), (0.0, 1.0, 0.0), "tslot_tenon_top"),
            AnchorPoint((neck_w * 0.5, h_base + h_top * 0.5, 0.0), (1.0, 0.0, 0.0), "tslot_wall_pos"),
            AnchorPoint((-neck_w * 0.5, h_base + h_top * 0.5, 0.0), (-1.0, 0.0, 0.0), "tslot_wall_neg"),
        ]
        assets.append(
            _build_asset(
                f"ext_tslot_{idx:02d}",
                "tslot_block",
                tris,
                anchors,
                (base_w, h_base + h_top, depth),
            )
        )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for asset in assets:
            (out_dir / f"{asset.asset_id}.stl").write_text(asset.stl_text, encoding="utf-8")

    return assets
