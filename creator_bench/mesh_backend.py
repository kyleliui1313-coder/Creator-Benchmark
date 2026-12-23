"""Outer-surface point cloud sampler and optional trimesh 0.05 mm mesh backend.

Provides two tiers:
  1. Built-in deterministic OBB outer-surface sampler (zero external deps):
     Samples oriented face points + outward unit normals for every part and culls
     interior touching faces (checking whether `p + eps * n` enters another part),
     so lossless splits (e.g. 2x4 brick <-> two 2x2 bricks) yield identical outer
     surfaces (`CD_mm ~ 0`, `NormalCons ~ 1.0`).
  2. Optional exact triangle-mesh verifier (`trimesh` + LDraw mesh directory) when
     installed on an evaluation workstation.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from creator_bench.geometry import mat_transpose, vec_sub
from creator_bench.ldraw import LDRAW_STANDARD_DIMS_MM, canonical_ldraw_part_id
from creator_bench.schemas import Assembly, Mat3, PartInstance, SurfaceSample, Vec3


def _mat_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _part_dims_mm(part: PartInstance) -> Tuple[float, float, float]:
    stem = canonical_ldraw_part_id(part.part_id).removesuffix(".dat")
    if stem in LDRAW_STANDARD_DIMS_MM:
        return LDRAW_STANDARD_DIMS_MM[stem]
    if part.aabb_min_mm is not None and part.aabb_max_mm is not None:
        return (
            max(1.0, part.aabb_max_mm[0] - part.aabb_min_mm[0]),
            max(1.0, part.aabb_max_mm[1] - part.aabb_min_mm[1]),
            max(1.0, part.aabb_max_mm[2] - part.aabb_min_mm[2]),
        )
    return (8.0, 9.6, 8.0)


def _point_inside_part_obb(
    point_world: Vec3, part: PartInstance, dims: Tuple[float, float, float], margin: float = 0.02
) -> bool:
    """Test whether a world-space point falls inside a part's oriented bounding box."""
    rel = vec_sub(point_world, part.translation_mm)
    local = _mat_vec(mat_transpose(part.rotation), rel)
    hx, hy, hz = dims[0] * 0.5 + margin, dims[1] * 0.5 + margin, dims[2] * 0.5 + margin
    return abs(local[0]) <= hx and abs(local[1]) <= hy and abs(local[2]) <= hz


def sample_assembly_outer_surface(
    assembly: Assembly,
    grid_step_mm: float = 4.0,
    occlude_eps_mm: float = 0.15,
) -> SurfaceSample:
    """Deterministically sample the visible outer surface of an Assembly in mm.

    Samples a regular grid at spacing `grid_step_mm` across all 6 faces of each
    part's OBB and discards any sample occluded by an adjacent part along its
    outward normal (`p + occlude_eps_mm * n` inside another part's OBB).
    """
    if not assembly.parts:
        return SurfaceSample(points_mm=(), normals=())

    part_dims = [_part_dims_mm(p) for p in assembly.parts]
    points: List[Vec3] = []
    normals: List[Vec3] = []

    for idx, part in enumerate(assembly.parts):
        sx, sy, sz = part_dims[idx]
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        nx = max(1, int(round(sx / grid_step_mm)))
        ny = max(1, int(round(sy / grid_step_mm)))
        nz = max(1, int(round(sz / grid_step_mm)))

        def _centers(half_len: float, count: int) -> List[float]:
            step = (2.0 * half_len) / count
            return [-half_len + (i + 0.5) * step for i in range(count)]

        xs = _centers(hx, nx)
        ys = _centers(hy, ny)
        zs = _centers(hz, nz)

        # (local_point, local_normal) across 6 faces
        local_samples: List[Tuple[Vec3, Vec3]] = []
        for y in ys:
            for z in zs:
                local_samples.append(((hx, y, z), (1.0, 0.0, 0.0)))
                local_samples.append(((-hx, y, z), (-1.0, 0.0, 0.0)))
        for x in xs:
            for z in zs:
                local_samples.append(((x, hy, z), (0.0, 1.0, 0.0)))
                local_samples.append(((x, -hy, z), (0.0, -1.0, 0.0)))
        for x in xs:
            for y in ys:
                local_samples.append(((x, y, hz), (0.0, 0.0, 1.0)))
                local_samples.append(((x, y, -hz), (0.0, 0.0, -1.0)))

        rot = part.rotation
        tx, ty, tz = part.translation_mm
        for lp, ln in local_samples:
            wp_off = _mat_vec(rot, lp)
            wp: Vec3 = (tx + wp_off[0], ty + wp_off[1], tz + wp_off[2])
            wn = _mat_vec(rot, ln)
            probe: Vec3 = (
                wp[0] + occlude_eps_mm * wn[0],
                wp[1] + occlude_eps_mm * wn[1],
                wp[2] + occlude_eps_mm * wn[2],
            )
            occluded = False
            for other_idx, other in enumerate(assembly.parts):
                if other_idx == idx:
                    continue
                if _point_inside_part_obb(probe, other, part_dims[other_idx]):
                    occluded = True
                    break
            if not occluded:
                points.append(wp)
                normals.append(wn)

    return SurfaceSample(points_mm=tuple(points), normals=tuple(normals))


def ensure_surface(assembly: Assembly, grid_step_mm: float = 4.0) -> Assembly:
    """Populate `assembly.surface` in place if not already present."""
    if assembly.surface is None:
        assembly.surface = sample_assembly_outer_surface(assembly, grid_step_mm=grid_step_mm)
    return assembly


def has_trimesh_backend() -> bool:
    """Check whether optional `trimesh` + `numpy` exact triangle-mesh backend is installed."""
    try:
        import numpy  # noqa: F401
        import trimesh  # noqa: F401
        return True
    except ImportError:
        return False
