"""Deterministic physics legality gate (0.05 mm penetration, connectivity, stability)."""

from __future__ import annotations

from collections import deque
from typing import List, Tuple

from creator_bench.schemas import Assembly, PartInstance, PhysicsReport, Vec3

MAX_PENETRATION_MM = 0.05
CONTACT_GAP_TOL_MM = 0.25
FLOOR_TOL_MM = 0.20


def _part_aabb(part: PartInstance) -> Tuple[Vec3, Vec3]:
    if part.aabb_min_mm is not None and part.aabb_max_mm is not None:
        return part.aabb_min_mm, part.aabb_max_mm
    # Fallback default small brick footprint (8x9.6x8 mm) centered on translation
    x, y, z = part.translation_mm
    return (x - 4.0, y - 4.8, z - 4.0), (x + 4.0, y + 4.8, z + 4.0)


def _aabb_penetration_and_gap(
    a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3
) -> Tuple[float, float]:
    """Return (penetration_depth_mm, separation_gap_mm) between two AABBs."""
    overlaps = [
        min(a_max[axis], b_max[axis]) - max(a_min[axis], b_min[axis])
        for axis in range(3)
    ]
    if all(ov > 0.0 for ov in overlaps):
        return min(overlaps), 0.0
    gap_sq = sum((-ov) ** 2 for ov in overlaps if ov < 0.0)
    return 0.0, gap_sq ** 0.5


def evaluate_physics_gate(
    assembly: Assembly,
    max_penetration_mm: float = MAX_PENETRATION_MM,
    contact_gap_tol_mm: float = CONTACT_GAP_TOL_MM,
    floor_tol_mm: float = FLOOR_TOL_MM,
) -> PhysicsReport:
    """Evaluate hard physics gate.

    If `assembly.physics_override` is supplied (e.g. from exact triangle-mesh
    0.05 mm collision & static equilibrium verifier), validate against the
    frozen threshold directly; otherwise run the built-in AABB contact/stability checker.
    """
    if assembly.physics_override is not None:
        rep = assembly.physics_override
        valid = (
            rep.max_penetration_mm <= max_penetration_mm
            and rep.connected_components == 1
            and rep.is_stable
        )
        reason = "ok" if valid else rep.reason or "physics_override_failed"
        return PhysicsReport(
            phys_valid=valid,
            max_penetration_mm=rep.max_penetration_mm,
            connected_components=rep.connected_components,
            is_stable=rep.is_stable,
            reason=reason,
        )

    n = len(assembly.parts)
    if n == 0:
        return PhysicsReport(
            phys_valid=False,
            max_penetration_mm=0.0,
            connected_components=0,
            is_stable=False,
            reason="empty_assembly",
        )

    boxes = [_part_aabb(p) for p in assembly.parts]
    adj: List[List[int]] = [[] for _ in range(n)]
    worst_pen = 0.0

    for i in range(n):
        for j in range(i + 1, n):
            pen, gap = _aabb_penetration_and_gap(
                boxes[i][0], boxes[i][1], boxes[j][0], boxes[j][1]
            )
            if pen > worst_pen:
                worst_pen = pen
            if pen > 0.0 or gap <= contact_gap_tol_mm:
                adj[i].append(j)
                adj[j].append(i)

    # Count connected components
    visited = [False] * n
    components = 0
    for start in range(n):
        if visited[start]:
            continue
        components += 1
        q = deque([start])
        visited[start] = True
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)

    # Grounding & static CoM stability over grounded support footprint (Y-up)
    min_y = min(b[0][1] for b in boxes)
    grounded = [b for b in boxes if b[0][1] <= min_y + floor_tol_mm]
    if not grounded:
        is_stable = False
    else:
        sup_x_min = min(b[0][0] for b in grounded)
        sup_x_max = max(b[1][0] for b in grounded)
        sup_z_min = min(b[0][2] for b in grounded)
        sup_z_max = max(b[1][2] for b in grounded)

        total_vol = 0.0
        com_x = 0.0
        com_z = 0.0
        for b_min, b_max in boxes:
            vol = max(
                1e-6,
                (b_max[0] - b_min[0])
                * (b_max[1] - b_min[1])
                * (b_max[2] - b_min[2]),
            )
            total_vol += vol
            com_x += vol * 0.5 * (b_min[0] + b_max[0])
            com_z += vol * 0.5 * (b_min[2] + b_max[2])
        com_x /= total_vol
        com_z /= total_vol
        is_stable = (sup_x_min <= com_x <= sup_x_max) and (
            sup_z_min <= com_z <= sup_z_max
        )

    reasons: List[str] = []
    if worst_pen > max_penetration_mm:
        reasons.append(f"penetration={worst_pen:.4f}mm>{max_penetration_mm}mm")
    if components != 1:
        reasons.append(f"components={components}")
    if not is_stable:
        reasons.append("unstable_com")

    return PhysicsReport(
        phys_valid=len(reasons) == 0,
        max_penetration_mm=worst_pen,
        connected_components=components,
        is_stable=is_stable,
        reason="ok" if not reasons else ";".join(reasons),
    )
