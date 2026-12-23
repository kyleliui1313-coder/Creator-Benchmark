"""Symmetry-aware Hungarian (Kuhn-Munkres) matching for part-level evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from creator_bench.geometry import symmetric_rotation_error_deg, vec_dist
from creator_bench.schemas import PartInstance


@dataclass(frozen=True)
class MatchedPartPair:
    pred: PartInstance
    gt: PartInstance
    trans_err_mm: float
    rot_err_deg: float


def linear_sum_assignment_min_cost(
    cost_matrix: Sequence[Sequence[float]],
) -> List[Tuple[int, int]]:
    """Exact minimum-cost bipartite matching (Hungarian / Jonker-Volgenant potential form).

    Supports rectangular matrices (rows <= cols or rows > cols) in O(n^2 * m).
    Returns list of (row_idx, col_idx) pairs of length min(rows, cols).
    """
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return []
    n_cols = len(cost_matrix[0])
    if n_cols == 0:
        return []

    transposed = False
    if n_rows > n_cols:
        transposed = True
        mat = [[cost_matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
    else:
        mat = [list(row) for row in cost_matrix]

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: List[Tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row, col = p[j] - 1, j - 1
            assignment.append((col, row) if transposed else (row, col))
    assignment.sort()
    return assignment


def match_parts_symmetry_aware(
    pred_parts: Sequence[PartInstance],
    gt_parts: Sequence[PartInstance],
    lambda_rot_mm_per_rad: float = 10.0,
) -> List[MatchedPartPair]:
    """Match predicted parts to GT parts grouped by exact part_id via Hungarian matching."""
    pred_by_id: Dict[str, List[PartInstance]] = {}
    gt_by_id: Dict[str, List[PartInstance]] = {}
    for p in pred_parts:
        pred_by_id.setdefault(p.part_id, []).append(p)
    for g in gt_parts:
        gt_by_id.setdefault(g.part_id, []).append(g)

    matched: List[MatchedPartPair] = []
    for part_id, gt_group in gt_by_id.items():
        pred_group = pred_by_id.get(part_id, [])
        if not pred_group:
            continue
        cost: List[List[float]] = []
        details: List[List[Tuple[float, float]]] = []
        for p in pred_group:
            row_cost: List[float] = []
            row_det: List[Tuple[float, float]] = []
            for g in gt_group:
                d_mm = vec_dist(p.translation_mm, g.translation_mm)
                sym = g.symmetry_group if g.symmetry_group != "identity" else p.symmetry_group
                r_deg = symmetric_rotation_error_deg(p.rotation, g.rotation, sym)
                row_cost.append(d_mm + lambda_rot_mm_per_rad * math.radians(r_deg))
                row_det.append((d_mm, r_deg))
            cost.append(row_cost)
            details.append(row_det)

        for r_idx, c_idx in linear_sum_assignment_min_cost(cost):
            d_mm, r_deg = details[r_idx][c_idx]
            matched.append(
                MatchedPartPair(
                    pred=pred_group[r_idx],
                    gt=gt_group[c_idx],
                    trans_err_mm=d_mm,
                    rot_err_deg=r_deg,
                )
            )
    return matched
