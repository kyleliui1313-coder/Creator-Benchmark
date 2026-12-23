"""T1: Constrained-Inventory Reconstruction evaluator."""

from __future__ import annotations

from typing import Dict, Optional

from creator_bench.geometry import surface_geometry_metrics
from creator_bench.matching import match_parts_symmetry_aware
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import Assembly, mean_safe


def evaluate_t1_case(
    pred: Assembly,
    gt: Assembly,
    inventory_counts: Optional[Dict[str, int]] = None,
    pos_tol_mm: float = 2.0,
    rot_tol_deg: float = 5.0,
) -> Dict[str, float]:
    """Evaluate a single T1 constrained-inventory reconstruction sample.

    Enforces:
    - Hard Physics Gate (`PhysValid`)
    - Strict inventory compliance (cannot exceed allowed counts or use unlisted parts)
    - Symmetry-aware Hungarian part matching (`PartMM_mm`, `PA@2mm`, `RotErr_deg`)
    - Optional outer-surface Chamfer (`CD_mm`)
    """
    phys = evaluate_physics_gate(pred)
    allowed = inventory_counts if inventory_counts is not None else gt.part_counts()
    used = pred.part_counts()

    inv_compliant = all(used.get(pid, 0) <= allowed.get(pid, 0) for pid in used)
    total_allowed = sum(allowed.values())
    used_valid = sum(min(used.get(pid, 0), cnt) for pid, cnt in allowed.items())
    inv_util = (used_valid / total_allowed) if total_allowed > 0 else 0.0

    matched = match_parts_symmetry_aware(pred.parts, gt.parts)
    if matched:
        part_mm = mean_safe([m.trans_err_mm for m in matched])
        rot_err_deg = mean_safe([m.rot_err_deg for m in matched])
        hits = sum(
            1
            for m in matched
            if m.trans_err_mm <= pos_tol_mm and m.rot_err_deg <= rot_tol_deg
        )
        pa_raw = hits / max(1, gt.num_parts)
    else:
        part_mm = float("inf")
        rot_err_deg = 180.0
        pa_raw = 0.0

    cd_mm = float("nan")
    if pred.surface is not None and gt.surface is not None:
        cd_mm = surface_geometry_metrics(pred.surface, gt.surface, tau_mm=pos_tol_mm)["CD_mm"]

    gate_ok = 1.0 if (phys.phys_valid and inv_compliant) else 0.0
    return {
        "PhysValid": 1.0 if phys.phys_valid else 0.0,
        "InvCompliant": 1.0 if inv_compliant else 0.0,
        "InvUtil": inv_util,
        "PartMM_mm": part_mm,
        "RotErr_deg": rot_err_deg,
        "PA@2mm_raw": pa_raw,
        "PA@2mm": pa_raw * gate_ok,
        "CD_mm": cd_mm,
    }
