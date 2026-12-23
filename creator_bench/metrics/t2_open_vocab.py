"""T2: Open-Vocabulary Reconstruction evaluator."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from creator_bench.geometry import delta_e_lab, surface_geometry_metrics
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import Assembly, mean_safe

RGB = Tuple[int, int, int]


def evaluate_t2_case(
    pred: Assembly,
    gt: Assembly,
    pred_fg_rgb: Optional[Sequence[RGB]] = None,
    gt_fg_rgb: Optional[Sequence[RGB]] = None,
    tau_mm: float = 2.0,
) -> Dict[str, float]:
    """Evaluate a single T2 open-vocabulary reconstruction sample.

    Avoids exact part-ID penalties; evaluates physical validity, outer surface
    F-Score@2mm, Chamfer, NormalCons, perceptual CIELAB ColorΔE, and PartRatio.
    """
    phys = evaluate_physics_gate(pred)
    gate_ok = 1.0 if phys.phys_valid else 0.0

    if pred.surface is not None and gt.surface is not None:
        geom = surface_geometry_metrics(pred.surface, gt.surface, tau_mm=tau_mm)
        cd_mm = geom["CD_mm"]
        f_score_raw = geom["F-Score"]
        normal_cons_raw = geom["NormalCons"]
    else:
        cd_mm = float("inf")
        f_score_raw = 0.0
        normal_cons_raw = 0.0

    color_de = float("nan")
    if pred_fg_rgb and gt_fg_rgb and len(pred_fg_rgb) == len(gt_fg_rgb):
        color_de = mean_safe([delta_e_lab(a, b) for a, b in zip(pred_fg_rgb, gt_fg_rgb)])

    part_ratio = pred.num_parts / max(1, gt.num_parts)

    return {
        "PhysValid": gate_ok,
        "F-Score@2mm_raw": f_score_raw,
        "F-Score@2mm": f_score_raw * gate_ok,
        "CD_mm": cd_mm,
        "NormalCons_raw": normal_cons_raw,
        "NormalCons": normal_cons_raw * gate_ok,
        "ColorΔE": color_de,
        "PartRatio": part_ratio,
    }


def compute_t2_minus_t1_delta(
    t1_summary: Dict[str, float], t2_summary: Dict[str, float]
) -> Dict[str, float]:
    """Diagnostic gap Δ(T2 - T1) separating visual/grammar vs. part-planning bottlenecks."""
    return {
        "Delta_PhysValid": t2_summary.get("PhysValid", 0.0) - t1_summary.get("PhysValid", 0.0),
        "Delta_CD_mm": t2_summary.get("CD_mm", 0.0) - t1_summary.get("CD_mm", 0.0),
    }
