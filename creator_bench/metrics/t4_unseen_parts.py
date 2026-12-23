"""T4: Unseen-Part Zero-Shot Generalization (T4-A Probe & T4-B Assembly)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

from creator_bench.geometry import (
    angle_between_normals_deg,
    average_precision,
    binary_f1,
    iou_masks,
    surface_geometry_metrics,
    vec_dist,
)
from creator_bench.matching import match_parts_symmetry_aware
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import AnchorPoint, Assembly, SurfaceSample, mean_safe


def evaluate_t4a_probe(
    pred_occ_grid: Sequence[int],
    gt_occ_grid: Sequence[int],
    pred_surface: SurfaceSample,
    gt_surface: SurfaceSample,
    pred_contact_probs: Sequence[float],
    gt_contact_labels: Sequence[int],
    pred_anchors: Sequence[AnchorPoint],
    gt_anchors: Sequence[AnchorPoint],
    anchor_pos_tol_mm: float = 1.5,
    anchor_norm_tol_deg: float = 10.0,
) -> Dict[str, float]:
    """Evaluate T4-A single-part representation & interface probe (Stage 0 ready)."""
    occ_iou = iou_masks(pred_occ_grid, gt_occ_grid)
    surf_cd = surface_geometry_metrics(pred_surface, gt_surface)["CD_mm"]
    contact_ap = average_precision(pred_contact_probs, gt_contact_labels)
    contact_f1 = binary_f1(pred_contact_probs, gt_contact_labels, threshold=0.5)

    hits = 0
    matched_norm_errs = []
    for gt_a in gt_anchors:
        best_norm_err: Optional[float] = None
        for pred_a in pred_anchors:
            d_mm = vec_dist(pred_a.position_mm, gt_a.position_mm)
            n_deg = angle_between_normals_deg(pred_a.normal, gt_a.normal)
            if d_mm <= anchor_pos_tol_mm and n_deg <= anchor_norm_tol_deg:
                if best_norm_err is None or n_deg < best_norm_err:
                    best_norm_err = n_deg
        if best_norm_err is not None:
            hits += 1
            matched_norm_errs.append(best_norm_err)

    anchor_recall = (hits / len(gt_anchors)) if gt_anchors else 0.0
    norm_err_deg = mean_safe(matched_norm_errs, default=180.0)

    return {
        "Occ-IoU": occ_iou,
        "Surf-CD_mm": surf_cd,
        "Contact-AP": contact_ap,
        "F1@0.3mm": contact_f1,
        "AnchorRecall@(1.5mm,10deg)": anchor_recall,
        "NormErr_deg": norm_err_deg,
    }


def evaluate_t4b_assembly(
    pred: Assembly,
    gt: Assembly,
    unseen_part_ids: Sequence[str],
    t1_reference_pa2mm: Optional[float] = None,
    min_unseen_usage: float = 0.80,
    pos_tol_mm: float = 2.0,
    rot_tol_deg: float = 5.0,
) -> Dict[str, float]:
    """Evaluate T4-B zero-shot unseen-part assembly.

    Anti-hacking gate: requires `PhysValid = 1` AND `UnseenUsage% >= 80%`
    (prevents bypassing unseen parts by substituting known parts).
    """
    phys = evaluate_physics_gate(pred)
    unseen_set = set(unseen_part_ids)

    gt_unseen = [p for p in gt.parts if p.part_id in unseen_set or p.is_unseen_part]
    pred_unseen = [p for p in pred.parts if p.part_id in unseen_set or p.is_unseen_part]

    required_unseen = len(gt_unseen)
    matched_unseen = match_parts_symmetry_aware(pred_unseen, gt_unseen)
    unseen_usage = (
        min(len(pred_unseen), required_unseen) / required_unseen
        if required_unseen > 0
        else 0.0
    )

    usage_pass = unseen_usage >= min_unseen_usage
    gate_ok = 1.0 if (phys.phys_valid and usage_pass) else 0.0

    seat_err_mm = mean_safe([m.trans_err_mm for m in matched_unseen], default=float("inf"))
    rot_err_deg = mean_safe([m.rot_err_deg for m in matched_unseen], default=180.0)

    all_matched = match_parts_symmetry_aware(pred.parts, gt.parts)
    hits_all = sum(
        1
        for m in all_matched
        if m.trans_err_mm <= pos_tol_mm and m.rot_err_deg <= rot_tol_deg
    )
    pa2mm_raw = hits_all / max(1, gt.num_parts)
    pa2mm_gated = pa2mm_raw * gate_ok

    drop_ratio = float("nan")
    if t1_reference_pa2mm is not None and t1_reference_pa2mm > 1e-9:
        drop_ratio = pa2mm_gated / t1_reference_pa2mm

    return {
        "PhysValid": 1.0 if phys.phys_valid else 0.0,
        "UnseenUsage%": unseen_usage,
        "UsageGatePass": 1.0 if usage_pass else 0.0,
        "SeatErr_mm": seat_err_mm,
        "RotErr_deg": rot_err_deg,
        "PA@2mm": pa2mm_gated,
        "DropRatio": drop_ratio,
    }
