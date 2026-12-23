"""T3: Real-World Object Reconstruction evaluator and CraftScore."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

from creator_bench.geometry import (
    iou_masks,
    mirror_surface_x,
    spearman_corr,
    surface_geometry_metrics,
    vec_dot,
    vec_unit,
)
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import Assembly, SurfaceSample, mean_safe


def compute_craft_score(
    skin_ratio: float,
    anti_step: float,
    sym_score: float,
    part_compactness: float,
) -> float:
    """Weighted geometry-only CraftScore in [0, 1] per CreatorBench v1.0 spec."""
    score = (
        0.30 * max(0.0, min(1.0, skin_ratio))
        + 0.25 * max(0.0, min(1.0, anti_step))
        + 0.25 * max(0.0, min(1.0, sym_score))
        + 0.20 * max(0.0, min(1.0, part_compactness))
    )
    return max(0.0, min(1.0, score))


def symmetry_score_from_surface(
    surface: SurfaceSample, plane_x_mm: float = 0.0, decay_mm: float = 4.0
) -> float:
    """Compute bilateral symmetry score exp(-CD_mirror / decay_mm) in (0, 1]."""
    mirrored = mirror_surface_x(surface, plane_x_mm=plane_x_mm)
    cd = surface_geometry_metrics(surface, mirrored)["CD_mm"]
    if not math.isfinite(cd):
        return 0.0
    return math.exp(-cd / max(1e-6, decay_mm))


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def evaluate_t3_case(
    pred: Assembly,
    input_mask: Sequence[int],
    rendered_view_masks: Sequence[Sequence[int]],
    input_depth_fg: Sequence[float],
    best_view_depth_fg: Sequence[float],
    input_dino_emb: Sequence[float],
    rendered_view_dino_embs: Sequence[Sequence[float]],
    skin_ratio: float,
    anti_step: float,
    part_compactness: float,
    sym_score: Optional[float] = None,
) -> Dict[str, float]:
    """Evaluate a single T3 real-world photo reconstruction case.

    Requires frozen external visual embeddings (DINOv2-Large) and depth values
    supplied by the rendering/inference pipeline, while all scoring & gating math
    is deterministic.
    """
    phys = evaluate_physics_gate(pred)
    gate_ok = 1.0 if phys.phys_valid else 0.0

    if rendered_view_masks:
        ious = [iou_masks(m, input_mask) for m in rendered_view_masks]
        best_idx = max(range(len(ious)), key=lambda i: ious[i])
        sil_iou_raw = ious[best_idx]
    else:
        best_idx = 0
        sil_iou_raw = 0.0

    depth_corr_raw = spearman_corr(best_view_depth_fg, input_depth_fg)

    vis_sim_raw = 0.0
    mv_coherence_raw = 0.0
    if rendered_view_dino_embs:
        best_emb = rendered_view_dino_embs[min(best_idx, len(rendered_view_dino_embs) - 1)]
        vis_sim_raw = max(0.0, _cosine_sim(input_dino_emb, best_emb))
        if len(rendered_view_dino_embs) >= 2:
            adj_sims = [
                max(
                    0.0,
                    _cosine_sim(
                        rendered_view_dino_embs[i],
                        rendered_view_dino_embs[(i + 1) % len(rendered_view_dino_embs)],
                    ),
                )
                for i in range(len(rendered_view_dino_embs))
            ]
            mv_coherence_raw = mean_safe(adj_sims)
        else:
            mv_coherence_raw = vis_sim_raw

    if sym_score is None:
        sym_score = (
            symmetry_score_from_surface(pred.surface)
            if pred.surface is not None
            else 0.0
        )

    craft_raw = compute_craft_score(
        skin_ratio=skin_ratio,
        anti_step=anti_step,
        sym_score=sym_score,
        part_compactness=part_compactness,
    )

    return {
        "PhysValid": gate_ok,
        "Sil-IoU_raw": sil_iou_raw,
        "Sil-IoU": sil_iou_raw * gate_ok,
        "Depth-Corr_raw": depth_corr_raw,
        "Depth-Corr": max(0.0, depth_corr_raw) * gate_ok,
        "MV-Coherence_raw": mv_coherence_raw,
        "MV-Coherence": mv_coherence_raw * gate_ok,
        "VisSim_raw": vis_sim_raw,
        "VisSim": vis_sim_raw * gate_ok,
        "CraftScore_raw": craft_raw,
        "CraftScore": craft_raw * gate_ok,
    }
