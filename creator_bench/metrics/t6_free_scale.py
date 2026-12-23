"""T6: Unconditional Free Generation (T6-A) & Large-Scale Stress Test (T6-B)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

from creator_bench.geometry import (
    jensen_shannon_divergence,
    mirror_surface_x,
    part_entropy_bits,
    surface_geometry_metrics,
)
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import Assembly, mean_safe


def evaluate_t6a_free_generation(
    samples: Sequence[Assembly],
    craft_scores: Optional[Sequence[float]] = None,
    fd_dino: float = float("nan"),
) -> Dict[str, float]:
    """Evaluate T6-A unconditional / style-conditioned generation over M seeds."""
    if not samples:
        return {
            "Free-PhysValid": 0.0,
            "DivCD": 0.0,
            "DivParts": 0.0,
            "FD-DINO": fd_dino,
            "CraftScore": 0.0,
        }

    valid_indices: List[int] = []
    for idx, asm in enumerate(samples):
        if evaluate_physics_gate(asm).phys_valid:
            valid_indices.append(idx)

    free_valid = len(valid_indices) / len(samples)

    # Pairwise geometric & part-distribution diversity among valid samples
    div_cds: List[float] = []
    div_parts: List[float] = []
    for a_pos in range(len(valid_indices)):
        for b_pos in range(a_pos + 1, len(valid_indices)):
            asm_a = samples[valid_indices[a_pos]]
            asm_b = samples[valid_indices[b_pos]]
            div_parts.append(
                jensen_shannon_divergence(asm_a.part_counts(), asm_b.part_counts())
            )
            if asm_a.surface is not None and asm_b.surface is not None:
                cd = surface_geometry_metrics(asm_a.surface, asm_b.surface)["CD_mm"]
                if math.isfinite(cd):
                    div_cds.append(cd)

    craft_mean = 0.0
    if craft_scores and len(craft_scores) == len(samples):
        craft_mean = mean_safe([craft_scores[i] for i in valid_indices])

    return {
        "Free-PhysValid": free_valid,
        "DivCD": mean_safe(div_cds),
        "DivParts": mean_safe(div_parts),
        "FD-DINO": fd_dino,
        "CraftScore": craft_mean,
    }


def evaluate_t6b_scale_stress(
    small_assemblies: Sequence[Assembly],
    medium_assemblies: Sequence[Assembly],
    large_assemblies: Sequence[Assembly],
    small_quality_scores: Optional[Sequence[float]] = None,
    large_quality_scores: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Evaluate T6-B large-scale (600-2,000+ parts) scalability & 3D BPE folding."""

    def _valid_rate(items: Sequence[Assembly]) -> float:
        if not items:
            return 0.0
        return sum(1.0 for a in items if evaluate_physics_gate(a).phys_valid) / len(items)

    small_valid = _valid_rate(small_assemblies)
    medium_valid = _valid_rate(medium_assemblies)
    large_valid = _valid_rate(large_assemblies)

    if small_quality_scores and large_quality_scores:
        s_score = mean_safe(small_quality_scores)
        l_score = mean_safe(large_quality_scores)
    else:
        s_score = small_valid
        l_score = large_valid

    scale_retention = (l_score / s_score) if s_score > 1e-9 else 0.0

    small_lat = mean_safe(
        [a.step_latency_ms for a in small_assemblies if a.step_latency_ms is not None]
    )
    large_lat = mean_safe(
        [a.step_latency_ms for a in large_assemblies if a.step_latency_ms is not None]
    )
    latency_ratio = (large_lat / small_lat) if small_lat > 1e-9 else float("nan")

    # Folding coverage, step savings, long-range symmetry drift, and part entropy on large bucket
    fold_coverages: List[float] = []
    step_saved_list: List[float] = []
    sym_errs: List[float] = []
    entropies: List[float] = []

    for asm in large_assemblies:
        total_logical_parts = sum(max(1, p.folded_children_count) for p in asm.parts)
        folded_parts = sum(
            p.folded_children_count for p in asm.parts if p.is_folded_group
        )
        fold_coverages.append(folded_parts / max(1, total_logical_parts))

        if asm.num_action_steps is not None and total_logical_parts > 0:
            step_saved_list.append(
                max(0.0, 1.0 - asm.num_action_steps / total_logical_parts)
            )
        if asm.surface is not None:
            cd_sym = surface_geometry_metrics(
                asm.surface, mirror_surface_x(asm.surface)
            )["CD_mm"]
            if math.isfinite(cd_sym):
                sym_errs.append(cd_sym)
        entropies.append(part_entropy_bits(asm.part_counts()))

    return {
        "Small_PhysValid": small_valid,
        "Medium_PhysValid": medium_valid,
        "Large_PhysValid": large_valid,
        "ScaleRetention": scale_retention,
        "LatencyRatio": latency_ratio,
        "FoldCoverage%": mean_safe(fold_coverages),
        "StepSaved%": mean_safe(step_saved_list),
        "SymErr_mm": mean_safe(sym_errs),
        "PartEntropy": mean_safe(entropies),
    }
