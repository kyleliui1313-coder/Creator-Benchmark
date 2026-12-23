"""T5: Structural Simplification (T5-A) & Localized Editing (T5-B) evaluators."""

from __future__ import annotations

from typing import Dict, Sequence, Set

from creator_bench.geometry import (
    surface_geometry_metrics,
    symmetric_rotation_error_deg,
    vec_dist,
)
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import Assembly


def evaluate_t5a_simplification(
    pred: Assembly,
    fragmented_input: Assembly,
    optimal_reference: Assembly,
    max_cd_mm: float = 1.0,
    min_normal_cons: float = 0.95,
    cap_opt_recovery: float = 1.20,
) -> Dict[str, float]:
    """Evaluate T5-A lossless structural simplification.

    Anti-hacking FidelityGate:
        PhysValid == 1
        AND CD_mm(pred, fragmented_input) <= 1.0 mm
        AND NormalCons(pred, fragmented_input) >= 0.95
        AND SeamSplit(pred) <= SeamSplit(fragmented_input)
    """
    phys = evaluate_physics_gate(pred)
    if pred.surface is not None and fragmented_input.surface is not None:
        geom = surface_geometry_metrics(pred.surface, fragmented_input.surface, tau_mm=max_cd_mm)
        cd_mm = geom["CD_mm"]
        normal_cons = geom["NormalCons"]
    else:
        cd_mm = float("inf")
        normal_cons = 0.0

    seam_ok = pred.seam_split_score <= fragmented_input.seam_split_score + 1e-9
    fidelity_gate = (
        phys.phys_valid
        and cd_mm <= max_cd_mm
        and normal_cons >= min_normal_cons
        and seam_ok
    )
    gate_val = 1.0 if fidelity_gate else 0.0

    n_frag = fragmented_input.num_parts
    n_pred = pred.num_parts
    n_opt = optimal_reference.num_parts

    raw_reduct = max(0, n_frag - n_pred) / max(1, n_frag)
    reducible_gap = max(1, n_frag - n_opt)
    raw_recovery = max(0.0, (n_frag - n_pred) / reducible_gap)

    return {
        "PhysValid": 1.0 if phys.phys_valid else 0.0,
        "FidelityGate": gate_val,
        "CD_mm": cd_mm,
        "NormalCons": normal_cons,
        "ValidReduct%": raw_reduct * gate_val,
        "OptRecovery%": min(cap_opt_recovery, raw_recovery) * gate_val,
    }


def evaluate_t5b_local_edit(
    before: Assembly,
    after: Assembly,
    untouched_instance_ids: Sequence[str],
    defect_resolved: bool,
    min_expected_edit_steps: int = 1,
    pos_tol_mm: float = 0.1,
    rot_tol_deg: float = 0.5,
    min_preservation_rate: float = 0.95,
) -> Dict[str, float]:
    """Evaluate T5-B localized repair / modification.

    Prevents full rebuild cheating via `PreservRate% >= 95%` on untouched regions.
    """
    phys = evaluate_physics_gate(after)
    untouched_set: Set[str] = set(untouched_instance_ids)

    before_untouched = [p for p in before.parts if p.instance_id in untouched_set]
    after_by_id = {p.instance_id: p for p in after.parts}

    preserved = 0
    for b_part in before_untouched:
        a_part = after_by_id.get(b_part.instance_id)
        if a_part is None:
            continue
        if a_part.part_id != b_part.part_id:
            continue
        d_mm = vec_dist(a_part.translation_mm, b_part.translation_mm)
        r_deg = symmetric_rotation_error_deg(
            a_part.rotation, b_part.rotation, b_part.symmetry_group
        )
        if d_mm <= pos_tol_mm and r_deg <= rot_tol_deg:
            preserved += 1

    preserv_rate = (preserved / len(before_untouched)) if before_untouched else 1.0
    preserv_ok = preserv_rate >= min_preservation_rate
    fixed_valid = bool(defect_resolved) and phys.phys_valid and preserv_ok

    actual_steps = after.num_action_steps if after.num_action_steps is not None else min_expected_edit_steps
    edit_step_ratio = actual_steps / max(1, min_expected_edit_steps)

    return {
        "PhysValid": 1.0 if phys.phys_valid else 0.0,
        "DefectFixed%": 1.0 if fixed_valid else 0.0,
        "PreservRate%": preserv_rate,
        "PreservGatePass": 1.0 if preserv_ok else 0.0,
        "EditSteps": edit_step_ratio,
    }
