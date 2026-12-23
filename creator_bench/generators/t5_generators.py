"""Deterministic T5-A (redundancy fragmentation) & T5-B (localized defect) generators."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from creator_bench.geometry import mat_mul, rot_y
from creator_bench.ldraw import (
    LDRAW_STANDARD_DIMS_MM,
    canonical_ldraw_part_id,
    infer_symmetry_group,
)
from creator_bench.schemas import Assembly, Mat3, PartInstance, Vec3

# Exact lossless split rules in local part coordinates (mm, along X or Z):
# parent_stem -> (child_part_id, list of local_offset_mm tuples)
# Standard LDraw stud pitch = 8.0 mm (20 LDU).
LOSSLESS_SPLIT_RULES: Dict[str, Tuple[str, Tuple[Vec3, ...]]] = {
    # 2x4 brick (32x9.6x16) -> 2x 2x2 bricks (16x9.6x16) along local X
    "3001": ("3003.dat", ((-8.0, 0.0, 0.0), (8.0, 0.0, 0.0))),
    # 2x6 brick (48x9.6x16) -> 3x 2x2 bricks
    "2456": ("3003.dat", ((-16.0, 0.0, 0.0), (0.0, 0.0, 0.0), (16.0, 0.0, 0.0))),
    # 1x4 brick (32x9.6x8) -> 2x 1x2 bricks
    "3010": ("3004.dat", ((-8.0, 0.0, 0.0), (8.0, 0.0, 0.0))),
    # 1x6 brick (48x9.6x8) -> 3x 1x2 bricks
    "3009": ("3004.dat", ((-16.0, 0.0, 0.0), (0.0, 0.0, 0.0), (16.0, 0.0, 0.0))),
    # 1x8 brick (64x9.6x8) -> 4x 1x2 bricks
    "3008": ("3004.dat", ((-24.0, 0.0, 0.0), (-8.0, 0.0, 0.0), (8.0, 0.0, 0.0), (24.0, 0.0, 0.0))),
    # 2x2 brick (16x9.6x16) -> 2x 1x2 bricks along local Z
    "3003": ("3004.dat", ((0.0, 0.0, -4.0), (0.0, 0.0, 4.0))),
    # 2x4 plate (32x3.2x16) -> 2x 2x2 plates
    "3020": ("3022.dat", ((-8.0, 0.0, 0.0), (8.0, 0.0, 0.0))),
    # 2x6 plate (48x3.2x16) -> 3x 2x2 plates
    "3795": ("3022.dat", ((-16.0, 0.0, 0.0), (0.0, 0.0, 0.0), (16.0, 0.0, 0.0))),
    # 2x8 plate (64x3.2x16) -> 4x 2x2 plates
    "3034": ("3022.dat", ((-24.0, 0.0, 0.0), (-8.0, 0.0, 0.0), (8.0, 0.0, 0.0), (24.0, 0.0, 0.0))),
    # 1x4 plate (32x3.2x8) -> 2x 1x2 plates
    "3710": ("3023.dat", ((-8.0, 0.0, 0.0), (8.0, 0.0, 0.0))),
    # 1x6 plate (48x3.2x8) -> 3x 1x2 plates
    "3666": ("3023.dat", ((-16.0, 0.0, 0.0), (0.0, 0.0, 0.0), (16.0, 0.0, 0.0))),
    # 1x8 plate (64x3.2x8) -> 4x 1x2 plates
    "3460": ("3023.dat", ((-24.0, 0.0, 0.0), (-8.0, 0.0, 0.0), (8.0, 0.0, 0.0), (24.0, 0.0, 0.0))),
    # 1x4 tile -> 2x 1x2 tiles
    "2431": ("3069b.dat", ((-8.0, 0.0, 0.0), (8.0, 0.0, 0.0))),
    # 1x6 tile -> 3x 1x2 tiles
    "6636": ("3069b.dat", ((-16.0, 0.0, 0.0), (0.0, 0.0, 0.0), (16.0, 0.0, 0.0))),
}


@dataclass(frozen=True)
class T5ADefragCase:
    case_id: str
    fragmented_input: Assembly
    optimal_reference: Assembly
    num_split_parents: int
    reducible_parts: int


@dataclass(frozen=True)
class T5BDefectCase:
    case_id: str
    defect_type: str
    broken_assembly: Assembly
    clean_reference: Assembly
    target_instance_ids: Tuple[str, ...]
    untouched_instance_ids: Tuple[str, ...]
    min_expected_edit_steps: int


def _rot_vec(rot: Mat3, v: Vec3) -> Vec3:
    return (
        rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
        rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
        rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
    )


def _child_aabb(center: Vec3, rot: Mat3, child_part_id: str) -> Tuple[Optional[Vec3], Optional[Vec3]]:
    stem = canonical_ldraw_part_id(child_part_id).removesuffix(".dat")
    dims = LDRAW_STANDARD_DIMS_MM.get(stem)
    if dims is None:
        return None, None
    hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
    ex = abs(rot[0][0]) * hx + abs(rot[0][1]) * hy + abs(rot[0][2]) * hz
    ey = abs(rot[1][0]) * hx + abs(rot[1][1]) * hy + abs(rot[1][2]) * hz
    ez = abs(rot[2][0]) * hx + abs(rot[2][1]) * hy + abs(rot[2][2]) * hz
    return (
        (center[0] - ex, center[1] - ey, center[2] - ez),
        (center[0] + ex, center[1] + ey, center[2] + ez),
    )


def generate_t5a_fragmentation_case(
    clean_assembly: Assembly,
    split_fraction: float = 0.5,
    seed: int = 42,
) -> T5ADefragCase:
    """Split eligible large bricks/plates/tiles into exact geometrically equivalent fragments."""
    rng = random.Random(seed)
    eligible_indices = [
        idx
        for idx, p in enumerate(clean_assembly.parts)
        if canonical_ldraw_part_id(p.part_id).removesuffix(".dat") in LOSSLESS_SPLIT_RULES
    ]
    rng.shuffle(eligible_indices)
    k = max(1, int(round(len(eligible_indices) * split_fraction))) if eligible_indices else 0
    chosen = set(eligible_indices[:k])

    frag_parts: List[PartInstance] = []
    seq = 0
    for idx, part in enumerate(clean_assembly.parts):
        stem = canonical_ldraw_part_id(part.part_id).removesuffix(".dat")
        if idx not in chosen or stem not in LOSSLESS_SPLIT_RULES:
            frag_parts.append(part)
            continue

        child_pid, offsets = LOSSLESS_SPLIT_RULES[stem]
        for local_off in offsets:
            seq += 1
            world_off = _rot_vec(part.rotation, local_off)
            pos = (
                round(part.translation_mm[0] + world_off[0], 6),
                round(part.translation_mm[1] + world_off[1], 6),
                round(part.translation_mm[2] + world_off[2], 6),
            )
            a_min, a_max = _child_aabb(pos, part.rotation, child_pid)
            frag_parts.append(
                PartInstance(
                    instance_id=f"{part.instance_id}_s{seq}",
                    part_id=child_pid,
                    translation_mm=pos,
                    rotation=part.rotation,
                    color_id=part.color_id,
                    symmetry_group=infer_symmetry_group(child_pid),
                    aabb_min_mm=a_min,
                    aabb_max_mm=a_max,
                )
            )

    frag_asm = Assembly(
        assembly_id=f"{clean_assembly.assembly_id}_t5a_frag",
        parts=frag_parts,
        coordinate_frame=clean_assembly.coordinate_frame,
        surface=clean_assembly.surface,
        seam_split_score=clean_assembly.seam_split_score + float(len(chosen)),
        metadata={
            "source_assembly": clean_assembly.assembly_id,
            "num_split_parents": len(chosen),
            "seed": seed,
        },
    )
    return T5ADefragCase(
        case_id=f"t5a_{clean_assembly.assembly_id}_s{seed}",
        fragmented_input=frag_asm,
        optimal_reference=clean_assembly,
        num_split_parents=len(chosen),
        reducible_parts=frag_asm.num_parts - clean_assembly.num_parts,
    )


def generate_t5b_defect_case(
    clean_assembly: Assembly,
    defect_type: str = "floating_offset",
    target_index: Optional[int] = None,
    seed: int = 42,
) -> T5BDefectCase:
    """Inject a single controlled localized defect while marking all other parts untouched.

    Supported `defect_type`:
      - `floating_offset`: lifts target part +12.0 mm along Y (disconnected floating brick)
      - `collision_shift`: shifts target part -2.0 mm along Y (guaranteed >0.05 mm penetration)
      - `missing_part`: removes target part (local structural/aesthetic gap)
      - `rotation_misalignment`: rotates target part by +37 deg around Y
    """
    if not clean_assembly.parts:
        raise ValueError("Cannot inject defect into an empty assembly")

    rng = random.Random(seed)
    idx = target_index if target_index is not None else rng.randrange(len(clean_assembly.parts))
    target = clean_assembly.parts[idx]
    untouched = tuple(p.instance_id for i, p in enumerate(clean_assembly.parts) if i != idx)

    broken_parts: List[PartInstance] = []
    for i, part in enumerate(clean_assembly.parts):
        if i != idx:
            broken_parts.append(part)
            continue

        if defect_type == "missing_part":
            continue

        dx, dy, dz = 0.0, 0.0, 0.0
        new_rot = part.rotation
        if defect_type == "floating_offset":
            dy = 12.0
        elif defect_type == "collision_shift":
            dy = -2.0
        elif defect_type == "rotation_misalignment":
            new_rot = mat_mul(rot_y(37.0), part.rotation)
        else:
            raise ValueError(f"Unsupported defect_type: {defect_type}")

        new_pos = (
            part.translation_mm[0] + dx,
            part.translation_mm[1] + dy,
            part.translation_mm[2] + dz,
        )
        new_min = (
            (part.aabb_min_mm[0] + dx, part.aabb_min_mm[1] + dy, part.aabb_min_mm[2] + dz)
            if part.aabb_min_mm is not None
            else None
        )
        new_max = (
            (part.aabb_max_mm[0] + dx, part.aabb_max_mm[1] + dy, part.aabb_max_mm[2] + dz)
            if part.aabb_max_mm is not None
            else None
        )
        broken_parts.append(
            PartInstance(
                instance_id=part.instance_id,
                part_id=part.part_id,
                translation_mm=new_pos,
                rotation=new_rot,
                color_id=part.color_id,
                symmetry_group=part.symmetry_group,
                aabb_min_mm=new_min,
                aabb_max_mm=new_max,
            )
        )

    broken_asm = Assembly(
        assembly_id=f"{clean_assembly.assembly_id}_t5b_{defect_type}",
        parts=broken_parts,
        coordinate_frame=clean_assembly.coordinate_frame,
        metadata={
            "source_assembly": clean_assembly.assembly_id,
            "defect_type": defect_type,
            "target_instance_id": target.instance_id,
            "seed": seed,
        },
    )
    return T5BDefectCase(
        case_id=f"t5b_{clean_assembly.assembly_id}_{defect_type}_s{seed}",
        defect_type=defect_type,
        broken_assembly=broken_asm,
        clean_reference=clean_assembly,
        target_instance_ids=(target.instance_id,),
        untouched_instance_ids=untouched,
        min_expected_edit_steps=1,
    )
