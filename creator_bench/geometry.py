"""Deterministic 3D geometry, symmetry, color, and distribution math utilities.

Implemented with pure Python standard library so all formulas are auditable,
deterministic, and runnable without external dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

from creator_bench.schemas import IDENTITY_MAT3, Mat3, SurfaceSample, Vec3


def vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_norm(a: Vec3) -> float:
    return math.sqrt(vec_dot(a, a))


def vec_dist(a: Vec3, b: Vec3) -> float:
    return vec_norm(vec_sub(a, b))


def vec_unit(a: Vec3) -> Vec3:
    n = vec_norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def angle_between_normals_deg(n1: Vec3, n2: Vec3) -> float:
    u1, u2 = vec_unit(n1), vec_unit(n2)
    cos_val = max(-1.0, min(1.0, vec_dot(u1, u2)))
    return math.degrees(math.acos(cos_val))


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(
            a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
            for c in range(3)
        )
        for r in range(3)
    )  # type: ignore[return-value]


def mat_transpose(a: Mat3) -> Mat3:
    return (
        (a[0][0], a[1][0], a[2][0]),
        (a[0][1], a[1][1], a[2][1]),
        (a[0][2], a[1][2], a[2][2]),
    )


def rot_y(deg: float) -> Mat3:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (
        (c, 0.0, s),
        (0.0, 1.0, 0.0),
        (-s, 0.0, c),
    )


def rot_x(deg: float) -> Mat3:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (
        (1.0, 0.0, 0.0),
        (0.0, c, -s),
        (0.0, s, c),
    )


def rot_z(deg: float) -> Mat3:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (
        (c, -s, 0.0),
        (s, c, 0.0),
        (0.0, 0.0, 1.0),
    )


SYMMETRY_GROUPS: Dict[str, Tuple[Mat3, ...]] = {
    "identity": (IDENTITY_MAT3,),
    "c2_y": (IDENTITY_MAT3, rot_y(180.0)),
    "c4_y": tuple(rot_y(90.0 * k) for k in range(4)),
    "c8_y": tuple(rot_y(45.0 * k) for k in range(8)),
    "d2": (
        IDENTITY_MAT3,
        rot_x(180.0),
        rot_y(180.0),
        rot_z(180.0),
    ),
}


def geodesic_rotation_error_deg(r_pred: Mat3, r_gt: Mat3) -> float:
    """Geodesic angle in degrees between two SO(3) rotation matrices."""
    rel = mat_mul(mat_transpose(r_pred), r_gt)
    trace = rel[0][0] + rel[1][1] + rel[2][2]
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return math.degrees(math.acos(cos_theta))


def symmetric_rotation_error_deg(
    r_pred: Mat3, r_gt: Mat3, symmetry_group: str = "identity"
) -> float:
    """Minimum geodesic rotation error under a part's discrete symmetry group."""
    if symmetry_group == "c_inf_y":
        # Cylindrical axial symmetry around local Y axis: only Y-axis alignment matters.
        pred_y = (r_pred[0][1], r_pred[1][1], r_pred[2][1])
        gt_y = (r_gt[0][1], r_gt[1][1], r_gt[2][1])
        return angle_between_normals_deg(pred_y, gt_y)

    group = SYMMETRY_GROUPS.get(symmetry_group, (IDENTITY_MAT3,))
    return min(geodesic_rotation_error_deg(mat_mul(r_pred, s), r_gt) for s in group)


def _nearest_neighbors(
    src: Sequence[Vec3], dst: Sequence[Vec3]
) -> List[Tuple[int, float]]:
    results: List[Tuple[int, float]] = []
    for p in src:
        best_idx = 0
        best_d2 = float("inf")
        px, py, pz = p
        for j, q in enumerate(dst):
            dx = px - q[0]
            dy = py - q[1]
            dz = pz - q[2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < best_d2:
                best_d2 = d2
                best_idx = j
        results.append((best_idx, math.sqrt(best_d2)))
    return results


def surface_geometry_metrics(
    pred: SurfaceSample, gt: SurfaceSample, tau_mm: float = 2.0
) -> Dict[str, float]:
    """Compute bidirectional Chamfer (mm), F-Score@tau, and NormalCons."""
    if not pred.points_mm or not gt.points_mm:
        return {
            "CD_mm": float("inf"),
            "Precision": 0.0,
            "Recall": 0.0,
            "F-Score": 0.0,
            "NormalCons": 0.0,
        }

    nn_p2g = _nearest_neighbors(pred.points_mm, gt.points_mm)
    nn_g2p = _nearest_neighbors(gt.points_mm, pred.points_mm)

    mean_p2g = sum(d for _, d in nn_p2g) / len(nn_p2g)
    mean_g2p = sum(d for _, d in nn_g2p) / len(nn_g2p)
    cd_mm = 0.5 * (mean_p2g + mean_g2p)

    prec = sum(1 for _, d in nn_p2g if d <= tau_mm) / len(nn_p2g)
    rec = sum(1 for _, d in nn_g2p if d <= tau_mm) / len(nn_g2p)
    f_score = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    normal_cons = 0.0
    if pred.normals and gt.normals:
        c_p2g = sum(
            abs(vec_dot(vec_unit(pred.normals[i]), vec_unit(gt.normals[j])))
            for i, (j, _) in enumerate(nn_p2g)
        ) / len(nn_p2g)
        c_g2p = sum(
            abs(vec_dot(vec_unit(gt.normals[i]), vec_unit(pred.normals[j])))
            for i, (j, _) in enumerate(nn_g2p)
        ) / len(nn_g2p)
        normal_cons = 0.5 * (c_p2g + c_g2p)

    return {
        "CD_mm": cd_mm,
        "Precision": prec,
        "Recall": rec,
        "F-Score": f_score,
        "NormalCons": normal_cons,
    }


def srgb_to_lab(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """Convert 8-bit sRGB tuple (0..255) to CIE L*a*b* (D65)."""

    def _lin(c: int) -> float:
        v = max(0.0, min(1.0, c / 255.0))
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def delta_e_lab(rgb1: Tuple[int, int, int], rgb2: Tuple[int, int, int]) -> float:
    """Euclidean CIE76 Delta-E color difference in CIELAB space."""
    l1, a1, b1 = srgb_to_lab(rgb1)
    l2, a2, b2 = srgb_to_lab(rgb2)
    return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


def _rank_average_ties(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation coefficient in [-1, 1]."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _rank_average_ties(xs)
    ry = _rank_average_ties(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x < 1e-12 or den_y < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (den_x * den_y)))


def part_entropy_bits(counts: Dict[str, int]) -> float:
    """Shannon entropy (bits) of a part-type frequency distribution."""
    total = sum(v for v in counts.values() if v > 0)
    if total <= 0:
        return 0.0
    h = 0.0
    for v in counts.values():
        if v > 0:
            p = v / total
            h -= p * math.log2(p)
    return h


def jensen_shannon_divergence(
    counts_a: Dict[str, int], counts_b: Dict[str, int]
) -> float:
    """Jensen-Shannon divergence (base-2, in [0, 1]) between two part distributions."""
    tot_a = sum(v for v in counts_a.values() if v > 0)
    tot_b = sum(v for v in counts_b.values() if v > 0)
    if tot_a == 0 or tot_b == 0:
        return 0.0
    keys = set(counts_a.keys()) | set(counts_b.keys())
    kl_am = 0.0
    kl_bm = 0.0
    for k in keys:
        pa = counts_a.get(k, 0) / tot_a
        pb = counts_b.get(k, 0) / tot_b
        m = 0.5 * (pa + pb)
        if pa > 0.0:
            kl_am += pa * math.log2(pa / m)
        if pb > 0.0:
            kl_bm += pb * math.log2(pb / m)
    return 0.5 * (kl_am + kl_bm)


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Average Precision for binary contact heatmaps."""
    if len(scores) != len(labels) or not scores:
        return 0.0
    num_pos = sum(1 for y in labels if y > 0)
    if num_pos == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    ap = 0.0
    for rank, idx in enumerate(order, start=1):
        if labels[idx] > 0:
            tp += 1
            ap += tp / rank
    return ap / num_pos


def binary_f1(scores: Sequence[float], labels: Sequence[int], threshold: float = 0.5) -> float:
    """Binary F1 score at a fixed probability threshold."""
    tp = fp = fn = 0
    for s, y in zip(scores, labels):
        pred_pos = s >= threshold
        gt_pos = y > 0
        if pred_pos and gt_pos:
            tp += 1
        elif pred_pos and not gt_pos:
            fp += 1
        elif not pred_pos and gt_pos:
            fn += 1
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def mirror_surface_x(surface: SurfaceSample, plane_x_mm: float = 0.0) -> SurfaceSample:
    """Mirror a surface point cloud across the plane X = plane_x_mm."""
    pts = tuple((2.0 * plane_x_mm - x, y, z) for x, y, z in surface.points_mm)
    norms = tuple((-nx, ny, nz) for nx, ny, nz in surface.normals) if surface.normals else ()
    return SurfaceSample(points_mm=pts, normals=norms)


def iou_masks(mask_a: Iterable[int], mask_b: Iterable[int]) -> float:
    """Binary IoU over flattened 0/1 masks."""
    inter = 0
    union = 0
    for a, b in zip(mask_a, mask_b):
        ba, bb = bool(a), bool(b)
        if ba and bb:
            inter += 1
        if ba or bb:
            union += 1
    return (inter / union) if union > 0 else 0.0
