"""Scorecard generation, lockfile validation, and regression diffing."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from creator_bench.schemas import Scorecard

# Metrics where smaller values are better
LOWER_IS_BETTER = {
    "PartMM_mm",
    "RotErr_deg",
    "CD_mm",
    "ColorΔE",
    "Surf-CD_mm",
    "NormErr_deg",
    "SeatErr_mm",
    "EditSteps",
    "FD-DINO",
    "LatencyRatio",
    "SymErr_mm",
}


def compute_lock_sha256(lock_data: Dict[str, Any]) -> str:
    """Compute canonical SHA-256 over splits_lock.json excluding `manifest_sha256`."""
    payload = {k: v for k, v in lock_data.items() if k != "manifest_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def validate_splits_lock(path: Path) -> Tuple[bool, List[str], str]:
    """Validate splits_lock.json structure and integrity."""
    errors: List[str] = []
    data = json.loads(path.read_text(encoding="utf-8"))

    for key in (
        "schema_version",
        "benchmark_name",
        "physics_policy",
        "image_policy",
        "zero_leakage_exclusions",
        "track_quotas",
    ):
        if key not in data:
            errors.append(f"Missing required key: {key}")

    physics = data.get("physics_policy", {})
    if physics.get("max_penetration_mm", 999.0) > 0.05 + 1e-9:
        errors.append("physics_policy.max_penetration_mm must be <= 0.05")
    if physics.get("unit") != "mm":
        errors.append("physics_policy.unit must be 'mm'")

    exclusions = data.get("zero_leakage_exclusions", {})
    part_ids = exclusions.get("excluded_ldraw_part_ids", [])
    if len(part_ids) != len(set(part_ids)):
        errors.append("Duplicate entries in excluded_ldraw_part_ids")

    omr_buckets = exclusions.get("heldout_omr_set_ids", {})
    all_omr: List[str] = []
    for bucket_name, ids in omr_buckets.items():
        if not isinstance(ids, list):
            errors.append(f"heldout_omr_set_ids.{bucket_name} must be a list")
        else:
            all_omr.extend(ids)
    if len(all_omr) != len(set(all_omr)):
        errors.append("Duplicate OMR set IDs across heldout_omr_set_ids buckets")

    digest = compute_lock_sha256(data)
    recorded = data.get("manifest_sha256")
    if recorded is not None and recorded != digest:
        errors.append(
            f"manifest_sha256 mismatch: recorded={recorded}, computed={digest}"
        )

    return len(errors) == 0, errors, digest


def build_scorecard(
    model_id: str,
    tracks: Dict[str, Dict[str, float]],
    benchmark_version: str = "1.0.0",
    split_lock_sha256: str | None = None,
) -> Scorecard:
    return Scorecard(
        benchmark_version=benchmark_version,
        model_id=model_id,
        split_lock_sha256=split_lock_sha256,
        created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        tracks=tracks,
    )


def format_scorecard_markdown(card: Scorecard) -> str:
    lines = [
        f"# CreatorBench v{card.benchmark_version} Scorecard — `{card.model_id}`",
        "",
        f"- Created (UTC): `{card.created_at_utc}`",
        f"- Split Lock SHA-256: `{card.split_lock_sha256 or 'unlocked-draft'}`",
        "",
        "| Track | Metric | Value |",
        "|---|---|---:|",
    ]
    for track, metrics in sorted(card.tracks.items()):
        for metric, val in metrics.items():
            val_str = "N/A" if not math.isfinite(val) else f"{val:.4f}"
            lines.append(f"| {track} | `{metric}` | {val_str} |")
    return "\n".join(lines)


def diff_scorecards_markdown(baseline: Scorecard, candidate: Scorecard) -> str:
    """Render a direction-aware Markdown regression comparison table."""
    lines = [
        f"# Scorecard Diff: `{baseline.model_id}` → `{candidate.model_id}`",
        "",
        "| Track | Metric | Baseline | Candidate | Delta | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    all_tracks = sorted(set(baseline.tracks.keys()) | set(candidate.tracks.keys()))
    for track in all_tracks:
        b_metrics = baseline.tracks.get(track, {})
        c_metrics = candidate.tracks.get(track, {})
        all_keys = list(dict.fromkeys(list(b_metrics.keys()) + list(c_metrics.keys())))
        for key in all_keys:
            bv = b_metrics.get(key, float("nan"))
            cv = c_metrics.get(key, float("nan"))
            if math.isfinite(bv) and math.isfinite(cv):
                delta = cv - bv
                if abs(delta) < 1e-6:
                    status = "="
                elif key in LOWER_IS_BETTER:
                    status = "BETTER" if delta < 0 else "REGRESSION"
                else:
                    status = "BETTER" if delta > 0 else "REGRESSION"
                lines.append(
                    f"| {track} | `{key}` | {bv:.4f} | {cv:.4f} | {delta:+.4f} | {status} |"
                )
            else:
                b_str = f"{bv:.4f}" if math.isfinite(bv) else "N/A"
                c_str = f"{cv:.4f}" if math.isfinite(cv) else "N/A"
                lines.append(f"| {track} | `{key}` | {b_str} | {c_str} | N/A | - |")
    return "\n".join(lines)
