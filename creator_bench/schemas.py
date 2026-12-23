"""Core data structures for CreatorBench v1.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

IDENTITY_MAT3: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class PartInstance:
    """Single placed rigid part in real-millimeter Y-up coordinates."""

    instance_id: str
    part_id: str
    translation_mm: Vec3
    rotation: Mat3 = IDENTITY_MAT3
    color_id: int = 0
    symmetry_group: str = "identity"
    aabb_min_mm: Optional[Vec3] = None
    aabb_max_mm: Optional[Vec3] = None
    is_unseen_part: bool = False
    is_folded_group: bool = False
    folded_children_count: int = 1


@dataclass(frozen=True)
class SurfaceSample:
    """Sampled outer-surface point cloud with unit normals (in mm)."""

    points_mm: Tuple[Vec3, ...]
    normals: Tuple[Vec3, ...] = ()

    def __post_init__(self) -> None:
        if self.normals and len(self.normals) != len(self.points_mm):
            raise ValueError("normals length must match points_mm length")


@dataclass(frozen=True)
class AnchorPoint:
    """Local functional contact anchor on a part mesh (mm + unit normal)."""

    position_mm: Vec3
    normal: Vec3
    anchor_type: str = "generic"


@dataclass(frozen=True)
class PhysicsReport:
    """Deterministic physics gate evaluation result."""

    phys_valid: bool
    max_penetration_mm: float
    connected_components: int
    is_stable: bool
    reason: str = "ok"


@dataclass
class Assembly:
    """Unified 3D assembly representation across Creator-1 and Creator-base."""

    assembly_id: str
    parts: List[PartInstance]
    coordinate_frame: str = "y_up_mm"
    surface: Optional[SurfaceSample] = None
    physics_override: Optional[PhysicsReport] = None
    num_action_steps: Optional[int] = None
    step_latency_ms: Optional[float] = None
    seam_split_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_parts(self) -> int:
        return len(self.parts)

    def part_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for part in self.parts:
            counts[part.part_id] = counts.get(part.part_id, 0) + 1
        return counts


@dataclass
class Scorecard:
    """Versioned benchmark report supporting cross-checkpoint regression diffing."""

    benchmark_version: str
    model_id: str
    split_lock_sha256: Optional[str]
    created_at_utc: str
    tracks: Dict[str, Dict[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark_version": self.benchmark_version,
            "split_lock_sha256": self.split_lock_sha256,
            "model_id": self.model_id,
            "created_at_utc": self.created_at_utc,
            "tracks": self.tracks,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Scorecard":
        return cls(
            benchmark_version=str(data["benchmark_version"]),
            model_id=str(data["model_id"]),
            split_lock_sha256=data.get("split_lock_sha256"),
            created_at_utc=str(data.get("created_at_utc", "")),
            tracks={
                str(track): {str(k): float(v) for k, v in metrics.items()}
                for track, metrics in data.get("tracks", {}).items()
            },
        )


def mean_safe(values: Sequence[float], default: float = 0.0) -> float:
    """Return arithmetic mean or default for empty sequences."""
    return sum(values) / len(values) if values else default
