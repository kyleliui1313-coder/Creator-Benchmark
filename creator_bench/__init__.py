"""CreatorBench v1.0: Deterministic 6-axis evaluation suite (T1-T6)."""

__version__ = "1.0.0"

from creator_bench.schemas import (
    AnchorPoint,
    Assembly,
    PartInstance,
    PhysicsReport,
    Scorecard,
    SurfaceSample,
)

__all__ = [
    "__version__",
    "AnchorPoint",
    "Assembly",
    "PartInstance",
    "PhysicsReport",
    "Scorecard",
    "SurfaceSample",
]
