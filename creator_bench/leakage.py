"""Zero-leakage auditing guard for Creator-base pretraining & post-training pipelines."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

from creator_bench.ldraw import canonical_ldraw_part_id
from creator_bench.scorecard import compute_lock_sha256


@dataclass(frozen=True)
class LeakageViolation:
    kind: str
    item_id: str
    detail: str


class ZeroLeakageGuard:
    """Read-only blacklist checker backed by `splits/splits_lock.json`.

    Every Creator-base data pipeline (L1-L6 pretraining & car post-training)
    should instantiate this guard to guarantee zero test leakage.
    """

    def __init__(
        self,
        excluded_parts: Set[str],
        excluded_mesh_hashes: Set[str],
        heldout_omr_sets: Set[str],
        heldout_image_hashes: Set[str],
        lock_sha256: str,
    ) -> None:
        self.excluded_parts = excluded_parts
        self.excluded_mesh_hashes = excluded_mesh_hashes
        self.heldout_omr_sets = heldout_omr_sets
        self.heldout_image_hashes = heldout_image_hashes
        self.lock_sha256 = lock_sha256

    @classmethod
    def from_lockfile(cls, path: Path) -> "ZeroLeakageGuard":
        data = json.loads(path.read_text(encoding="utf-8"))
        excl = data.get("zero_leakage_exclusions", {})

        parts = {
            canonical_ldraw_part_id(p)
            for p in excl.get("excluded_ldraw_part_ids", [])
        }
        meshes = {str(h).lower() for h in excl.get("excluded_external_mesh_hashes", [])}
        imgs = {str(h).lower() for h in excl.get("heldout_real_world_image_hashes", [])}

        omr_sets: Set[str] = set()
        for bucket_ids in excl.get("heldout_omr_set_ids", {}).values():
            for sid in bucket_ids:
                omr_sets.add(str(sid).strip().lower())
        for sid in excl.get("t4_coupled_excluded_omr_set_ids", []):
            omr_sets.add(str(sid).strip().lower())

        return cls(
            excluded_parts=parts,
            excluded_mesh_hashes=meshes,
            heldout_omr_sets=omr_sets,
            heldout_image_hashes=imgs,
            lock_sha256=compute_lock_sha256(data),
        )

    def check_part_id(self, part_id: str) -> bool:
        """Return True if part_id is CLEAN (allowed in training)."""
        return canonical_ldraw_part_id(part_id) not in self.excluded_parts

    def check_omr_set(self, set_num: str, part_ids: Iterable[str] = ()) -> List[LeakageViolation]:
        """Check whether an OMR set or any of its parts violate the zero-leakage lock."""
        violations: List[LeakageViolation] = []
        norm_set = str(set_num).strip().lower()
        if norm_set in self.heldout_omr_sets:
            violations.append(
                LeakageViolation("heldout_omr_set", set_num, "Set ID is locked in benchmark split")
            )
        for pid in part_ids:
            cpid = canonical_ldraw_part_id(pid)
            if cpid in self.excluded_parts:
                violations.append(
                    LeakageViolation(
                        "excluded_unseen_part",
                        cpid,
                        f"Set {set_num} references T4 unseen LDraw part {cpid}",
                    )
                )
        return violations

    def audit_manifest(
        self,
        training_sets: Dict[str, Iterable[str]],
        external_mesh_hashes: Iterable[str] = (),
        image_hashes: Iterable[str] = (),
    ) -> List[LeakageViolation]:
        """Audit an entire training manifest against all exclusion lists."""
        violations: List[LeakageViolation] = []
        for set_num, pids in training_sets.items():
            violations.extend(self.check_omr_set(set_num, pids))
        for mh in external_mesh_hashes:
            if str(mh).lower() in self.excluded_mesh_hashes:
                violations.append(
                    LeakageViolation("excluded_external_mesh", mh, "External mesh hash is locked for T4")
                )
        for ih in image_hashes:
            if str(ih).lower() in self.heldout_image_hashes:
                violations.append(
                    LeakageViolation("heldout_real_world_image", ih, "Image hash is locked for T3")
                )
        return violations
