"""Zero-dependency OpenAI-compatible & offline-manual LLM/VLM runner for CreatorBench v1.0.

Works with any OpenAI-compatible Chat Completions endpoint (OpenAI, Gemini OpenAI-compat,
DeepSeek, OpenRouter, Qwen DashScope, Ollama, vLLM) OR offline manual web-chat exports.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from creator_bench.generators.t5_generators import (
    generate_t5a_fragmentation_case,
    generate_t5b_defect_case,
)
from creator_bench.geometry import part_entropy_bits, rot_y
from creator_bench.ldraw import (
    export_assembly_to_ldr,
    infer_symmetry_group,
    parse_mpd_file,
    parse_mpd_text,
)
from creator_bench.llm_eval.extractor import extract_ldraw_from_response
from creator_bench.llm_eval.prompts import (
    SYSTEM_PROMPT_LDRAW,
    build_t3_prompt,
    build_t5a_prompt,
    build_t5b_prompt,
    build_t6a_prompt,
)
from creator_bench.mesh_backend import ensure_surface
from creator_bench.metrics.t3_real_world import symmetry_score_from_surface
from creator_bench.metrics.t5_edit_simplify import (
    evaluate_t5a_simplification,
    evaluate_t5b_local_edit,
)
from creator_bench.metrics.t6_free_scale import evaluate_t6a_free_generation
from creator_bench.physics import evaluate_physics_gate
from creator_bench.schemas import Assembly, PartInstance, Scorecard, mean_safe
from creator_bench.scorecard import build_scorecard, compute_lock_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class LLMCallResult:
    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OpenAICompatClient:
    """Minimal stdlib-only OpenAI-compatible Chat Completions client (text + vision)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout_sec: int = 120,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    @staticmethod
    def _encode_image_data_url(image_path: Path) -> str:
        mime, _ = mimetypes.guess_type(str(image_path))
        if not mime:
            mime = "image/webp" if image_path.suffix.lower() == ".webp" else "image/png"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        image_paths: Sequence[Path] = (),
    ) -> LLMCallResult:
        if image_paths:
            user_content: Any = [{"type": "text", "text": user_prompt}]
            for img in image_paths:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": self._encode_image_data_url(img)},
                    }
                )
        else:
            user_content = user_prompt

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "Creator-Benchmark/1.0",
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                msg = data["choices"][0]["message"]["content"]
                if isinstance(msg, list):
                    msg = "\n".join(
                        part.get("text", "") for part in msg if isinstance(part, dict)
                    )
                usage = data.get("usage") or {}
                return LLMCallResult(
                    text=str(msg or ""),
                    latency_ms=elapsed_ms,
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                )
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(2.0 ** (attempt + 1))
                    continue
                raise
            except Exception as e:
                last_err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 ** (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"LLM API call failed after retries: {last_err}")


def _builtin_structural_reference_assemblies() -> List[Assembly]:
    """Deterministic multi-layer structural LDraw models ready for zero-download LLM testing."""
    # 1. Stepped chassis platform (4 stacked/interlocked large bricks + smooth tiles)
    a1 = Assembly(
        assembly_id="builtin_chassis_01",
        parts=[
            PartInstance("p1", "3001.dat", (0.0, 4.8, 0.0), color_id=72, symmetry_group="c2_y", aabb_min_mm=(-16, 0, -8), aabb_max_mm=(16, 9.6, 8)),
            PartInstance("p2", "3020.dat", (0.0, 11.2, 0.0), color_id=4, symmetry_group="c2_y", aabb_min_mm=(-16, 9.6, -8), aabb_max_mm=(16, 12.8, 8)),
            PartInstance("p3", "3010.dat", (0.0, 17.6, -4.0), color_id=4, symmetry_group="c2_y", aabb_min_mm=(-16, 12.8, -8), aabb_max_mm=(16, 22.4, 0)),
            PartInstance("p4", "2431.dat", (0.0, 24.0, -4.0), color_id=15, symmetry_group="c2_y", aabb_min_mm=(-16, 22.4, -8), aabb_max_mm=(16, 25.6, 0)),
        ],
    )
    # 2. Symmetric arch-like pillar frame
    a2 = Assembly(
        assembly_id="builtin_arch_02",
        parts=[
            PartInstance("p1", "3795.dat", (0.0, 1.6, 0.0), color_id=71, symmetry_group="c2_y", aabb_min_mm=(-24, 0, -8), aabb_max_mm=(24, 3.2, 8)),
            PartInstance("p2", "3003.dat", (-16.0, 8.0, 0.0), color_id=14, symmetry_group="c4_y", aabb_min_mm=(-24, 3.2, -8), aabb_max_mm=(-8, 12.8, 8)),
            PartInstance("p3", "3003.dat", (16.0, 8.0, 0.0), color_id=14, symmetry_group="c4_y", aabb_min_mm=(8, 3.2, -8), aabb_max_mm=(24, 12.8, 8)),
            PartInstance("p4", "2456.dat", (0.0, 17.6, 0.0), color_id=1, symmetry_group="c2_y", aabb_min_mm=(-24, 12.8, -8), aabb_max_mm=(24, 22.4, 8)),
        ],
    )
    # 3. 30-degree angled wing beam assembly (tests arbitrary continuous angle handling!)
    a3 = Assembly(
        assembly_id="builtin_angled_beam_03",
        parts=[
            PartInstance("p1", "3001.dat", (0.0, 4.8, 0.0), rotation=rot_y(30.0), color_id=0, symmetry_group="c2_y"),
            PartInstance("p2", "3020.dat", (0.0, 11.2, 0.0), rotation=rot_y(30.0), color_id=25, symmetry_group="c2_y"),
            PartInstance("p3", "3710.dat", (0.0, 14.4, 0.0), rotation=rot_y(30.0), color_id=15, symmetry_group="c2_y"),
        ],
    )
    # 4. Compact vehicle body block
    a4 = Assembly(
        assembly_id="builtin_coupe_04",
        parts=[
            PartInstance("p1", "3034.dat", (0.0, 1.6, 0.0), color_id=0, symmetry_group="c2_y", aabb_min_mm=(-32, 0, -8), aabb_max_mm=(32, 3.2, 8)),
            PartInstance("p2", "3009.dat", (0.0, 8.0, -4.0), color_id=4, symmetry_group="c2_y", aabb_min_mm=(-24, 3.2, -8), aabb_max_mm=(24, 12.8, 0)),
            PartInstance("p3", "3009.dat", (0.0, 8.0, 4.0), color_id=4, symmetry_group="c2_y", aabb_min_mm=(-24, 3.2, 0), aabb_max_mm=(24, 12.8, 8)),
            PartInstance("p4", "3666.dat", (0.0, 14.4, -4.0), color_id=15, symmetry_group="c2_y", aabb_min_mm=(-24, 12.8, -8), aabb_max_mm=(24, 16.0, 0)),
            PartInstance("p5", "6636.dat", (0.0, 14.4, 4.0), color_id=15, symmetry_group="c2_y", aabb_min_mm=(-24, 12.8, 0), aabb_max_mm=(24, 16.0, 8)),
        ],
    )
    return [ensure_surface(a) for a in (a1, a2, a3, a4)]


def _build_cases_for_tracks(
    tracks: Sequence[str],
    limit_per_track: int = 4,
    repo_root: Path = REPO_ROOT,
) -> List[Dict[str, Any]]:
    """Build deterministic LLM evaluation cases for requested tracks (T3, T5A, T5B, T6A)."""
    cases: List[Dict[str, Any]] = []
    norm_tracks = [t.upper() for t in tracks]

    base_assemblies = _builtin_structural_reference_assemblies()

    if "T5A" in norm_tracks:
        for i, asm in enumerate(base_assemblies[:limit_per_track]):
            c = generate_t5a_fragmentation_case(asm, split_fraction=0.75, seed=100 + i)
            cases.append(
                {
                    "case_id": c.case_id,
                    "track": "T5A",
                    "prompt": build_t5a_prompt(c.fragmented_input, c.case_id),
                    "image_paths": [],
                    "meta": {
                        "frag_ldr": export_assembly_to_ldr(c.fragmented_input),
                        "opt_ldr": export_assembly_to_ldr(c.optimal_reference),
                        "frag_seam": c.fragmented_input.seam_split_score,
                    },
                }
            )

    if "T5B" in norm_tracks:
        defects = ("floating_offset", "collision_shift", "rotation_misalignment", "missing_part")
        for i, asm in enumerate(base_assemblies[:limit_per_track]):
            defect = defects[i % len(defects)]
            target_idx = min(1, asm.num_parts - 1)
            c = generate_t5b_defect_case(asm, defect_type=defect, target_index=target_idx, seed=200 + i)
            untouched_set = set(c.untouched_instance_ids)
            untouched_specs = [
                {
                    "part_id": p.part_id,
                    "translation_mm": list(p.translation_mm),
                }
                for p in c.broken_assembly.parts
                if p.instance_id in untouched_set
            ]
            cases.append(
                {
                    "case_id": c.case_id,
                    "track": "T5B",
                    "prompt": build_t5b_prompt(c.broken_assembly, c.case_id, defect_hint=defect),
                    "image_paths": [],
                    "meta": {
                        "broken_ldr": export_assembly_to_ldr(c.broken_assembly),
                        "clean_ldr": export_assembly_to_ldr(c.clean_reference),
                        "defect_type": defect,
                        "untouched_parts": untouched_specs,
                    },
                }
            )

    if "T6A" in norm_tracks:
        styles = ("sports car", "biplane aircraft", "coastal lighthouse", "bipedal mech")
        for i in range(limit_per_track):
            style = styles[i % len(styles)]
            cid = f"t6a_free_{i+1:02d}"
            cases.append(
                {
                    "case_id": cid,
                    "track": "T6A",
                    "prompt": build_t6a_prompt(i + 1, style_hint=style, target_parts_range="30-80"),
                    "image_paths": [],
                    "meta": {"style": style},
                }
            )

    if "T3" in norm_tracks:
        t3_manifest_path = repo_root / "splits" / "t3_real_world_manifest.json"
        if t3_manifest_path.exists():
            t3_manifest = json.loads(t3_manifest_path.read_text(encoding="utf-8"))
            # Prioritize human calibration subset first for small runs
            items = sorted(
                t3_manifest["items"],
                key=lambda x: (0 if x.get("is_human_calibration") else 1, x["id"]),
            )[:limit_per_track]
            for it in items:
                img_path = repo_root / it["file"]
                cases.append(
                    {
                        "case_id": it["id"],
                        "track": "T3",
                        "prompt": build_t3_prompt(it["id"], it["category"]),
                        "image_paths": [str(img_path)],
                        "meta": {"category": it["category"], "image_file": it["file"]},
                    }
                )

    return cases


def _score_cases_with_responses(
    cases: Sequence[Dict[str, Any]],
    responses_by_id: Dict[str, str],
    model_id: str,
    repo_root: Path = REPO_ROOT,
) -> Tuple[Scorecard, List[Dict[str, Any]]]:
    """Score extracted LLM LDraw outputs across all included tracks."""
    t5a_rows: List[Dict[str, float]] = []
    t5b_rows: List[Dict[str, float]] = []
    t6a_assemblies: List[Assembly] = []
    t6a_parse_ok: List[float] = []
    t3_rows: List[Dict[str, float]] = []
    per_case_logs: List[Dict[str, Any]] = []

    for case in cases:
        cid = case["case_id"]
        track = case["track"]
        raw_resp = responses_by_id.get(cid, "")
        extracted = extract_ldraw_from_response(raw_resp, assembly_id=cid)
        pred_asm = ensure_surface(extracted.assembly) if extracted.parse_valid else extracted.assembly

        case_log: Dict[str, Any] = {
            "case_id": cid,
            "track": track,
            "parse_valid": extracted.parse_valid,
            "num_parts_pred": pred_asm.num_parts,
            "error": extracted.error,
        }

        if track == "T5A":
            frag_asm = ensure_surface(parse_mpd_text(case["meta"]["frag_ldr"], assembly_id=f"{cid}_frag"))
            frag_asm.seam_split_score = float(case["meta"].get("frag_seam", 0.0))
            opt_asm = ensure_surface(parse_mpd_text(case["meta"]["opt_ldr"], assembly_id=f"{cid}_opt"))
            if extracted.parse_valid:
                m = evaluate_t5a_simplification(pred_asm, frag_asm, opt_asm)
                m["ParseRate"] = 1.0
            else:
                m = {"ParseRate": 0.0, "PhysValid": 0.0, "FidelityGate": 0.0, "ValidReduct%": 0.0, "OptRecovery%": 0.0}
            t5a_rows.append(m)
            case_log["metrics"] = m

        elif track == "T5B":
            if extracted.parse_valid:
                phys = evaluate_physics_gate(pred_asm)
                untouched_specs = case["meta"].get("untouched_parts", [])
                preserved_hits = 0
                used_pred = set()
                for spec in untouched_specs:
                    spid = spec["part_id"]
                    st = spec["translation_mm"]
                    for j, pp in enumerate(pred_asm.parts):
                        if j in used_pred or pp.part_id != spid:
                            continue
                        dx = pp.translation_mm[0] - st[0]
                        dy = pp.translation_mm[1] - st[1]
                        dz = pp.translation_mm[2] - st[2]
                        if (dx * dx + dy * dy + dz * dz) ** 0.5 <= 0.15:
                            preserved_hits += 1
                            used_pred.add(j)
                            break
                preserv_rate = preserved_hits / max(1, len(untouched_specs))
                preserv_ok = preserv_rate >= 0.95
                fixed = phys.phys_valid and preserv_ok
                m = {
                    "ParseRate": 1.0,
                    "PhysValid": 1.0 if phys.phys_valid else 0.0,
                    "PreservRate%": preserv_rate,
                    "DefectFixed%": 1.0 if fixed else 0.0,
                }
            else:
                m = {"ParseRate": 0.0, "PhysValid": 0.0, "PreservRate%": 0.0, "DefectFixed%": 0.0}
            t5b_rows.append(m)
            case_log["metrics"] = m

        elif track == "T6A":
            t6a_parse_ok.append(1.0 if extracted.parse_valid else 0.0)
            t6a_assemblies.append(pred_asm)
            phys = evaluate_physics_gate(pred_asm) if extracted.parse_valid else None
            case_log["metrics"] = {
                "ParseRate": 1.0 if extracted.parse_valid else 0.0,
                "PhysValid": 1.0 if (phys and phys.phys_valid) else 0.0,
                "PartEntropy": part_entropy_bits(pred_asm.part_counts()) if extracted.parse_valid else 0.0,
            }

        elif track == "T3":
            if extracted.parse_valid:
                phys = evaluate_physics_gate(pred_asm)
                sym = symmetry_score_from_surface(pred_asm.surface) if pred_asm.surface else 0.0
                ent = part_entropy_bits(pred_asm.part_counts())
                m = {
                    "ParseRate": 1.0,
                    "PhysValid": 1.0 if phys.phys_valid else 0.0,
                    "SymScore": sym * (1.0 if phys.phys_valid else 0.0),
                    "PartEntropy": ent,
                    "AvgParts": float(pred_asm.num_parts),
                }
            else:
                m = {"ParseRate": 0.0, "PhysValid": 0.0, "SymScore": 0.0, "PartEntropy": 0.0, "AvgParts": 0.0}
            t3_rows.append(m)
            case_log["metrics"] = m

        per_case_logs.append(case_log)

    tracks_summary: Dict[str, Dict[str, float]] = {}
    if t3_rows:
        tracks_summary["T3_GeomGate"] = {
            k: mean_safe([r[k] for r in t3_rows])
            for k in ("ParseRate", "PhysValid", "SymScore", "PartEntropy", "AvgParts")
        }
    if t5a_rows:
        tracks_summary["T5A"] = {
            k: mean_safe([r[k] for r in t5a_rows])
            for k in ("ParseRate", "PhysValid", "FidelityGate", "ValidReduct%", "OptRecovery%")
        }
    if t5b_rows:
        tracks_summary["T5B"] = {
            k: mean_safe([r[k] for r in t5b_rows])
            for k in ("ParseRate", "PhysValid", "PreservRate%", "DefectFixed%")
        }
    if t6a_assemblies:
        t6a_res = evaluate_t6a_free_generation(t6a_assemblies)
        tracks_summary["T6A"] = {
            "ParseRate": mean_safe(t6a_parse_ok),
            "Free-PhysValid": t6a_res["Free-PhysValid"],
            "DivCD": t6a_res["DivCD"],
            "DivParts": t6a_res["DivParts"],
        }

    lock_path = repo_root / "splits" / "splits_lock.json"
    lock_sha = (
        compute_lock_sha256(json.loads(lock_path.read_text(encoding="utf-8")))
        if lock_path.exists()
        else None
    )
    card = build_scorecard(
        model_id=model_id,
        tracks=tracks_summary,
        split_lock_sha256=lock_sha,
    )
    return card, per_case_logs


def evaluate_llm_tracks(
    client: OpenAICompatClient,
    tracks: Sequence[str],
    out_dir: Path,
    limit_per_track: int = 4,
    repo_root: Path = REPO_ROOT,
) -> Scorecard:
    """Run live OpenAI-compatible LLM/VLM evaluation and persist responses + Scorecard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw_responses"
    ldr_dir = out_dir / "extracted_ldr"
    raw_dir.mkdir(exist_ok=True)
    ldr_dir.mkdir(exist_ok=True)

    cases = _build_cases_for_tracks(tracks, limit_per_track=limit_per_track, repo_root=repo_root)
    responses: Dict[str, str] = {}

    for idx, case in enumerate(cases, start=1):
        cid = case["case_id"]
        imgs = [Path(p) for p in case["image_paths"]]
        res = client.complete(SYSTEM_PROMPT_LDRAW, case["prompt"], image_paths=imgs)
        responses[cid] = res.text
        (raw_dir / f"{cid}.txt").write_text(res.text, encoding="utf-8")
        ext = extract_ldraw_from_response(res.text, assembly_id=cid)
        if ext.raw_ldr_text:
            (ldr_dir / f"{cid}.ldr").write_text(ext.raw_ldr_text + "\n", encoding="utf-8")
        print(
            f"[{idx}/{len(cases)}] {case['track']} {cid}: parse={ext.parse_valid}, "
            f"parts={ext.assembly.num_parts}, latency={res.latency_ms:.0f}ms",
            flush=True,
        )

    card, logs = _score_cases_with_responses(cases, responses, model_id=client.model, repo_root=repo_root)
    (out_dir / "scorecard.json").write_text(
        json.dumps(card.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "case_logs.json").write_text(
        json.dumps(logs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return card


def export_manual_prompt_pack(
    out_dir: Path,
    tracks: Sequence[str] = ("T5A", "T5B", "T6A", "T3"),
    limit_per_track: int = 4,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Export standalone prompts for manual web-UI testing (ChatGPT / Gemini / Claude / DeepSeek)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir = out_dir / "prompts"
    resp_dir = out_dir / "responses"
    prompts_dir.mkdir(exist_ok=True)
    resp_dir.mkdir(exist_ok=True)

    cases = _build_cases_for_tracks(tracks, limit_per_track=limit_per_track, repo_root=repo_root)
    for case in cases:
        cid = case["case_id"]
        header = f"# {case['track']} — {cid}\n\n"
        if case["image_paths"]:
            header += f"> Attach image: `{case['image_paths'][0]}`\n\n"
        full_md = (
            header
            + "## System Prompt\n\n"
            + SYSTEM_PROMPT_LDRAW
            + "\n\n## User Prompt\n\n"
            + case["prompt"]
            + "\n"
        )
        (prompts_dir / f"{cid}.md").write_text(full_md, encoding="utf-8")

    manifest_path = out_dir / "cases_manifest.json"
    manifest_path.write_text(
        json.dumps({"cases": cases}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def score_manual_ldr_directory(
    pack_dir: Path,
    responses_dir: Path,
    model_id: str,
    out_json: Optional[Path] = None,
    repo_root: Path = REPO_ROOT,
) -> Scorecard:
    """Score a directory of manual LLM outputs (`<case_id>.txt` or `<case_id>.ldr`)."""
    manifest = json.loads((pack_dir / "cases_manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    responses: Dict[str, str] = {}
    for case in cases:
        cid = case["case_id"]
        for ext in (".txt", ".md", ".ldr"):
            cand = responses_dir / f"{cid}{ext}"
            if cand.exists():
                responses[cid] = cand.read_text(encoding="utf-8", errors="ignore")
                break

    card, logs = _score_cases_with_responses(cases, responses, model_id=model_id, repo_root=repo_root)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(card.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out_json.parent / f"{out_json.stem}_cases.json").write_text(
            json.dumps(logs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return card
