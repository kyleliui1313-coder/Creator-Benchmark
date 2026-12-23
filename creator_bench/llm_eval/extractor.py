"""Robust LDraw `.ldr` extractor for arbitrary LLM / reasoning-model responses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from creator_bench.ldraw import parse_mpd_text
from creator_bench.schemas import Assembly

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_CODE_BLOCK_RE = re.compile(
    r"```(?:ldraw|ldr|mpd|txt|text)?\s*\n(.*?)```",
    flags=re.IGNORECASE | re.DOTALL,
)
_TYPE1_LINE_RE = re.compile(
    r"^\s*1\s+-?\d+(?:\s+[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?){12}\s+\S+"
)


@dataclass
class ExtractedLDraw:
    parse_valid: bool
    raw_ldr_text: str
    assembly: Assembly
    num_type1_lines: int
    error: Optional[str] = None


def extract_ldraw_from_response(
    response_text: str,
    assembly_id: str = "llm_pred",
) -> ExtractedLDraw:
    """Extract and parse LDraw `.ldr` content from an LLM/VLM text response.

    Handles:
      - Reasoning traces (`<think>...</think>`) stripped before extraction
      - Multiple fenced markdown blocks (picks the last block containing Type-1 lines)
      - Raw unfenced LDraw Type-1 lines fallback
    """
    if not response_text or not response_text.strip():
        return ExtractedLDraw(
            parse_valid=False,
            raw_ldr_text="",
            assembly=Assembly(assembly_id=assembly_id, parts=[]),
            num_type1_lines=0,
            error="empty_response",
        )

    cleaned = _THINK_TAG_RE.sub("", response_text).strip()

    candidate_text = ""
    blocks = _CODE_BLOCK_RE.findall(cleaned)
    for blk in reversed(blocks):
        lines = [ln for ln in blk.splitlines() if _TYPE1_LINE_RE.match(ln)]
        if lines:
            candidate_text = blk.strip()
            break

    if not candidate_text:
        # Fallback: extract raw Type-1 / 0 FILE / 0 STEP lines directly from prose
        raw_lines: List[str] = []
        for ln in cleaned.splitlines():
            s = ln.strip()
            if s.upper().startswith(("0 FILE ", "0 STEP")) or _TYPE1_LINE_RE.match(s):
                raw_lines.append(s)
        candidate_text = "\n".join(raw_lines)

    type1_count = sum(1 for ln in candidate_text.splitlines() if _TYPE1_LINE_RE.match(ln))
    if type1_count == 0:
        return ExtractedLDraw(
            parse_valid=False,
            raw_ldr_text=candidate_text,
            assembly=Assembly(assembly_id=assembly_id, parts=[]),
            num_type1_lines=0,
            error="no_valid_ldraw_type1_lines",
        )

    asm = parse_mpd_text(candidate_text, assembly_id=assembly_id)
    if asm.num_parts == 0:
        return ExtractedLDraw(
            parse_valid=False,
            raw_ldr_text=candidate_text,
            assembly=asm,
            num_type1_lines=type1_count,
            error="parsed_zero_parts",
        )

    return ExtractedLDraw(
        parse_valid=True,
        raw_ldr_text=candidate_text,
        assembly=asm,
        num_type1_lines=type1_count,
        error=None,
    )
