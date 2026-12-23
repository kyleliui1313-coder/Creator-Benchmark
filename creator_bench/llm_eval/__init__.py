"""LLM / VLM evaluation harness for CreatorBench v1.0."""

from creator_bench.llm_eval.extractor import ExtractedLDraw, extract_ldraw_from_response
from creator_bench.llm_eval.prompts import (
    SYSTEM_PROMPT_LDRAW,
    build_t1_prompt,
    build_t2_prompt,
    build_t3_prompt,
    build_t5a_prompt,
    build_t5b_prompt,
    build_t6a_prompt,
)
from creator_bench.llm_eval.runner import (
    OpenAICompatClient,
    evaluate_llm_tracks,
    export_manual_prompt_pack,
    score_manual_ldr_directory,
)

__all__ = [
    "ExtractedLDraw",
    "extract_ldraw_from_response",
    "SYSTEM_PROMPT_LDRAW",
    "build_t1_prompt",
    "build_t2_prompt",
    "build_t3_prompt",
    "build_t5a_prompt",
    "build_t5b_prompt",
    "build_t6a_prompt",
    "OpenAICompatClient",
    "evaluate_llm_tracks",
    "export_manual_prompt_pack",
    "score_manual_ldr_directory",
]
