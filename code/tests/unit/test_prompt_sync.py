"""Keep the investigator prompt mirror in lockstep with the runtime prompt."""
from __future__ import annotations

import re
from pathlib import Path

from src.agents.prompts import INVESTIGATOR_SYSTEM, PROMPT_VERSION


def _tools(text: str) -> set[str]:
    return set(re.findall(r"\b(search_evidence|read_evidence|resource_timeline|"
                          r"extract_pdf_vision|extract_image_vision)\b", text))


def _schema_keys(text: str) -> set[str]:
    match = re.search(r'\{"authorizes_deletion".*"evidence_requests".*?\}', text, re.S)
    assert match, "investigator response schema not found"
    return set(re.findall(r'"([a-z_]+)":', match.group(0)))


def test_investigator_prompt_mirror_matches_runtime():
    md = (Path(__file__).resolve().parents[2] / "prompts" / "investigator_system.md").read_text(
        encoding="utf-8")
    assert f"Prompt version: {PROMPT_VERSION}." in INVESTIGATOR_SYSTEM
    assert f"Prompt version: {PROMPT_VERSION}." in md
    assert _tools(INVESTIGATOR_SYSTEM) == _tools(md)
    assert _schema_keys(INVESTIGATOR_SYSTEM) == _schema_keys(md)
