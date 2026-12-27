"""Vision grounding, MIME accuracy, and error diagnosability."""
from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.agents.investigator import InvestigatorAgent
from src.config import LLMConfig
from src.ingestion.index import EvidenceIndex
from src.ingestion import readers
from src.llm.client import LLMClient, LLMProviderError
from src.llm.usage import UsageLedger
from src.models import EvidenceFile, Extractor, ObservationKind
from src.planning.citations import CitationResolver
from src.policies.engine import PolicyEngine

from tests.conftest import MockLLM

AUDIT_AT = datetime(2026, 9, 10, tzinfo=timezone.utc)
CAPTURED_AT = datetime(2026, 9, 1, tzinfo=timezone.utc)


def test_vision_mime_matches_image_format(monkeypatch):
    client = LLMClient(LLMConfig(base_url="http://mock/v1", api_key="mock",
                                 vision_model="vision-model"), UsageLedger())
    captured = {}

    def fake_request(url, payload):
        captured["body"] = json.loads(payload)
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1}}

    monkeypatch.setattr(client, "_do_request", fake_request)
    client.vision(case_id="c", node="n", agent="a", model="vision-model",
                  image_base64=base64.b64encode(b"\x89PNG\r\n\x1a\n").decode(),
                  prompt="read")
    content = captured["body"]["messages"][0]["content"][1]["image_url"]["url"]
    assert content.startswith("data:image/png;base64,")

    client.vision(case_id="c", node="n", agent="a", model="vision-model",
                  image_base64=base64.b64encode(b"\xff\xd8\xff\xe0").decode(),
                  prompt="read")
    content = captured["body"]["messages"][0]["content"][1]["image_url"]["url"]
    assert content.startswith("data:image/jpeg;base64,")


def test_vision_extract_text_surfaces_provider_errors(tmp_path, monkeypatch):
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    cfg = LLMConfig(base_url="http://mock/v1", api_key="mock", vision_model="vision-model")

    class FailingClient:
        def vision(self, **kwargs):
            raise LLMProviderError("auth failed")

    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")
    with pytest.raises(LLMProviderError, match="auth failed"):
        readers.vision_extract_text(img, FailingClient(), cfg,
                                    case_id="c", node="n", agent="a")


def test_vision_tool_grounds_text_in_index(tmp_path, monkeypatch):
    img = tmp_path / "evidence" / "shot.png"
    img.parent.mkdir()
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    index = EvidenceIndex(tmp_path)
    ef = EvidenceFile(file_id="evidence_01", file_path="evidence/shot.png",
                      origin="customer_upload", captured_at=CAPTURED_AT)
    index.evidence_files[ef.file_id] = ef
    citations = CitationResolver(index)
    llm = MockLLM()
    llm.config.vision_model = "vision-model"
    agent = InvestigatorAgent(llm, index, PolicyEngine([]), citations)
    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")

    text = "customer jane@example.com\naccount_1234 ACTIVE\n"
    monkeypatch.setattr("src.agents.investigator.vision_extract_text",
                        lambda *a, **kw: text)
    body = agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1", want_pdf=False)
    assert "account_1234" in body

    vision_obs = [o for o in index.observations
                  if o.extractor == Extractor.VISION and o.kind == ObservationKind.MENTION]
    assert len(vision_obs) == 1
    assert vision_obs[0].captured_at == CAPTURED_AT
    assert any(o.evidence_id == "evidence_01"
               for o in index.observations_for_identifiers(["jane@example.com"]))
    assert any(o.evidence_id == "evidence_01"
               for o in index.observations_for_resource("account_1234"))
    assert citations.resolve("account_1234", "account_service", AUDIT_AT,
                             allow_mentions=True) == ("evidence_01", "observed")

    # repeated extraction must not duplicate observations
    agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1", want_pdf=False)
    assert sum(1 for o in index.observations if o.extractor == Extractor.VISION) == 1


def test_vision_tool_reports_diagnostic_on_failure(tmp_path, monkeypatch):
    img = tmp_path / "evidence" / "shot.png"
    img.parent.mkdir()
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    index = EvidenceIndex(tmp_path)
    index.evidence_files["evidence_01"] = EvidenceFile(
        file_id="evidence_01", file_path="evidence/shot.png",
        origin="customer_upload", captured_at=CAPTURED_AT)
    llm = MockLLM()
    llm.config.vision_model = "vision-model"
    agent = InvestigatorAgent(llm, index, PolicyEngine([]))

    def fail(*a, **kw):
        raise LLMProviderError("provider 401 unauthorized")

    monkeypatch.setattr("src.agents.investigator.vision_extract_text", fail)
    body = agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1", want_pdf=False)
    assert "401 unauthorized" in body
    assert index.observations == []


def test_vision_tool_refuses_post_cutoff_evidence(tmp_path, monkeypatch):
    img = tmp_path / "evidence" / "shot.png"
    img.parent.mkdir()
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    index = EvidenceIndex(tmp_path)
    index.evidence_files["evidence_01"] = EvidenceFile(
        file_id="evidence_01", file_path="evidence/shot.png",
        origin="customer_upload", captured_at=datetime(2026, 9, 20, tzinfo=timezone.utc))
    agent = InvestigatorAgent(MockLLM(), index, PolicyEngine([]))
    called = []
    monkeypatch.setattr("src.agents.investigator.vision_extract_text",
                        lambda *a, **kw: called.append(1) or "text")
    body = agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1", want_pdf=False)
    assert "not eligible at audit_at" in body
    assert not called
