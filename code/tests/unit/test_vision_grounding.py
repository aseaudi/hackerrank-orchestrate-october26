"""Vision grounding, MIME accuracy, and error diagnosability."""
from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.agents.investigator import EvidenceRequest, InvestigatorAgent
from src.config import LLMConfig
from src.ingestion.index import EvidenceIndex, ScopedEvidenceView
from src.ingestion import readers
from src.llm.client import LLMClient, LLMProviderError
from src.llm.usage import UsageLedger
from src.models import (DeletionRequest, EvidenceFile, Extractor, Observation,
                        ObservationKind, ResolvedIdentity)
from src.planning.citations import CitationResolver
from src.policies.engine import PolicyEngine
from src.temporal.reconstructor import ReconstructedCase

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


def test_vision_cache_key_includes_model(tmp_path, monkeypatch):
    """Code review review-3 #5: the vision disk cache key includes the
    configured model/provider, so re-running with a different LLM_VISION_MODEL
    does not reuse the previous model's cached extraction for the same
    image+prompt — results stay reproducible across configuration changes."""
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")

    calls: list = []

    class FakeClient:
        def vision(self, **kwargs):
            calls.append(kwargs.get("model"))
            return SimpleNamespace(content=f"text-by-{kwargs.get('model')}")

    cfg_a = LLMConfig(base_url="http://mock/v1", api_key="mock",
                      provider="prov", vision_model="model-a")
    cfg_b = LLMConfig(base_url="http://mock/v1", api_key="mock",
                      provider="prov", vision_model="model-b")

    # first call with model-a: hits the API and caches the result
    assert readers.vision_extract_text(img, FakeClient(), cfg_a,
                                       case_id="c", node="n", agent="a") == "text-by-model-a"
    assert calls == ["model-a"]
    # repeat with model-a: served from cache, no second API call
    assert readers.vision_extract_text(img, FakeClient(), cfg_a,
                                       case_id="c", node="n", agent="a") == "text-by-model-a"
    assert calls == ["model-a"]
    # different model: cache miss, fresh API call — model-a's text is not reused
    assert readers.vision_extract_text(img, FakeClient(), cfg_b,
                                       case_id="c", node="n", agent="a") == "text-by-model-b"
    assert calls == ["model-a", "model-b"]


def test_vision_tool_grounds_text_request_local(tmp_path, monkeypatch):
    """Code review #18: vision extractions are request-local. The requesting
    case sees its own extracted text through the scoped view (discovery,
    search, read-back), while the shared index, another case's view, and the
    citation metadata stay untouched — concurrent cases can never observe each
    other's extracted text."""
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
    agent = InvestigatorAgent(llm, index, PolicyEngine([]))
    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")

    text = "customer jane@example.com\naccount_1234 ACTIVE\n"
    monkeypatch.setattr("src.agents.investigator.vision_extract_text",
                        lambda *a, **kw: text)
    view = ScopedEvidenceView(index)
    body = agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1",
                                      want_pdf=False, view=view)
    assert "account_1234" in body

    # the shared index is never mutated by a vision extraction
    assert index.observations == []
    assert len(view.extra) == 1
    assert view.extra[0].captured_at == CAPTURED_AT
    # the requesting case sees it through the scoped view ...
    assert any(o.evidence_id == "evidence_01"
               for o in view.observations_for_identifiers(["jane@example.com"]))
    assert any(o.evidence_id == "evidence_01"
               for o in view.observations_for_resource("account_1234"))
    assert any(o.evidence_id == "evidence_01"
               for o in view.search("account_1234", before=AUDIT_AT))
    assert "account_1234" in view.text_excerpt("evidence_01", before=AUDIT_AT)
    # ... while another case's view over the same index does not
    other = ScopedEvidenceView(index)
    assert not other.observations_for_identifiers(["jane@example.com"])
    assert not other.observations_for_resource("account_1234")
    assert not other.search("account_1234", before=AUDIT_AT)
    # citation metadata is untouched: no global refresh side effect
    assert citations.resolve("account_1234", "account_service", AUDIT_AT,
                             allow_mentions=True) == (None, "none")

    # repeated extraction must not duplicate observations
    agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1",
                               want_pdf=False, view=view)
    assert len(view.extra) == 1

    # the case's own tools read back the request-local extraction
    out = agent._run_tools(
        [EvidenceRequest(tool="read_evidence", argument="evidence_01"),
         EvidenceRequest(tool="search_evidence", argument="account_1234")],
        AUDIT_AT, [], "case_1", view)
    assert "account_1234" in out


def test_investigate_seeds_view_with_prior_vision_observations(tmp_path, monkeypatch):
    """Code review review-3 #2: investigate() seeds the scoped view with the
    prior pass's request-local vision observations, so a reinvestigation's
    tools still see the first pass's extracted text without re-extracting."""
    img = tmp_path / "evidence" / "shot.png"
    img.parent.mkdir()
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    index = EvidenceIndex(tmp_path)
    ef = EvidenceFile(file_id="evidence_01", file_path="evidence/shot.png",
                      origin="customer_upload", captured_at=CAPTURED_AT)
    index.evidence_files[ef.file_id] = ef
    llm = MockLLM()
    llm.config.vision_model = "vision-model"
    agent = InvestigatorAgent(llm, index, PolicyEngine([]))
    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")

    prior = Observation(
        evidence_id="evidence_01", source_path="evidence/shot.png",
        origin="customer_upload", captured_at=CAPTURED_AT,
        kind=ObservationKind.MENTION, extractor=Extractor.VISION,
        excerpt="account_1234 ACTIVE", confidence=0.85)

    # no evidence requests: a single structured call, no tool rounds
    llm.structured_fn = lambda node, schema, user_prompt: schema(
        authorizes_deletion=True, status="COMPLETE", status_rationale="ok",
        resource_judgements=[], coverage_concerns=[], evidence_requests=[])

    req = DeletionRequest(case_id="case_1", email="jane@example.com",
                          requested_at=CAPTURED_AT, reported_status="COMPLETE",
                          reported_at=CAPTURED_AT, audit_at=AUDIT_AT,
                          request_text="delete my account")
    identity = ResolvedIdentity(user_id="user_1", current_email="jane@example.com",
                                all_identifiers=["jane@example.com", "user_1"])
    rec = ReconstructedCase(identity=identity, audit_at=AUDIT_AT)

    judgement, tool_log, view = agent.investigate(
        req, identity, rec, {}, [], "judge-model",
        prior_observations=[prior])
    # the seeded observation is visible to this pass's tools ...
    assert any(o.evidence_id == "evidence_01"
               for o in view.observations_for_resource("account_1234"))
    assert "account_1234" in view.text_excerpt("evidence_01", before=AUDIT_AT)
    # ... and the shared index is still untouched
    assert index.observations == []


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
    body = agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1",
                                      want_pdf=False, view=ScopedEvidenceView(index))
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
    body = agent._vision_extract_tool("evidence_01", AUDIT_AT, "case_1",
                                      want_pdf=False, view=ScopedEvidenceView(index))
    assert "not eligible at audit_at" in body
    assert not called
