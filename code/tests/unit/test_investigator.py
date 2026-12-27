from datetime import datetime, timezone

from src.agents.investigator import InvestigatorAgent, _mention_context, EvidenceRequest
from src.ingestion.index import EvidenceIndex, ScopedEvidenceView
from src.ingestion.readers import Observation, ObservationKind, Extractor
from src.models import EvidenceFile
from src.policies.engine import PolicyEngine

from tests.conftest import MockLLM


def test_mention_context_centers_on_identifier():
    ob = Observation(
        evidence_id="evidence_01", captured_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
        kind=ObservationKind.MENTION, extractor=Extractor.PDF,
        excerpt=("irrelevant opening " * 100) + "account_1234 remains in the support archive "
                 + (" trailing context" * 100),
    )
    excerpt = _mention_context(ob, ["account_1234"], radius=40)
    assert "account_1234" in excerpt
    assert len(excerpt) < len(ob.excerpt)


def _index_with_captures(tmp_path):
    index = EvidenceIndex(tmp_path)
    index.evidence_files["evidence_01"] = EvidenceFile(
        file_id="evidence_01", file_path="evidence/document.pdf",
        origin="customer_upload",
        captured_at=datetime(2026, 9, 1, tzinfo=timezone.utc))
    index.evidence_files["evidence_02"] = EvidenceFile(
        file_id="evidence_02", file_path="evidence/late.pdf",
        origin="customer_upload",
        captured_at=datetime(2026, 9, 20, tzinfo=timezone.utc))
    index.observations = [
        Observation(evidence_id="evidence_01", captured_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
                    kind=ObservationKind.MENTION, extractor=Extractor.PDF,
                    excerpt="eligible text"),
        Observation(evidence_id="evidence_02", captured_at=datetime(2026, 9, 20, tzinfo=timezone.utc),
                    kind=ObservationKind.MENTION, extractor=Extractor.PDF,
                    excerpt="post-cutoff text"),
        Observation(evidence_id="evidence_01", captured_at=None,
                    kind=ObservationKind.MENTION, extractor=Extractor.PDF,
                    excerpt="undated text"),
    ]
    return index


def test_text_excerpt_enforces_time_cutoff(tmp_path):
    index = _index_with_captures(tmp_path)
    audit_at = datetime(2026, 9, 10, tzinfo=timezone.utc)
    assert index.text_excerpt("evidence_02", before=audit_at) == ""
    excerpt = index.text_excerpt("evidence_01", before=audit_at)
    assert "eligible text" in excerpt
    assert "undated text" not in excerpt
    assert "post-cutoff text" not in excerpt


def test_read_evidence_tool_refuses_post_cutoff_file(tmp_path):
    index = _index_with_captures(tmp_path)
    agent = InvestigatorAgent(MockLLM(), index, PolicyEngine([]))
    audit_at = datetime(2026, 9, 10, tzinfo=timezone.utc)
    view = ScopedEvidenceView(index)
    out = agent._run_tools([EvidenceRequest(tool="read_evidence", argument="evidence_02")],
                           audit_at, [], "case_1", view)
    assert "post-cutoff text" not in out
    assert "not eligible at audit_at" in out

    out = agent._run_tools([EvidenceRequest(tool="read_evidence", argument="evidence_01")],
                           audit_at, [], "case_1", view)
    assert "eligible text" in out
    assert "undated text" not in out
