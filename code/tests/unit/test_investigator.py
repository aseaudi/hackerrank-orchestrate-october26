from datetime import datetime, timezone

from src.agents.investigator import _mention_context
from src.ingestion.readers import Observation, ObservationKind, Extractor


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
