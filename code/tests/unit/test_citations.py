"""Unit tests for the citation resolver (rule validated 75/75 on sample goldens)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.ingestion.index import ActivityRow, EvidenceIndex
from src.ingestion.readers import EvidenceFile, Observation, ObservationKind, Extractor
from src.planning.citations import CitationResolver

AUDIT = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)


class FakeIndex:
    def __init__(self, files, observations):
        self.evidence_files = {f.file_id: f for f in files}
        self.observations = observations

    def activities_for_resource(self, resource_id, before=None):
        return []


def _file(fid, captured, origin, ):
    return EvidenceFile(file_id=fid, file_path=f"evidence/{fid}", origin=origin,
                        captured_at=datetime.fromisoformat(captured))


def _obs(fid, captured, rid=None, system=None, kind=ObservationKind.RECORD_PRESENT,
         excerpt="", **fields):
    return Observation(evidence_id=fid, source_path="x", origin="t", captured_at=captured,
                       kind=kind, extractor=Extractor.LOG, system=system, resource_id=rid,
                       fields=fields, excerpt=excerpt)


def _resolver(files, observations):
    return CitationResolver(FakeIndex(files, observations))


def test_latest_observed_wins():
    files = [
        _file("evidence_01", "2026-09-01T00:00:00+00:00", "central_observability_export"),
        _file("evidence_02", "2026-09-10T00:00:00+00:00", "records_assurance_snapshot_bundle"),
        _file("evidence_03", "2026-09-20T00:00:00+00:00", "service_resource_export"),  # after audit
    ]
    obs = [
        _obs("evidence_01", datetime(2026, 9, 1, tzinfo=timezone.utc), rid="account_001",
             system="account_service"),
        _obs("evidence_02", datetime(2026, 9, 10, tzinfo=timezone.utc), rid="account_001",
             system="account_service"),
        _obs("evidence_03", datetime(2026, 9, 20, tzinfo=timezone.utc), rid="account_001",
             system="account_service"),
    ]
    r = _resolver(files, obs)
    fid, how = r.resolve("account_001", "account_service", AUDIT)
    assert fid == "evidence_02" and how == "observed"  # latest eligible, not the after-audit one


def test_text_mention_does_not_prove_resource_state():
    files = [_file("evidence_58", "2026-09-12T07:30:00+00:00", "support_platform")]
    obs = [_obs("evidence_58", datetime(2026, 9, 12, 7, 30, tzinfo=timezone.utc),
                kind=ObservationKind.MENTION,
                excerpt="Support reference CS-4827 / support_001 belongs to priya@x.com")]
    r = _resolver(files, obs)
    fid, how = r.resolve("support_001", "support_platform", AUDIT)
    assert fid is None and how == "none"
    fid, how = r.resolve("support_001", "support_platform", AUDIT, allow_mentions=True)
    assert fid == "evidence_58" and how == "observed"


def test_absence_falls_back_to_latest_store_capture():
    files = [
        _file("evidence_10", "2026-08-01T00:00:00+00:00", "customer_data_read_replica_capture"),
        _file("evidence_54", "2026-09-02T23:00:00+00:00", "customer_account_failover_replica_capture"),
        _file("evidence_08", "2026-09-06T00:00:00+00:00", "search_index_service"),  # log, not store
    ]
    obs = [
        _obs("evidence_10", datetime(2026, 8, 1, tzinfo=timezone.utc), rid="other_1",
             system="account_service"),
        _obs("evidence_54", datetime(2026, 9, 2, 23, 0, tzinfo=timezone.utc), rid="other_2",
             system="account_service"),
        _obs("evidence_08", datetime(2026, 9, 6, tzinfo=timezone.utc), rid="other_3",
             system="account_service"),
    ]
    r = _resolver(files, obs)
    # account_009 never observed -> latest store capture covering account_service
    fid, how = r.resolve("account_009", "account_service", AUDIT)
    assert fid == "evidence_54" and how == "store_fallback"


def test_never_cites_after_audit():
    files = [_file("evidence_99", "2026-10-01T00:00:00+00:00", "service_resource_export")]
    obs = [_obs("evidence_99", datetime(2026, 10, 1, tzinfo=timezone.utc), rid="account_001",
                system="account_service")]
    r = _resolver(files, obs)
    fid, how = r.resolve("account_001", "account_service", AUDIT)
    assert fid is None and how == "none"


def test_delete_success_claim_is_not_an_activity_citation():
    r = _resolver([], [])
    r.index.activities_for_resource = lambda resource_id, before=None: [
        ActivityRow(
            activity_id="activity_delete_01",
            event_time=datetime(2026, 9, 1, tzinfo=timezone.utc),
            event_type="DELETE_RECORD",
            source_system="deletion_worker",
            target_system="account_service",
            resource_id="account_001",
            reported_result="SUCCESS",
            details="claimed deleted",
        )
    ]
    assert r.resolve_activity_fallback("account_001", AUDIT) is None


def test_reference_token_in_another_record_is_not_state_citation():
    files = [_file("evidence_70", "2026-09-10T00:00:00+00:00", "service_resource_export")]
    obs = [_obs("evidence_70", datetime(2026, 9, 10, tzinfo=timezone.utc),
                rid="search_001", system="search_service",
                source_resource_id="account_001")]
    r = _resolver(files, obs)
    fid, how = r.resolve("account_001", "account_service", AUDIT)
    assert fid is None and how == "none"


def test_tie_break_prefers_structured_observation():
    """On equal capture times a structured observation must win over a mere text
    mention (code review #8). The sort inverts the structured flag via -x[1], so
    the structured entry (flag 0 -> 0) sorts after the mention (flag 1 -> -1) and
    observed[-1] selects it. A plain tuple sort would pick the weaker mention."""
    files = [
        _file("evidence_01", "2026-09-10T00:00:00+00:00", "service_resource_export"),
        _file("evidence_02", "2026-09-10T00:00:00+00:00", "support_platform"),
    ]
    captured = datetime(2026, 9, 10, tzinfo=timezone.utc)
    obs = [
        # structured observation that establishes the account_001 state
        _obs("evidence_01", captured, rid="account_001", system="account_service"),
        # identical capture time, but only a text mention of account_001
        _obs("evidence_02", captured, kind=ObservationKind.MENTION, rid="account_001",
             excerpt="account_001 appears in this support note"),
    ]
    r = _resolver(files, obs)
    fid, how = r.resolve("account_001", "account_service", AUDIT, allow_mentions=True)
    assert fid == "evidence_01" and how == "observed"
