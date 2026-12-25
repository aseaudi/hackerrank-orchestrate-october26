"""Unit tests for identity resolution."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.identity.resolver import IdentityResolver
from src.ingestion.index import EvidenceIndex
from src.models import IdentityChange


class FakeIndex:
    def __init__(self, identities, changes):
        self.identities = identities
        self.identity_changes = changes


CHANGES = [
    IdentityChange(audit_id="audit_01", user_id="user_01",
                   event_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
                   field_name="email", old_value="old@x.com", new_value="new@x.com"),
    IdentityChange(audit_id="audit_02", user_id="user_01",
                   event_time=datetime(2025, 6, 1, tzinfo=timezone.utc),
                   field_name="email", old_value="new@x.com", new_value="final@x.com"),
    IdentityChange(audit_id="audit_03", user_id="user_01",
                   event_time=datetime(2025, 3, 1, tzinfo=timezone.utc),
                   field_name="phone", old_value="+1 555 000", new_value="+1 555 111"),
    IdentityChange(audit_id="audit_04", user_id="user_01",
                   event_time=datetime(2025, 3, 1, tzinfo=timezone.utc),
                   field_name="email_hash", old_value="AAA", new_value="BBB"),
]

IDENTITIES = {
    "user_01": {"user_id": "user_01", "name": "A", "email": "final@x.com",
                "phone": "+1555111", "email_hash": "CCC", "updated_at": "2026-01-01T00:00:00Z"},
}


@pytest.fixture
def resolver():
    return IdentityResolver(FakeIndex(IDENTITIES, CHANGES))


def test_current_email(resolver):
    ident = resolver.resolve("final@x.com")
    assert ident.user_id == "user_01"
    assert ident.resolution_how == "current"
    assert "old@x.com" in ident.historical_emails
    assert "new@x.com" in ident.historical_emails


def test_case_insensitive(resolver):
    assert resolver.resolve("FINAL@X.COM").user_id == "user_01"


def test_historical_email(resolver):
    ident = resolver.resolve("old@x.com")
    assert ident.user_id == "user_01"
    assert ident.resolution_how == "historical"


def test_unresolved(resolver):
    ident = resolver.resolve("nobody@nowhere.com")
    assert ident.user_id == ""
    assert ident.resolution_how == "unresolved"


def test_all_identifiers_include_history(resolver):
    ident = resolver.resolve("final@x.com")
    assert "1555111" in ident.all_identifiers      # phone digit-normalized
    assert "ccc" in ident.all_identifiers          # current hash lowercased
    assert "bbb" in ident.all_identifiers          # historical hash
    assert "user_01" in ident.all_identifiers


def test_identity_history_respects_audit_cutoff(resolver):
    ident = resolver.resolve("final@x.com", audit_at=datetime(2025, 2, 1, tzinfo=timezone.utc))
    assert "old@x.com" in ident.historical_emails
    assert "new@x.com" in ident.historical_emails
    assert ident.historical_phones == []
    assert ident.historical_email_hashes == []


def test_duplicate_current_email_uses_latest_snapshot():
    identities = {
        "user_01": {"user_id": "user_01", "name": "Old", "email": "same@x.com",
                    "phone": "1", "email_hash": "a", "updated_at": "2026-01-01T00:00:00Z"},
        "user_02": {"user_id": "user_02", "name": "New", "email": "same@x.com",
                    "phone": "2", "email_hash": "b", "updated_at": "2026-02-01T00:00:00Z"},
    }
    ident = IdentityResolver(FakeIndex(identities, [])).resolve("same@x.com")
    assert ident.user_id == "user_02"


def test_no_cutoff_keeps_snapshot(resolver):
    ident = resolver.resolve("final@x.com")
    assert ident.current_email == "final@x.com"
    assert ident.current_phone == "1555111"
    assert ident.current_email_hash == "ccc"


def test_cutoff_after_all_changes_keeps_snapshot(resolver):
    ident = resolver.resolve("final@x.com", audit_at=datetime(2025, 7, 1, tzinfo=timezone.utc))
    assert ident.current_email == "final@x.com"
    assert ident.current_phone == "1555111"
    assert ident.current_email_hash == "ccc"


def test_snapshot_rolled_back_to_audit_cutoff(resolver):
    # audit_02 (email new->final, 2025-06-01), audit_03 (phone) and audit_04
    # (hash) are all after the cutoff and must be rolled back.
    ident = resolver.resolve("final@x.com", audit_at=datetime(2025, 2, 1, tzinfo=timezone.utc))
    assert ident.current_email == "new@x.com"
    assert ident.current_phone == "1555000"
    assert ident.current_email_hash == "aaa"
    # the post-cutoff snapshot email must not become a search identifier
    assert "final@x.com" not in ident.all_identifiers
    assert "new@x.com" in ident.all_identifiers


def test_rollback_walks_chained_changes(resolver):
    # both email changes are after the cutoff: roll back through the whole chain
    ident = resolver.resolve("final@x.com", audit_at=datetime(2024, 12, 1, tzinfo=timezone.utc))
    assert ident.current_email == "old@x.com"


def test_post_cutoff_requested_email_not_admitted(resolver):
    # final@x.com only exists after 2025-06-01; at an earlier cutoff it is a
    # future value and must not be appended as a historical identifier
    ident = resolver.resolve("final@x.com", audit_at=datetime(2025, 5, 1, tzinfo=timezone.utc))
    assert "final@x.com" not in ident.historical_emails
    assert "final@x.com" not in ident.all_identifiers


def test_historical_email_uses_latest_matching_change():
    changes = [
        IdentityChange(audit_id="audit_old", user_id="user_01",
                       event_time=datetime(2025, 1, 1, tzinfo=timezone.utc),
                       field_name="email", old_value="same@x.com", new_value="one@x.com"),
        IdentityChange(audit_id="audit_new", user_id="user_02",
                       event_time=datetime(2025, 6, 1, tzinfo=timezone.utc),
                       field_name="email", old_value="same@x.com", new_value="two@x.com"),
    ]
    identities = {
        "user_01": {"user_id": "user_01", "name": "One", "email": "one@x.com",
                    "phone": "1", "email_hash": "a", "updated_at": "2026-01-01T00:00:00Z"},
        "user_02": {"user_id": "user_02", "name": "Two", "email": "two@x.com",
                    "phone": "2", "email_hash": "b", "updated_at": "2026-01-01T00:00:00Z"},
    }
    ident = IdentityResolver(FakeIndex(identities, changes)).resolve("same@x.com")
    assert ident.user_id == "user_02"
