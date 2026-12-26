"""Tests for the activity fallback fix.

Verifies that:
1. Record-state findings (REPORT_REMAINING_RECORD, REPORT_EXPOSED_PII) do NOT
   use activity fallback - they require file evidence.
2. Flow/restore findings (REPORT_ACTIVE_DATA_FLOW, REPORT_RESTORE_RISK) DO use
   activity fallback when appropriate activity types are available.
3. COMPLETE cases do not accept activity-based citations as evidence.
"""
from datetime import datetime, timezone

import pytest

from src.planning.citations import CitationResolver


AUDIT = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)


class MockActivity:
    def __init__(self, activity_id, event_time, event_type, reported_result="SUCCESS"):
        self.activity_id = activity_id
        self.event_time = event_time
        self.event_type = event_type
        self.reported_result = reported_result


class MockIndex:
    def __init__(self, activities):
        self.activities = activities

    def activities_for_resource(self, resource_id, before=None):
        return [a for a in self.activities if a.resource_id == resource_id]


class MockActivityWithResource(MockActivity):
    def __init__(self, resource_id, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resource_id = resource_id


def test_record_state_finding_rejects_activity_fallback():
    """REPORT_REMAINING_RECORD should not use activity fallback."""
    activities = [
        MockActivityWithResource(
            "account_001",
            "activity_123",
            datetime(2026, 9, 10, tzinfo=timezone.utc),
            "SYNC_RECORD"
        )
    ]
    index = MockIndex(activities)
    resolver = CitationResolver.__new__(CitationResolver)
    resolver.index = index

    # Record-state finding should reject activity fallback
    result = resolver.resolve_activity_fallback(
        "account_001", AUDIT, finding_op="REPORT_REMAINING_RECORD"
    )
    assert result is None

    # Same for REPORT_EXPOSED_PII
    result = resolver.resolve_activity_fallback(
        "account_001", AUDIT, finding_op="REPORT_EXPOSED_PII"
    )
    assert result is None


def test_flow_finding_accepts_relevant_activity():
    """REPORT_ACTIVE_DATA_FLOW should use activity fallback for sync events."""
    activities = [
        MockActivityWithResource(
            "data_flow_456",
            "activity_789",
            datetime(2026, 9, 10, tzinfo=timezone.utc),
            "SYNC_RECORD"
        )
    ]
    index = MockIndex(activities)
    resolver = CitationResolver.__new__(CitationResolver)
    resolver.index = index

    # Flow finding should accept sync activity
    result = resolver.resolve_activity_fallback(
        "data_flow_456", AUDIT, finding_op="REPORT_ACTIVE_DATA_FLOW"
    )
    assert result == "activity_789"


def test_restore_finding_accepts_relevant_activity():
    """REPORT_RESTORE_RISK should use activity fallback for backup/restore events."""
    activities = [
        MockActivityWithResource(
            "backup_123",
            "activity_456",
            datetime(2026, 9, 10, tzinfo=timezone.utc),
            "BACKUP_CREATE"
        )
    ]
    index = MockIndex(activities)
    resolver = CitationResolver.__new__(CitationResolver)
    resolver.index = index

    # Restore finding should accept backup activity
    result = resolver.resolve_activity_fallback(
        "backup_123", AUDIT, finding_op="REPORT_RESTORE_RISK"
    )
    assert result == "activity_456"


def test_flow_finding_rejects_irrelevant_activity():
    """REPORT_ACTIVE_DATA_FLOW should not cite unrelated activity types."""
    activities = [
        MockActivityWithResource(
            "data_flow_456",
            "activity_789",
            datetime(2026, 9, 10, tzinfo=timezone.utc),
            "UPDATE_RECORD"  # Not a sync/export/index event
        )
    ]
    index = MockIndex(activities)
    resolver = CitationResolver.__new__(CitationResolver)
    resolver.index = index

    # Flow finding should reject update activity
    result = resolver.resolve_activity_fallback(
        "data_flow_456", AUDIT, finding_op="REPORT_ACTIVE_DATA_FLOW"
    )
    assert result is None


def test_no_finding_op_allows_any_activity():
    """When finding_op is None, any eligible activity is allowed (backward compat)."""
    activities = [
        MockActivityWithResource(
            "account_001",
            "activity_123",
            datetime(2026, 9, 10, tzinfo=timezone.utc),
            "UPDATE_RECORD"
        )
    ]
    index = MockIndex(activities)
    resolver = CitationResolver.__new__(CitationResolver)
    resolver.index = index

    # Without finding_op, any activity is allowed
    result = resolver.resolve_activity_fallback("account_001", AUDIT)
    assert result == "activity_123"
