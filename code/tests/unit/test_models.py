"""Unit tests for canonical models and step validation."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.models import DeletionStatus, Phase, Step
from src.output.serializer import serialize_steps


def _step(**kw):
    base = dict(step_no=1, phase=Phase.FINDING, system_id="account_service",
                resource_id="account_001", operation="REPORT_REMAINING_RECORD",
                state="PRESENT", evidence_id="evidence_01")
    base.update(kw)
    return Step(**base)


def test_step_valid():
    s = _step()
    assert s.phase == Phase.FINDING


def test_step_rejects_unknown_operation():
    with pytest.raises(ValidationError):
        _step(operation="TELEPORT_RECORD")


def test_step_rejects_state_mismatch():
    with pytest.raises(ValidationError):
        _step(state="ABSENT")  # REPORT_REMAINING_RECORD requires PRESENT
    with pytest.raises(ValidationError):
        _step(operation="DELETE_RECORD", state="PRESENT")  # requires ABSENT


def test_serialize_steps_key_order_and_numbers():
    steps = [_step(step_no=2), _step(step_no=1, phase=Phase.REMEDIATION,
                                     operation="DELETE_RECORD", state="ABSENT")]
    out = json.loads(serialize_steps(steps))
    assert out[0]["step_no"] == 2
    assert set(out[0].keys()) == {"step_no", "phase", "system_id", "resource_id",
                                  "operation", "state", "evidence_id"}


def test_not_applicable_status_values():
    assert {s.value for s in DeletionStatus} == {"COMPLETE", "INCOMPLETE", "NOT_APPLICABLE"}


def test_system_record_type_is_single_source_of_truth():
    """The reader record_type view, the reconstructor category view, and the
    data_store whitelist must all derive from one canonical mapping so they
    cannot drift apart (code review #15)."""
    from src.ingestion.readers import RECORD_TYPE_BY_SYSTEM, STORE_SYSTEM
    from src.models import SYSTEM_RECORD_TYPE
    from src.temporal.reconstructor import CATEGORY_BY_SYSTEM

    assert RECORD_TYPE_BY_SYSTEM is SYSTEM_RECORD_TYPE
    assert CATEGORY_BY_SYSTEM is SYSTEM_RECORD_TYPE
    # STORE_SYSTEM is an identity whitelist over the same system ids
    assert set(STORE_SYSTEM) == set(SYSTEM_RECORD_TYPE)
    assert all(STORE_SYSTEM[s] == s for s in STORE_SYSTEM)