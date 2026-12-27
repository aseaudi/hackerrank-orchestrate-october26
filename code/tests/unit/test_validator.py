from datetime import datetime, timezone
from types import SimpleNamespace

from src.models import DeletionRequest, Phase, Step
from src.output.validator import validate_steps


AUDIT = datetime(2026, 9, 15, tzinfo=timezone.utc)


def _request():
    return DeletionRequest(case_id="case_1", email="a@b.com", requested_at=AUDIT,
                           reported_status="COMPLETE", reported_at=AUDIT,
                           audit_at=AUDIT, request_text="delete my account")


def _step(no, phase, operation, resource="account_1", evidence=""):
    states = {
        "REPORT_REMAINING_RECORD": "PRESENT", "DELETE_RECORD": "ABSENT",
        "VERIFY_RECORD_ABSENT": "ABSENT", "VERIFY_RECORD_PRESENT": "PRESENT",
    }
    return Step(step_no=no, phase=phase, system_id="account_service",
                resource_id=resource, operation=operation, state=states[operation],
                evidence_id=evidence)


def _index():
    return SimpleNamespace(evidence_files={}, activities=[], identity_changes=[])


def test_incomplete_requires_finding_remediation_and_verification():
    steps = [_step(1, Phase.VERIFICATION, "VERIFY_RECORD_PRESENT")]
    problems = validate_steps("INCOMPLETE", steps, _request(), _index())
    assert any("no FINDING" in p for p in problems)
    assert any("no REMEDIATION" in p for p in problems)


def test_remediation_requires_same_resource_verification():
    steps = [
        _step(1, Phase.FINDING, "REPORT_REMAINING_RECORD", evidence="evidence_1"),
        _step(2, Phase.REMEDIATION, "DELETE_RECORD"),
    ]
    problems = validate_steps("INCOMPLETE", steps, _request(), _index())
    assert any("lacks VERIFICATION" in p for p in problems)


def _index_with_valid_evidence():
    return SimpleNamespace(
        evidence_files={"evidence_1": SimpleNamespace(captured_at=AUDIT)},
        activities=[], identity_changes=[])


def test_complete_rejects_remediation_step_even_with_valid_citation():
    index = _index_with_valid_evidence()
    steps = [
        _step(1, Phase.REMEDIATION, "DELETE_RECORD", evidence="evidence_1"),
        _step(2, Phase.VERIFICATION, "VERIFY_RECORD_ABSENT", evidence="evidence_1"),
    ]
    problems = validate_steps("COMPLETE", steps, _request(), index)
    assert any("non-VERIFICATION" in p for p in problems)
    # the citation itself is valid; the phase shape is the only defect, and it
    # must not match the reinvestigate trigger phrases in route_after_validate
    assert not any("evidence" in p for p in problems)
    assert not any("has no VERIFICATION" in p or "has no steps" in p for p in problems)


def test_complete_rejects_finding_step():
    index = _index_with_valid_evidence()
    steps = [
        _step(1, Phase.FINDING, "REPORT_REMAINING_RECORD", evidence="evidence_1"),
        _step(2, Phase.VERIFICATION, "VERIFY_RECORD_ABSENT", evidence="evidence_1"),
    ]
    problems = validate_steps("COMPLETE", steps, _request(), index)
    assert any("non-VERIFICATION" in p for p in problems)


def test_complete_with_only_verifications_still_clean():
    index = _index_with_valid_evidence()
    steps = [_step(1, Phase.VERIFICATION, "VERIFY_RECORD_ABSENT", evidence="evidence_1")]
    assert validate_steps("COMPLETE", steps, _request(), index) == []


def test_activity_citation_must_exist_and_precede_audit():
    request = _request()
    index = _index()
    index.activities = [SimpleNamespace(activity_id="activity_old",
                                        event_time=datetime(2026, 9, 1, tzinfo=timezone.utc)),
                       SimpleNamespace(activity_id="activity_late",
                                        event_time=datetime(2026, 9, 16, tzinfo=timezone.utc))]
    old = _step(1, Phase.VERIFICATION, "VERIFY_RECORD_PRESENT", evidence="activity_old")
    late = _step(1, Phase.VERIFICATION, "VERIFY_RECORD_PRESENT", evidence="activity_late")
    missing = _step(1, Phase.VERIFICATION, "VERIFY_RECORD_PRESENT", evidence="activity_none")
    assert not validate_steps("COMPLETE", [old], request, index)
    assert validate_steps("COMPLETE", [late], request, index)
    assert validate_steps("COMPLETE", [missing], request, index)


def test_evidence_ok_uses_preindex_when_available():
    """When the index exposes the O(1) id pre-indexes, _evidence_ok must consult
    them (code review #20). The activities/identity_changes lists are deliberately
    left empty so a result can only come from the pre-index, proving it is used."""
    from src.output.validator import _evidence_ok
    request = _request()  # audit_at = 2026-09-15
    act_old = SimpleNamespace(activity_id="activity_old",
                              event_time=datetime(2026, 9, 1, tzinfo=timezone.utc))
    audit_old = SimpleNamespace(audit_id="audit_old",
                                event_time=datetime(2026, 9, 1, tzinfo=timezone.utc))
    index = SimpleNamespace(
        evidence_files={}, activities=[], identity_changes=[],
        _act_by_id={"activity_old": act_old},
        _audit_by_id={"audit_old": audit_old})
    assert _evidence_ok("activity_old", request, index) is True
    assert _evidence_ok("activity_missing", request, index) is False
    assert _evidence_ok("audit_old", request, index) is True
    assert _evidence_ok("audit_missing", request, index) is False


def test_evidence_ok_preindex_respects_audit_cutoff():
    """A pre-indexed activity/audit row after audit_at must still be rejected."""
    from src.output.validator import _evidence_ok
    request = _request()  # audit_at = 2026-09-15
    act_late = SimpleNamespace(activity_id="activity_late",
                               event_time=datetime(2026, 9, 16, tzinfo=timezone.utc))
    index = SimpleNamespace(evidence_files={}, activities=[], identity_changes=[],
                            _act_by_id={"activity_late": act_late}, _audit_by_id={})
    assert _evidence_ok("activity_late", request, index) is False
