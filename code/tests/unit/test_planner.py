"""Unit tests for the deterministic step planner: ordering, gating, serialization shape."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.agents.investigator import InvestigationJudgement, ResourceJudgement
from src.models import (DeletionRequest, Phase, ResourceState, ResolvedIdentity,
                        Step)
from src.policies.engine import PolicyEngine, DeletionRule
from src.planning.citations import CitationResolver
from src.planning.planner import StepPlanner
from src.temporal.reconstructor import ResourceTimeline
from src.ingestion.readers import Observation, ObservationKind, Extractor

AUDIT = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)
RULES = [
    DeletionRule(rule_id="rule_01", data_category="USER_PROFILE", condition="Always", required_action="DELETE"),
    DeletionRule(rule_id="rule_03", data_category="SEARCH_INDEX_ENTRY", condition="Always", required_action="DELETE"),
    DeletionRule(rule_id="rule_07", data_category="ANALYTICS_PROFILE", condition="attributable", required_action="ANONYMIZE"),
    DeletionRule(rule_id="rule_12", data_category="SECURITY_AUDIT_LOG", condition="retention", required_action="RETAIN"),
    DeletionRule(rule_id="rule_06", data_category="SUPPORT_ATTACHMENT", condition="only subject", required_action="DELETE"),
]


class FakeEngine(PolicyEngine):
    pass


class FakeCitations:
    def resolve(self, rid, system, audit, allow_mentions=False):
        return (f"evidence_{rid}", "observed")


def _req():
    return DeletionRequest(case_id="case_x", email="a@b.com", requested_at=AUDIT,
                           reported_status="COMPLETE", reported_at=AUDIT, audit_at=AUDIT,
                           request_text="delete my account")


def _identity():
    return ResolvedIdentity(user_id="user_01", all_identifiers=["a@b.com", "user_01"])


def _timeline(rid, system, category, state, exposed=None):
    tl = ResourceTimeline(resource_id=rid, system_id=system, category=category,
                          state=state, exposed_fields=exposed or [])
    return tl


@pytest.fixture
def planner():
    engine = PolicyEngine(RULES)
    return StepPlanner(engine, FakeCitations())


def _rec(timelines):
    class R:
        pass
    r = R()
    r.timelines = timelines
    r.expansion_notes = []
    return r


def test_ordering_follows_contract(planner):
    tls = {
        "search_001": _timeline("search_001", "search_service", "SEARCH_INDEX_ENTRY",
                                ResourceState.PRESENT, ["email"]),
        "analytics_1": _timeline("analytics_1", "analytics_platform", "ANALYTICS_PROFILE",
                                 ResourceState.PRESENT, ["email"]),
        "data_flow_1": _timeline("data_flow_1", "integration_service", "DATA_FLOW",
                                 ResourceState.ACTIVE),
        "account_001": _timeline("account_001", "account_service", "USER_PROFILE",
                                 ResourceState.ABSENT),
        "audit_record_1": _timeline("audit_record_1", "security_service",
                                    "SECURITY_AUDIT_LOG", ResourceState.PRESENT),
    }
    evaluations = {}
    engine = planner.engine
    for rid, tl in tls.items():
        evaluations[rid] = engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                           tl.exposed_fields)
    rec = _rec(tls)
    plan = planner.plan(_req(), _identity(), rec, evaluations, None)
    assert plan.status == "INCOMPLETE"
    phases = [s.phase for s in plan.steps]
    # phase order
    assert phases == sorted(phases, key=lambda p: {"FINDING": 0, "REMEDIATION": 1,
                                                   "VERIFICATION": 2}[p.value])
    # numbering consecutive from 1
    assert [s.step_no for s in plan.steps] == list(range(1, len(plan.steps) + 1))
    findings = [s for s in plan.steps if s.phase == Phase.FINDING]
    # finding operation order: REMAINING(0) < EXPOSED_PII(1) < ACTIVE_FLOW(2)
    ops = [s.operation for s in findings]
    assert ops == ["REPORT_REMAINING_RECORD", "REPORT_EXPOSED_PII",
                   "REPORT_ACTIVE_DATA_FLOW"]
    # within same operation, system_id ascending
    # (only one EXPOSED_PII here) — check remediation order: DISABLE < DELETE < ANONYMIZE
    rems = [s.operation for s in plan.steps if s.phase == Phase.REMEDIATION]
    assert rems == ["DISABLE_DATA_FLOW", "DELETE_RECORD", "ANONYMIZE_RECORD"]
    # verification order per contract: ABSENT(0) < PRESENT(1) < ANONYMIZED(3) < DISABLED(4)
    vers = [s.operation for s in plan.steps if s.phase == Phase.VERIFICATION]
    assert vers == ["VERIFY_RECORD_ABSENT", "VERIFY_RECORD_ABSENT",
                    "VERIFY_RECORD_PRESENT", "VERIFY_RECORD_ANONYMIZED",
                    "VERIFY_DATA_FLOW_DISABLED"]


def test_compliant_case_is_complete_with_citations(planner):
    tls = {
        "account_001": _timeline("account_001", "account_service", "USER_PROFILE",
                                 ResourceState.ABSENT),
        "audit_record_1": _timeline("audit_record_1", "security_service",
                                    "SECURITY_AUDIT_LOG", ResourceState.PRESENT),
    }
    evaluations = {rid: planner.engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                                tl.exposed_fields)
                   for rid, tl in tls.items()}
    rec = _rec(tls)
    judgement = InvestigationJudgement(status="COMPLETE", status_rationale="ok")
    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)
    assert plan.status == "COMPLETE"
    assert all(s.phase == Phase.VERIFICATION for s in plan.steps)
    assert all(s.evidence_id for s in plan.steps)  # COMPLETE verifications cite evidence


def test_grounded_compliance_does_not_depend_on_llm_status(planner):
    tl = _timeline("account_001", "account_service", "USER_PROFILE",
                   ResourceState.ABSENT)
    evaluations = {"account_001": planner.engine.evaluate(
        tl.resource_id, tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    plan = planner.plan(_req(), _identity(), _rec({tl.resource_id: tl}), evaluations, None)
    assert plan.status == "COMPLETE"
    assert plan.steps and all(s.phase == Phase.VERIFICATION for s in plan.steps)


def test_missing_retained_record_blocks_complete_without_delete(planner):
    tl = _timeline("audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
                   ResourceState.ABSENT)
    evaluations = {"audit_record_1": planner.engine.evaluate(
        tl.resource_id, tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    rec = _rec({tl.resource_id: tl})
    plan = planner.plan(_req(), _identity(), rec, evaluations,
                        InvestigationJudgement(status="COMPLETE"))

    assert plan.status == "INCOMPLETE"
    assert all(step.operation != "DELETE_RECORD" for step in plan.steps)
    assert not any(step.phase == Phase.FINDING for step in plan.steps)
    assert any("retained record" in concern for concern in plan.coverage_concerns)


def test_unexpected_retained_state_is_coverage_only(planner):
    tl = _timeline("audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
                   ResourceState.ACTIVE)
    evaluations = {"audit_record_1": planner.engine.evaluate(
        tl.resource_id, tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    plan = planner.plan(_req(), _identity(), _rec({tl.resource_id: tl}), evaluations,
                        InvestigationJudgement(status="INCOMPLETE"))

    assert all(step.operation != "DELETE_RECORD" for step in plan.steps)
    assert any("retained record" in concern for concern in plan.coverage_concerns)


def test_empty_cluster_cannot_be_complete(planner):
    rec = _rec({})
    plan = planner.plan(_req(), _identity(), rec, {},
                        InvestigationJudgement(status="COMPLETE"))
    assert plan.status == "INCOMPLETE"
    assert not plan.steps
    assert any("empty evidence cluster" in concern for concern in plan.coverage_concerns)


def test_llm_cannot_force_complete_over_violation(planner):
    tls = {
        "search_001": _timeline("search_001", "search_service", "SEARCH_INDEX_ENTRY",
                                ResourceState.PRESENT, ["email"]),
    }
    evaluations = {rid: planner.engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                                tl.exposed_fields)
                   for rid, tl in tls.items()}
    rec = _rec(tls)
    judgement = InvestigationJudgement(status="COMPLETE", status_rationale="trust me")
    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)
    assert plan.status == "INCOMPLETE"
    assert any("forced INCOMPLETE" in d for d in plan.discrepancies)


def test_llm_state_cannot_replace_deterministic_present_state(planner):
    tl = _timeline("search_001", "search_service", "SEARCH_INDEX_ENTRY",
                   ResourceState.PRESENT, ["email"])
    evaluations = {"search_001": planner.engine.evaluate(
        "search_001", tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    rec = _rec({"search_001": tl})
    judgement = InvestigationJudgement(
        status="COMPLETE", status_rationale="claimed deleted",
        resource_judgements=[ResourceJudgement(
            resource_id="search_001", state="ABSENT", violated=False)])

    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)

    resource = plan.resources[0]
    assert resource.state == ResourceState.PRESENT
    assert resource.state_source == "deterministic"
    assert resource.violated
    assert plan.status == "INCOMPLETE"
    assert any("kept deterministic" in d for d in plan.discrepancies)


def test_eligible_co_located_mention_can_upgrade_unknown_state(planner):
    mention = Observation(
        evidence_id="evidence_58", source_path="delivery.pdf", captured_at=AUDIT,
        kind=ObservationKind.MENTION, extractor=Extractor.PDF,
        excerpt="support_001 belongs to a@b.com and remains in the archive")
    tl = _timeline("support_001", "support_platform", "SUPPORT_ATTACHMENT",
                   ResourceState.UNKNOWN)
    tl.mentions = [mention]
    evaluations = {"support_001": planner.engine.evaluate(
        "support_001", tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    rec = _rec({"support_001": tl})
    judgement = InvestigationJudgement(
        status="INCOMPLETE", resource_judgements=[ResourceJudgement(
            resource_id="support_001", state="PRESENT", violated=True,
            evidence_id="evidence_58", treatment="DELETE")])
    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)
    assert plan.resources[0].state == ResourceState.PRESENT
    assert plan.resources[0].state_source == "llm_mention"
    assert plan.steps[0].evidence_id == "evidence_58"
    assert any(s.operation == "DELETE_RECORD" for s in plan.steps)


def test_mention_upgrade_reevaluation_keeps_condition_inputs(planner):
    """Issue #10: the mention-upgrade re-evaluation must pass the same condition
    inputs (latest observation fields + audit_at) as the normal policy pass, so
    field-dependent conditions keep their outcome for upgraded resources."""
    rules = RULES + [
        DeletionRule(rule_id="rule_05", data_category="SUPPORT_MESSAGE",
                     condition="shared context", required_action="REDACT"),
    ]
    engine = PolicyEngine(rules)
    planner = StepPlanner(engine, FakeCitations())

    mention = Observation(
        evidence_id="evidence_58", source_path="delivery.pdf", captured_at=AUDIT,
        kind=ObservationKind.MENTION, extractor=Extractor.PDF,
        excerpt="support_001 belongs to a@b.com and remains in the archive")
    tl = _timeline("support_001", "support_platform", "SUPPORT_MESSAGE",
                   ResourceState.UNKNOWN)
    tl.mentions = [mention]
    # The latest observation carries shared_context=false, which fails the
    # REDACT condition and triggers the DELETE fallback.
    tl.latest_observation = Observation(
        evidence_id="evidence_58", source_path="delivery.pdf", captured_at=AUDIT,
        kind=ObservationKind.RECORD_PRESENT, extractor=Extractor.PDF,
        system="support_platform", resource_id="support_001",
        fields={"shared_context": "false"},
        excerpt="support_001 shared_context=false")
    evaluations = {"support_001": engine.evaluate(
        "support_001", tl.system_id, tl.category, tl.state, tl.exposed_fields,
        fields=tl.latest_observation.fields, audit_at=AUDIT)}
    rec = _rec({"support_001": tl})
    judgement = InvestigationJudgement(
        status="INCOMPLETE", resource_judgements=[ResourceJudgement(
            resource_id="support_001", state="PRESENT", violated=True,
            evidence_id="evidence_58", treatment="DELETE")])
    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)
    assert plan.resources[0].state == ResourceState.PRESENT
    assert plan.resources[0].state_source == "llm_mention"
    # The re-evaluation saw shared_context=false -> DELETE fallback, not REDACT.
    rems = [s.operation for s in plan.steps if s.phase == Phase.REMEDIATION]
    assert "DELETE_RECORD" in rems
    assert "REDACT_RECORD" not in rems


def test_incomplete_steps_have_empty_evidence_for_remediation(planner):
    tls = {
        "search_001": _timeline("search_001", "search_service", "SEARCH_INDEX_ENTRY",
                                ResourceState.PRESENT, ["email"]),
        "account_001": _timeline("account_001", "account_service", "USER_PROFILE",
                                 ResourceState.ABSENT),
    }
    evaluations = {rid: planner.engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                                tl.exposed_fields)
                   for rid, tl in tls.items()}
    rec = _rec(tls)
    judgement = InvestigationJudgement(status="INCOMPLETE", status_rationale="x")
    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)
    for s in plan.steps:
        if s.phase == Phase.FINDING:
            assert s.evidence_id  # findings cite evidence
        else:
            assert s.evidence_id == ""  # remediation/future verification do not


def test_llm_cannot_invent_violation_or_remediation(planner):
    tls = {
        "support_001": _timeline("support_001", "support_platform", "SUPPORT_MESSAGE",
                                 ResourceState.UNKNOWN),
    }
    evaluations = {rid: planner.engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                                tl.exposed_fields)
                   for rid, tl in tls.items()}
    rec = _rec(tls)
    judgement = InvestigationJudgement(
        status="INCOMPLETE", status_rationale="attachment remains",
        resource_judgements=[ResourceJudgement(
            resource_id="support_001", state="PRESENT", violated=True,
            treatment="DELETE", rationale="customer form attachment, belongs only to subject")])
    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)
    assert not plan.steps
    assert not plan.resources[0].violated
    assert any("LLM flagged violation without deterministic basis" in concern
               for concern in plan.coverage_concerns)


def test_llm_cannot_delete_retained_record(planner):
    tl = _timeline("audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
                   ResourceState.PRESENT)
    evaluations = {"audit_record_1": planner.engine.evaluate(
        "audit_record_1", tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    rec = _rec({"audit_record_1": tl})
    judgement = InvestigationJudgement(
        status="INCOMPLETE", status_rationale="delete it",
        resource_judgements=[ResourceJudgement(
            resource_id="audit_record_1", state="PRESENT", violated=True,
            treatment="DELETE", rationale="remove retained record")])

    plan = planner.plan(_req(), _identity(), rec, evaluations, judgement)

    assert all(step.operation == "VERIFY_RECORD_PRESENT" for step in plan.steps)
    assert not plan.resources[0].violated


class NoCitations:
    def resolve(self, rid, system, audit, allow_mentions=False):
        return (None, "none")

    def resolve_activity_fallback(self, rid, audit, finding_op=None):
        return None


class PartialCitations:
    def __init__(self, cited):
        self.cited = set(cited)

    def resolve(self, rid, system, audit, allow_mentions=False):
        return (f"evidence_{rid}", "observed") if rid in self.cited else (None, "none")

    def resolve_activity_fallback(self, rid, audit, finding_op=None):
        return None


def _compliant_evaluations(planner, tls):
    return {rid: planner.engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                         tl.exposed_fields)
            for rid, tl in tls.items()}


_COMPLIANT_TLS = {
    "account_001": ("account_service", "USER_PROFILE", ResourceState.ABSENT),
    "audit_record_1": ("security_service", "SECURITY_AUDIT_LOG", ResourceState.PRESENT),
}


def test_complete_without_citable_state_is_forced_incomplete():
    """An LLM COMPLETE claim with nothing citable must not produce a COMPLETE
    plan: no verification can be evidence-backed, so validation could only
    reject it. The planner downgrades and records why."""
    engine = PolicyEngine(RULES)
    planner = StepPlanner(engine, NoCitations())
    tls = {rid: _timeline(rid, sys_, cat, state)
           for rid, (sys_, cat, state) in _COMPLIANT_TLS.items()}
    plan = planner.plan(_req(), _identity(), _rec(tls),
                        _compliant_evaluations(planner, tls),
                        InvestigationJudgement(status="COMPLETE"))
    assert plan.status == "INCOMPLETE"
    assert any("evidence-citable" in d for d in plan.discrepancies)
    assert not any(s.phase == Phase.FINDING for s in plan.steps)


def test_complete_never_emits_uncited_verifications():
    """COMPLETE verifications are only emitted for resources with a resolvable
    citation; uncited determinate resources become recorded concerns instead
    of contract-violating uncited steps."""
    engine = PolicyEngine(RULES)
    planner = StepPlanner(engine, PartialCitations({"account_001"}))
    tls = {rid: _timeline(rid, sys_, cat, state)
           for rid, (sys_, cat, state) in _COMPLIANT_TLS.items()}
    plan = planner.plan(_req(), _identity(), _rec(tls),
                        _compliant_evaluations(planner, tls),
                        InvestigationJudgement(status="COMPLETE"))
    assert plan.status == "COMPLETE"
    assert all(s.evidence_id for s in plan.steps)
    vers = [s for s in plan.steps if s.phase == Phase.VERIFICATION]
    assert [s.resource_id for s in vers] == ["account_001"]
    assert any("audit_record_1" in c for c in plan.coverage_concerns)


def test_data_flow_present_state_blocks_complete():
    """A DATA_FLOW in PRESENT state (connector config without an enabled field)
    has required=DISABLE but no actionable violation. The planner must treat
    this as a coverage gap and block COMPLETE, not emit VERIFY_RECORD_PRESENT
    for a flow."""
    # DATA_FLOW has no deletion rule; the engine uses LIFECYCLE_ACTIONS -> DISABLE
    engine = PolicyEngine(RULES)
    planner = StepPlanner(engine, FakeCitations())
    tl = _timeline("data_flow_1", "integration_service", "DATA_FLOW",
                   ResourceState.PRESENT)
    evaluations = {"data_flow_1": engine.evaluate(
        "data_flow_1", tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    # Verify the engine returns satisfied=False, violation=None for PRESENT flow
    assert not evaluations["data_flow_1"].satisfied
    assert evaluations["data_flow_1"].violation is None
    plan = planner.plan(_req(), _identity(), _rec({"data_flow_1": tl}),
                        evaluations, InvestigationJudgement(status="COMPLETE"))
    assert plan.status == "INCOMPLETE"
    assert not any(s.operation == "VERIFY_RECORD_PRESENT" for s in plan.steps)
    assert not any(s.operation == "VERIFY_RESTORE_BLOCKED" for s in plan.steps)
    assert any("required treatment" in c for c in plan.coverage_concerns)


def test_unknown_state_blocks_complete_even_without_rule():
    """A resource with no deletion rule but UNKNOWN state still blocks COMPLETE:
    the grounded check requires all resources to have a provable state, and an
    LLM COMPLETE claim must not override unresolved states."""
    engine = PolicyEngine(RULES)
    planner = StepPlanner(engine, FakeCitations())
    # CUSTOM_CATEGORY has no rule, so the engine returns satisfied=True
    tl = _timeline("custom_1", "custom_service", "CUSTOM_CATEGORY",
                   ResourceState.UNKNOWN)
    evaluations = {"custom_1": engine.evaluate(
        "custom_1", tl.system_id, tl.category, tl.state, tl.exposed_fields)}
    assert evaluations["custom_1"].satisfied  # no rule -> satisfied
    plan = planner.plan(_req(), _identity(), _rec({"custom_1": tl}),
                        evaluations, InvestigationJudgement(status="COMPLETE"))
    assert plan.status == "INCOMPLETE"
    assert any("unresolved states" in c for c in plan.coverage_concerns)
    assert any("forced INCOMPLETE" in d for d in plan.discrepancies)
