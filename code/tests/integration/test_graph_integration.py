"""Integration tests: full LangGraph workflow + batch runner with a mocked LLM."""
from __future__ import annotations

import json
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.agents.classifier import Classification
from src.agents.investigator import EvidenceRequest, ResourceJudgement
from src.batch import BatchRunner
from src.config import AppConfig
from src.graph.workflow import WorkflowDeps, build_graph, run_case
from src.ingestion.index import EvidenceIndex
from src.models import (CaseResult, DeletionRequest, DeletionStatus, Extractor,
                        Phase, ResourceState, Step)
from src.output.validator import validate_steps
from src.planning.planner import Plan, PlannedResource
from src.temporal.reconstructor import ReconstructedCase, ResourceTimeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conftest import MockLLM  # noqa: E402

REAL = Path(__file__).resolve().parents[3] / "dataset"


@pytest.fixture(scope="module")
def index():
    return EvidenceIndex(REAL).build()


@pytest.fixture
def deps(index, mock_llm):
    cfg = AppConfig.from_env(dataset_dir=REAL)
    return WorkflowDeps(index, mock_llm, cfg)


def test_graph_incomplete_with_deterministic_violation(deps, index, mock_llm):
    """case_05: account_005 survives in a failover replica despite a deletion claim.
    The deterministic violation must survive even when the mock LLM says COMPLETE."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    ops = {(s.phase.value, s.resource_id): s.operation for s in result.steps}
    assert ops[("FINDING", "account_005")] == "REPORT_REMAINING_RECORD"
    assert ops[("REMEDIATION", "account_005")] == "DELETE_RECORD"
    assert ops[("VERIFICATION", "account_005")] == "VERIFY_RECORD_ABSENT"
    finding = [s for s in result.steps if s.phase == Phase.FINDING][0]
    assert finding.evidence_id  # evidence-backed finding


def test_graph_not_applicable(deps, index, mock_llm):
    """case_540: invoice-copy request -> NOT_APPLICABLE with empty steps."""
    req = [r for r in index.load_requests() if r.case_id == "case_540"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.NOT_APPLICABLE
    assert result.steps == []


def test_graph_llm_failure_records_error(deps, index, mock_llm):
    """Investigation provider failure must be recorded in diagnostics, not
    fabricated, and must not mark the still-valid deterministic row as errored
    (otherwise every resume re-runs it and burns LLM calls)."""
    mock_llm.raise_on = {"investigate"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.error is None
    assert any("investigation_failed" in e for e in diags.get("nonfatal_errors", []))
    # deterministic violation still produced a contract-valid plan
    assert any(s.phase == Phase.FINDING for s in result.steps)


def test_graph_classification_failure_continues(deps, index, mock_llm):
    """Classification failure is recorded in diagnostics; investigation can still
    judge applicability and the valid row is not marked errored."""
    mock_llm.raise_on = {"classify_request"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.error is None
    assert any("classification_failed" in e for e in diags.get("nonfatal_errors", []))


def test_graph_classification_parse_error_continues(deps, index, mock_llm):
    """LLMParseError (unparseable/off-schema output) must not crash the case:
    it is recorded and the investigator re-checks applicability instead."""
    mock_llm.parse_error_on = {"classify_request"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert "case_crashed" not in (result.error or "")
    assert any("classification_failed" in e for e in diags.get("nonfatal_errors", []))
    # the intended fallback ran: the investigator re-assessed the case
    assert any(c["node"] == "investigate" for c in mock_llm.calls)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert any(s.phase == Phase.FINDING for s in result.steps)


def test_graph_investigation_parse_error_records_error(deps, index, mock_llm):
    """A parse failure during investigation is recorded in diagnostics, not
    raised out of the graph, and does not taint the valid deterministic row."""
    mock_llm.parse_error_on = {"investigate"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert "case_crashed" not in (result.error or "")
    assert result.error is None
    assert any("investigation_failed" in e for e in diags.get("nonfatal_errors", []))
    assert any(s.phase == Phase.FINDING for s in result.steps)


def _unresolvable_request(case_id: str, text: str) -> DeletionRequest:
    return DeletionRequest(
        case_id=case_id, email=f"unknown-{case_id}@nowhere.example",
        requested_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        reported_status="NOT_STARTED",
        reported_at=datetime(2026, 7, 2, tzinfo=timezone.utc),
        audit_at=datetime(2026, 7, 3, tzinfo=timezone.utc),
        request_text=text)


def test_graph_unresolved_identity_classification_failure_checks_applicability(
        deps, index, mock_llm):
    """Classification failure + unresolved identity must not skip the applicability
    check: a non-deletion request finalizes NOT_APPLICABLE instead of failing."""
    mock_llm.raise_on = {"classify_request"}
    mock_llm.structured_fn = lambda node, schema, prompt: (
        schema(authorizes_deletion=False, status="INCOMPLETE",
               status_rationale="not a deletion request", resource_judgements=[],
               coverage_concerns=[], evidence_requests=[])
        if node == "investigate" else None)
    req = _unresolvable_request("case_unres_na",
                                "Please email me a copy of my last invoices.")
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.NOT_APPLICABLE
    assert result.steps == []
    assert result.error is None  # valid row: must not be re-run on resume
    assert any("classification_failed" in e for e in diags.get("nonfatal_errors", []))
    assert any(c["node"] == "investigate" for c in mock_llm.calls)


def test_graph_unresolved_identity_deletion_request_fails_loudly(deps, index, mock_llm):
    """Same path, but a real deletion request with no resolvable subject: fail for
    manual review; never fabricate NOT_APPLICABLE or steps. The placeholder row is
    contract-invalid (INCOMPLETE with no steps), so it always carries an error and
    is flagged for retry/review instead of passing silently as a determination."""
    mock_llm.raise_on = {"classify_request"}
    # default mock investigator confirms authorizes_deletion=True
    req = _unresolvable_request("case_unres_del",
                                "Please delete my account and all my personal data.")
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    assert result.error  # contract-invalid placeholder is flagged, not silent
    reasons = diags.get("failure_reasons", [])
    assert any("classification_failed" in e for e in reasons)
    assert any("identity_unresolved" in e for e in reasons)
    assert diags.get("manual_review") is True


def test_graph_reconstruction_failure_fails_loudly(deps, index, mock_llm):
    """A reconstructor exception must not crash the case: it is recorded and
    routed to explicit failure with manual review. The placeholder row is
    contract-invalid, so it always carries an error flag."""
    def boom(*a, **kw):
        raise RuntimeError("simulated reconstructor failure")

    deps.reconstructor.discover_cluster = boom
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    assert result.error  # contract-invalid placeholder is flagged, not silent
    assert any("evidence_reconstruction_failed" in e
               for e in diags.get("failure_reasons", []))
    assert diags.get("manual_review") is True


def test_graph_complete_case_steps_pass_contract_validation(deps, index, mock_llm):
    """A finalized COMPLETE row must satisfy the output contract end-to-end:
    verification steps present and every one evidence-backed."""
    req = [r for r in index.load_requests() if r.case_id == "case_530"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.COMPLETE
    assert result.steps and all(s.evidence_id for s in result.steps)
    assert validate_steps(result.deletion_status.value, result.steps, req, index) == []


def test_graph_ungroundable_case_fails_for_manual_review(deps, index, mock_llm):
    """When no resource state can be grounded, no contract-valid plan exists
    (no finding fits, and fabricating one is forbidden): the case must fail
    explicitly for manual review rather than emit a step-less INCOMPLETE that
    silently passes as a determination. The placeholder is flagged with error so
    it surfaces for review instead of passing silently as a verdict."""
    req = [r for r in index.load_requests() if r.case_id == "case_45"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    assert result.error  # flagged for review, not a silent placeholder
    assert any("validation" in e for e in diags.get("failure_reasons", []))
    assert diags.get("manual_review") is True


def test_graph_complete_without_verification_reinvestigates(deps, index, mock_llm):
    """A COMPLETE plan with no steps is a status-shaped failure: it must earn
    one more model call via reinvestigate before the bounded repair/fail path
    takes over. The validator reports it as "COMPLETE case has no steps"
    (empty lists short-circuit), so the router must match that phrasing."""
    deps.planner.plan = lambda *a, **kw: Plan(status="COMPLETE", steps=[])
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    # initial investigation plus exactly one reinvestigation round
    assert sum(1 for c in mock_llm.calls if c["node"] == "investigate") == 2
    # the defective plan survives repair, so the case fails explicitly
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    assert result.error  # flagged for review, not a silent placeholder
    assert any("COMPLETE case has no steps" in e
               for e in diags.get("failure_reasons", []))
    assert diags.get("manual_review") is True


def _earliest_eligible_evidence(index, req) -> str:
    eligible = sorted((ef for ef in index.evidence_files.values()
                       if ef.captured_at and ef.captured_at <= req.audit_at),
                      key=lambda ef: ef.captured_at)
    return eligible[0].file_id


def test_graph_repair_drops_uncited_complete_verification(deps, index, mock_llm):
    """A COMPLETE verification the validator rejects cannot be submitted: repair
    must drop that resource's step and keep COMPLETE on the remaining cited
    proof instead of failing a likely-correct case to an empty row."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    valid_ev = _earliest_eligible_evidence(index, req)

    def stub(*a, **kw):
        return Plan(status="COMPLETE", steps=[
            Step(step_no=1, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
            Step(step_no=2, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_006", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=valid_ev),
        ], resources=[])

    deps.planner.plan = stub
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.COMPLETE
    assert [(s.resource_id, s.step_no, s.evidence_id) for s in result.steps] == \
        [("account_006", 1, valid_ev)]
    assert result.error is None
    assert diags.get("manual_review") is True


def test_graph_repair_restates_findingless_incomplete_as_complete(deps, index, mock_llm):
    """No grounded violation means no contract-valid INCOMPLETE shape. Repair
    re-states the case as COMPLETE over the verifications the validator will
    accept and leaves resources without provable state out."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    valid_ev = _earliest_eligible_evidence(index, req)

    def stub(*a, **kw):
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
            Step(step_no=2, phase=Phase.VERIFICATION, system_id="search_service",
                 resource_id="search_doc_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id="account_005", system_id="identity_service",
                            category="ACCOUNT_TOMBSTONE", state=ResourceState.ABSENT,
                            violated=False, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=valid_ev),
            PlannedResource(resource_id="search_doc_005", system_id="search_service",
                            category="SEARCH_INDEX", state=ResourceState.ABSENT,
                            violated=False, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=valid_ev),
            PlannedResource(resource_id="export_file_005", system_id="export_service",
                            category="USER_EXPORT", state=ResourceState.UNKNOWN,
                            violated=False, evidence_id=""),
        ])

    deps.planner.plan = stub
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.COMPLETE
    assert {s.resource_id for s in result.steps} == {"account_005", "search_doc_005"}
    assert all(s.phase == Phase.VERIFICATION and s.evidence_id == valid_ev
               for s in result.steps)
    assert result.error is None
    assert diags.get("manual_review") is True


def test_graph_repair_recites_uncited_finding_and_preserves_remediation(deps, index, mock_llm):
    """An uncited finding is re-resolved when eligible evidence exists: the
    finding is re-cited and the INCOMPLETE case keeps its finding + remediation
    plan instead of dropping the whole resource. The violated resource still
    blocks any restatement to COMPLETE."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    valid_ev = _earliest_eligible_evidence(index, req)

    def stub(*a, **kw):
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.FINDING, system_id="identity_service",
                 resource_id="account_005", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=2, phase=Phase.REMEDIATION, system_id="identity_service",
                 resource_id="account_005", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=3, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
            Step(step_no=4, phase=Phase.VERIFICATION, system_id="search_service",
                 resource_id="search_doc_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id="account_005", system_id="identity_service",
                            category="ACCOUNT", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
            PlannedResource(resource_id="search_doc_005", system_id="search_service",
                            category="SEARCH_INDEX", state=ResourceState.ABSENT,
                            violated=False, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=valid_ev),
        ])

    deps.planner.plan = stub
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    # the finding was re-cited, so the case keeps its finding + remediation plan
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert any(s.phase == Phase.FINDING and s.resource_id == "account_005"
               and s.evidence_id for s in result.steps)
    assert any(s.phase == Phase.REMEDIATION and s.resource_id == "account_005"
               for s in result.steps)
    # the violated account_005 blocks any restatement to COMPLETE
    assert result.deletion_status != DeletionStatus.COMPLETE
    assert result.error is None  # re-cited finding makes the row contract-valid


def test_graph_repair_drops_uncited_finding_but_keeps_remediation(deps, index, mock_llm):
    """When a finding's citation cannot be re-resolved by ANY fallback (no
    resolver citation, no timeline grounding, no mention-only file), repair
    drops ONLY that FINDING step and keeps the resource's remediation and
    verification, so the remediation plan for an evidenced violation is not
    silently omitted. A second resource whose finding can be re-cited keeps
    the INCOMPLETE row contract-valid (it still carries a grounded finding)."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    valid_ev = _earliest_eligible_evidence(index, req)

    def stub(*a, **kw):
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.FINDING, system_id="identity_service",
                 resource_id="account_005", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=2, phase=Phase.FINDING, system_id="identity_service",
                 resource_id="account_006", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=3, phase=Phase.REMEDIATION, system_id="identity_service",
                 resource_id="account_005", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=4, phase=Phase.REMEDIATION, system_id="identity_service",
                 resource_id="account_006", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=5, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
            Step(step_no=6, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_006", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id="account_005", system_id="identity_service",
                            category="ACCOUNT", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
            PlannedResource(resource_id="account_006", system_id="identity_service",
                            category="ACCOUNT", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
        ])

    deps.planner.plan = stub

    def fake_resolve(resource_id, system_id, audit_at, allow_mentions=False):
        # account_005 has eligible evidence to re-cite; account_006 has no
        # resolver citation in any mode.
        if resource_id == "account_005":
            return (valid_ev, "structured")
        return (None, "")

    deps.citations.resolve = fake_resolve
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    # account_006 is absent from the reconstruction, so no timeline grounding
    # can save its finding either: it is dropped, but its remediation and
    # verification survive so the remediation plan is not silently omitted
    assert not any(s.phase == Phase.FINDING and s.resource_id == "account_006"
                   for s in result.steps)
    assert any(s.phase == Phase.REMEDIATION and s.resource_id == "account_006"
               for s in result.steps)
    assert any(s.phase == Phase.VERIFICATION and s.resource_id == "account_006"
               for s in result.steps)
    # account_005's finding is re-cited, keeping the INCOMPLETE row valid
    assert any(s.phase == Phase.FINDING and s.resource_id == "account_005"
               and s.evidence_id for s in result.steps)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.error is None
    assert diags.get("manual_review") is True
    assert any("account_006" in c for c in diags.get("coverage_concerns", []))


def test_graph_repair_all_findings_ungroundable_fails_loud(deps, index, mock_llm):
    """Code review review-3 #3: when EVERY finding of an INCOMPLETE case is
    genuinely ungroundable (no resolver citation, no timeline grounding, no
    mention-only file), repair must not fabricate evidence. It drops the
    findings, the finding-less INCOMPLETE cannot be re-stated (violated
    resources block completion), the bounded repair loop gives up, and the
    case ends as the contract-invalid placeholder: INCOMPLETE with no steps,
    carrying `error` so resume retries it, flagged for manual review."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]

    def stub(*a, **kw):
        # synthetic resources absent from the reconstruction: no timeline can
        # ground their findings
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.FINDING, system_id="identity_service",
                 resource_id="account_91001", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=2, phase=Phase.FINDING, system_id="identity_service",
                 resource_id="account_91002", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=3, phase=Phase.REMEDIATION, system_id="identity_service",
                 resource_id="account_91001", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=4, phase=Phase.REMEDIATION, system_id="identity_service",
                 resource_id="account_91002", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=5, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_91001", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
            Step(step_no=6, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_91002", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id="account_91001", system_id="identity_service",
                            category="ACCOUNT", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
            PlannedResource(resource_id="account_91002", system_id="identity_service",
                            category="ACCOUNT", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
        ])

    deps.planner.plan = stub
    deps.citations.resolve = lambda *a, **kw: (None, "")
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    # the safe fail-loud outcome: no fabricated finding, contract-invalid
    # placeholder row that resume will retry
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    assert result.error  # flagged for review, not a silent placeholder
    assert any("no FINDING" in e for e in diags.get("failure_reasons", []))
    assert diags.get("manual_review") is True
    # both ungroundable findings are recorded as coverage concerns
    concerns = diags.get("coverage_concerns", [])
    assert any("account_91001" in c for c in concerns)
    assert any("account_91002" in c for c in concerns)


def test_graph_repair_keeps_last_finding_via_timeline_grounding(deps, index, mock_llm):
    """Code review #12: when the resolver cannot re-cite a finding at all,
    repair falls back to the timeline grounding the violation was derived
    from (the state observation). The INCOMPLETE case keeps its only valid
    FINDING instead of looping repair and degrading to the fail-case
    placeholder."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]

    def stub(*a, **kw):
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.FINDING, system_id="identity_service",
                 resource_id="account_005", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=2, phase=Phase.REMEDIATION, system_id="identity_service",
                 resource_id="account_005", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=3, phase=Phase.VERIFICATION, system_id="identity_service",
                 resource_id="account_005", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id="account_005", system_id="identity_service",
                            category="ACCOUNT", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
        ])

    deps.planner.plan = stub

    def fake_resolve(resource_id, system_id, audit_at, allow_mentions=False):
        # No resolver citation in any mode: only the timeline grounding can
        # save this finding.
        return (None, "")

    deps.citations.resolve = fake_resolve
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    # the finding is re-cited from the reconstruction's state observation, so
    # the INCOMPLETE row keeps a valid FINDING and never degrades
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.error is None
    findings = [s for s in result.steps if s.phase == Phase.FINDING]
    assert len(findings) == 1 and findings[0].resource_id == "account_005"
    assert findings[0].evidence_id
    assert any(s.phase == Phase.REMEDIATION and s.resource_id == "account_005"
               for s in result.steps)


def test_graph_repair_recites_finding_from_risk_activity_state(deps, index, mock_llm):
    """Code review #12 / review-3 #1: a flow finding whose state came from a
    risk activity is re-cited from that activity (state_evidence_id), and
    timeline grounding is preferred over the generic resolver: the resolver's
    store_fallback snapshot must not win even though it covers the system."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    act = next(a for a in index.activities
               if a.event_type == "CHECK_DATA_FLOW" and a.resource_id
               and a.event_time <= req.audit_at)
    store_ev = _earliest_eligible_evidence(index, req)

    identity = deps.identity_resolver.resolve(req.email, audit_at=req.audit_at)
    tl = ResourceTimeline(resource_id=act.resource_id, system_id="integration_service",
                          category="DATA_FLOW", state=ResourceState.ACTIVE,
                          state_evidence_id=act.activity_id)
    tl.activities = [act]
    synthetic = ReconstructedCase(identity=identity, audit_at=req.audit_at,
                                  timelines={act.resource_id: tl})
    deps.reconstructor.discover_cluster = lambda *a, **kw: synthetic

    def stub(*a, **kw):
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.FINDING, system_id="integration_service",
                 resource_id=act.resource_id, operation="REPORT_ACTIVE_DATA_FLOW",
                 state="ACTIVE", evidence_id=""),
            Step(step_no=2, phase=Phase.REMEDIATION, system_id="integration_service",
                 resource_id=act.resource_id, operation="DISABLE_DATA_FLOW",
                 state="DISABLED", evidence_id=""),
            Step(step_no=3, phase=Phase.VERIFICATION, system_id="integration_service",
                 resource_id=act.resource_id, operation="VERIFY_DATA_FLOW_DISABLED",
                 state="DISABLED", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id=act.resource_id, system_id="integration_service",
                            category="DATA_FLOW", state=ResourceState.ACTIVE,
                            violated=True, verify_op="VERIFY_DATA_FLOW_DISABLED",
                            evidence_id=""),
        ])

    deps.planner.plan = stub

    def fake_resolve(resource_id, system_id, audit_at, allow_mentions=False):
        # The generic resolver would cite a store snapshot covering the system;
        # the timeline's risk activity must be preferred over it.
        return (store_ev, "store_fallback")

    deps.citations.resolve = fake_resolve
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.error is None
    findings = [s for s in result.steps if s.phase == Phase.FINDING]
    assert len(findings) == 1
    # re-cited from the activity that established the violation, not the
    # weaker store snapshot the resolver would have returned first
    assert findings[0].evidence_id == act.activity_id


def test_graph_repair_recites_vision_grounded_finding_from_mentions(deps, index, mock_llm,
                                                                    monkeypatch):
    """Code review #18 / review-3 #1: a finding whose only grounding is a
    request-local vision mention is re-cited from the timeline's mentions when
    it needs repair — the shared resolver never sees scoped observations, so
    the mention path is the only way to recover the citation."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    mock_llm.config.vision_model = "vision-model"
    vision_text = ("search index inspector console: entry search_9001 for "
                   "leila.haddad@yahoo.com is still present in the live index. "
                   "ZZVISIONMARKER")
    monkeypatch.setattr("src.agents.investigator.vision_extract_text",
                        lambda *a, **kw: vision_text)

    calls = {"n": 0}

    def structured_fn(node, schema, user_prompt):
        if node != "investigate":
            return None
        calls["n"] += 1
        if calls["n"] == 1:
            return schema(authorizes_deletion=True, status="INCOMPLETE",
                          status_rationale="need vision", resource_judgements=[],
                          coverage_concerns=[],
                          evidence_requests=[EvidenceRequest(
                              tool="extract_image_vision", argument="evidence_09")])
        return schema(authorizes_deletion=True, status="INCOMPLETE",
                      status_rationale="vision grounded", resource_judgements=[],
                      coverage_concerns=[], evidence_requests=[])

    mock_llm.structured_fn = structured_fn

    def stub(*a, **kw):
        return Plan(status="INCOMPLETE", steps=[
            Step(step_no=1, phase=Phase.FINDING, system_id="search_service",
                 resource_id="search_9001", operation="REPORT_REMAINING_RECORD",
                 state="PRESENT", evidence_id=""),
            Step(step_no=2, phase=Phase.REMEDIATION, system_id="search_service",
                 resource_id="search_9001", operation="DELETE_RECORD",
                 state="ABSENT", evidence_id=""),
            Step(step_no=3, phase=Phase.VERIFICATION, system_id="search_service",
                 resource_id="search_9001", operation="VERIFY_RECORD_ABSENT",
                 state="ABSENT", evidence_id=""),
        ], resources=[
            PlannedResource(resource_id="search_9001", system_id="search_service",
                            category="SEARCH_INDEX_ENTRY", state=ResourceState.PRESENT,
                            violated=True, verify_op="VERIFY_RECORD_ABSENT",
                            evidence_id=""),
        ])

    deps.planner.plan = stub

    def fake_resolve(resource_id, system_id, audit_at, allow_mentions=False):
        # search_9001 exists only in the request-local vision extraction: the
        # shared resolver has no citation for it in any mode.
        return (None, "")

    deps.citations.resolve = fake_resolve
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.error is None
    findings = [s for s in result.steps if s.phase == Phase.FINDING]
    assert len(findings) == 1 and findings[0].resource_id == "search_9001"
    # re-cited from the scoped vision mention on the timeline, not dropped
    assert findings[0].evidence_id == "evidence_09"


def test_graph_vision_extraction_is_request_local(deps, index, mock_llm, monkeypatch):
    """Code review #18 at graph level: a vision extraction is request-local.
    The requesting case's cluster is rebuilt over the scoped view, so the
    vision-grounded resource reaches the planner and its finding cites the
    vision file — while the shared index stays free of VISION observations and
    a later case's dossier never sees the extracted text."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    mock_llm.config.vision_model = "vision-model"
    vision_text = ("search index inspector console: entry search_9001 for "
                   "leila.haddad@yahoo.com is still present in the live index. "
                   "ZZVISIONMARKER")
    monkeypatch.setattr("src.agents.investigator.vision_extract_text",
                        lambda *a, **kw: vision_text)

    calls = {"n": 0}

    def structured_fn(node, schema, user_prompt):
        if node != "investigate":
            return None
        calls["n"] += 1
        if calls["n"] == 1:
            return schema(authorizes_deletion=True, status="INCOMPLETE",
                          status_rationale="need vision", resource_judgements=[],
                          coverage_concerns=[],
                          evidence_requests=[EvidenceRequest(
                              tool="extract_image_vision", argument="evidence_09")])
        return schema(authorizes_deletion=True, status="INCOMPLETE",
                      status_rationale="vision grounded",
                      resource_judgements=[ResourceJudgement(
                          resource_id="search_9001", state="PRESENT",
                          evidence_id="evidence_09",
                          rationale="search index entry visible in evidence_09")],
                      coverage_concerns=[], evidence_requests=[])

    mock_llm.structured_fn = structured_fn
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)

    # the tool ran, and its extraction stayed request-local: the shared index
    # never receives a VISION observation
    assert any("extract_image_vision" in t
               for t in diags.get("investigator_tools", []))
    assert not any(o.extractor == Extractor.VISION for o in index.observations)

    # the requesting case's planner cited the vision-grounded evidence: the
    # scoped-view rebuild surfaced search_9001 and the mention upgrade was
    # grounded on the vision file (evidence_09, captured before audit_at)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.error is None
    assert any(s.phase == Phase.FINDING and s.resource_id == "search_9001"
               and s.evidence_id == "evidence_09" for s in result.steps)

    # cross-case isolation: a later case's dossier is built from the shared
    # index and must not contain the earlier case's extracted text
    prompts: list[str] = []

    def capture(node, schema, user_prompt):
        prompts.append((node, user_prompt))
        return None

    mock_llm.structured_fn = capture
    mock_llm.classify_fn = lambda prompt: Classification(
        authorizes_deletion=True, request_type="delete_account", rationale="mock")
    other = [r for r in index.load_requests("sample_deletion_requests.csv")
             if r.case_id == "case_01"][0]
    run_case(graph, deps, other)
    investigate_prompts = [p for node, p in prompts if node == "investigate"]
    assert investigate_prompts
    assert not any("ZZVISIONMARKER" in p or "search_9001" in p
                   for p in investigate_prompts)


def test_graph_vision_observations_persist_across_reinvestigate(deps, index, mock_llm,
                                                                monkeypatch):
    """Code review review-3 #2: a case sent back to investigate (COMPLETE
    without verification steps) must not lose the first pass's request-local
    vision observations. The second pass's scoped view is seeded with them, so
    its tools still see the extracted text and the reconstruction keeps the
    vision-only resources instead of restarting from identity alone."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    mock_llm.config.vision_model = "vision-model"
    vision_text = ("search index inspector console: entry search_9001 for "
                   "leila.haddad@yahoo.com is still present in the live index. "
                   "ZZVISIONMARKER")
    monkeypatch.setattr("src.agents.investigator.vision_extract_text",
                        lambda *a, **kw: vision_text)

    calls = {"n": 0}

    def structured_fn(node, schema, user_prompt):
        if node != "investigate":
            return None
        calls["n"] += 1
        if calls["n"] == 1:
            # first pass: request the vision extraction, then judge COMPLETE
            return schema(authorizes_deletion=True, status="INCOMPLETE",
                          status_rationale="need vision", resource_judgements=[],
                          coverage_concerns=[],
                          evidence_requests=[EvidenceRequest(
                              tool="extract_image_vision", argument="evidence_09")])
        # every later round judges COMPLETE with no further requests
        return schema(authorizes_deletion=True, status="COMPLETE",
                      status_rationale="compliant", resource_judgements=[],
                      coverage_concerns=[], evidence_requests=[])

    mock_llm.structured_fn = structured_fn

    # an empty COMPLETE plan fails validation ("COMPLETE case has no steps")
    # and routes the case back to investigate exactly once
    deps.planner.plan = lambda *a, **kw: Plan(status="COMPLETE", steps=[],
                                              resources=[])

    views_seen = []
    orig_investigate = deps.investigator.investigate

    def spy_investigate(*args, **kwargs):
        judgement, tool_log, view = orig_investigate(*args, **kwargs)
        views_seen.append(view)
        return judgement, tool_log, view

    monkeypatch.setattr(deps.investigator, "investigate", spy_investigate)

    graph = build_graph(deps)
    run_case(graph, deps, req)

    # the case was reinvestigated once after the COMPLETE-without-verification
    # validation failure
    assert len(views_seen) == 2
    first, second = views_seen
    # first pass: the vision extraction landed in the request-local view
    assert [o.evidence_id for o in first.extra] == ["evidence_09"]
    # second pass: the view was seeded with the first pass's observations, so
    # its tools still see the extracted text (pre-fix: an empty view)
    assert [o.evidence_id for o in second.extra] == ["evidence_09"]
    assert second.search("ZZVISIONMARKER", before=req.audit_at)
    assert "ZZVISIONMARKER" in second.text_excerpt("evidence_09",
                                                   before=req.audit_at)


def test_graph_fail_case_unknown_applicability_emits_flagged_placeholder(deps, index, mock_llm):
    """When both the classifier and the investigator fail, authorizes_deletion is
    None: a deterministic deletion row could be wrong for a request that is really
    an access, correction, or opt-out, so fail_case must not fabricate one. The
    failure is transient (provider outage / rate limit), so the placeholder carries
    error and resume retries it instead of skipping it permanently."""
    mock_llm.raise_on = {"classify_request", "investigate"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    # no deletion row is fabricated while applicability is unknown
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    assert diags.get("fallback") is None
    # the transient LLM failure is flagged so resume retries it
    assert result.error
    reasons = diags.get("failure_reasons", [])
    assert any("classification_failed" in e for e in reasons)
    assert any("investigation_failed" in e for e in reasons)
    assert diags.get("manual_review") is True


def test_graph_transient_failures_with_unresolved_identity_are_retried(deps, index, mock_llm):
    """Classification failed + identity unresolved + investigation failed: the
    placeholder row is contract-invalid (INCOMPLETE with no steps), so it always
    carries an error and resume retries it. A re-run could still settle
    applicability (e.g. NOT_APPLICABLE for a non-deletion request)."""
    mock_llm.raise_on = {"classify_request", "investigate"}
    req = _unresolvable_request("case_transient_unres",
                                "Please delete my account and all my personal data.")
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert result.steps == []
    # applicability unknown: no deletion row is fabricated
    assert diags.get("fallback") is None
    # transient failures + unresolved subject must not be treated as permanent
    assert result.error
    reasons = diags.get("failure_reasons", [])
    assert any("classification_failed" in e for e in reasons)
    assert any("identity_unresolved" in e for e in reasons)
    assert any("investigation_failed" in e for e in reasons)
    assert diags.get("manual_review") is True


def test_batch_runner_resume_and_isolation(deps, index, mock_llm, tmp_path):
    results_file = tmp_path / "results.jsonl"
    diag_file = tmp_path / "diag.jsonl"
    runner = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                         results_path=results_file)
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_01", "case_05")]
    # first run
    results = runner.run(reqs, workers=1, resume=False)
    assert len(results) == 2
    assert results_file.exists()
    first_run_lines = len(results_file.read_text().splitlines())
    # second run with resume -> everything skipped
    runner2 = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                          results_path=results_file)
    results2 = runner2.run(reqs, workers=1, resume=True)
    assert len(results2) == 2
    assert len(results_file.read_text().splitlines()) == first_run_lines
    runner.close()
    runner2.close()


def test_batch_runner_nonfatal_error_not_retried_on_resume(deps, index, mock_llm, tmp_path):
    """A case whose LLM call failed but still produced a contract-valid row must
    keep error=None: resume must not re-run it and burn LLM calls again. Only
    invalid/missing rows (error set) are retried."""
    results_file = tmp_path / "results.jsonl"
    diag_file = tmp_path / "d.jsonl"
    mock_llm.raise_on = {"investigate"}
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id == "case_05"]
    runner = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                         results_path=results_file)
    results = runner.run(reqs, workers=1, resume=False)
    assert results[0].error is None
    calls_after_first = len(mock_llm.calls)
    diag = json.loads(diag_file.read_text().splitlines()[0])
    assert any("investigation_failed" in e
               for e in diag["diagnostics"].get("nonfatal_errors", []))
    runner.close()

    runner2 = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                          results_path=results_file)
    results2 = runner2.run(reqs, workers=1, resume=True)
    assert {r.case_id for r in results2} == {"case_05"}
    # resumed from the persisted row: zero additional LLM calls
    assert len(mock_llm.calls) == calls_after_first
    assert len(results_file.read_text().splitlines()) == 1
    runner2.close()


def test_batch_runner_deterministic_failure_retried_on_resume(deps, index, mock_llm, tmp_path):
    """A case that deterministically cannot produce a valid row emits a
    contract-invalid placeholder (INCOMPLETE with no steps). It is persisted with
    an error flag so resume re-runs it instead of treating the invalid row as a
    complete determination."""
    results_file = tmp_path / "results.jsonl"
    diag_file = tmp_path / "d.jsonl"

    def boom(*a, **kw):
        raise RuntimeError("simulated reconstructor failure")

    deps.reconstructor.discover_cluster = boom
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id == "case_05"]
    runner = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                         results_path=results_file)
    results = runner.run(reqs, workers=1, resume=False)
    assert results[0].error  # contract-invalid placeholder is flagged
    assert results[0].steps == []
    runner.close()

    runner2 = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                          results_path=results_file)
    results2 = runner2.run(reqs, workers=1, resume=True)
    assert {r.case_id for r in results2} == {"case_05"}
    # the flagged case was re-run, so a second result row was appended
    assert len(results_file.read_text().splitlines()) == 2
    assert results2[0].error
    runner2.close()


def test_batch_runner_transient_failure_retried_on_resume(deps, index, mock_llm, tmp_path):
    """A transient LLM failure (provider outage / rate limit) is flagged with
    error, so resume re-runs the case instead of permanently skipping it - the
    mirror of the deterministic-failure test, where error=None keeps the row."""
    results_file = tmp_path / "results.jsonl"
    diag_file = tmp_path / "d.jsonl"
    mock_llm.raise_on = {"classify_request", "investigate"}
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id == "case_05"]
    runner = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                         results_path=results_file)
    results = runner.run(reqs, workers=1, resume=False)
    assert results[0].error  # transient failure is flagged for retry
    runner.close()

    runner2 = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                          results_path=results_file)
    results2 = runner2.run(reqs, workers=1, resume=True)
    assert {r.case_id for r in results2} == {"case_05"}
    # the errored case was re-run, so a second result row was appended
    assert len(results_file.read_text().splitlines()) == 2
    assert results2[0].error
    runner2.close()


def test_batch_runner_force_rerun_keeps_full_set(deps, index, mock_llm, tmp_path):
    """A targeted --force rerun must return the full known set, not just the rerun."""
    results_file = tmp_path / "results.jsonl"
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_01", "case_05")]
    runner = BatchRunner(deps, mock_llm.ledger,
                         diagnostics_path=tmp_path / "d.jsonl",
                         results_path=results_file)
    first = runner.run(reqs, workers=1, resume=False)
    assert {r.case_id for r in first} == {"case_01", "case_05"}
    lines_after_first = len(results_file.read_text().splitlines())

    runner2 = BatchRunner(deps, mock_llm.ledger,
                          diagnostics_path=tmp_path / "d.jsonl",
                          results_path=results_file)
    forced = runner2.run(reqs, case_ids={"case_01"}, workers=1, resume=True, force=True)
    # full known set is preserved so output.csv is never clobbered by a subset
    assert {r.case_id for r in forced} == {"case_01", "case_05"}
    # the forced case was re-run and appended (last-wins on reload)
    assert len(results_file.read_text().splitlines()) == lines_after_first + 1
    runner.close()
    runner2.close()


def test_batch_runner_resume_excludes_stale_case_ids(deps, index, mock_llm, tmp_path):
    """Stale rows in the results JSONL whose case_id is not in the request file
    being processed must not leak into the returned set (code review #17). The
    output must hold exactly one row per requested case."""
    results_file = tmp_path / "results.jsonl"
    # Seed the JSONL with a stale row from a different dataset plus a valid row.
    stale = CaseResult(case_id="case_999", deletion_status=DeletionStatus.COMPLETE,
                       steps=[], error=None)
    valid = CaseResult(case_id="case_05", deletion_status=DeletionStatus.INCOMPLETE,
                       steps=[], error=None)
    results_file.write_text(
        stale.model_dump_json() + "\n" + valid.model_dump_json() + "\n",
        encoding="utf-8")
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id == "case_05"]
    runner = BatchRunner(deps, mock_llm.ledger,
                         diagnostics_path=tmp_path / "d.jsonl",
                         results_path=results_file)
    results = runner.run(reqs, workers=1, resume=True)
    # case_05 is resumed from the JSONL; the stale case_999 is excluded because
    # it is not in the request file being processed.
    assert {r.case_id for r in results} == {"case_05"}
    runner.close()


def test_batch_runner_case_isolation(deps, index, mock_llm, tmp_path):
    """A crashing case must not stop the batch."""
    calls = {"n": 0}
    orig = deps.investigator.investigate

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash")
        return orig(*a, **kw)

    deps.investigator.investigate = flaky
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_01", "case_05")]
    runner = BatchRunner(deps, mock_llm.ledger,
                         diagnostics_path=tmp_path / "d.jsonl",
                         results_path=tmp_path / "r.jsonl")
    results = runner.run(reqs, workers=1, resume=False)
    by_id = {r.case_id: r for r in results}
    assert len(by_id) == 2
    crashed = [r for r in results if r.error]
    ok = [r for r in results if not r.error]
    assert len(crashed) == 1 and len(ok) == 1
    runner.close()
    deps.investigator.investigate = orig


def test_batch_parallel_vision_extractions_stay_case_isolated(deps, index, mock_llm,
                                                              monkeypatch, tmp_path):
    """Test coverage note (a): BatchRunner with workers > 1 runs cases
    concurrently, and vision extractions must stay request-local. Each case's
    scoped view sees only its own extraction, the shared index never receives a
    VISION observation, and one case's extracted text never appears in another
    case's investigate prompts. A barrier forces both cases to be in flight at
    the same time, so the two vision extractions genuinely overlap instead of
    running back-to-back."""
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_05", "case_06")]
    mock_llm.config.vision_model = "vision-model"

    # Distinct per-case vision text: if request-locality breaks, the markers
    # cross into the other case's prompts.
    vision_texts = {
        "case_05": ("search index inspector console: entry search_9001 for "
                    "leila.haddad@yahoo.com is still present in the live index. "
                    "ZZPARALLEL_A"),
        "case_06": ("account admin console screenshot: profile view for "
                    "jonas.berg@outlook.com. ZZPARALLEL_B"),
    }

    def fake_vision(path, client, cfg, *, case_id, node, agent, **kw):
        return vision_texts[case_id]

    monkeypatch.setattr("src.agents.investigator.vision_extract_text", fake_vision)

    mock_llm.classify_fn = lambda prompt: Classification(
        authorizes_deletion=True, request_type="delete_account", rationale="mock")

    lock = threading.Lock()
    calls = {"case_05": 0, "case_06": 0}
    prompts_by_case = {"case_05": [], "case_06": []}
    # Force both cases to reach the investigate node simultaneously: the second
    # case waits here until the first arrives, so the two vision extractions
    # genuinely overlap (workers > 1).
    barrier = threading.Barrier(2, timeout=30)

    def structured_fn(node, schema, user_prompt):
        if node != "investigate":
            return None
        case_id = re.search(r"^case_id: (\S+)", user_prompt, re.MULTILINE).group(1)
        prompts_by_case[case_id].append(user_prompt)
        with lock:
            calls[case_id] += 1
            n = calls[case_id]
        if n == 1:
            barrier.wait()
            # first pass: request the vision extraction
            return schema(authorizes_deletion=True, status="INCOMPLETE",
                          status_rationale="need vision", resource_judgements=[],
                          coverage_concerns=[],
                          evidence_requests=[EvidenceRequest(
                              tool="extract_image_vision", argument="evidence_09")])
        # second pass: judge on the case-local vision evidence
        if case_id == "case_05":
            return schema(authorizes_deletion=True, status="INCOMPLETE",
                          status_rationale="vision grounded",
                          resource_judgements=[ResourceJudgement(
                              resource_id="search_9001", state="PRESENT",
                              evidence_id="evidence_09",
                              rationale="search index entry visible in evidence_09")],
                          coverage_concerns=[], evidence_requests=[])
        # case_06: the deterministic violation (search_001) grounds the plan
        return schema(authorizes_deletion=True, status="INCOMPLETE",
                      status_rationale="vision grounded", resource_judgements=[],
                      coverage_concerns=[], evidence_requests=[])

    mock_llm.structured_fn = structured_fn

    runner = BatchRunner(deps, mock_llm.ledger,
                         diagnostics_path=tmp_path / "d.jsonl",
                         results_path=tmp_path / "r.jsonl")
    results = runner.run(reqs, workers=2, resume=False)
    runner.close()

    by_id = {r.case_id: r for r in results}
    assert set(by_id) == {"case_05", "case_06"}
    assert all(r.error is None for r in results)

    # the shared index never receives a VISION observation
    assert not any(o.extractor == Extractor.VISION for o in index.observations)

    # positive control: each case's own extraction reached its own prompts
    assert any("ZZPARALLEL_A" in p for p in prompts_by_case["case_05"])
    assert any("ZZPARALLEL_B" in p for p in prompts_by_case["case_06"])

    # isolation: neither case's prompts ever contain the other's extraction
    assert not any("ZZPARALLEL_B" in p for p in prompts_by_case["case_05"])
    assert not any("ZZPARALLEL_A" in p for p in prompts_by_case["case_06"])

    # the vision-grounded path still worked end-to-end under concurrency
    assert by_id["case_05"].deletion_status == DeletionStatus.INCOMPLETE
    assert any(s.phase == Phase.FINDING and s.resource_id == "search_9001"
               and s.evidence_id == "evidence_09" for s in by_id["case_05"].steps)
    # case_06's deterministic violation survived the concurrent run too
    assert by_id["case_06"].deletion_status == DeletionStatus.INCOMPLETE
    assert any(s.phase == Phase.FINDING and s.resource_id == "search_001"
               for s in by_id["case_06"].steps)
