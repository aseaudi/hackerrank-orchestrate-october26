"""Deterministic step planner.

Merges LLM judgements with the policy engine, applies safety gates (never allow a
false COMPLETE over evidenced violations), generates findings/remediation/verification
steps, orders them per the contract, and numbers them consecutively.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..agents.investigator import InvestigationJudgement
from ..models import (DeletionRequest, FINDING_OP_ORDER, FINDING_OPERATIONS, Phase,
                      REMEDIATION_OP_ORDER, REMEDIATION_OPERATIONS, Step,
                      VERIFICATION_OP_ORDER, VERIFICATION_OPERATIONS, ResourceState,
                      ResolvedIdentity)
from ..policies.engine import Evaluation, PolicyEngine, Violation

TREATMENT_OPS = {
    "DELETE": ("REPORT_REMAINING_RECORD", "DELETE_RECORD", "VERIFY_RECORD_ABSENT"),
    "REDACT": ("REPORT_EXPOSED_PII", "REDACT_RECORD", "VERIFY_RECORD_REDACTED"),
    "ANONYMIZE": ("REPORT_EXPOSED_PII", "ANONYMIZE_RECORD", "VERIFY_RECORD_ANONYMIZED"),
    "DISABLE": ("REPORT_ACTIVE_DATA_FLOW", "DISABLE_DATA_FLOW", "VERIFY_DATA_FLOW_DISABLED"),
    "BLOCK": ("REPORT_RESTORE_RISK", "BLOCK_RESTORE", "VERIFY_RESTORE_BLOCKED"),
}
from ..planning.citations import CitationResolver
from ..temporal.reconstructor import ReconstructedCase, ResourceTimeline

FINDING_STATE = {op: st for op, st in FINDING_OPERATIONS.items()}
REMEDIATION_STATE = {op: st for op, st in REMEDIATION_OPERATIONS.items()}
VERIFICATION_STATE = {op: st for op, st in VERIFICATION_OPERATIONS.items()}

VERIFY_OP_FOR_STATE = {
    ResourceState.ABSENT: "VERIFY_RECORD_ABSENT",
    ResourceState.PRESENT: "VERIFY_RECORD_PRESENT",
    ResourceState.REDACTED: "VERIFY_RECORD_REDACTED",
    ResourceState.ANONYMIZED: "VERIFY_RECORD_ANONYMIZED",
    ResourceState.DISABLED: "VERIFY_DATA_FLOW_DISABLED",
    ResourceState.BLOCKED: "VERIFY_RESTORE_BLOCKED",
}

REMEDIATION_TO_VERIFY = {
    "DELETE_RECORD": "VERIFY_RECORD_ABSENT",
    "REDACT_RECORD": "VERIFY_RECORD_REDACTED",
    "ANONYMIZE_RECORD": "VERIFY_RECORD_ANONYMIZED",
    "DISABLE_DATA_FLOW": "VERIFY_DATA_FLOW_DISABLED",
    "BLOCK_RESTORE": "VERIFY_RESTORE_BLOCKED",
}


@dataclass
class PlannedResource:
    resource_id: str
    system_id: str
    category: str
    state: ResourceState
    violated: bool
    violation: Optional[Violation] = None
    verify_op: Optional[str] = None
    evidence_id: str = ""
    rationale: str = ""
    state_source: str = "deterministic"   # deterministic | llm


@dataclass
class Plan:
    status: str
    steps: list[Step] = field(default_factory=list)
    resources: list[PlannedResource] = field(default_factory=list)
    discrepancies: list[str] = field(default_factory=list)
    coverage_concerns: list[str] = field(default_factory=list)


class StepPlanner:
    def __init__(self, engine: PolicyEngine, citations: CitationResolver):
        self.engine = engine
        self.citations = citations

    def plan(self, req: DeletionRequest, identity: ResolvedIdentity,
             rec: ReconstructedCase, evaluations: dict[str, Evaluation],
             judgement: Optional[InvestigationJudgement]) -> Plan:
        discrepancies: list[str] = []
        concerns: list[str] = list(judgement.coverage_concerns) if judgement else []

        if judgement is not None and judgement.status == "NOT_APPLICABLE":
            pass  # handled by caller; planner only runs for deletion cases

        planned: dict[str, PlannedResource] = {}
        judgements_by_rid = {j.resource_id: j for j in (judgement.resource_judgements if judgement else [])}

        for rid, tl in rec.timelines.items():
            ev = evaluations.get(rid)
            det_state = tl.state
            det_violation = ev.violation if ev else None
            det_verify = ev.verify_op if ev else None

            j = judgements_by_rid.get(rid)
            state = det_state
            state_source = "deterministic"
            violated = det_violation is not None
            violation = det_violation
            verify_op = det_verify
            if j is not None:
                try:
                    j_state = ResourceState(j.state)
                except ValueError:
                    j_state = det_state
                    discrepancies.append(f"{rid}: LLM returned invalid state {j.state!r}; kept deterministic")
                if j_state != det_state:
                    discrepancies.append(
                        f"{rid}: LLM state {j_state.value} differs from deterministic {det_state.value}")
                    state = j_state
                    state_source = "llm"
                    # re-evaluate policy under the corrected state
                    new_ev = self.engine.evaluate(rid, tl.system_id, tl.category, state,
                                                  tl.exposed_fields,
                                                  treatment_hint=tl.treatment_hint)
                    violation = new_ev.violation
                    verify_op = new_ev.verify_op
                    violated = violation is not None
                elif bool(j.violated) != violated:
                    discrepancies.append(
                        f"{rid}: LLM violated={j.violated} differs from deterministic {violated}")
                    if j.violated and not violated:
                        # trust the LLM's stricter reading only if it also flags a concern
                        concerns.append(f"{rid}: LLM flagged violation without deterministic basis")
                    violated = j.violated if j.violated else violated
                    if violated and violation is None:
                        violation = Violation(
                            resource_id=rid, system_id=tl.system_id, category=tl.category,
                            finding_op="REPORT_REMAINING_RECORD", remediation_op="DELETE_RECORD",
                            verify_op="VERIFY_RECORD_ABSENT",
                            rationale="LLM-judged violation")

            # safety gate: a PRESENT/ACTIVE record under a destructive requirement can
            # never be compliant, regardless of LLM output
            if violation is None and state in (ResourceState.PRESENT, ResourceState.ACTIVE):
                req_action = (ev.required_action if ev else "")
                if req_action in ("DELETE", "ANONYMIZE", "REDACT", "DISABLE") or \
                        (tl.category == "BACKUP_ARCHIVE" and state == ResourceState.ACTIVE):
                    new_ev = self.engine.evaluate(rid, tl.system_id, tl.category, state,
                                                  tl.exposed_fields,
                                                  treatment_hint=tl.treatment_hint)
                    if new_ev.violation is not None:
                        discrepancies.append(
                            f"{rid}: safety gate re-instated violation over LLM judgement")
                        violation = new_ev.violation
                        violated = True

            # investigator treatment override: when the investigator judges a
            # violation, its treatment class (e.g. attachment vs conversation)
            # selects the finding/remediation/verification operation triple
            if violated and j is not None:
                t = (j.treatment or "").upper()
                if t in TREATMENT_OPS:
                    finding, remediation, verify = TREATMENT_OPS[t]
                    base = violation.rationale if violation else "investigator-judged violation"
                    violation = Violation(
                        resource_id=rid, system_id=tl.system_id, category=tl.category,
                        finding_op=finding, remediation_op=remediation, verify_op=verify,
                        exposed_fields=tl.exposed_fields,
                        rationale=f"{base} [treatment per investigator: {t}]")
                    verify_op = verify

            evidence_id, _how = self.citations.resolve(rid, tl.system_id, req.audit_at)
            if not evidence_id:
                evidence_id = self.citations.resolve_activity_fallback(
                    rid, req.audit_at) or ""
            planned[rid] = PlannedResource(
                resource_id=rid, system_id=tl.system_id, category=tl.category,
                state=state, violated=violated, violation=violation, verify_op=verify_op,
                evidence_id=evidence_id or "", rationale=(j.rationale if j else ""),
                state_source=state_source)

        # ---- status determination with deterministic gate
        llm_status = judgement.status if judgement else "INCOMPLETE"
        if llm_status not in ("COMPLETE", "INCOMPLETE"):
            llm_status = "INCOMPLETE"
        violations = [p for p in planned.values() if p.violated]
        if violations:
            status = "INCOMPLETE"
            if llm_status == "COMPLETE":
                discrepancies.append(
                    "LLM said COMPLETE but evidenced violations exist; forced INCOMPLETE")
        else:
            # No violations: respect the LLM's contextual status, but an INCOMPLETE
            # call needs a concrete basis (concerns about this user's evidence);
            # otherwise fall back to COMPLETE with a recorded discrepancy.
            status = llm_status
            if status == "INCOMPLETE" and not concerns and judgement is not None \
                    and judgement.resource_judgements:
                all_compliant = all(
                    (not j.violated) for j in judgement.resource_judgements)
                if all_compliant:
                    discrepancies.append(
                        "LLM said INCOMPLETE without violations or concerns; using COMPLETE")
                    status = "COMPLETE"
            if status == "COMPLETE":
                unknowns = [p.resource_id for p in planned.values()
                            if p.state == ResourceState.UNKNOWN]
                if unknowns:
                    concerns.append(
                        f"COMPLETE asserted with unresolved states: {unknowns}")

        # ---- step generation
        steps: list[Step] = []
        if status == "NOT_APPLICABLE":
            return Plan(status=status, steps=[], resources=list(planned.values()),
                        discrepancies=discrepancies, coverage_concerns=concerns)

        findings: list[tuple] = []
        remediations: list[tuple] = []
        verifications: list[tuple] = []

        for p in planned.values():
            if status == "INCOMPLETE" and p.violated and p.violation is not None:
                v = p.violation
                findings.append((v.finding_op, p))
                remediations.append((v.remediation_op, p))
            # verification coverage:
            #  COMPLETE -> every clustered resource with a determinate final state
            #  INCOMPLETE -> the whole cluster (account + remediated + retained + compliant)
            verify = None
            if p.violated and p.violation is not None:
                verify = p.violation.verify_op
            elif p.verify_op:
                verify = p.verify_op
            elif p.state in VERIFY_OP_FOR_STATE and status == "COMPLETE":
                verify = VERIFY_OP_FOR_STATE[p.state]
            elif status == "INCOMPLETE" and p.state in VERIFY_OP_FOR_STATE:
                # compliant cluster members still get verified
                verify = VERIFY_OP_FOR_STATE[p.state]
            if verify is not None and p.state != ResourceState.UNKNOWN:
                verifications.append((verify, p))

        for op, p in findings:
            steps.append(self._mk(Phase.FINDING, p.system_id, p.resource_id, op,
                                  FINDING_STATE[op], p.evidence_id))
        for op, p in remediations:
            steps.append(self._mk(Phase.REMEDIATION, p.system_id, p.resource_id, op,
                                  REMEDIATION_STATE[op], ""))
        for op, p in verifications:
            steps.append(self._mk(Phase.VERIFICATION, p.system_id, p.resource_id, op,
                                  VERIFICATION_STATE[op],
                                  p.evidence_id if status == "COMPLETE" else ""))

        # ---- deterministic ordering + numbering
        steps = self._order(steps)
        for i, s in enumerate(steps, start=1):
            s.step_no = i
        return Plan(status=status, steps=steps, resources=list(planned.values()),
                    discrepancies=discrepancies, coverage_concerns=concerns)

    def _mk(self, phase: Phase, system_id: str, resource_id: str, operation: str,
            state: str, evidence_id: str) -> Step:
        return Step(step_no=0, phase=phase, system_id=system_id, resource_id=resource_id,
                    operation=operation, state=state, evidence_id=evidence_id)

    @staticmethod
    def _order(steps: list[Step]) -> list[Step]:
        def key(s: Step):
            if s.phase == Phase.FINDING:
                op_order = FINDING_OP_ORDER.get(s.operation, 99)
            elif s.phase == Phase.REMEDIATION:
                op_order = REMEDIATION_OP_ORDER.get(s.operation, 99)
            else:
                op_order = VERIFICATION_OP_ORDER.get(s.operation, 99)
            return (s.phase.value in ("FINDING", "REMEDIATION", "VERIFICATION"),
                    {"FINDING": 0, "REMEDIATION": 1, "VERIFICATION": 2}[s.phase.value],
                    op_order, s.system_id, s.resource_id)
        return sorted(steps, key=key)