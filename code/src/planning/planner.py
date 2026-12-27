"""Deterministic step planner.

Merges LLM judgements with the policy engine, applies safety gates (never allow a
false COMPLETE over evidenced violations), generates findings/remediation/verification
steps, orders them per the contract, and numbers them consecutively.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re
from typing import Optional

from ..agents.investigator import InvestigationJudgement
from ..models import (DeletionRequest, FINDING_OP_ORDER, FINDING_OPERATIONS, Phase,
                      REMEDIATION_OP_ORDER, REMEDIATION_OPERATIONS, Step,
                      VERIFICATION_OP_ORDER, VERIFICATION_OPERATIONS, ResourceState,
                      ResolvedIdentity)
from ..policies.engine import Evaluation, PolicyEngine, Violation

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
    coverage_gap: bool = False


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

    @staticmethod
    def _coverage_gap(ev: Optional[Evaluation]) -> bool:
        """True when an evaluation is unsatisfied without an actionable
        violation: the required treatment cannot be proven from eligible
        evidence (UNKNOWN record states, indeterminate flow/restore states,
        RETAIN records in a wrong/missing state)."""
        return bool(
            ev and not ev.satisfied
            and (ev.violation is None
                 or (ev.required_action == "RETAIN"
                     and ev.violation.remediation_op == "DELETE_RECORD")))

    @staticmethod
    def _mention_upgrade(tl: ResourceTimeline, identity: ResolvedIdentity,
                         judgement, audit_at: datetime) -> Optional[str]:
        evidence_id = judgement.evidence_id
        if not evidence_id:
            match = re.search(r"\b(evidence_\d+)\b", judgement.rationale or "")
            evidence_id = match.group(1) if match else ""
        if not evidence_id:
            return None
        identifiers = [tl.resource_id, *identity.all_identifiers]
        for mention in tl.mentions:
            if mention.evidence_id != evidence_id or not mention.captured_at \
                    or mention.captured_at > audit_at:
                continue
            text = mention.excerpt + " " + " ".join(str(v) for v in mention.fields.values())
            low = text.lower()
            resource_positions = [m.start() for m in re.finditer(
                re.escape(tl.resource_id.lower()), low)]
            subject_positions = [m.start() for ident in identity.all_identifiers
                                 for m in re.finditer(re.escape(ident.lower()), low)]
            if any(abs(rp - sp) <= 200 for rp in resource_positions for sp in subject_positions):
                return evidence_id
        return None

    def plan(self, req: DeletionRequest, identity: ResolvedIdentity,
             rec: ReconstructedCase, evaluations: dict[str, Evaluation],
             judgement: Optional[InvestigationJudgement]) -> Plan:
        discrepancies: list[str] = []
        concerns: list[str] = list(judgement.coverage_concerns) if judgement else []

        if not identity.user_id:
            return Plan(status="INCOMPLETE", steps=[], resources=[],
                        discrepancies=["identity unresolved; no deletion determination made"],
                        coverage_concerns=["subject identity could not be resolved"])
        if not rec.timelines:
            return Plan(status="INCOMPLETE", steps=[], resources=[],
                        discrepancies=["no eligible evidence resources were grounded"],
                        coverage_concerns=["empty evidence cluster; completion cannot be established"])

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
            state_evidence_override = ""
            violated = det_violation is not None
            violation = det_violation
            verify_op = det_verify
            # Any evaluation that is unsatisfied without an actionable violation
            # is a coverage gap: the required treatment cannot be proven from
            # eligible evidence. This blocks COMPLETE for RETAIN records in a
            # wrong/missing state, DATA_FLOW in PRESENT/BLOCKED state, and any
            # other indeterminate policy outcome.
            coverage_gap = self._coverage_gap(ev)
            if j is not None:
                try:
                    j_state = ResourceState(j.state)
                except ValueError:
                    j_state = det_state
                    discrepancies.append(f"{rid}: LLM returned invalid state {j.state!r}; kept deterministic")
                mention_evidence = None
                if det_state == ResourceState.UNKNOWN and j_state == ResourceState.PRESENT:
                    mention_evidence = self._mention_upgrade(tl, identity, j, req.audit_at)
                if mention_evidence:
                    state = ResourceState.PRESENT
                    state_source = "llm_mention"
                    state_evidence_override = mention_evidence
                    # Re-evaluate with the same condition inputs as the normal
                    # policy pass (latest observation fields + audit_at) so
                    # retention/legal-hold/shared-context conditions keep their
                    # outcome for mention-upgraded resources.
                    ev = self.engine.evaluate(
                        rid, tl.system_id, tl.category, state, tl.exposed_fields,
                        fields=(tl.latest_observation.fields
                                if tl.latest_observation else {}),
                        audit_at=req.audit_at,
                        policy_intent=tl.policy_intent)
                    violation = ev.violation
                    verify_op = ev.verify_op
                    violated = violation is not None
                    # The upgrade establishes the state from eligible mention
                    # evidence, so a prior coverage gap is resolved; recompute
                    # it against the new evaluation (a BACKUP_ARCHIVE upgraded
                    # to PRESENT can still be a gap: restore access remains
                    # unestablished). Without this, a mention-upgraded resource
                    # keeps its stale gap and emits remediation without the
                    # verification step the contract requires.
                    coverage_gap = self._coverage_gap(ev)
                elif j_state != det_state:
                    discrepancies.append(
                        f"{rid}: LLM state {j_state.value} differs from deterministic "
                        f"{det_state.value}; kept deterministic")
                    # The reconstructed state is evidence-derived and is the
                    # authority for policy evaluation. An LLM state must not be
                    # able to turn PRESENT/ACTIVE into ABSENT/DISABLED and evade
                    # the no-false-COMPLETE safety gate.
                if bool(j.violated) != violated:
                    discrepancies.append(
                        f"{rid}: LLM violated={j.violated} differs from deterministic {violated}")
                    if j.violated and not violated:
                        # A judgement cannot create a violation or choose its
                        # remediation. Findings must come from deterministic
                        # policy evaluation and evidence-backed state.
                        concerns.append(f"{rid}: LLM flagged violation without deterministic basis")

            if coverage_gap:
                if ev.required_action == "RETAIN":
                    concerns.append(
                        f"{rid}: retained record state is not established or the record is missing")
                else:
                    concerns.append(
                        f"{rid}: required treatment is not established by eligible evidence")
                # A coverage gap is never permission to delete or otherwise
                # remediate: RETAIN preservation and indeterminate flow/restore
                # states block COMPLETE without authorizing a destructive action.
                violation = None
                violated = False

            # safety gate: a PRESENT/ACTIVE record under a destructive requirement can
            # never be compliant, regardless of LLM output
            if violation is None and state in (ResourceState.PRESENT, ResourceState.ACTIVE):
                req_action = (ev.required_action if ev else "")
                if req_action in ("DELETE", "ANONYMIZE", "REDACT", "DISABLE") or \
                        (tl.category == "BACKUP_ARCHIVE" and state == ResourceState.ACTIVE):
                    new_ev = self.engine.evaluate(rid, tl.system_id, tl.category, state,
                                                  tl.exposed_fields,
                                                  fields=(tl.latest_observation.fields
                                                          if tl.latest_observation else {}),
                                                  audit_at=req.audit_at,
                                                  policy_intent=tl.policy_intent)
                    if new_ev.violation is not None:
                        discrepancies.append(
                            f"{rid}: safety gate re-instated violation over LLM judgement")
                        violation = new_ev.violation
                        violated = True

            if state_evidence_override:
                evidence_id = state_evidence_override
            elif tl.state_evidence_id:
                evidence_id = tl.state_evidence_id
            else:
                if state_source == "llm_mention":
                    evidence_id, _how = self.citations.resolve(
                        rid, tl.system_id, req.audit_at, allow_mentions=True)
                else:
                    evidence_id, _how = self.citations.resolve(rid, tl.system_id, req.audit_at)
            if not evidence_id:
                # Determine the finding operation to filter activity types appropriately.
                # Record-state findings (REPORT_REMAINING_RECORD, REPORT_EXPOSED_PII)
                # require file evidence, not activity claims.
                finding_op = violation.finding_op if (violated and violation) else None
                evidence_id = self.citations.resolve_activity_fallback(
                    rid, req.audit_at, finding_op=finding_op) or ""
            planned[rid] = PlannedResource(
                resource_id=rid, system_id=tl.system_id, category=tl.category,
                state=state, violated=violated, violation=violation, verify_op=verify_op,
                evidence_id=evidence_id or "", rationale=(j.rationale if j else ""),
                state_source=state_source, coverage_gap=coverage_gap)

        # ---- status determination with deterministic gate
        llm_status = judgement.status if judgement else "INCOMPLETE"
        if llm_status not in ("COMPLETE", "INCOMPLETE"):
            llm_status = "INCOMPLETE"
        violations = [p for p in planned.values() if p.violated]
        coverage_gaps = [p for p in planned.values() if p.coverage_gap]
        if violations or coverage_gaps:
            status = "INCOMPLETE"
            if llm_status == "COMPLETE":
                reason = "coverage gaps" if coverage_gaps and not violations \
                    else "evidenced violations"
                discrepancies.append(f"LLM said COMPLETE but {reason} exist; forced INCOMPLETE")
        else:
            # A missing/failed judgement must not decide status when the
            # reconstructed evidence already proves every resource's state.
            # Conversely, unresolved states remain an explicit coverage gap.
            grounded = bool(planned) and all(
                p.state != ResourceState.UNKNOWN and bool(p.evidence_id)
                for p in planned.values())
            if grounded:
                status = "COMPLETE"
                if llm_status != "COMPLETE":
                    discrepancies.append(
                        "deterministic evidence proves compliance; ignored non-COMPLETE LLM status")
            else:
                status = llm_status
                if status == "COMPLETE":
                    # COMPLETE requires every relevant resource to have a
                    # provable state. Unresolved (UNKNOWN) states block
                    # COMPLETE regardless of the LLM's claim or the presence
                    # of other citable resources.
                    unknowns = [p.resource_id for p in planned.values()
                                if p.state == ResourceState.UNKNOWN]
                    if unknowns:
                        status = "INCOMPLETE"
                        discrepancies.append(
                            "LLM said COMPLETE but some resources have unresolved "
                            "states; forced INCOMPLETE")
                        concerns.append(
                            f"COMPLETE blocked: unresolved states: {unknowns}")
                if status == "INCOMPLETE":
                    concerns.append(
                        "no violation was grounded and at least one resource lacks a provable state")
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
                citable = [p for p in planned.values()
                           if p.state != ResourceState.UNKNOWN and p.evidence_id
                           and not p.evidence_id.startswith("activity_")]
                if not citable:
                    # COMPLETE must be provable by at least one evidence-backed
                    # verification. With no citable resource state there is
                    # nothing to prove completion with: downgrade instead of
                    # emitting a COMPLETE the contract validator would reject.
                    status = "INCOMPLETE"
                    discrepancies.append(
                        "LLM said COMPLETE but no resource state is evidence-citable; "
                        "forced INCOMPLETE")
                    concerns.append(
                        "no citable resource state; completion cannot be established")
                else:
                    uncited = [p.resource_id for p in planned.values()
                               if p.state != ResourceState.UNKNOWN and not p.evidence_id]
                    if uncited:
                        concerns.append(
                            f"COMPLETE asserted without citable proof for: {uncited}")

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
            #  COMPLETE -> citable resources with a determinate final state
            #  INCOMPLETE -> the whole cluster (account + remediated + retained + compliant)
            verify = None
            if p.coverage_gap:
                verify = None
            elif p.violated and p.violation is not None:
                verify = p.violation.verify_op
            elif p.verify_op:
                verify = p.verify_op
            elif p.state in VERIFY_OP_FOR_STATE and status == "COMPLETE":
                verify = VERIFY_OP_FOR_STATE[p.state]
            elif status == "INCOMPLETE" and p.state in VERIFY_OP_FOR_STATE:
                # compliant cluster members still get verified
                verify = VERIFY_OP_FOR_STATE[p.state]
            if verify is not None and p.state != ResourceState.UNKNOWN and \
                    (status != "COMPLETE" or p.evidence_id):
                # A COMPLETE plan may only carry evidence-backed verifications;
                # an uncited resource is a recorded concern, never an uncited step.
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
        steps = self.order_steps(steps)
        for i, s in enumerate(steps, start=1):
            s.step_no = i
        return Plan(status=status, steps=steps, resources=list(planned.values()),
                    discrepancies=discrepancies, coverage_concerns=concerns)

    def _mk(self, phase: Phase, system_id: str, resource_id: str, operation: str,
            state: str, evidence_id: str) -> Step:
        return Step(step_no=0, phase=phase, system_id=system_id, resource_id=resource_id,
                    operation=operation, state=state, evidence_id=evidence_id)

    @staticmethod
    def order_steps(steps: list[Step]) -> list[Step]:
        def key(s: Step):
            if s.phase == Phase.FINDING:
                op_order = FINDING_OP_ORDER.get(s.operation, 99)
            elif s.phase == Phase.REMEDIATION:
                op_order = REMEDIATION_OP_ORDER.get(s.operation, 99)
            else:
                op_order = VERIFICATION_OP_ORDER.get(s.operation, 99)
            return ({"FINDING": 0, "REMEDIATION": 1, "VERIFICATION": 2}[s.phase.value],
                    op_order, s.system_id, s.resource_id)
        return sorted(steps, key=key)
