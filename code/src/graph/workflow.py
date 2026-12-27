"""LangGraph workflow: stateful, bounded, per-case investigation graph."""
from __future__ import annotations

import logging
import re
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from ..agents.classifier import classify_request
from ..agents.investigator import InvestigatorAgent, InvestigationJudgement
from ..config import AppConfig
from ..identity.resolver import IdentityResolver
from ..ingestion.index import EvidenceIndex
from ..llm.client import LLMClient, LLMParseError, LLMProviderError
from ..models import (CaseResult, DeletionRequest, DeletionStatus, Phase, Step,
                      ResourceState, VERIFICATION_OPERATIONS)
from ..output.validator import validate_steps, _evidence_ok
from ..policies.engine import PolicyEngine
from ..planning.citations import CitationResolver
from ..planning.planner import StepPlanner, VERIFY_OP_FOR_STATE
from ..temporal.reconstructor import ReconstructedCase, TemporalReconstructor

log = logging.getLogger("ghost.graph")

_MIN_TS = datetime.min.replace(tzinfo=timezone.utc)


def _mention_citations(mentions: list, resource_id: str) -> list:
    """Evidence ids of mentions that reference resource_id, latest capture first.

    A mention only grounds a finding when it actually references the resource
    (structured resource_id or a resource token in its text); artifact-linked
    mentions attached to a timeline as context may not. Used by the repair
    recitation path so mention-only grounding — including request-local vision
    extractions — can recover a finding citation (code review #12, review-3 #1).
    """
    out: list = []
    for ob in sorted(mentions, key=lambda o: o.captured_at or _MIN_TS, reverse=True):
        blob = ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())
        if ob.resource_id == resource_id or resource_id in blob:
            out.append(ob.evidence_id)
    return out


class CaseGraphState(TypedDict, total=False):
    request: DeletionRequest
    identity: Any
    classification: Any
    authorizes_deletion: Optional[bool]
    rec: Any
    evaluations: dict
    judgement: Optional[InvestigationJudgement]
    plan: Any
    status: str
    steps: list
    errors: list
    diagnostics: dict
    retry_count: int
    result: Any
    # Request-local vision observations accumulated across investigation
    # passes of this case (code review review-3 #2): a reinvestigation seeds
    # its scoped view with them instead of starting from an empty view.
    vision_observations: list


class WorkflowDeps:
    def __init__(self, index: EvidenceIndex, client: LLMClient, config: AppConfig):
        self.index = index
        self.client = client
        self.config = config
        self.engine = PolicyEngine(index.load_rules())
        self.citations = CitationResolver(index)
        self.planner = StepPlanner(self.engine, self.citations)
        self.reconstructor = TemporalReconstructor(index)
        self.investigator = InvestigatorAgent(client, index, self.engine)
        # resolve() is lock-guarded, so one resolver is safely shared
        # across batch worker threads; building it per case re-indexed every row.
        # Vision observations are request-local (code review #18), so the
        # resolver is never mutated after build.
        self.identity_resolver = IdentityResolver(index)


def evaluate_timelines(engine: PolicyEngine, rec: ReconstructedCase,
                       audit_at) -> dict:
    """Evaluate the deletion policy for every timeline in a reconstructed case.

    The evaluate-all-timelines call is shared by the policy node, the
    investigator's post-vision re-evaluation, and the dry-run smoke test so the
    safety-critical evaluation inputs (fields, audit_at, policy_intent) live in
    exactly one place and cannot drift between call sites (code review #16)."""
    return {
        rid: engine.evaluate(
            rid, tl.system_id, tl.category, tl.state, tl.exposed_fields,
            fields=(tl.latest_observation.fields if tl.latest_observation else {}),
            audit_at=audit_at,
            policy_intent=tl.policy_intent)
        for rid, tl in rec.timelines.items()
    }


def build_graph(deps: WorkflowDeps):
    cfg = deps.config

    def load_case(state: CaseGraphState) -> CaseGraphState:
        return {"errors": [], "diagnostics": {}, "retry_count": 0,
                "vision_observations": []}

    def classify_request_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        try:
            cls = classify_request(deps.client, req, cfg.llm.fast_model, req.case_id)
            return {"classification": cls, "authorizes_deletion": cls.authorizes_deletion}
        except (LLMProviderError, LLMParseError) as exc:
            log.warning("%s: classification failed: %s", req.case_id, exc)
            # fail explicitly: do not fabricate applicability
            return {"errors": state.get("errors", []) + [f"classification_failed: {exc}"],
                    "authorizes_deletion": None}

    def route_after_classify(state: CaseGraphState) -> str:
        if state.get("authorizes_deletion") is False:
            return "finalize_not_applicable"
        # None (classification failed) continues: the investigator re-assesses
        # applicability from the request text; failure is recorded either way.
        return "resolve_identity"

    def resolve_identity_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        identity = deps.identity_resolver.resolve(req.email, audit_at=req.audit_at)
        diags = dict(state.get("diagnostics", {}))
        diags["identity"] = {
            "user_id": identity.user_id, "how": identity.resolution_how,
            "historical_emails": identity.historical_emails,
        }
        if not identity.user_id:
            return {"identity": identity, "diagnostics": diags,
                    "errors": state.get("errors", []) + ["identity_unresolved"]}
        return {"identity": identity, "diagnostics": diags}

    def gather_evidence_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        diags = dict(state.get("diagnostics", {}))
        try:
            rec = deps.reconstructor.discover_cluster(state["identity"], req.audit_at)
        except Exception as exc:
            # A reconstructor failure must not crash the case: record it and fail
            # explicitly for manual review instead of fabricating a cluster.
            log.exception("%s: evidence reconstruction failed", req.case_id)
            return {"errors": state.get("errors", []) + [f"evidence_reconstruction_failed: {exc}"],
                    "diagnostics": diags}
        diags["cluster"] = sorted(rec.timelines.keys())
        diags["expansion_notes"] = rec.expansion_notes
        return {"rec": rec, "diagnostics": diags}

    def route_after_gather(state: CaseGraphState) -> str:
        if any(e.startswith("evidence_reconstruction_failed")
               for e in state.get("errors", [])):
            return "fail_case"
        return "evaluate_policy"

    def route_after_identity(state: CaseGraphState) -> str:
        if state["identity"].user_id:
            return "gather_evidence"
        if state.get("authorizes_deletion") is None:
            # Classification failed and the subject is unresolved: continue with
            # an empty cluster so the investigator can still judge applicability
            # from the request text before the case fails.
            return "gather_evidence"
        return "fail_case"

    def evaluate_policy_node(state: CaseGraphState) -> CaseGraphState:
        rec = state["rec"]
        evaluations = evaluate_timelines(deps.engine, rec, state["request"].audit_at)
        diags = dict(state.get("diagnostics", {}))
        diags["policy"] = {rid: {"category": tl.category, "state": tl.state.value,
                                 "satisfied": ev.satisfied,
                                 "violation": (ev.violation.finding_op if ev.violation else None)}
                           for rid, (tl, ev) in
                           ((rid, (rec.timelines[rid], evaluations[rid]))
                            for rid in rec.timelines)}
        return {"evaluations": evaluations, "diagnostics": diags}

    def investigate_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        update: CaseGraphState = {"errors": state.get("errors", [])}
        try:
            judgement, tool_log, view = deps.investigator.investigate(
                req, state["identity"], state["rec"], state["evaluations"],
                deps.index.load_rules(), cfg.llm.effective_judge_model,
                prior_observations=state.get("vision_observations"))
            diags = dict(state.get("diagnostics", {}))
            diags["investigator_tools"] = tool_log
            diags["llm_status"] = judgement.status
            diags["llm_concerns"] = judgement.coverage_concerns
            update["judgement"] = judgement
            update["diagnostics"] = diags
            if state.get("authorizes_deletion") is None and \
                    judgement.authorizes_deletion is not None:
                update["authorizes_deletion"] = judgement.authorizes_deletion
            # The tool loop may uncover a resource absent from the initial
            # identity cluster. search_evidence results are global, multi-user
            # data, so a named resource is admitted only when the temporal
            # reconstructor can ground it in eligible evidence AND the subject
            # owns it (a subject identifier inside one of its observations, or
            # a LINK activity); never trust an LLM-only ID.
            rec = state["rec"]
            evaluations = dict(state["evaluations"])
            rec_fn = deps.reconstructor
            if view.extra:
                # Persist the case's request-local observations (code review
                # review-3 #2): a later reinvestigation seeds its scoped view
                # with them, so the first pass's vision extractions stay
                # visible to the second pass's tools and reconstruction.
                update["vision_observations"] = list(view.extra)
                # Vision extraction adds grounded MENTION observations to the
                # request-local scoped view (code review #18); rebuild the
                # case's cluster over the view so newly surfaced resource
                # tokens and mention evidence reach the planner, without
                # mutating the shared index for concurrent cases.
                rec_fn = TemporalReconstructor(view)
                rec = rec_fn.discover_cluster(state["identity"], req.audit_at)
                evaluations = evaluate_timelines(deps.engine, rec, req.audit_at)
                update["rec"] = rec
                update["evaluations"] = evaluations
            added = []
            new_timelines = dict(rec.timelines)
            for resource_judgement in judgement.resource_judgements:
                rid = resource_judgement.resource_id
                if rid in new_timelines:
                    continue
                timeline = rec_fn.build_timeline(rid, req.audit_at)
                if timeline is None or not (timeline.observations or timeline.mentions):
                    continue
                if not rec_fn.subject_grounded(
                        rid, timeline, state["identity"], req.audit_at):
                    continue
                new_timelines[rid] = timeline
                evaluations[rid] = deps.engine.evaluate(
                    rid, timeline.system_id, timeline.category, timeline.state,
                    timeline.exposed_fields,
                    fields=(timeline.latest_observation.fields
                            if timeline.latest_observation else {}),
                    audit_at=req.audit_at,
                    policy_intent=timeline.policy_intent)
                added.append(rid)
            if added:
                # Copy-on-write: never mutate the state's ReconstructedCase in
                # place, so reinvestigation cannot silently accumulate additions
                # on an object shared with earlier passes.
                diags["tool_discovered_resources"] = sorted(
                    set(diags.get("tool_discovered_resources", [])) | set(added))
                update["rec"] = replace(rec, timelines=new_timelines,
                                        expansion_notes=list(rec.expansion_notes))
                update["evaluations"] = evaluations
            return update
        except (LLMProviderError, LLMParseError) as exc:
            log.warning("%s: investigation failed: %s", req.case_id, exc)
            update["judgement"] = None
            update["errors"] = update["errors"] + [f"investigation_failed: {exc}"]
            return update

    def route_after_investigate(state: CaseGraphState) -> str:
        if state.get("authorizes_deletion") is False:
            return "finalize_not_applicable"
        if not state["identity"].user_id:
            # Unresolved subject: no grounded steps can be planned; only the
            # applicability check above could have produced NOT_APPLICABLE.
            return "fail_case"
        if state.get("judgement") is None and state.get("authorizes_deletion") is None:
            return "fail_case"
        return "plan_steps"

    def plan_steps_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        plan = deps.planner.plan(req, state["identity"], state["rec"],
                                 state["evaluations"], state.get("judgement"))
        diags = dict(state.get("diagnostics", {}))
        diags["discrepancies"] = plan.discrepancies
        diags["coverage_concerns"] = plan.coverage_concerns
        if plan.status == "INCOMPLETE" and not any(
                step.phase == Phase.FINDING for step in plan.steps):
            diags["manual_review"] = True
            log.error("%s: no grounded finding can be emitted for incomplete plan; "
                      "flagging manual review", req.case_id)
        return {"plan": plan, "status": plan.status, "steps": plan.steps,
                "diagnostics": diags}

    def validate_case_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        steps: list[Step] = state.get("steps", [])
        problems = validate_steps(state["status"], steps, req, deps.index)
        prior_errors = [e for e in state.get("errors", [])
                        if not e.startswith("validation:")]
        if problems:
            return {"errors": prior_errors + [f"validation: {p}" for p in problems],
                    "retry_count": state.get("retry_count", 0) + 1}
        # A successful retry clears stale validation errors so the case can
        # finalize instead of being retried forever because of old diagnostics.
        return {"errors": prior_errors}

    def route_after_validate(state: CaseGraphState) -> str:
        errors = state.get("errors", [])
        validation_errors = [e for e in errors if e.startswith("validation:")]
        # Only a status-shaped validation failure merits another model call:
        # COMPLETE claimed without verification proof. The validator
        # short-circuits an empty step list as "COMPLETE case has no steps";
        # the planner otherwise emits only VERIFICATION steps for COMPLETE, so
        # match both phrasings. Citation, ordering, and empty-finding failures
        # are deterministic and go through the local repair node instead.
        llm_status_failure = any(
            "COMPLETE case has no VERIFICATION" in e
            or "COMPLETE case has no steps" in e
            for e in validation_errors)
        if validation_errors and llm_status_failure and \
                state.get("retry_count", 0) <= 1 and state.get("judgement") is not None:
            return "reinvestigate"
        if validation_errors and state.get("retry_count", 0) <= 2:
            return "repair_case"
        if validation_errors:
            return "fail_case"
        return "finalize"

    def _restate_complete_if_citable(status, steps, plan, req, excluded=frozenset()):
        """Re-state a finding-less INCOMPLETE as COMPLETE over the verifications
        the validator will accept.

        Shared by ``repair_case`` and ``_deterministic_fallback`` so this
        safety-critical completion decision lives in exactly one place (code
        review #16). Returns ``(new_status, new_steps, citable_ids)`` when the
        case can be honestly re-stated, otherwise ``None``.

        ``excluded`` lists resources whose steps were dropped upstream (e.g. an
        uncited finding) and must not be re-admitted as completions.
        """
        if status != "INCOMPLETE" or plan is None:
            return None
        if any(s.phase == Phase.FINDING for s in steps):
            return None
        if any(p.violated for p in plan.resources) or \
                any(p.coverage_gap for p in plan.resources):
            return None
        citable = []
        for p in plan.resources:
            if p.resource_id in excluded or p.violated or p.coverage_gap or \
                    p.state == ResourceState.UNKNOWN:
                continue
            if not p.evidence_id or not _evidence_ok(p.evidence_id, req, deps.index):
                continue
            verify = p.verify_op or VERIFY_OP_FOR_STATE.get(p.state)
            if verify:
                citable.append((verify, p))
        if not citable:
            return None
        new_steps = StepPlanner.order_steps([
            Step(step_no=0, phase=Phase.VERIFICATION, system_id=p.system_id,
                 resource_id=p.resource_id, operation=op,
                 state=VERIFICATION_OPERATIONS[op], evidence_id=p.evidence_id)
            for op, p in citable])
        return "COMPLETE", new_steps, sorted(p.resource_id for _, p in citable)

    def repair_case(state: CaseGraphState) -> CaseGraphState:
        """Repair deterministic output defects without asking the LLM again."""
        req: DeletionRequest = state["request"]
        errors = state.get("errors", [])
        validation_errors = [e for e in errors if e.startswith("validation:")]
        diagnostics = dict(state.get("diagnostics", {}))
        steps = list(state.get("steps", []))
        plan = None

        # Re-run the deterministic planner first. This recomputes status from
        # policy violations and restores the required phase/step sequence.
        if state.get("rec") is not None and state.get("evaluations") is not None:
            plan = deps.planner.plan(req, state["identity"], state["rec"],
                                     state["evaluations"], state.get("judgement"))
            steps = plan.steps
            state_status = plan.status
            diagnostics["repair"] = "recomputed plan from deterministic evaluations"
        else:
            state_status = state.get("status", "INCOMPLETE")

        # An uncited finding cannot be submitted. First attempt to re-resolve a
        # valid citation for the finding; if that fails, drop ONLY the finding
        # step (keeping the resource's remediation and verification, which are
        # future work with empty evidence_id) so the remediation plan for an
        # evidenced violation is not silently omitted from the row.
        bad_finding_resources = set()
        for error in validation_errors:
            match = re.search(r"finding ([^ ]+)", error)
            if match and ("lacks evidence" in error or "invalid/late evidence" in error):
                bad_finding_resources.add(match.group(1))
        rec = state.get("rec")

        def _recite_finding(step) -> str:
            """Re-resolve a valid citation for an uncited/rejected FINDING.

            Tries, in order, the grounding the violation was actually derived
            from before any generic resolver fallback (code review #12 and
            review-3 #1):
              1. the timeline's own state evidence — the risk activity recorded
                 as state_evidence_id, or the state observation the policy was
                 evaluated on;
              2. eligible mentions of the resource, latest capture first:
                 mention-only grounding, which is also where request-local
                 vision extractions live when the cluster was rebuilt over the
                 scoped view;
              3. the shared resolver (structured observations, then
                 mention-eligible files).
            The resolver runs last on purpose: for a timeline whose state came
            from a risk activity it can return a generic store snapshot
            covering the system, which is weaker than the activity that
            established the violation. A grounded violation must keep a
            reportable finding instead of letting the INCOMPLETE row degrade to
            the fail-case placeholder. Returns "" when nothing eligible exists.
            """
            candidates: list = []
            tl = rec.timelines.get(step.resource_id) if rec is not None else None
            if tl is not None:
                candidates.append(tl.state_evidence_id or "")
                if tl.latest_observation is not None:
                    candidates.append(tl.latest_observation.evidence_id)
                candidates.extend(_mention_citations(tl.mentions, step.resource_id))
            ev, _how = deps.citations.resolve(step.resource_id, step.system_id,
                                              req.audit_at)
            candidates.append(ev)
            ev, _how = deps.citations.resolve(step.resource_id, step.system_id,
                                              req.audit_at, allow_mentions=True)
            candidates.append(ev)
            for cand in candidates:
                if cand and _evidence_ok(cand, req, deps.index):
                    return cand
            return ""

        uncited_finding_resources = set()
        if bad_finding_resources:
            for s in steps:
                if s.phase == Phase.FINDING and s.resource_id in bad_finding_resources:
                    new_ev = _recite_finding(s)
                    if new_ev:
                        s.evidence_id = new_ev
                    else:
                        uncited_finding_resources.add(s.resource_id)
            # Drop only the FINDING steps that could not be re-cited; keep the
            # resource's remediation and verification steps so the remediation
            # plan for an evidenced violation is preserved for review.
            steps = [s for s in steps
                     if not (s.phase == Phase.FINDING and
                             s.resource_id in uncited_finding_resources)]
            if uncited_finding_resources:
                diagnostics.setdefault("coverage_concerns", []).extend(
                    f"{rid}: uncited finding dropped; remediation retained; "
                    f"manual review required"
                    for rid in sorted(uncited_finding_resources))
                diagnostics["manual_review"] = True

        # A COMPLETE verification must be evidence-backed. Drop the steps of any
        # resource whose citation the validator rejected; the remaining cited
        # verifications still prove completion. If none remain, the case cannot
        # honestly stay COMPLETE and the normal validation path fails it.
        bad_verification_resources = set()
        for error in validation_errors:
            match = re.search(r"COMPLETE verification ([^ ]+)", error)
            if match and ("lacks evidence" in error or "invalid/late evidence" in error):
                bad_verification_resources.add(match.group(1))
        if bad_verification_resources:
            steps = [s for s in steps if s.resource_id not in bad_verification_resources]
            diagnostics.setdefault("coverage_concerns", []).extend(
                f"{rid}: uncited COMPLETE verification dropped; manual review required"
                for rid in sorted(bad_verification_resources))
            diagnostics["manual_review"] = True

        # A finding-less INCOMPLETE has no contract-valid shape: with no grounded
        # violation there is nothing to report, and dropping an uncited finding
        # can leave the same hole. Re-check in this same pass and, when nothing
        # blocks completion deterministically (no violation, no retention gap),
        # re-state the case as COMPLETE over the verifications the validator will
        # accept; resources without provable state stay out and are recorded for
        # manual review. Otherwise leave the defect for the bounded fail path.
        restated = _restate_complete_if_citable(
            state_status, steps, plan, req,
            excluded=uncited_finding_resources | bad_verification_resources)
        if restated is not None:
            state_status, steps, citable_ids = restated
            diagnostics.setdefault("coverage_concerns", []).append(
                "no grounded finding; re-stated COMPLETE over cited verifications "
                f"for: {citable_ids}")
            diagnostics["manual_review"] = True

        for i, step in enumerate(steps, start=1):
            step.step_no = i
        return {"status": state_status, "steps": steps,
                "errors": [e for e in errors if not e.startswith("validation:")],
                "retry_count": state.get("retry_count", 0) + 1,
                "diagnostics": diagnostics}

    def finalize_node(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        status = state.get("status", "INCOMPLETE")
        steps: list[Step] = state.get("steps", [])
        errors = state.get("errors", [])
        diags = dict(state.get("diagnostics", {}))
        # `error` is reserved for rows that are invalid or missing so resume
        # only re-runs those: a non-fatal LLM failure that still produced a
        # contract-valid row must not cost another run on every resume.
        problems = validate_steps(status, steps, req, deps.index)
        if problems:
            diags["manual_review"] = True
            result = CaseResult(case_id=req.case_id, deletion_status=DeletionStatus(status),
                                steps=steps, error="; ".join(problems))
            return {"result": result, "diagnostics": diags}  # type: ignore[typeddict-item]
        if errors:
            diags["nonfatal_errors"] = errors
        result = CaseResult(case_id=req.case_id, deletion_status=DeletionStatus(status),
                            steps=steps, error=None)
        return {"result": result, "diagnostics": diags}  # type: ignore[typeddict-item]

    def finalize_not_applicable(state: CaseGraphState) -> CaseGraphState:
        req: DeletionRequest = state["request"]
        errors = state.get("errors", [])
        diags = dict(state.get("diagnostics", {}))
        # NOT_APPLICABLE with empty steps is always contract-valid: keep the
        # row error-free and record any non-fatal failures for audit only.
        if errors:
            diags["nonfatal_errors"] = errors
        result = CaseResult(case_id=req.case_id, deletion_status=DeletionStatus.NOT_APPLICABLE,
                            steps=[], error=None)
        return {"result": result, "diagnostics": diags}  # type: ignore[typeddict-item]

    def _deterministic_fallback(state: CaseGraphState) -> Optional[CaseResult]:
        """Best contract-valid row the deterministic pipeline can build without
        the LLM: re-plan from the grounded evidence and accept the result only
        if it passes the output contract (e.g. COMPLETE over cited
        verifications). Returns None when nothing valid can be constructed."""
        req: DeletionRequest = state["request"]
        identity = state.get("identity")
        rec = state.get("rec")
        evaluations = state.get("evaluations")
        if identity is None or not identity.user_id or rec is None or \
                not rec.timelines or evaluations is None:
            return None
        try:
            plan = deps.planner.plan(req, identity, rec, evaluations,
                                     state.get("judgement"))
        except Exception:
            log.exception("%s: deterministic fallback replanning failed", req.case_id)
            return None
        status, steps = plan.status, list(plan.steps)
        # A finding-less INCOMPLETE has no contract-valid shape; re-state it as
        # COMPLETE over the cited verifications when the evidence allows.
        restated = _restate_complete_if_citable(status, steps, plan, req)
        if restated is not None:
            status, steps, _citable_ids = restated
        for i, step in enumerate(steps, start=1):
            step.step_no = i
        if validate_steps(status, steps, req, deps.index):
            return None
        return CaseResult(case_id=req.case_id, deletion_status=DeletionStatus(status),
                          steps=steps, error=None)

    def fail_case(state: CaseGraphState) -> CaseGraphState:
        """Last resort: the LLM path produced no grounded determination.

        Build a deterministic fallback row only when applicability is known:
        when both the classifier and the investigator failed, authorizes_deletion
        is None, and a deletion row could be wrong for a request that is really
        an access, correction, or opt-out (which must be NOT_APPLICABLE). Emit
        the placeholder INCOMPLETE row otherwise. Either way the row is flagged
        for manual review in diagnostics; `error` decides whether resume retries.
        """
        req: DeletionRequest = state["request"]
        errors = state.get("errors", []) or ["investigation_failed"]
        diagnostics = dict(state.get("diagnostics", {}))
        diagnostics["manual_review"] = True
        diagnostics["failure_reasons"] = errors

        # Resume recovers from a transient LLM failure (provider outage, rate
        # limit), so those keep `error` and are re-run. The deterministic
        # fallback row below is contract-valid, so it can be error-free; the
        # placeholder row is not, so it always carries an error (see below).
        transient = any(
            "classification_failed" in e or "investigation_failed" in e
            for e in errors
        )
        authorizes_known = state.get("authorizes_deletion") is not None

        # A deletion row is only grounded when the request is known to authorize
        # deletion; with applicability unknown the placeholder is the honest row.
        fallback = _deterministic_fallback(state) if authorizes_known else None
        if fallback is not None:
            log.warning("%s: no grounded LLM determination; emitting deterministic "
                        "fallback row (%s)", req.case_id, fallback.deletion_status.value)
            diagnostics["fallback"] = fallback.deletion_status.value
            # The fallback row passed the output contract, so it is a valid row:
            # keep it error-free (resume must not re-run a valid row) unless a
            # transient LLM failure means a re-run could replace it with a
            # grounded determination.
            fallback.error = "; ".join(errors) if transient else None
            return {"result": fallback, "diagnostics": diagnostics}  # type: ignore[typeddict-item]
        log.error("%s: unable to produce a grounded output row; manual review required",
                  req.case_id)
        # The placeholder row is contract-invalid: an INCOMPLETE row must carry
        # findings/remediation/verification, but none can be grounded here. It
        # must therefore always carry a non-None error so resume retries it and
        # it is never mistaken for a complete, valid row.
        result = CaseResult(case_id=req.case_id, deletion_status=DeletionStatus.INCOMPLETE,
                            steps=[], error="; ".join(errors))
        return {"result": result, "diagnostics": diagnostics}  # type: ignore[typeddict-item]

    g = StateGraph(CaseGraphState)
    g.add_node("load_case", load_case)
    g.add_node("classify_request", classify_request_node)
    g.add_node("resolve_identity", resolve_identity_node)
    g.add_node("gather_evidence", gather_evidence_node)
    g.add_node("evaluate_policy", evaluate_policy_node)
    g.add_node("investigate", investigate_node)
    g.add_node("plan_steps", plan_steps_node)
    g.add_node("validate_case", validate_case_node)
    g.add_node("repair_case", repair_case)
    g.add_node("finalize", finalize_node)
    g.add_node("finalize_not_applicable", finalize_not_applicable)
    g.add_node("fail_case", fail_case)

    g.add_edge(START, "load_case")
    g.add_edge("load_case", "classify_request")
    g.add_conditional_edges("classify_request", route_after_classify, {
        "finalize_not_applicable": "finalize_not_applicable",
        "fail_case": "fail_case",
        "resolve_identity": "resolve_identity",
    })
    g.add_conditional_edges("resolve_identity", route_after_identity, {
        "gather_evidence": "gather_evidence",
        "fail_case": "fail_case",
    })
    g.add_conditional_edges("gather_evidence", route_after_gather, {
        "evaluate_policy": "evaluate_policy",
        "fail_case": "fail_case",
    })
    g.add_edge("evaluate_policy", "investigate")
    g.add_conditional_edges("investigate", route_after_investigate, {
        "finalize_not_applicable": "finalize_not_applicable",
        "fail_case": "fail_case",
        "plan_steps": "plan_steps",
    })
    g.add_edge("plan_steps", "validate_case")
    g.add_conditional_edges("validate_case", route_after_validate, {
        "reinvestigate": "investigate",
        "repair_case": "repair_case",
        "fail_case": "fail_case",
        "finalize": "finalize",
    })
    g.add_edge("repair_case", "validate_case")
    g.add_edge("finalize", END)
    g.add_edge("finalize_not_applicable", END)
    g.add_edge("fail_case", END)
    return g.compile()


def run_case(graph, deps: WorkflowDeps, req: DeletionRequest) -> tuple[CaseResult, dict]:
    initial: CaseGraphState = {"request": req}
    final = graph.invoke(initial)
    result: Optional[CaseResult] = final.get("result")  # type: ignore[typeddict-item]
    diagnostics = final.get("diagnostics", {}) or {}
    if result is None:  # pragma: no cover — graph contract violation
        return (CaseResult(case_id=req.case_id, deletion_status=DeletionStatus.INCOMPLETE,
                           steps=[], error="graph produced no result"), diagnostics)
    return result, diagnostics
