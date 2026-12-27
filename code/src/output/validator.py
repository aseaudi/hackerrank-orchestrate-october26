"""Contract validation for the output schema (per-case and full-file)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from ..ingestion.index import EvidenceIndex
from ..ingestion.readers import parse_ts
from ..models import (DeletionStatus, Phase, Step,
                      FINDING_OPERATIONS, REMEDIATION_OPERATIONS, VERIFICATION_OPERATIONS,
                      PHASE_ORDER, FINDING_OP_ORDER, REMEDIATION_OP_ORDER,
                      VERIFICATION_OP_ORDER)


def validate_steps(status: str, steps: list, request, index: EvidenceIndex) -> list:
    """Contract validation for one case's steps. Returns list of problems."""
    problems: list = []
    if status == DeletionStatus.NOT_APPLICABLE.value:
        if steps:
            problems.append("NOT_APPLICABLE must have empty steps")
        return problems
    if not steps:
        problems.append(f"{status} case has no steps")
        return problems
    if status == DeletionStatus.COMPLETE.value:
        if not any(s.phase == Phase.VERIFICATION for s in steps):
            problems.append("COMPLETE case has no VERIFICATION steps")
        # Contract: COMPLETE carries only evidence-backed verification steps.
        # The message must not match the reinvestigate trigger phrases in
        # route_after_validate; this is a deterministic defect for repair_case.
        non_verify = [s for s in steps if s.phase != Phase.VERIFICATION]
        if non_verify:
            problems.append("COMPLETE case contains non-VERIFICATION steps: " +
                            ", ".join(f"{s.phase.value} {s.resource_id}"
                                      for s in non_verify))
    if status == DeletionStatus.INCOMPLETE.value:
        if not any(s.phase == Phase.FINDING for s in steps):
            problems.append("INCOMPLETE case has no FINDING steps")
        if not any(s.phase == Phase.REMEDIATION for s in steps):
            problems.append("INCOMPLETE case has no REMEDIATION steps")
        remediated = {s.resource_id for s in steps if s.phase == Phase.REMEDIATION}
        verified = {s.resource_id for s in steps if s.phase == Phase.VERIFICATION}
        for rid in sorted(remediated - verified):
            problems.append(f"remediated resource {rid} lacks VERIFICATION step")
    for i, s in enumerate(steps, start=1):
        if s.step_no != i:
            problems.append(f"step_no {s.step_no} out of sequence (expected {i})")
            break
    last_phase = -1
    for s in steps:
        po = PHASE_ORDER[s.phase]
        if po < last_phase:
            problems.append(f"phase order violated at {s.operation}")
            break
        last_phase = po
    phase_orders = {
        Phase.FINDING: FINDING_OP_ORDER,
        Phase.REMEDIATION: REMEDIATION_OP_ORDER,
        Phase.VERIFICATION: VERIFICATION_OP_ORDER,
    }
    for phase, order in phase_orders.items():
        previous = None
        for s in (step for step in steps if step.phase == phase):
            # Ordering rule (problem_statement.md): within a phase, steps follow
            # the operation order, then system_id and resource_id ascending.
            key = (order[s.operation], s.system_id, s.resource_id)
            if previous is not None and key < previous:
                problems.append(f"{phase.value} operation order violated at {s.operation}")
                break
            previous = key
    for s in steps:
        if s.phase == Phase.FINDING:
            if not s.evidence_id:
                problems.append(f"finding {s.resource_id} lacks evidence_id")
            elif index is not None and not _evidence_ok(s.evidence_id, request, index):
                problems.append(f"finding {s.resource_id} cites invalid/late evidence "
                                f"{s.evidence_id}")
        elif status == DeletionStatus.INCOMPLETE.value:
            if s.evidence_id:
                problems.append(f"{s.phase.value} step {s.resource_id} must have empty "
                                f"evidence_id")
        elif status == DeletionStatus.COMPLETE.value:
            if not s.evidence_id:
                problems.append(f"COMPLETE verification {s.resource_id} lacks evidence_id")
            elif index is not None and not _evidence_ok(s.evidence_id, request, index):
                problems.append(f"COMPLETE verification {s.resource_id} cites invalid/late "
                                f"evidence {s.evidence_id}")
    return problems


def _evidence_ok(evidence_id: str, request, index: EvidenceIndex) -> bool:
    if evidence_id.startswith("evidence_"):
        ef = index.evidence_files.get(evidence_id)
        if ef is None:
            return False
        return ef.captured_at is not None and ef.captured_at <= request.audit_at
    if evidence_id.startswith(("activity_", "audit_")):
        # Prefer the O(1) id pre-index when the index provides one; fall back to
        # a linear scan so lightweight/fake index objects still validate.
        if evidence_id.startswith("activity_"):
            by_id = getattr(index, "_act_by_id", None)
            row = (by_id.get(evidence_id) if by_id is not None else
                   next((a for a in getattr(index, "activities", [])
                         if a.activity_id == evidence_id), None))
        else:
            by_id = getattr(index, "_audit_by_id", None)
            row = (by_id.get(evidence_id) if by_id is not None else
                   next((a for a in getattr(index, "identity_changes", [])
                         if a.audit_id == evidence_id), None))
        event_time = getattr(row, "event_time", None) if row is not None else None
        return event_time is not None and event_time <= request.audit_at
    return False


_PHASE_OPERATIONS = {
    Phase.FINDING: frozenset(FINDING_OPERATIONS),
    Phase.REMEDIATION: frozenset(REMEDIATION_OPERATIONS),
    Phase.VERIFICATION: frozenset(VERIFICATION_OPERATIONS),
}


def _load_request_rows(requests_path: Path) -> list:
    """Read the requests CSV once. Returns [] when the file is unreadable so the
    row-count / case_id-set checks below still report the mismatch."""
    try:
        with open(requests_path, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _reconstruct_steps(steps_json: list, cid: str):
    """Rebuild Step objects from parsed steps_json so the full per-case contract
    (validate_steps) can run. Returns (steps, problems); problems short-circuit
    the row. Validates required fields, phase, operation/state, and that the
    operation belongs to the step's phase."""
    steps: list = []
    problems: list = []
    for i, s in enumerate(steps_json, start=1):
        if not isinstance(s, dict):
            problems.append(f"{cid}: step {i} not an object")
            continue
        missing = {"step_no", "phase", "system_id", "resource_id", "operation",
                   "state", "evidence_id"} - set(s.keys())
        if missing:
            problems.append(f"{cid}: step {i} missing fields {sorted(missing)}")
            continue
        try:
            step = Step(**s)
        except Exception as exc:  # invalid phase / operation / state value
            problems.append(f"{cid}: step {i} invalid: {exc}")
            continue
        allowed = _PHASE_OPERATIONS.get(step.phase)
        if allowed is not None and step.operation not in allowed:
            problems.append(f"{cid}: step {i} operation {step.operation} is not a "
                            f"{step.phase.value} operation")
            continue
        steps.append(step)
    return steps, problems


def validate_output_file(path: Path, requests_path: Path,
                         index: EvidenceIndex | None = None) -> list:
    """Full-file contract validation.

    Each row is reconstructed into Step objects and run through validate_steps so
    the per-case contract (phase values, INCOMPLETE findings/remediation/verification
    shape, evidence-id rules, phase/operation/system_id/resource_id ordering, and —
    when an index is supplied — audit_at evidence eligibility) is enforced, not just
    the file-level shape checks below."""
    problems: list = []
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    request_rows = _load_request_rows(requests_path)
    expected_ids = [r["case_id"] for r in request_rows if r.get("case_id")]
    if len(rows) != len(expected_ids):
        problems.append(f"row count {len(rows)} != {len(expected_ids)}")
    ids = [r["case_id"] for r in rows]
    if ids != sorted(ids):
        problems.append("rows not sorted by case_id")
    if len(set(ids)) != len(ids):
        problems.append("duplicate case_ids")
    if set(ids) != set(expected_ids):
        problems.append("case_id set mismatch with deletion_requests.csv")

    requests_by_id = {r["case_id"]: SimpleNamespace(case_id=r["case_id"],
                                                    audit_at=parse_ts(r.get("audit_at")))
                      for r in request_rows if r.get("case_id")}
    for r in rows:
        cid = r["case_id"]
        status = r["deletion_status"]
        if status not in ("COMPLETE", "INCOMPLETE", "NOT_APPLICABLE"):
            problems.append(f"{cid}: invalid status {status}")
            continue
        try:
            steps_json = json.loads(r["steps_json"])
        except json.JSONDecodeError as exc:
            problems.append(f"{cid}: steps_json invalid JSON: {exc}")
            continue
        if not isinstance(steps_json, list):
            problems.append(f"{cid}: steps_json is not an array")
            continue
        steps, step_problems = _reconstruct_steps(steps_json, cid)
        problems.extend(step_problems)
        if step_problems:
            continue
        request = requests_by_id.get(cid)
        problems.extend(f"{cid}: {p}"
                        for p in validate_steps(status, steps, request, index))
    return problems
