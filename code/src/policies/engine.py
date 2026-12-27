"""Deletion policy engine.

Maps each resource category to its rule from deletion_rules.csv and evaluates the
reconstructed state at audit_at into: satisfied / violation (+ required treatment).
Independently testable: pure function of (category, state, fields).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..ingestion.readers import EMAIL_RE, as_bool
from ..models import DeletionRule, ResourceState

# DATA_FLOW is a lifecycle control rather than a deletion-rule data category in
# the supplied CSV. All data-category actions must come from the loaded rules.
LIFECYCLE_ACTIONS = {"DATA_FLOW": "DISABLE"}

# finding/remediation/verification operations per (category, situation)
VIOLATION_OP = {
    ("DELETE", "PRESENT"): ("REPORT_REMAINING_RECORD", "DELETE_RECORD", "VERIFY_RECORD_ABSENT"),
    ("DELETE", "ACTIVE"): ("REPORT_REMAINING_RECORD", "DELETE_RECORD", "VERIFY_RECORD_ABSENT"),
    ("ANONYMIZE", "PRESENT"): ("REPORT_EXPOSED_PII", "ANONYMIZE_RECORD", "VERIFY_RECORD_ANONYMIZED"),
    ("REDACT", "PRESENT"): ("REPORT_EXPOSED_PII", "REDACT_RECORD", "VERIFY_RECORD_REDACTED"),
    ("DISABLE", "ACTIVE"): ("REPORT_ACTIVE_DATA_FLOW", "DISABLE_DATA_FLOW", "VERIFY_DATA_FLOW_DISABLED"),
    ("RETAIN_RESTORE", "ACTIVE"): ("REPORT_RESTORE_RISK", "BLOCK_RESTORE", "VERIFY_RESTORE_BLOCKED"),
}

SATISFIED_VERIFY = {
    ResourceState.ABSENT: "VERIFY_RECORD_ABSENT",
    ResourceState.PRESENT: "VERIFY_RECORD_PRESENT",       # retained records only
    ResourceState.REDACTED: "VERIFY_RECORD_REDACTED",
    ResourceState.ANONYMIZED: "VERIFY_RECORD_ANONYMIZED",
    ResourceState.DISABLED: "VERIFY_DATA_FLOW_DISABLED",
    ResourceState.BLOCKED: "VERIFY_RESTORE_BLOCKED",
}


@dataclass
class Violation:
    resource_id: str
    system_id: str
    category: str
    finding_op: str
    remediation_op: str
    verify_op: str
    exposed_fields: list[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class Evaluation:
    resource_id: str
    system_id: str
    category: str
    state: ResourceState
    required_action: str
    satisfied: bool
    violation: Optional[Violation] = None
    verify_op: Optional[str] = None     # when satisfied, the verification proving it
    rationale: str = ""


class PolicyEngine:
    def __init__(self, rules: list[DeletionRule]):
        self.rules = {r.data_category: r for r in rules}

    def rule_for(self, category: str) -> Optional[DeletionRule]:
        return self.rules.get(category)

    @staticmethod
    def _key_tokens(key) -> list[str]:
        """Lowercase tokens of a field name, split on separators and case
        boundaries: ``shared_context`` -> [shared, context], ``customerEmail``
        -> [customer, email], ``share_count`` -> [share, count]."""
        tokens: list[str] = []
        for part in re.split(r"[^A-Za-z0-9]+", str(key)):
            tokens.extend(re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+", part))
        return [t.lower() for t in tokens if t]

    @staticmethod
    def _field_by_name(fields: dict, exact: tuple[str, ...], fragment: str,
                       head_only: bool = False):
        """Field lookup tolerant of record-schema variation (code review #6,
        tightened by review-3 #4).

        Exact names win; otherwise a key matches when one of its *tokens*
        (split on separators and case boundaries) starts with ``fragment`` —
        token matching instead of raw substrings, so ``share_count`` /
        ``share_token`` no longer match the shared-context fragment ``shared``
        and an unrelated key can never be mistaken for the concept. With
        ``head_only`` the fragment must match the key's LAST token (the head
        noun of the name), so ``email_hash`` and ``email_verified`` are not
        mistaken for an email-address field while ``customer_email`` /
        ``owner_email`` still are. Returns None when no key matches, leaving
        the caller to apply its conservative default.
        """
        for key in exact:
            if key in fields:
                return fields[key]
        frag = fragment.lower()
        for key in fields:
            tokens = PolicyEngine._key_tokens(key)
            if not tokens:
                continue
            if head_only:
                if tokens[-1].startswith(frag):
                    return fields[key]
            elif any(t.startswith(frag) for t in tokens):
                return fields[key]
        return None

    @staticmethod
    def _condition_applies(rule: Optional[DeletionRule], state: ResourceState,
                           fields: dict, audit_at: Optional[datetime]) -> bool:
        """Evaluate the small, participant-facing condition vocabulary in the CSV."""
        if rule is None:
            return True
        condition = rule.condition.lower()
        if "always" in condition:
            return True
        if "retention" in condition:
            expiry = fields.get("retention_until") or fields.get("retained_until")
            # Direct callers that do not supply a cutoff retain the historical
            # rule semantics; the workflow always supplies audit_at.
            if expiry and audit_at is None:
                return True
            if not fields and audit_at is None:
                return True
            if expiry and audit_at:
                try:
                    value = datetime.fromisoformat(str(expiry).replace("Z", "+00:00"))
                    if value.tzinfo is None:
                        value = value.replace(tzinfo=audit_at.tzinfo)
                    return value > audit_at
                except ValueError:
                    pass
            # Retention is a protective obligation: only a proven expiry (a
            # retention_until in the past, returned False above) releases it. A
            # missing or unparseable retention horizon cannot prove the record
            # falls outside its retention period, so the condition conservatively
            # holds and the record is retained rather than falling through to the
            # DELETE fallback.
            return True
        if "legal hold" in condition:
            status = str(fields.get("hold_status", fields.get("status", ""))).lower()
            active = fields.get("hold_active", fields.get("active"))
            if active is not None:
                return str(active).lower() not in {"false", "0", "no", "expired"}
            if status:
                return status not in {"inactive", "expired", "released", "closed"}
            # A legal hold is a preservation obligation: only explicit evidence
            # that the hold is inactive releases it. Missing hold fields cannot
            # prove the hold is over, so the condition conservatively holds and
            # the record is retained rather than falling through to DELETE.
            return True
        if "attributable" in condition:
            # A clean terminal state still needs its evidence-backed verification;
            # only an explicit absent record makes the attribution condition moot.
            # An ANONYMIZED record has been irreversibly unlinked from the user,
            # so it is no longer attributable either.
            return state not in (ResourceState.ABSENT, ResourceState.ANONYMIZED)
        if "shared" in condition:
            shared = PolicyEngine._field_by_name(fields, ("shared_context", "shared"), "shared")
            if shared is None:
                # Missing shared-context evidence cannot prove the conversation
                # is free of shared customer/agent/order context, so the
                # condition conservatively holds and the record keeps its
                # REDACT treatment rather than falling through to DELETE.
                return True
            parsed = as_bool(shared)
            if parsed is None:
                # A non-boolean value (e.g. a count) is not shared-context
                # evidence either way: keep the conservative REDACT.
                return True
            return parsed
        if "only subject" in condition or "belongs only to" in condition:
            # Attachment ownership (rule_06): the DELETE applies only when the
            # attachment belongs exclusively to the deletion subject. If the
            # record explicitly carries a shared flag, the condition fails and
            # the attachment must not be deleted. Absent evidence stays
            # conservatively active.
            shared = PolicyEngine._field_by_name(fields, ("shared", "shared_context"), "shared")
            if shared is None:
                return True
            parsed = as_bool(shared)
            if parsed is None:
                # An uninterpretable value is not evidence of exclusive
                # ownership: keep the condition active rather than guessing.
                return True
            return not parsed
        if "contains a user email" in condition or "contains user email" in condition:
            # Email-delivery log condition (rule_11): the REDACT applies when the
            # log carries a user email address. Scan every value first (the
            # address may sit in a message body or a differently named field),
            # then fall back to email-named keys. The fallback matches only keys
            # whose HEAD token is "email" (customer_email, owner_email, ...), so
            # email_hash / email_verified — which modify "email" but are not
            # address fields — cannot flip the condition (review-3 #4). A record
            # whose only email evidence is explicitly empty fails the condition;
            # absent evidence stays conservative.
            if any(EMAIL_RE.search(str(v)) for v in fields.values()):
                return True
            email = PolicyEngine._field_by_name(fields, ("email", "user_email"),
                                                "email", head_only=True)
            if email is not None:
                return bool(str(email).strip())
            return True
        # Attachment ownership and restore-blockability require corroborating
        # evidence fields when present; absent fields remain conservatively active.
        return True

    def evaluate(self, resource_id: str, system_id: str, category: str,
                 state: ResourceState, exposed_fields: list[str],
                 fields: Optional[dict] = None,
                 audit_at: Optional[datetime] = None,
                 policy_intent: Optional[str] = None) -> Evaluation:
        # NOTE: policy_intent (a treatment class recovered from a deletion-worker /
        # service operation type) is deliberately NOT used to override the rule.
        # Activities are claims, not evidence; the contract requires applying
        # deletion_rules.csv. The parameter is accepted for call-site compatibility
        # but ignored.
        fields = fields or {}
        rule = self.rule_for(category)
        condition_applies = self._condition_applies(rule, state, fields, audit_at)
        fallback_action = None
        if not condition_applies and rule is not None:
            if rule.required_action in ("RETAIN", "REDACT"):
                fallback_action = "DELETE"
            elif rule.required_action == "DELETE":
                # A DELETE rule whose condition does not hold (e.g. a shared
                # attachment) must not be deleted: fall back to retention so the
                # record is preserved rather than destroyed.
                fallback_action = "RETAIN"

        if category == "BACKUP_ARCHIVE" and fallback_action is None:
            required = "RETAIN"
            if state == ResourceState.ACTIVE:      # restore_allowed=true
                v = Violation(resource_id, system_id, category,
                              *VIOLATION_OP[("RETAIN_RESTORE", "ACTIVE")],
                              exposed_fields=exposed_fields,
                              rationale="archive can restore deleted personal data")
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=False, violation=v,
                                  rationale=v.rationale)
            if state == ResourceState.BLOCKED:
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op="VERIFY_RESTORE_BLOCKED",
                                  rationale="archive retained; restore access blocked")
            if state == ResourceState.PRESENT:
                # Archive existence alone does not prove restore access.
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=False, violation=None,
                                  rationale="restore access not established by eligible evidence")
            if state == ResourceState.ABSENT:
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op=None,
                                  rationale="archive absent")
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False, violation=None,
                              rationale="backup state not established by eligible evidence")

        required = fallback_action or (rule.required_action if rule is not None
                                       else LIFECYCLE_ACTIONS.get(category))
        if required is None:
            return Evaluation(resource_id, system_id, category, state, "UNKNOWN",
                              satisfied=True, rationale="no policy mapping; no action required")

        if required == "RETAIN":
            if state == ResourceState.PRESENT:
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op="VERIFY_RECORD_PRESENT",
                                  rationale=f"{rule.rule_id if rule else '?'}: retain")
            if state in (ResourceState.ABSENT, ResourceState.UNKNOWN):
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=False,
                                  verify_op=None,
                                  rationale="retained record missing or unknown")
            if state in (ResourceState.REDACTED, ResourceState.ANONYMIZED):
                # Retention is about preserving the record. A privacy-safe
                # representation remains available and must not be deleted.
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op="VERIFY_RECORD_PRESENT",
                                  rationale="retained record remains available in transformed form")
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False,
                              violation=Violation(resource_id, system_id, category,
                                                  "REPORT_REMAINING_RECORD", "DELETE_RECORD",
                                                  "VERIFY_RECORD_ABSENT",
                                                  rationale="retained record in wrong state"),
                              rationale="retained record mis-stated")

        # A failed RETAIN condition must not make a missing record look
        # compliant merely because DELETE would also consider it absent. Keep
        # the coverage gap explicit so planning can block COMPLETE.
        if (fallback_action == "DELETE" and rule is not None
                and rule.required_action == "RETAIN"
                and state == ResourceState.ABSENT):
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False, violation=None,
                              rationale="retained record missing; condition could not be established")

        if required == "DISABLE":
            if state == ResourceState.ACTIVE:
                v = Violation(resource_id, system_id, category,
                              *VIOLATION_OP[("DISABLE", "ACTIVE")],
                              rationale="active data flow can copy/recreate user data")
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=False, violation=v, rationale=v.rationale)
            if state == ResourceState.DISABLED:
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op="VERIFY_DATA_FLOW_DISABLED",
                                  rationale="data flow disabled")
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False,
                              violation=None,
                              rationale="unknown flow state")

        # DELETE / REDACT / ANONYMIZE
        if state == ResourceState.PRESENT or state == ResourceState.ACTIVE:
            key = (required, "PRESENT" if state == ResourceState.PRESENT else "ACTIVE")
            if key not in VIOLATION_OP:
                key = (required, "PRESENT")
            finding, remediation, verify = VIOLATION_OP[key]
            v = Violation(resource_id, system_id, category, finding, remediation, verify,
                          exposed_fields=exposed_fields,
                          rationale=f"{rule.rule_id if rule else '?'} requires {required}; "
                                    f"record still present"
                                    + (f" with exposed fields {exposed_fields}" if exposed_fields else ""))
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False, violation=v, rationale=v.rationale)
        if state in (ResourceState.ABSENT, ResourceState.REDACTED, ResourceState.ANONYMIZED,
                     ResourceState.DISABLED, ResourceState.BLOCKED):
            expected = {
                "DELETE": {ResourceState.ABSENT: "VERIFY_RECORD_ABSENT"},
                "REDACT": {ResourceState.REDACTED: "VERIFY_RECORD_REDACTED"},
                "ANONYMIZE": {ResourceState.ANONYMIZED: "VERIFY_RECORD_ANONYMIZED"},
            }[required]
            verify = expected.get(state)
            if verify:
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op=verify,
                                  rationale=f"{rule.rule_id if rule else '?'} satisfied ({state.value})")
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False,
                              violation=Violation(resource_id, system_id, category,
                                                  "REPORT_REMAINING_RECORD", "DELETE_RECORD",
                                                  "VERIFY_RECORD_ABSENT",
                                                  rationale=f"unexpected state {state.value}"),
                              rationale=f"state {state.value} does not satisfy {required}")
        # UNKNOWN: no positive evidence of the record's state. Findings must be
        # evidence-backed, so this is NOT a violation; it is a coverage gap.
        return Evaluation(resource_id, system_id, category, state, required,
                          satisfied=False, violation=None,
                          rationale="state not established by eligible evidence "
                                    "(coverage gap, not a violation)")
