"""Deletion policy engine.

Maps each resource category to its rule from deletion_rules.csv and evaluates the
reconstructed state at audit_at into: satisfied / violation (+ required treatment).
Independently testable: pure function of (category, state, fields).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..models import DeletionRule, ResourceState

ACTION_BY_CATEGORY = {
    "USER_PROFILE": "DELETE",
    "SECONDARY_IDENTIFIER": "DELETE",
    "SEARCH_INDEX_ENTRY": "DELETE",
    "CACHE_ENTRY": "DELETE",
    "SUPPORT_MESSAGE": "REDACT",
    "SUPPORT_ATTACHMENT": "DELETE",
    "ANALYTICS_PROFILE": "ANONYMIZE",
    "PRODUCT_TELEMETRY": "ANONYMIZE",
    "USER_EXPORT": "DELETE",
    "MARKETING_PROFILE": "DELETE",
    "EMAIL_DELIVERY_LOG": "REDACT",
    "SECURITY_AUDIT_LOG": "RETAIN",
    "LEGAL_HOLD_RECORD": "RETAIN",
    "BACKUP_ARCHIVE": "RETAIN",
    "ACCOUNT_TOMBSTONE": "REDACT",
    "DATA_FLOW": "DISABLE",       # lifecycle: active flows must be stopped
}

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

    def evaluate(self, resource_id: str, system_id: str, category: str,
                 state: ResourceState, exposed_fields: list[str],
                 treatment_hint: str = "") -> Evaluation:
        # Policy-intent override: the operation type a deletion worker attempted on a
        # resource reflects the treatment class the platform's policy assigned to it.
        # When it conflicts with the evidence-inferred category action, trust the
        # activity (e.g. an analytics-hosted contact record the worker tried to DELETE
        # is a marketing record, not an analytics profile to anonymize).
        hint_action = {"DELETE": "DELETE", "ANONYMIZE": "ANONYMIZE",
                       "REDACT": "REDACT"}.get(treatment_hint, "")

        if category == "BACKUP_ARCHIVE":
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
                # archive exists but restore policy unknown -> treat as risk-unknown
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=False,
                                  violation=Violation(resource_id, system_id, category,
                                                      *VIOLATION_OP[("RETAIN_RESTORE", "ACTIVE")],
                                                      rationale="restore access not proven blocked"),
                                  rationale="restore access unproven")
            if state == ResourceState.ABSENT:
                return Evaluation(resource_id, system_id, category, state, required,
                                  satisfied=True, verify_op=None,
                                  rationale="archive absent")
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False,
                              violation=Violation(resource_id, system_id, category,
                                                  *VIOLATION_OP[("RETAIN_RESTORE", "ACTIVE")],
                                                  rationale="backup state unknown"),
                              rationale="unknown backup state")

        required = ACTION_BY_CATEGORY.get(category)
        if hint_action and required in ("DELETE", "ANONYMIZE", "REDACT") \
                and required != hint_action:
            required = hint_action
        rule = self.rule_for(category)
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
                                  satisfied=(state == ResourceState.ABSENT),
                                  verify_op=None,
                                  rationale="retained record missing or unknown"
                                  if state == ResourceState.ABSENT else "state unknown")
            return Evaluation(resource_id, system_id, category, state, required,
                              satisfied=False,
                              violation=Violation(resource_id, system_id, category,
                                                  "REPORT_REMAINING_RECORD", "DELETE_RECORD",
                                                  "VERIFY_RECORD_ABSENT",
                                                  rationale="retained record in wrong state"),
                              rationale="retained record mis-stated")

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
                              violation=Violation(resource_id, system_id, category,
                                                  "REPORT_ACTIVE_DATA_FLOW", "DISABLE_DATA_FLOW",
                                                  "VERIFY_DATA_FLOW_DISABLED",
                                                  rationale="data flow state unknown"),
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