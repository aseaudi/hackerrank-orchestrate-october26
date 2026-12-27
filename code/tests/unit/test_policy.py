"""Unit tests for the deletion policy engine."""
from __future__ import annotations

import pytest

from src.models import DeletionRule, ResourceState
from src.policies.engine import PolicyEngine

RULES = [
    DeletionRule(rule_id="rule_01", data_category="USER_PROFILE", condition="Always", required_action="DELETE"),
    DeletionRule(rule_id="rule_03", data_category="SEARCH_INDEX_ENTRY", condition="Always", required_action="DELETE"),
    DeletionRule(rule_id="rule_05", data_category="SUPPORT_MESSAGE", condition="shared context", required_action="REDACT"),
    DeletionRule(rule_id="rule_06", data_category="SUPPORT_ATTACHMENT", condition="only subject", required_action="DELETE"),
    DeletionRule(rule_id="rule_07", data_category="ANALYTICS_PROFILE", condition="attributable", required_action="ANONYMIZE"),
    DeletionRule(rule_id="rule_09", data_category="USER_EXPORT", condition="Always", required_action="DELETE"),
    DeletionRule(rule_id="rule_10", data_category="MARKETING_PROFILE", condition="Always", required_action="DELETE"),
    DeletionRule(rule_id="rule_12", data_category="SECURITY_AUDIT_LOG", condition="retention", required_action="RETAIN"),
    DeletionRule(rule_id="rule_13", data_category="LEGAL_HOLD_RECORD", condition="legal hold active", required_action="RETAIN"),
    DeletionRule(rule_id="rule_14", data_category="BACKUP_ARCHIVE", condition="blockable", required_action="RETAIN"),
    DeletionRule(rule_id="rule_15", data_category="ACCOUNT_TOMBSTONE", condition="deleted account", required_action="REDACT"),
]


@pytest.fixture
def engine():
    return PolicyEngine(RULES)


def test_delete_present_is_violation(engine):
    ev = engine.evaluate("account_001", "account_service", "USER_PROFILE",
                         ResourceState.PRESENT, ["email"])
    assert not ev.satisfied and ev.violation is not None
    assert ev.violation.finding_op == "REPORT_REMAINING_RECORD"
    assert ev.violation.remediation_op == "DELETE_RECORD"
    assert ev.violation.verify_op == "VERIFY_RECORD_ABSENT"


def test_delete_absent_satisfied(engine):
    ev = engine.evaluate("account_001", "account_service", "USER_PROFILE",
                         ResourceState.ABSENT, [])
    assert ev.satisfied and ev.verify_op == "VERIFY_RECORD_ABSENT"


def test_analytics_exposed_is_exposed_pii(engine):
    ev = engine.evaluate("analytics_1", "analytics_platform", "ANALYTICS_PROFILE",
                         ResourceState.PRESENT, ["email"])
    assert ev.violation.finding_op == "REPORT_EXPOSED_PII"
    assert ev.violation.remediation_op == "ANONYMIZE_RECORD"


def test_analytics_anonymized_satisfied(engine):
    ev = engine.evaluate("analytics_1", "analytics_platform", "ANALYTICS_PROFILE",
                         ResourceState.ANONYMIZED, [])
    assert ev.satisfied and ev.verify_op == "VERIFY_RECORD_ANONYMIZED"


def test_tombstone_redact(engine):
    ev = engine.evaluate("tombstone_1", "identity_service", "ACCOUNT_TOMBSTONE",
                         ResourceState.PRESENT, ["email", "phone"])
    assert ev.violation.remediation_op == "REDACT_RECORD"
    ok = engine.evaluate("tombstone_1", "identity_service", "ACCOUNT_TOMBSTONE",
                         ResourceState.REDACTED, [])
    assert ok.satisfied and ok.verify_op == "VERIFY_RECORD_REDACTED"


def test_security_audit_retain_present(engine):
    ev = engine.evaluate("audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
                         ResourceState.PRESENT, [],
                         fields={"retention_until": "2034-01-01T00:00:00Z"})
    assert ev.satisfied and ev.verify_op == "VERIFY_RECORD_PRESENT"


def test_retained_record_absent_is_not_satisfied(engine):
    ev = engine.evaluate("audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
                         ResourceState.ABSENT, [])
    assert not ev.satisfied
    assert ev.violation is None


def test_retained_transformed_record_is_not_deleted(engine):
    ev = engine.evaluate("audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
                         ResourceState.REDACTED, [],
                         fields={"retention_until": "2034-01-01T00:00:00Z"})
    assert ev.satisfied
    assert ev.verify_op == "VERIFY_RECORD_PRESENT"
    assert ev.violation is None


def test_backup_restorable_is_risk(engine):
    ev = engine.evaluate("backup_1", "backup_service", "BACKUP_ARCHIVE",
                         ResourceState.ACTIVE, [])
    assert ev.violation.finding_op == "REPORT_RESTORE_RISK"
    assert ev.violation.remediation_op == "BLOCK_RESTORE"
    blocked = engine.evaluate("backup_1", "backup_service", "BACKUP_ARCHIVE",
                              ResourceState.BLOCKED, [])
    assert blocked.satisfied and blocked.verify_op == "VERIFY_RESTORE_BLOCKED"


def test_data_flow_active_is_violation(engine):
    ev = engine.evaluate("data_flow_1", "integration_service", "DATA_FLOW",
                         ResourceState.ACTIVE, [])
    assert ev.violation.finding_op == "REPORT_ACTIVE_DATA_FLOW"
    assert ev.violation.remediation_op == "DISABLE_DATA_FLOW"
    off = engine.evaluate("data_flow_1", "integration_service", "DATA_FLOW",
                          ResourceState.DISABLED, [])
    assert off.satisfied and off.verify_op == "VERIFY_DATA_FLOW_DISABLED"


def test_unknown_flow_and_backup_are_coverage_gaps(engine):
    flow = engine.evaluate("data_flow_1", "integration_service", "DATA_FLOW",
                           ResourceState.UNKNOWN, [])
    backup = engine.evaluate("backup_1", "backup_service", "BACKUP_ARCHIVE",
                             ResourceState.UNKNOWN, [])
    present_backup = engine.evaluate("backup_1", "backup_service", "BACKUP_ARCHIVE",
                                    ResourceState.PRESENT, [])
    assert not flow.satisfied and flow.violation is None
    assert not backup.satisfied and backup.violation is None
    assert not present_backup.satisfied and present_backup.violation is None


def test_unknown_state_is_not_a_violation(engine):
    ev = engine.evaluate("account_001", "account_service", "USER_PROFILE",
                         ResourceState.UNKNOWN, [])
    assert ev.violation is None  # findings must be evidence-backed
    assert not ev.satisfied


def test_loaded_rule_action_is_authoritative():
    custom = PolicyEngine([
        DeletionRule(rule_id="custom", data_category="USER_PROFILE",
                     condition="Always", required_action="REDACT")
    ])
    ev = custom.evaluate("account_001", "account_service", "USER_PROFILE",
                         ResourceState.PRESENT, ["email"])
    assert ev.required_action == "REDACT"
    assert ev.violation.remediation_op == "REDACT_RECORD"


def test_retention_condition_uses_audit_cutoff():
    from datetime import datetime, timezone
    policy = PolicyEngine(RULES)
    retained = policy.evaluate(
        "audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
        ResourceState.PRESENT, [],
        fields={"retention_until": "2026-09-20T00:00:00Z"},
        audit_at=datetime(2026, 9, 15, tzinfo=timezone.utc))
    expired = policy.evaluate(
        "audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
        ResourceState.PRESENT, [],
        fields={"retention_until": "2026-09-10T00:00:00Z"},
        audit_at=datetime(2026, 9, 15, tzinfo=timezone.utc))
    assert retained.required_action == "RETAIN"
    assert expired.required_action == "DELETE"
    assert expired.violation is not None and expired.violation.remediation_op == "DELETE_RECORD"


def test_missing_retention_horizon_conservatively_retains():
    from datetime import datetime, timezone
    policy = PolicyEngine(RULES)
    # No retention_until evidence: the record cannot be proven to fall outside its
    # retention period, so it is retained rather than falling through to DELETE.
    ev = policy.evaluate(
        "audit_record_1", "security_service", "SECURITY_AUDIT_LOG",
        ResourceState.PRESENT, [], fields={"rows": "1"},
        audit_at=datetime(2026, 9, 15, tzinfo=timezone.utc))
    assert ev.required_action == "RETAIN"
    assert ev.satisfied and ev.verify_op == "VERIFY_RECORD_PRESENT"


def test_failed_redact_condition_falls_back_to_delete(engine):
    # An explicit no-shared-context field fails the REDACT condition, so the
    # fallback deletes the message.
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"shared_context": "false"})
    assert ev.required_action == "DELETE"
    assert ev.violation is not None and ev.violation.remediation_op == "DELETE_RECORD"


def test_missing_shared_context_conservatively_redacts(engine):
    # No shared_context evidence cannot prove the conversation is free of
    # shared context, so the REDACT condition conservatively holds: the record
    # is redacted, never deleted by the fallback.
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"], fields={})
    assert ev.required_action == "REDACT"
    assert ev.violation is not None and ev.violation.remediation_op == "REDACT_RECORD"
    assert ev.violation.finding_op == "REPORT_EXPOSED_PII"


def test_missing_hold_evidence_conservatively_retains(engine):
    # A legal hold is a preservation obligation: without hold evidence the
    # condition holds and the record is retained, not deleted.
    ev = engine.evaluate("legal_hold_1", "legal_service", "LEGAL_HOLD_RECORD",
                         ResourceState.PRESENT, [], fields={"rows": "1"})
    assert ev.required_action == "RETAIN"
    assert ev.satisfied and ev.verify_op == "VERIFY_RECORD_PRESENT"


def test_released_hold_falls_back_to_delete(engine):
    # Only explicit evidence that the hold is over releases the condition.
    ev = engine.evaluate("legal_hold_1", "legal_service", "LEGAL_HOLD_RECORD",
                         ResourceState.PRESENT, [],
                         fields={"hold_status": "released"})
    assert ev.required_action == "DELETE"
    assert ev.violation is not None and ev.violation.remediation_op == "DELETE_RECORD"


def test_policy_intent_does_not_override_category_delete(engine):
    # Activities are claims: a worker RETAIN op must not override the USER_PROFILE
    # DELETE rule. The rule action governs.
    ev = engine.evaluate("account_001", "account_service", "USER_PROFILE",
                         ResourceState.PRESENT, ["email"], policy_intent="RETAIN")
    assert ev.required_action == "DELETE"
    assert not ev.satisfied
    assert ev.violation is not None and ev.violation.remediation_op == "DELETE_RECORD"


def test_policy_intent_does_not_override_condition_fallback(engine):
    # SUPPORT_MESSAGE falls back to DELETE when its REDACT condition fails; a
    # worker REDACT op must not resurrect the REDACT treatment.
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"shared_context": "false"},
                         policy_intent="REDACT")
    assert ev.required_action == "DELETE"
    assert ev.violation is not None and ev.violation.remediation_op == "DELETE_RECORD"


def test_policy_intent_does_not_override_retain_condition(engine):
    # A worker DELETE op must not override the SUPPORT_MESSAGE REDACT rule when
    # its shared-context condition conservatively holds.
    ev = engine.evaluate("support_002", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, [], policy_intent="DELETE")
    assert ev.required_action == "REDACT"
    assert ev.violation is not None and ev.violation.remediation_op == "REDACT_RECORD"


def test_policy_intent_matching_category_action_is_consistent(engine):
    # When the worker op happens to match the rule action the outcome is the
    # same as the rule alone (ANONYMIZE for an attributable analytics profile).
    ev = engine.evaluate("analytics_1", "analytics_platform", "ANALYTICS_PROFILE",
                         ResourceState.PRESENT, ["email"], policy_intent="ANONYMIZE")
    assert ev.required_action == "ANONYMIZE"
    assert ev.violation is not None and ev.violation.remediation_op == "ANONYMIZE_RECORD"


def test_policy_intent_none_preserves_existing_behavior(engine):
    # default (no worker op) keeps the category action: with no shared-context
    # evidence the REDACT condition conservatively holds (no DELETE fallback)
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"], fields={})
    assert ev.required_action == "REDACT"


def test_shared_attachment_fails_delete_condition(engine):
    # rule_06: DELETE applies only when the attachment belongs only to the
    # subject. An explicitly shared attachment fails the condition and must
    # not be deleted (falls back to RETAIN).
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"shared": "true"})
    assert ev.required_action == "RETAIN"
    assert ev.violation is None or ev.violation.remediation_op != "DELETE_RECORD"


def test_unshared_attachment_still_deleted(engine):
    # rule_06 with an explicitly unshared attachment: condition holds, DELETE.
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"shared": "false"})
    assert ev.required_action == "DELETE"
    assert ev.violation is not None and ev.violation.remediation_op == "DELETE_RECORD"


def test_anonymized_record_is_not_attributable(engine):
    # rule_07: ANONYMIZE applies while the record is attributable. An already
    # ANONYMIZED record is no longer attributable, so the condition fails;
    # the record is already in the desired terminal state.
    ev = engine.evaluate("analytics_1", "analytics_platform", "ANALYTICS_PROFILE",
                         ResourceState.ANONYMIZED, [])
    assert ev.satisfied
    assert ev.verify_op == "VERIFY_RECORD_ANONYMIZED"


def test_email_delivery_log_condition_parsed(engine):
    # rule_11: REDACT applies when the log contains a user email. An explicitly
    # empty email field fails the condition.
    rules_with_11 = RULES + [
        DeletionRule(rule_id="rule_11", data_category="EMAIL_DELIVERY_LOG",
                     condition="Log contains a user email address",
                     required_action="REDACT"),
    ]
    policy = PolicyEngine(rules_with_11)
    with_email = policy.evaluate("email_delivery_1", "notification_service",
                                 "EMAIL_DELIVERY_LOG", ResourceState.PRESENT, [],
                                 fields={"email": "user@example.com"})
    assert with_email.required_action == "REDACT"
    empty_email = policy.evaluate("email_delivery_1", "notification_service",
                                  "EMAIL_DELIVERY_LOG", ResourceState.PRESENT, [],
                                  fields={"email": ""})
    # Empty email fails the REDACT condition -> DELETE fallback
    assert empty_email.required_action == "DELETE"


def test_shared_condition_matches_variant_keys(engine):
    # Code review #6: the shared-context condition must not depend on the
    # exact key names. A variant key carrying an explicit false fails the
    # condition (DELETE fallback), while a variant key without one keeps the
    # conservative REDACT.
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"is_shared": "false"})
    assert ev.required_action == "DELETE"
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"shared_with_team": "no"})
    assert ev.required_action == "DELETE"
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"shared_scope": "true"})
    assert ev.required_action == "REDACT"


def test_attachment_ownership_matches_variant_keys(engine):
    # Code review #6: rule_06 ownership must also tolerate variant key names.
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"is_shared": "true"})
    assert ev.required_action == "RETAIN"
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"shared_flag": "false"})
    assert ev.required_action == "DELETE"


def test_email_condition_scans_values_and_variant_keys(engine):
    # Code review #6: rule_11 must find the email address wherever the record
    # carries it, not only under the exact email/user_email keys.
    rules_with_11 = RULES + [
        DeletionRule(rule_id="rule_11", data_category="EMAIL_DELIVERY_LOG",
                     condition="Log contains a user email address",
                     required_action="REDACT"),
    ]
    policy = PolicyEngine(rules_with_11)

    def action(fields):
        return policy.evaluate("email_delivery_1", "notification_service",
                               "EMAIL_DELIVERY_LOG", ResourceState.PRESENT, [],
                               fields=fields).required_action

    # address embedded in a differently named field / message body -> REDACT
    assert action({"recipient_email": "user@example.com"}) == "REDACT"
    assert action({"message": "bounce for bob@example.com"}) == "REDACT"
    # an empty exact key does not hide an address elsewhere in the record
    assert action({"email": "", "message": "bounce for bob@example.com"}) == "REDACT"
    # an explicitly empty email under a variant key fails the condition
    assert action({"customer_email": ""}) == "DELETE"
    # no email evidence at all stays conservative (REDACT, not DELETE)
    assert action({"message": "delivery failed"}) == "REDACT"
    assert action({}) == "REDACT"


def test_share_prefixed_keys_do_not_match_shared_condition(engine):
    # Code review review-3 #4: token matching replaces raw substrings, so
    # share_* keys (a count, a token, a scope) are not mistaken for the
    # shared-context flag. Without shared evidence the condition stays
    # conservative (REDACT); a real shared flag is found deterministically
    # regardless of dict order.
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"share_count": 5})
    assert ev.required_action == "REDACT"
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"share_count": 5, "is_shared": "false"})
    assert ev.required_action == "DELETE"
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"share_token": "abc", "shared_scope": "true"})
    assert ev.required_action == "REDACT"


def test_share_prefixed_keys_do_not_flip_attachment_condition(engine):
    # Code review review-3 #4: rule_06 ownership must not be flipped by an
    # unrelated share_* key. A real shared flag (even under a variant key)
    # wins over share_token regardless of dict order; with no shared
    # evidence at all the condition stays active.
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"share_token": "abc", "is_shared": "true"})
    assert ev.required_action == "RETAIN"
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"share_count": 5})
    assert ev.required_action == "DELETE"


def test_email_modifier_keys_do_not_flip_email_condition(engine):
    # Code review review-3 #4: the rule_11 fallback matches only keys whose
    # head token is "email". email_hash / email_verified modify "email" but
    # are not address fields: an empty one must not flip the condition to
    # DELETE, and a non-empty one must not fabricate an address either.
    rules_with_11 = RULES + [
        DeletionRule(rule_id="rule_11", data_category="EMAIL_DELIVERY_LOG",
                     condition="Log contains a user email address",
                     required_action="REDACT"),
    ]
    policy = PolicyEngine(rules_with_11)

    def action(fields):
        return policy.evaluate("email_delivery_1", "notification_service",
                               "EMAIL_DELIVERY_LOG", ResourceState.PRESENT, [],
                               fields=fields).required_action

    # an empty email_verified is not an empty address: stays conservative
    assert action({"email_verified": ""}) == "REDACT"
    assert action({"email_verified": "false"}) == "REDACT"
    # a hash is not an address either
    assert action({"email_hash": "deadbeefdeadbeefdeadbeef"}) == "REDACT"
    # ... but a real address under a head-email key still fails the condition
    assert action({"email_verified": "", "customer_email": ""}) == "DELETE"
    # and an address anywhere in the record still triggers REDACT
    assert action({"email_hash": "x", "message": "bounce for bob@example.com"}) == "REDACT"


def test_condition_booleans_use_tri_state_parsing(engine):
    # Code review review-3 #4: boolean conditions parse with the shared
    # tri-state as_bool helper. Genuine booleans (incl. SQL 0/1 ints) drive
    # the condition; uninterpretable values keep the conservative default.
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"shared_context": 0})
    assert ev.required_action == "DELETE"
    ev = engine.evaluate("support_1", "support_platform", "SUPPORT_MESSAGE",
                         ResourceState.PRESENT, ["requester_email"],
                         fields={"shared_context": "maybe"})
    assert ev.required_action == "REDACT"
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"shared": 1})
    assert ev.required_action == "RETAIN"
    ev = engine.evaluate("object_1", "support_platform", "SUPPORT_ATTACHMENT",
                         ResourceState.PRESENT, [],
                         fields={"shared": "perhaps"})
    assert ev.required_action == "DELETE"
