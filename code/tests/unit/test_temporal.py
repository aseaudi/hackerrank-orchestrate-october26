"""Unit tests for temporal reconstruction and state derivation."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.ingestion.index import ActivityRow, EvidenceIndex
from src.ingestion.readers import EvidenceFile, Observation, ObservationKind, Extractor
from src.models import ResolvedIdentity, ResourceState
from src.temporal.reconstructor import TemporalReconstructor, family_of, system_of_resource


AUDIT = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)


def _obs(kind, rid, system=None, captured=AUDIT, observed=None, **fields):
    return Observation(
        evidence_id="evidence_01", source_path="x", origin="t", captured_at=captured,
        observed_at=observed, kind=kind, extractor=Extractor.LOG, system=system,
        resource_id=rid, fields=fields, excerpt="")


class FakeIndex:
    """Minimal index stand-in for reconstructor unit tests."""

    def __init__(self, observations=None, activities=None):
        self.observations = observations or []
        self.activities = activities or []

    def observations_for_identifiers(self, idents, before=None):
        return list(self.observations)

    def observations_for_resource(self, rid, before=None):
        return [o for o in self.observations if o.resource_id == rid]

    def activities_for_resource(self, rid, before=None):
        return [a for a in self.activities if a.resource_id == rid]

    def activities_for_identifiers(self, idents, before=None):
        return list(self.activities)


IDENT = ResolvedIdentity(user_id="user_01", current_email="a@b.com",
                         all_identifiers=["a@b.com", "user_01"])


def _recon(observations, activities=None):
    return TemporalReconstructor(FakeIndex(observations, activities))


def test_family_and_system():
    assert family_of("account_001") == "account"
    assert system_of_resource("data_flow_9") == "integration_service"
    assert system_of_resource("audit_record_3") == "security_service"
    assert system_of_resource("tombstone_4") == "identity_service"


def test_resource_family_categories_cover_secondary_systems():
    recon = _recon([])
    assert recon._category_for([], "support_platform", "object_19") == "SUPPORT_ATTACHMENT"
    assert recon._category_for([], "account_service", "cache_19") == "CACHE_ENTRY"
    assert recon._category_for([], "notification_service", "email_delivery_19") == "EMAIL_DELIVERY_LOG"


def test_category_record_type_matching_is_case_insensitive():
    ob = _obs(ObservationKind.RECORD_PRESENT, "support_19", "support_platform")
    ob.record_type = "Support_Records"
    assert _recon([])._category_for([ob], "support_platform", "support_19") == "SUPPORT_MESSAGE"


def test_activity_only_timeline_uses_family_category():
    activity = ActivityRow(activity_id="activity_object_1",
                           event_time=datetime(2026, 9, 1, tzinfo=timezone.utc),
                           event_type="SYNC_RECORD", source_system="support_platform",
                           target_system="support_platform", resource_id="object_19",
                           reported_result="SUCCESS", details="")
    tl = _recon([], [activity])._build_timeline("object_19", AUDIT)
    assert tl.category == "SUPPORT_ATTACHMENT"


def test_analytics_contact_lookup_is_marketing_profile():
    ob = _obs(ObservationKind.RECORD_PRESENT, "analytics_9914", "analytics_platform",
              event="contact_lookup_completed", email_opt_in="true")
    assert _recon([])._category_for([ob], "analytics_platform", "analytics_9914") == "MARKETING_PROFILE"


def test_account_404_is_absent():
    r = _recon([_obs(ObservationKind.RECORD_ABSENT, "account_001", "account_service",
                     rows=0, http_status="404")])
    tl = r._build_timeline("account_001", AUDIT)
    assert tl.state == ResourceState.ABSENT


def test_profile_200_is_present_with_exposed():
    r = _recon([_obs(ObservationKind.RECORD_PRESENT, "account_001", "account_service",
                     full_name="A B", email="a@b.com", phone="+1", email_hash="h")])
    tl = r._build_timeline("account_001", AUDIT)
    assert tl.state == ResourceState.PRESENT
    assert "email" in tl.exposed_fields


def test_connector_enabled_states():
    r = _recon([_obs(ObservationKind.FIELD_VALUE, "data_flow_1", "integration_service",
                     enabled="true")])
    tl = r._build_timeline("data_flow_1", AUDIT)
    assert tl.state == ResourceState.ACTIVE
    r2 = _recon([_obs(ObservationKind.FIELD_VALUE, "data_flow_1", "integration_service",
                      enabled="false")])
    assert r2._build_timeline("data_flow_1", AUDIT).state == ResourceState.DISABLED


def test_restore_allowed_states():
    r = _recon([_obs(ObservationKind.FIELD_VALUE, "backup_1", "backup_service",
                     restore_allowed="true", archive_present="true")])
    assert r._build_timeline("backup_1", AUDIT).state == ResourceState.ACTIVE
    r2 = _recon([_obs(ObservationKind.FIELD_VALUE, "backup_1", "backup_service",
                      restore_allowed="false")])
    assert r2._build_timeline("backup_1", AUDIT).state == ResourceState.BLOCKED


def test_restore_decision_deny_allow():
    r = _recon([_obs(ObservationKind.FIELD_VALUE, "backup_2", "backup_service",
                     decision="deny", policy="privacy_deletion")])
    assert r._build_timeline("backup_2", AUDIT).state == ResourceState.BLOCKED
    r2 = _recon([_obs(ObservationKind.FIELD_VALUE, "backup_2", "backup_service",
                      decision="allow")])
    assert r2._build_timeline("backup_2", AUDIT).state == ResourceState.ACTIVE


def test_analytics_identifier_presence():
    exposed = _recon([_obs(ObservationKind.RECORD_PRESENT, "analytics_1",
                           "analytics_platform", email="a@b.com", phone=None)])
    tl = exposed._build_timeline("analytics_1", AUDIT)
    assert tl.state == ResourceState.PRESENT and "email" in tl.exposed_fields
    clean = _recon([_obs(ObservationKind.RECORD_PRESENT, "analytics_1",
                         "analytics_platform", email=None, phone=None, email_hash=None)])
    assert clean._build_timeline("analytics_1", AUDIT).state == ResourceState.ANONYMIZED


def test_tombstone_states():
    exposed = _recon([_obs(ObservationKind.RECORD_PRESENT, "tombstone_1", "identity_service",
                           name="A", email="a@b.com", phone=None, email_hash=None)])
    assert exposed._build_timeline("tombstone_1", AUDIT).state == ResourceState.PRESENT
    clean = _recon([_obs(ObservationKind.RECORD_PRESENT, "tombstone_1", "identity_service",
                         name=None, email=None, phone=None, email_hash=None)])
    assert clean._build_timeline("tombstone_1", AUDIT).state == ResourceState.REDACTED


def test_support_message_states():
    exposed = _recon([_obs(ObservationKind.RECORD_PRESENT, "support_1", "support_platform",
                           requester_email="a@b.com", requester_name=None)])
    assert exposed._build_timeline("support_1", AUDIT).state == ResourceState.PRESENT
    redacted = _recon([_obs(ObservationKind.RECORD_PRESENT, "support_1", "support_platform",
                            requester_email=None, requester_name=None, requester_phone=None)])
    assert redacted._build_timeline("support_1", AUDIT).state == ResourceState.REDACTED


def test_support_message_non_requester_identifier_blocks_redacted():
    # A conversation still carrying a plain `email` field (not requester_*) is
    # still exposing identifiers and must not be marked REDACTED.
    tl = _recon([_obs(ObservationKind.RECORD_PRESENT, "support_1", "support_platform",
                      requester_email=None, requester_name=None, requester_phone=None,
                      email="a@b.com")])._build_timeline("support_1", AUDIT)
    assert tl.state == ResourceState.PRESENT
    assert "email" in tl.exposed_fields
    # customer_reference alone is a stable internal reference preserved after
    # redaction (like a tombstone's user_id), so the record stays REDACTED.
    ref_only = _recon([_obs(ObservationKind.RECORD_PRESENT, "support_1",
                            "support_platform", requester_email=None, requester_name=None,
                            requester_phone=None, customer_reference="user_01")]) \
        ._build_timeline("support_1", AUDIT)
    assert ref_only.state == ResourceState.REDACTED


def test_product_telemetry_states():
    # PRODUCT_TELEMETRY is an attributable category: identifiers present ->
    # PRESENT with exposed fields; no identifiers -> ANONYMIZED (not PRESENT).
    exposed = _recon([_obs(ObservationKind.RECORD_PRESENT, "telemetry_1",
                           "analytics_platform", email="a@b.com", customer_reference="user_01")]) \
        ._build_timeline("telemetry_1", AUDIT)
    assert exposed.state == ResourceState.PRESENT
    assert "email" in exposed.exposed_fields
    clean = _recon([_obs(ObservationKind.RECORD_PRESENT, "telemetry_1",
                         "analytics_platform", email=None, customer_reference=None,
                         user_id=None)]) \
        ._build_timeline("telemetry_1", AUDIT)
    assert clean.state == ResourceState.ANONYMIZED


def test_result_column_backup_states():
    # lookup-style sources (manifests, connector configs, record_lookup logs)
    # carry the restore state in `result`; it must not collapse to PRESENT
    r = _recon([_obs(ObservationKind.RECORD_PRESENT, "backup_1", "backup_service",
                     result="ACTIVE", subject_reference="a@b.com")])
    assert r._build_timeline("backup_1", AUDIT).state == ResourceState.ACTIVE
    r2 = _recon([_obs(ObservationKind.RECORD_PRESENT, "backup_1", "backup_service",
                      result="BLOCKED")])
    assert r2._build_timeline("backup_1", AUDIT).state == ResourceState.BLOCKED


def test_result_column_data_flow_states():
    active = _recon([_obs(ObservationKind.RECORD_PRESENT, "data_flow_1",
                          "integration_service", result="ACTIVE")])
    assert active._build_timeline("data_flow_1", AUDIT).state == ResourceState.ACTIVE
    disabled = _recon([_obs(ObservationKind.RECORD_PRESENT, "data_flow_1",
                            "integration_service", result="DISABLED")])
    assert disabled._build_timeline("data_flow_1", AUDIT).state == ResourceState.DISABLED


def test_result_column_identifiable_is_not_anonymized():
    # an IDENTIFIABLE record must not fall into the "no identifier fields ->
    # anonymized/redacted" heuristic, which would silently satisfy the policy
    tl = _recon([_obs(ObservationKind.RECORD_PRESENT, "analytics_1",
                      "analytics_platform", result="IDENTIFIABLE",
                      subject_reference="a@b.com")])._build_timeline("analytics_1", AUDIT)
    assert tl.state == ResourceState.PRESENT
    assert tl.exposed_fields
    support = _recon([_obs(ObservationKind.RECORD_PRESENT, "support_1",
                           "support_platform", result="REDACTED",
                           requester_email="a@b.com")])._build_timeline("support_1", AUDIT)
    assert support.state == ResourceState.REDACTED


def test_result_column_lookup_outcomes_keep_heuristics():
    # FOUND/NOT_FOUND/hit are lookup outcomes, not terminal states: the
    # existing kind and per-category heuristics still govern them
    export = _recon([_obs(ObservationKind.RECORD_PRESENT, "export_1", "export_service",
                          result="FOUND", available="false")])
    assert export._build_timeline("export_1", AUDIT).state == ResourceState.ABSENT
    hit = _recon([_obs(ObservationKind.RECORD_PRESENT, "search_1", "search_service",
                       result="hit")])
    assert hit._build_timeline("search_1", AUDIT).state == ResourceState.PRESENT


def test_state_column_takes_precedence_over_result():
    tl = _recon([_obs(ObservationKind.RECORD_PRESENT, "backup_1", "backup_service",
                      state="BLOCKED", result="ACTIVE")])._build_timeline("backup_1", AUDIT)
    assert tl.state == ResourceState.BLOCKED


def test_audit_record_is_present_retained():
    r = _recon([_obs(ObservationKind.RECORD_PRESENT, "audit_record_1", "security_service",
                     rows=1, subject_reference="user_01", retention_until="2034-01-01")])
    assert r._build_timeline("audit_record_1", AUDIT).state == ResourceState.PRESENT


def test_manifest_time_governs_eligibility():
    # internal observed_at earlier, but manifest captured_at AFTER audit -> ineligible
    later_manifest = datetime(2026, 9, 17, tzinfo=timezone.utc)
    r = _recon([_obs(ObservationKind.RECORD_PRESENT, "account_001", "account_service",
                     captured=later_manifest, observed=datetime(2026, 9, 10, tzinfo=timezone.utc),
                     email="a@b.com")])
    tl = r._build_timeline("account_001", AUDIT)
    assert tl.state == ResourceState.UNKNOWN  # nothing eligible


def test_latest_eligible_observation_wins():
    old = _obs(ObservationKind.RECORD_PRESENT, "account_001", "account_service",
               captured=datetime(2026, 9, 1, tzinfo=timezone.utc), email="a@b.com")
    new = _obs(ObservationKind.RECORD_ABSENT, "account_001", "account_service",
               captured=datetime(2026, 9, 10, tzinfo=timezone.utc), rows=0)
    r = _recon([old, new])
    tl = r._build_timeline("account_001", AUDIT)
    assert tl.state == ResourceState.ABSENT
    assert tl.conflict


def test_reference_from_other_resource_is_not_state_evidence():
    # a search doc citing account_006 as source must not mark account_006 PRESENT
    doc = _obs(ObservationKind.RECORD_PRESENT, "search_001", "search_service",
               display_name="X", email="a@b.com", source_resource_id="account_006")
    r = _recon([doc])
    tl = r._build_timeline("account_006", AUDIT)
    assert tl is None or tl.state == ResourceState.UNKNOWN


def test_delete_success_claim_does_not_establish_absence_when_unobserved():
    acts = [ActivityRow(activity_id="activity_1", event_time=datetime(2026, 9, 1, tzinfo=timezone.utc),
                        event_type="DELETE_RECORD", source_system="deletion_worker",
                        target_system="account_service", resource_id="account_006",
                        reported_result="SUCCESS", details="")]
    r = _recon([], acts)
    tl = r._build_timeline("account_006", AUDIT)
    assert tl.state == ResourceState.UNKNOWN
    assert any("activity claims only" in n for n in tl.notes)


def test_activity_claim_not_overriding_observation():
    acts = [ActivityRow(activity_id="activity_1", event_time=datetime(2026, 9, 1, tzinfo=timezone.utc),
                        event_type="DELETE_RECORD", source_system="deletion_worker",
                        target_system="account_service", resource_id="account_005",
                        reported_result="SUCCESS", details="")]
    obs = [_obs(ObservationKind.RECORD_PRESENT, "account_005", "account_service",
                captured=datetime(2026, 9, 2, tzinfo=timezone.utc), email="a@b.com")]
    r = _recon(obs, acts)
    tl = r._build_timeline("account_005", AUDIT)
    assert tl.state == ResourceState.PRESENT  # observation wins over claim


def test_cluster_does_not_expand_through_unrelated_user_reference():
    seed = _obs(ObservationKind.RECORD_PRESENT, "account_001", "account_service",
                customer_reference="user_01", related_user="user_99", email="a@b.com")
    unrelated = _obs(ObservationKind.RECORD_PRESENT, "export_099", "export_service",
                     owner_user="user_99")

    class ScopedIndex(FakeIndex):
        def observations_for_resource(self, rid, before=None):
            return [ob for ob in (seed, unrelated) if ob.resource_id == rid]

    index = ScopedIndex([seed, unrelated])
    recon = TemporalReconstructor(index)

    # Return only observations containing a requested identifier, as the real
    # inverted index does.
    def observations_for_identifiers(idents, before=None):
        wanted = set(idents)
        out = []
        for ob in (seed, unrelated):
            blob = ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())
            if any(token in blob for token in wanted):
                out.append(ob)
        return out
    index.observations_for_identifiers = observations_for_identifiers

    rec = recon.discover_cluster(IDENT, AUDIT)
    assert set(rec.timelines) == {"account_001"}


def test_risk_activities_tie_to_established_resources_and_discover_downstream():
    """Real activity details never carry user identifiers: risk activities are
    tied to the case through resources already established (LINK rows / evidence
    seeds) and may discover the downstream resources they reference. Activities
    after audit_at must not inform discovery."""
    link = ActivityRow("activity_link", datetime(2026, 8, 1, tzinfo=timezone.utc),
                       "LINK_RESOURCE_IDENTITY", "data_catalog", "backup_service",
                       "backup_001", "SUCCESS",
                       "Data catalog linked backup_001 to a@b.com and user_01.")
    backup = _obs(ObservationKind.FIELD_VALUE, "backup_001", "backup_service",
                  restore_allowed="true", archive_present="true")
    downstream = _obs(ObservationKind.FIELD_VALUE, "search_777", "search_service",
                      event="index_query_completed", result="hit")
    restore = ActivityRow("activity_restore", datetime(2026, 8, 20, tzinfo=timezone.utc),
                          "RESTORE_BACKUP", "backup_service", "search_service",
                          "backup_001", "SUCCESS",
                          "Restore job repopulated downstream resource search_777.")
    later_restore = ActivityRow("activity_later", datetime(2026, 10, 1, tzinfo=timezone.utc),
                                "RESTORE_BACKUP", "backup_service", "search_service",
                                "backup_001", "SUCCESS",
                                "Restore job repopulated downstream resource search_888.")
    activities = [link, restore, later_restore]

    class ActivityIndex(FakeIndex):
        def observations_for_identifiers(self, idents, before=None):
            return []

        def activities_for_resource(self, rid, before=None):
            return [a for a in activities if a.resource_id == rid
                    and (before is None or a.event_time <= before)]

    rec = TemporalReconstructor(ActivityIndex([backup, downstream],
                                              activities)).discover_cluster(IDENT, AUDIT)
    # backup_001 is established via the LINK row; its pre-audit restore job
    # references search_777, which carries no identifier of its own
    assert "backup_001" in rec.timelines
    assert "search_777" in rec.timelines
    assert "search_888" not in rec.timelines
    assert rec.timelines["backup_001"].state == ResourceState.ACTIVE


def test_marketing_heuristic_ignores_mention_document_text():
    doc = _obs(ObservationKind.MENTION, "analytics_9914", "analytics_platform")
    doc.excerpt = ("Handover packet: the analytics platform still stores a contact "
                   "record for every signup; email_opt_in flags were never purged.")
    assert _recon([])._category_for([doc], "analytics_platform", "analytics_9914") \
        == "ANALYTICS_PROFILE"


def test_marketing_heuristic_reads_structured_log_excerpt():
    ob = _obs(ObservationKind.RECORD_PRESENT, "analytics_9914", "analytics_platform",
              rows="1", correlation_key="44a65154")
    ob.excerpt = ('resource_id=analytics_9914 event=contact_lookup_completed '
                  'email_opt_in=true')
    assert _recon([])._category_for([ob], "analytics_platform", "analytics_9914") \
        == "MARKETING_PROFILE"


def test_risk_activity_checks_establish_citable_states():
    activities = [
        ActivityRow("activity_flow_check", AUDIT, "CHECK_DATA_FLOW", "deletion_worker",
                    "integration_service", "data_flow_001", "SUCCESS", "remains enabled"),
        ActivityRow("activity_restore_check", AUDIT, "CHECK_RESTORE_ACCESS", "deletion_worker",
                    "backup_service", "backup_001", "SUCCESS", "can still be restored"),
    ]
    index = FakeIndex([], activities)
    recon = TemporalReconstructor(index)
    flow = recon._build_timeline("data_flow_001", AUDIT)
    backup = recon._build_timeline("backup_001", AUDIT)
    assert (flow.state, flow.state_evidence_id) == (ResourceState.ACTIVE, "activity_flow_check")
    assert (backup.state, backup.state_evidence_id) == (ResourceState.ACTIVE, "activity_restore_check")


def test_sync_after_delete_marks_recreation_risk():
    activities = [
        ActivityRow("activity_delete", datetime(2026, 9, 1, tzinfo=timezone.utc),
                    "DELETE_RECORD", "deletion_worker", "analytics_platform",
                    "analytics_001", "SUCCESS", "deleted"),
        ActivityRow("activity_sync", datetime(2026, 9, 2, tzinfo=timezone.utc),
                    "SYNC_RECORD", "account_service", "analytics_platform",
                    "analytics_001", "SUCCESS", "synced"),
    ]
    tl = TemporalReconstructor(FakeIndex([], activities))._build_timeline("analytics_001", AUDIT)
    assert tl.state == ResourceState.PRESENT
    assert tl.state_evidence_id == "activity_sync"


def _act(event_type, rid="account_001",
         t=datetime(2026, 9, 1, tzinfo=timezone.utc)):
    return ActivityRow(activity_id=f"activity_{rid}_{event_type}", event_time=t,
                       event_type=event_type, source_system="deletion_worker",
                       target_system="account_service", resource_id=rid,
                       reported_result="SUCCESS", details="")


def test_policy_intent_picks_latest_treatment_op():
    acts = [_act("REDACT_RECORD", t=datetime(2026, 9, 1, tzinfo=timezone.utc)),
            _act("DELETE_RECORD", t=datetime(2026, 9, 3, tzinfo=timezone.utc)),
            _act("ANONYMIZE_RECORD", t=datetime(2026, 9, 5, tzinfo=timezone.utc))]
    assert TemporalReconstructor._policy_intent(acts) == "ANONYMIZE"


def test_policy_intent_ignores_control_and_non_treatment_ops():
    acts = [_act("CHECK_DATA_FLOW"), _act("DISABLE_DATA_FLOW"), _act("BLOCK_RESTORE"),
            _act("SYNC_RECORD"), _act("LINK_RESOURCE_IDENTITY")]
    assert TemporalReconstructor._policy_intent(acts) is None


def test_policy_intent_empty_is_none():
    assert TemporalReconstructor._policy_intent([]) is None


def test_timeline_exposes_policy_intent_from_retain_activity():
    tl = _recon([], [_act("RETAIN_RECORD", rid="audit_record_1")])._build_timeline(
        "audit_record_1", AUDIT)
    assert tl is not None and tl.policy_intent == "RETAIN"


def test_timeline_policy_intent_excludes_post_audit_activity():
    early = _act("ANONYMIZE_RECORD", rid="analytics_1",
                 t=datetime(2026, 9, 1, tzinfo=timezone.utc))
    late = _act("DELETE_RECORD", rid="analytics_1",
                t=datetime(2026, 9, 20, tzinfo=timezone.utc))  # after AUDIT (9/15)
    tl = _recon([], [early, late])._build_timeline("analytics_1", AUDIT)
    assert tl.policy_intent == "ANONYMIZE"


# ---------------------------------------------------------------- subject grounding

def _scoped_index(observations, activities=None):
    """FakeIndex whose identifier lookups return only rows that actually contain
    one of the requested identifiers, mirroring the real inverted index."""
    class Scoped(FakeIndex):
        def observations_for_identifiers(self, idents, before=None):
            wanted = {i.lower() for i in idents}
            out = []
            for ob in observations:
                if before is not None and (ob.captured_at is None
                                           or ob.captured_at > before):
                    continue
                blob = (ob.excerpt + " " +
                        " ".join(str(v) for v in ob.fields.values())).lower()
                if any(w in blob for w in wanted):
                    out.append(ob)
            return out

        def activities_for_identifiers(self, idents, before=None):
            wanted = {i.lower() for i in idents}
            out = []
            for a in (activities or []):
                if before is not None and a.event_time > before:
                    continue
                blob = a.details.lower()
                if a.resource_id in wanted or any(w in blob for w in wanted):
                    out.append(a)
            return out

    return Scoped(observations, activities)


def test_subject_grounded_admits_resource_containing_subject_identifier():
    ob = _obs(ObservationKind.RECORD_PRESENT, "account_001", "account_service",
              email="a@b.com", customer_reference="user_01")
    recon = TemporalReconstructor(_scoped_index([ob]))
    tl = recon._build_timeline("account_001", AUDIT)
    assert recon.subject_grounded("account_001", tl, IDENT, AUDIT)


def test_subject_grounded_via_user_reference_only():
    ob = _obs(ObservationKind.RECORD_PRESENT, "audit_record_1", "security_service",
              subject_reference="user_01", event_name="deletion_reviewed")
    recon = TemporalReconstructor(_scoped_index([ob]))
    tl = recon._build_timeline("audit_record_1", AUDIT)
    assert recon.subject_grounded("audit_record_1", tl, IDENT, AUDIT)


def test_subject_grounded_rejects_unrelated_user_resource():
    decoy = _obs(ObservationKind.RECORD_PRESENT, "export_099", "export_service",
                 owner_email="other@z.com", customer_reference="user_99")
    recon = TemporalReconstructor(_scoped_index([decoy]))
    tl = recon._build_timeline("export_099", AUDIT)
    assert tl is not None and tl.observations  # eligible evidence exists...
    assert not recon.subject_grounded("export_099", tl, IDENT, AUDIT)  # ...but no subject link


def test_subject_grounded_accepts_subject_link_activity():
    link = ActivityRow("activity_link", datetime(2026, 8, 1, tzinfo=timezone.utc),
                       "LINK_RESOURCE_IDENTITY", "data_catalog", "backup_service",
                       "backup_001", "SUCCESS",
                       "Data catalog linked backup_001 to a@b.com and user_01.")
    ob = _obs(ObservationKind.FIELD_VALUE, "backup_001", "backup_service",
              restore_allowed="true")
    recon = TemporalReconstructor(_scoped_index([ob], [link]))
    tl = recon._build_timeline("backup_001", AUDIT)
    assert recon.subject_grounded("backup_001", tl, IDENT, AUDIT)


def test_subject_grounded_rejects_other_users_link_activity():
    link = ActivityRow("activity_link", datetime(2026, 8, 1, tzinfo=timezone.utc),
                       "LINK_RESOURCE_IDENTITY", "data_catalog", "backup_service",
                       "backup_001", "SUCCESS",
                       "Data catalog linked backup_001 to other@z.com and user_99.")
    ob = _obs(ObservationKind.FIELD_VALUE, "backup_001", "backup_service",
              restore_allowed="true")
    recon = TemporalReconstructor(_scoped_index([ob], [link]))
    tl = recon._build_timeline("backup_001", AUDIT)
    assert not recon.subject_grounded("backup_001", tl, IDENT, AUDIT)


def test_subject_grounded_ignores_post_audit_evidence():
    ob = _obs(ObservationKind.RECORD_PRESENT, "account_001", "account_service",
              captured=datetime(2026, 9, 20, tzinfo=timezone.utc), email="a@b.com")
    recon = TemporalReconstructor(_scoped_index([ob]))
    tl = recon._build_timeline("account_001", AUDIT)
    assert not recon.subject_grounded("account_001", tl, IDENT, AUDIT)
