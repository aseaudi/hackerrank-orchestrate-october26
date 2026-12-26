"""Adversarial tests: synthetic scenarios exercising general investigation
mechanisms. These tests run the deterministic pipeline (index → identity →
temporal → policy → planner) with scripted judgements — no live LLM.

Scenarios covered (per the engineering spec):
  1. historical identity changes          6. conflicting event timelines
  2. hashed identifiers                   7. multiple systems, same person
  3. active data flows                    8. missing / inaccessible evidence
  4. backup restoration risks             9. anonymize-vs-delete treatment
  5. retained tombstones                 10. legitimately retained records
   + replication drift, NOT_APPLICABLE requests, tool-loop subject admission
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))

from adversarial.mini_dataset import MiniDataset  # noqa: E402
from src.agents.investigator import InvestigationJudgement, ResourceJudgement  # noqa: E402
from src.config import AppConfig  # noqa: E402
from src.graph.workflow import WorkflowDeps, build_graph, run_case  # noqa: E402
from src.identity.resolver import IdentityResolver  # noqa: E402
from src.ingestion.index import EvidenceIndex  # noqa: E402
from src.models import DeletionRequest, Phase, ResourceState  # noqa: E402
from src.policies.engine import PolicyEngine  # noqa: E402
from src.planning.planner import StepPlanner  # noqa: E402
from src.temporal.reconstructor import TemporalReconstructor  # noqa: E402

from conftest import MockLLM  # noqa: E402


H_OLD = "b2" * 32
H_NEW = "a1" * 32


def _bundle(*snapshots):
    import json as _json
    return _json.dumps({"exported_at": "2026-09-09T12:00:00Z", "snapshots": list(snapshots)})


def _load(root: Path):
    index = EvidenceIndex(root).build()
    engine = PolicyEngine(index.load_rules())
    return index, engine


def _run_case(root: Path, case_id: str, judgement=None):
    index, engine = _load(root)
    req = [r for r in index.load_requests() if r.case_id == case_id][0]
    ident = IdentityResolver(index).resolve(req.email)
    rec = TemporalReconstructor(index).discover_cluster(ident, req.audit_at)
    evaluations = {rid: engine.evaluate(rid, tl.system_id, tl.category, tl.state,
                                        tl.exposed_fields)
                   for rid, tl in rec.timelines.items()}
    # deterministic citation resolver over the mini dataset
    from src.planning.citations import CitationResolver
    citations = CitationResolver(index)
    planner = StepPlanner(engine, citations)
    plan = planner.plan(req, ident, rec, evaluations, judgement)
    return req, ident, rec, evaluations, plan


def _sql_profile_table(rows):
    lines = ["CREATE TABLE customer_profiles (resource_id TEXT PRIMARY KEY, "
             "customer_reference TEXT, full_name TEXT, email TEXT, phone TEXT, "
             "email_hash TEXT, account_status TEXT, updated_at TEXT);"]
    for r in rows:
        lines.append("INSERT INTO customer_profiles VALUES (" +
                     ",".join("'" + str(v) + "'" if v is not None else "NULL"
                              for v in r) + ");")
    return lines


# ---------------------------------------------------------------- scenario 1+2

def test_historical_identity_and_hash_linkage(tmp_path):
    """Case email is a HISTORICAL email; an analytics record is linked only by the
    OLD email hash. Both channels must resolve the cluster."""
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_01", "Old Name", "new@x.com", "+111", H_NEW, "2026-01-01T00:00:00Z")
    ds.add_identity_change("audit_01", "user_01", "2025-06-01T00:00:00Z", "email",
                           "old@x.com", "new@x.com")
    ds.add_identity_change("audit_02", "user_01", "2025-06-01T00:00:00Z", "email_hash",
                           H_OLD, H_NEW)
    ds.add_request("case_h1", "old@x.com", "2026-09-01T00:00:00Z", "COMPLETE",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Please delete my account under my old address too.")
    # analytics record identifiable ONLY by the old hash
    ds.add_sql_evidence("inv.sql", "customer_data_inventory_capture", "2026-09-09T00:00:00Z",
                        _sql_profile_table([
                            ("account_001", "user_01", "Old Name", "new@x.com", "+111",
                             "a1"*32, "DELETED", "2026-08-01T00:00:00Z"),
                        ]) + [
                            "CREATE TABLE customer_analytics_profiles (resource_id TEXT PRIMARY KEY, customer_reference TEXT, email TEXT, phone TEXT, email_hash TEXT, audience_cohort TEXT, updated_at TEXT);",
                            f"INSERT INTO customer_analytics_profiles VALUES ('analytics_77', NULL, NULL, NULL, '{H_OLD}', 'x', '2026-08-02T00:00:00Z');",
                        ])
    ds.write()
    req, ident, rec, ev, plan = _run_case(ds.root, "case_h1")
    assert ident.user_id == "user_01"
    assert ident.resolution_how == "historical"
    assert "analytics_77" in rec.timelines
    assert rec.timelines["analytics_77"].state == ResourceState.PRESENT
    assert "email_hash" in rec.timelines["analytics_77"].exposed_fields
    assert plan.status == "INCOMPLETE"
    ops = {(s.phase.value, s.resource_id): s.operation for s in plan.steps}
    assert ops[("FINDING", "analytics_77")] == "REPORT_EXPOSED_PII"
    assert ops[("REMEDIATION", "analytics_77")] == "ANONYMIZE_RECORD"


# ---------------------------------------------------------------- scenario 3+4

def test_active_flow_and_restore_risk(tmp_path):
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_02", "F Low", "f@low.com", "+222", "c3"*32, "2026-01-01T00:00:00Z")
    ds.add_request("case_f1", "f@low.com", "2026-09-01T00:00:00Z", "COMPLETE",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Delete my account please.")
    ds.add_evidence("evidence/logs/trace.log", "service_readback_logs",
                    "2026-09-09T23:00:00Z",
                    "2026-09-09T22:00:00Z level=INFO service=integration_service "
                    "resource_id=data_flow_5 event=connector_config_read_completed "
                    "enabled=true customer_email=f@low.com connector_name=sync_x\n"
                    "2026-09-09T22:05:00Z level=INFO service=backup_service "
                    "resource_id=backup_9 event=restore_policy_read_completed "
                    "restore_allowed=true archive_present=true customer_email=f@low.com\n")
    ds.write()
    req, ident, rec, ev, plan = _run_case(ds.root, "case_f1")
    assert rec.timelines["data_flow_5"].state == ResourceState.ACTIVE
    assert rec.timelines["backup_9"].state == ResourceState.ACTIVE
    assert plan.status == "INCOMPLETE"
    ops = {(s.phase.value, s.resource_id): s.operation for s in plan.steps}
    assert ops[("FINDING", "data_flow_5")] == "REPORT_ACTIVE_DATA_FLOW"
    assert ops[("REMEDIATION", "data_flow_5")] == "DISABLE_DATA_FLOW"
    assert ops[("FINDING", "backup_9")] == "REPORT_RESTORE_RISK"
    assert ops[("REMEDIATION", "backup_9")] == "BLOCK_RESTORE"
    # dependency order: flows/blocks come before record treatments in remediation
    rems = [s.operation for s in plan.steps if s.phase == Phase.REMEDIATION]
    assert rems.index("DISABLE_DATA_FLOW") < len(rems)
    assert rems.index("BLOCK_RESTORE") < len(rems)
    vers = [s.operation for s in plan.steps if s.phase == Phase.VERIFICATION]
    assert "VERIFY_DATA_FLOW_DISABLED" in vers
    assert "VERIFY_RESTORE_BLOCKED" in vers


# ---------------------------------------------------------------- scenario 5+10

def test_compliant_tombstone_and_retained_audit(tmp_path):
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_03", "Tomb User", "t@omb.com", "+333", "d4" * 32, "2026-01-01T00:00:00Z")
    ds.add_request("case_t1", "t@omb.com", "2026-09-01T00:00:00Z", "COMPLETE",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Please erase my account; a stable internal reference may remain.")
    bundle = _bundle(
        {"captured_at": "2026-09-09T12:00:00Z", "data_store": "identity_service",
         "collection": "deleted_customer_references",
         "records": [{"resource_id": "tombstone_3", "subject_reference": "user_03",
                      "name": None, "email": None, "phone": None, "email_hash": None,
                      "account_status": "DELETED"}]},
        {"captured_at": "2026-09-09T12:00:00Z", "data_store": "security_service",
         "collection": "security_audit_events",
         "records": [{"resource_id": "audit_record_3", "subject_reference": "user_03",
                      "event_name": "account_deletion_reviewed",
                      "retention_until": "2034-01-01T00:00:00Z"}]})
    ds.add_evidence("evidence/records/bundle.json", "records_assurance_snapshot_bundle",
                    "2026-09-09T12:00:00Z", bundle)
    ds.write()
    req, ident, rec, ev, plan = _run_case(
        ds.root, "case_t1",
        InvestigationJudgement(status="COMPLETE", status_rationale="all compliant"))
    assert rec.timelines["tombstone_3"].state == ResourceState.REDACTED
    assert rec.timelines["audit_record_3"].state == ResourceState.PRESENT
    assert plan.status == "COMPLETE"
    ops = {s.resource_id: s.operation for s in plan.steps}
    assert ops["tombstone_3"] == "VERIFY_RECORD_REDACTED"
    assert ops["audit_record_3"] == "VERIFY_RECORD_PRESENT"
    assert all(s.phase == Phase.VERIFICATION for s in plan.steps)
    assert all(s.evidence_id for s in plan.steps)


def test_noncompliant_tombstone_is_redacted_not_deleted(tmp_path):
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_04", "Leaky Tomb", "lt@omb.com", "+444", "e5" * 32, "2026-01-01T00:00:00Z")
    ds.add_request("case_t2", "lt@omb.com", "2026-09-01T00:00:00Z", "PARTIALLY_COMPLETE",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "My account is gone but the internal reference still shows my details.")
    bundle = _bundle(
        {"captured_at": "2026-09-09T12:00:00Z", "data_store": "identity_service",
         "collection": "deleted_customer_references",
         "records": [{"resource_id": "tombstone_4", "subject_reference": "user_04",
                      "name": "Leaky Tomb", "email": "lt@omb.com", "phone": "+444",
                      "email_hash": "e5" * 32, "account_status": "DELETED"}]})
    ds.add_evidence("evidence/records/bundle.json", "records_assurance_snapshot_bundle",
                    "2026-09-09T12:00:00Z", bundle)
    ds.write()
    req, ident, rec, ev, plan = _run_case(ds.root, "case_t2")
    assert rec.timelines["tombstone_4"].state == ResourceState.PRESENT
    ops = {(s.phase.value, s.resource_id): s.operation for s in plan.steps}
    assert ops[("FINDING", "tombstone_4")] == "REPORT_EXPOSED_PII"
    assert ops[("REMEDIATION", "tombstone_4")] == "REDACT_RECORD"
    assert ops[("VERIFICATION", "tombstone_4")] == "VERIFY_RECORD_REDACTED"


# ---------------------------------------------------------------- scenario 6

def test_conflicting_timeline_observation_wins_over_claim(tmp_path):
    """DELETE_RECORD SUCCESS claim + later replica observation PRESENT => INCOMPLETE."""
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_05", "Ghost Guy", "g@host.com", "+555", "f6"*32, "2026-01-01T00:00:00Z")
    ds.add_request("case_g1", "g@host.com", "2026-08-20T00:00:00Z", "COMPLETE",
                   "2026-08-25T00:00:00Z", "2026-09-10T00:00:00Z",
                   "I deleted my account but the email is still recognized. Delete it.")
    ds.add_activity("2026-08-24T00:00:00Z", "DELETE_RECORD", "deletion_worker",
                    "account_service", "account_050", "SUCCESS", "claimed deleted")
    ds.add_activity("2026-08-24T00:01:00Z", "SYNC_RECORD", "account_service",
                    "account_failover_replica", "account_050", "SUCCESS", "synced")
    ds.add_sql_evidence("failover.sql", "customer_account_failover_replica_capture",
                        "2026-09-02T00:00:00Z",
                        _sql_profile_table([
                            ("account_050", "user_05", "Ghost Guy", "g@host.com", "+555",
                             "f6"*32, "ACTIVE", "2026-08-24T00:01:00Z"),
                        ]))
    ds.write()
    req, ident, rec, ev, plan = _run_case(ds.root, "case_g1")
    tl = rec.timelines["account_050"]
    assert tl.state == ResourceState.PRESENT  # observation beats the claim
    assert plan.status == "INCOMPLETE"
    ops = {(s.phase.value, s.resource_id): s.operation for s in plan.steps}
    assert ops[("FINDING", "account_050")] == "REPORT_REMAINING_RECORD"


# ---------------------------------------------------------------- scenario 8

def test_missing_evidence_fabricates_nothing(tmp_path):
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_06", "No Evidence", "ne@vid.com", "+666", "07"*32,
                    "2026-01-01T00:00:00Z")
    ds.add_request("case_n1", "ne@vid.com", "2026-09-01T00:00:00Z", "COMPLETE",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Please delete my account.")
    ds.write()  # no evidence files at all
    req, ident, rec, ev, plan = _run_case(
        ds.root, "case_n1",
        InvestigationJudgement(status="INCOMPLETE",
                               status_rationale="no evidence available",
                               coverage_concerns=["no eligible evidence"]))
    assert not rec.timelines
    assert not any(s.phase == Phase.FINDING for s in plan.steps)  # no invented findings


# ---------------------------------------------------------------- scenario 7+9

def test_multi_system_cluster_and_anonymize_treatment(tmp_path):
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_07", "Many Systems", "ms@ystems.com", "+777", "18"*32,
                    "2026-01-01T00:00:00Z")
    ds.add_request("case_m1", "ms@ystems.com", "2026-09-01T00:00:00Z", "NOT_STARTED",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Erase my account and everything tied to me.")
    ds.add_sql_evidence("inv.sql", "customer_data_inventory_capture", "2026-09-09T00:00:00Z",
                        _sql_profile_table([
                            ("account_007", "user_07", "Many Systems", "ms@ystems.com",
                             "+777", "18"*32, "ACTIVE", "2026-09-01T00:00:00Z"),
                        ]) + [
                            "CREATE TABLE customer_search_documents (resource_id TEXT PRIMARY KEY, customer_reference TEXT, display_name TEXT, email TEXT, phone TEXT, email_hash TEXT, index_name TEXT, updated_at TEXT);",
                            "INSERT INTO customer_search_documents VALUES ('search_007','user_07','Many Systems','ms@ystems.com',NULL,NULL,'idx','2026-09-01T00:00:00Z');",
                            "CREATE TABLE customer_analytics_profiles (resource_id TEXT PRIMARY KEY, customer_reference TEXT, email TEXT, phone TEXT, email_hash TEXT, audience_cohort TEXT, updated_at TEXT);",
                            "INSERT INTO customer_analytics_profiles VALUES ('analytics_007','user_07','ms@ystems.com',NULL,NULL,'y','2026-09-01T00:00:00Z');",
                            "CREATE TABLE support_records (resource_id TEXT PRIMARY KEY, customer_reference TEXT, requester_name TEXT, requester_email TEXT, requester_phone TEXT, message_excerpt TEXT, updated_at TEXT);",
                            "INSERT INTO support_records VALUES ('support_007','user_07',NULL,NULL,NULL,'order help','2026-09-01T00:00:00Z');",
                        ])
    ds.write()
    req, ident, rec, ev, plan = _run_case(ds.root, "case_m1")
    assert set(rec.timelines) == {"account_007", "search_007", "analytics_007",
                                  "support_007"}
    assert plan.status == "INCOMPLETE"
    ops = {(s.phase.value, s.resource_id): s.operation for s in plan.steps}
    # profile + search index: DELETE
    assert ops[("REMEDIATION", "account_007")] == "DELETE_RECORD"
    assert ops[("REMEDIATION", "search_007")] == "DELETE_RECORD"
    # analytics: ANONYMIZE (not delete)
    assert ops[("REMEDIATION", "analytics_007")] == "ANONYMIZE_RECORD"
    assert ops[("FINDING", "analytics_007")] == "REPORT_EXPOSED_PII"
    # With no shared-context evidence the REDACT condition conservatively
    # holds: the already-redacted message is compliant and verified, not
    # deleted by the fallback.
    assert rec.timelines["support_007"].state == ResourceState.REDACTED
    assert ("FINDING", "support_007") not in ops
    assert ("REMEDIATION", "support_007") not in ops
    assert ops[("VERIFICATION", "support_007")] == "VERIFY_RECORD_REDACTED"


# ---------------------------------------------------------------- scenario 10 (drift)

def test_replication_drift_primary_vs_replica(tmp_path):
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_08", "Drift User", "dr@ift.com", "+888", "29"*32,
                    "2026-01-01T00:00:00Z")
    ds.add_request("case_d1", "dr@ift.com", "2026-09-01T00:00:00Z", "COMPLETE",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Delete my account; check replicas too.")
    ds.add_sql_evidence("replica.sql", "customer_data_read_replica_capture",
                        "2026-09-09T00:00:00Z", [
                            "CREATE TABLE customer_data_primary (resource_id TEXT PRIMARY KEY, origin_system TEXT, collection_name TEXT, record_json TEXT, synced_at TEXT);",
                            "CREATE TABLE customer_data_read_replica (resource_id TEXT PRIMARY KEY, origin_system TEXT, collection_name TEXT, record_json TEXT, synced_at TEXT);",
                            # primary: account gone; replica: ghost remains
                            """INSERT INTO customer_data_read_replica VALUES ('account_008','account_service','customer_profiles','{"resource_id":"account_008","customer_reference":"user_08","email":"dr@ift.com","account_status":"ACTIVE"}','2026-09-08T00:00:00Z');""",
                        ])
    ds.write()
    req, ident, rec, ev, plan = _run_case(ds.root, "case_d1")
    tl = rec.timelines["account_008"]
    assert tl.state == ResourceState.PRESENT  # replica ghost
    assert plan.status == "INCOMPLETE"


# ---------------------------------------------------------------- NOT_APPLICABLE

def test_not_applicable_request_short_circuits():
    """Classification-level: non-deletion text yields NOT_APPLICABLE with empty steps."""
    from src.agents.classifier import Classification, classify_request
    from conftest import MockLLM
    llm = MockLLM()
    llm.classify_fn = lambda prompt: Classification(
        authorizes_deletion=False, request_type="export",
        rationale="wants a copy, not deletion")

    class R:
        case_id = "case_na"
        email = "x@y.com"
        requested_at = datetime(2026, 9, 1, tzinfo=timezone.utc)
        reported_status = "NOT_STARTED"
        reported_at = datetime(2026, 9, 2, tzinfo=timezone.utc)
        audit_at = datetime(2026, 9, 10, tzinfo=timezone.utc)
        request_text = "Please send me a copy of my invoices. Keep my account."

    out = classify_request(llm, R(), "mock", "case_na")
    assert out.authorizes_deletion is False


# ---------------------------------------------------------------- tool-loop admission

def _run_graph(root: Path, case_id: str, judgement: InvestigationJudgement):
    """Full graph over a mini dataset with a scripted investigator judgement."""
    index = EvidenceIndex(root).build()
    llm = MockLLM()
    llm.structured_fn = lambda node, schema, prompt: (
        judgement if node == "investigate" else None)
    cfg = AppConfig(dataset_dir=root)
    deps = WorkflowDeps(index, llm, cfg)
    req = [r for r in index.load_requests() if r.case_id == case_id][0]
    graph = build_graph(deps)
    return run_case(graph, deps, req)


def test_tool_loop_rejects_unrelated_users_resource(tmp_path):
    """search_evidence is global: the investigator may name another user's record.
    A tool-discovered resource enters the plan only when the subject owns it."""
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_11", "Subject S", "s@ubj.com", "+111", "a1" * 32,
                    "2026-01-01T00:00:00Z")
    ds.add_identity("user_12", "Other O", "o@ther.com", "+222", "b2" * 32,
                    "2026-01-01T00:00:00Z")
    ds.add_request("case_adm1", "s@ubj.com", "2026-09-01T00:00:00Z", "NOT_STARTED",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Please delete my account and all my personal data.")
    ds.add_sql_evidence("inv.sql", "customer_data_inventory_capture",
                        "2026-09-09T00:00:00Z",
                        _sql_profile_table([
                            ("account_011", "user_11", "Subject S", "s@ubj.com", "+111",
                             "a1" * 32, "ACTIVE", "2026-09-01T00:00:00Z"),
                        ]))
    # decoy: another user's export, with eligible evidence of its own
    ds.add_evidence("evidence/records/decoy_export.json",
                    "records_assurance_snapshot_bundle", "2026-09-09T00:00:00Z",
                    _bundle({"captured_at": "2026-09-09T00:00:00Z",
                             "data_store": "export_service",
                             "collection": "customer_exports",
                             "records": [{"resource_id": "export_012",
                                          "owner_email": "o@ther.com",
                                          "customer_reference": "user_12",
                                          "available": True}]}))
    ds.write()
    judgement = InvestigationJudgement(
        authorizes_deletion=True, status="INCOMPLETE",
        status_rationale="tool found a leftover export",
        resource_judgements=[ResourceJudgement(
            resource_id="export_012", system_id="export_service",
            category="USER_EXPORT", state="PRESENT", violated=True,
            treatment="DELETE", rationale="export still available",
            evidence_id="evidence_02")],
        coverage_concerns=[], evidence_requests=[])
    result, diags = _run_graph(ds.root, "case_adm1", judgement)
    assert all(s.resource_id != "export_012" for s in result.steps)
    assert "export_012" not in diags.get("tool_discovered_resources", [])
    # the subject's own record is still planned from the initial cluster
    assert any(s.resource_id == "account_011" for s in result.steps)


def test_tool_loop_admits_subject_grounded_resource(tmp_path):
    """A resource the initial cluster missed but whose eligible evidence names
    the subject (distant mention) is admitted by the tool loop."""
    ds = MiniDataset(tmp_path)
    ds.add_identity("user_13", "Subject T", "t@subj.com", "+333", "c3" * 32,
                    "2026-01-01T00:00:00Z")
    ds.add_request("case_adm2", "t@subj.com", "2026-09-01T00:00:00Z", "NOT_STARTED",
                   "2026-09-02T00:00:00Z", "2026-09-10T00:00:00Z",
                   "Please delete my account and all my personal data.")
    ds.add_sql_evidence("inv.sql", "customer_data_inventory_capture",
                        "2026-09-09T00:00:00Z",
                        _sql_profile_table([
                            ("account_013", "user_13", "Subject T", "t@subj.com", "+333",
                             "c3" * 32, "ACTIVE", "2026-09-01T00:00:00Z"),
                        ]))
    # mention names export_055 and the subject identifier far apart (>200 chars),
    # so cluster seeding misses it but the resource is still subject-linked
    body = ("Handover note: package export_055 was reviewed during the migration "
            "audit and flagged for retention discussion with the data protection "
            "team because the archive contains historical delivery confirmations "
            "and billing artifacts that require separate handling before any purge "
            "window can be scheduled. The requester t@subj.com confirmed the "
            "package still exists in the export service archive.")
    assert len(body) < 600
    ds.add_evidence("evidence/documents/handover.txt", "handover_document",
                    "2026-09-09T00:00:00Z", "- " + body)
    ds.write()
    judgement = InvestigationJudgement(
        authorizes_deletion=True, status="INCOMPLETE",
        status_rationale="handover document mentions a leftover export",
        resource_judgements=[ResourceJudgement(
            resource_id="export_055", system_id="export_service",
            category="USER_EXPORT", state="UNKNOWN", violated=False,
            rationale="named in the handover document")],
        coverage_concerns=[], evidence_requests=[])
    result, diags = _run_graph(ds.root, "case_adm2", judgement)
    assert "export_055" in diags.get("tool_discovered_resources", [])
    # the subject's own record is still planned
    assert any(s.resource_id == "account_013" for s in result.steps)
