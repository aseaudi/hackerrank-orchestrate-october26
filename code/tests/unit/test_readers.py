"""Unit tests for format readers (SQL/JSON/log/txt) and temporal parsing."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from src.ingestion.readers import (EvidenceFile, ObservationKind, parse_ts,
                                   read_json_file, read_log_file, read_sql_file,
                                   read_txt_file, identifiers_in_text, _extract_kv)
from src.llm.client import _extract_json as client_extract_json


def _ev(file_id="evidence_99", path="x.sql", captured="2026-05-01T00:00:00Z"):
    return EvidenceFile(file_id=file_id, file_path=path, origin="test",
                        captured_at=parse_ts(captured))


def test_parse_ts():
    assert parse_ts("2026-05-01T12:00:00Z") == datetime(2026, 5, 1, 12, tzinfo=timezone.utc)
    assert parse_ts("2026-05-01T12:00:00+02:00") == datetime(2026, 5, 1, 10, tzinfo=timezone.utc)
    assert parse_ts(None) is None
    assert parse_ts("garbage") is None


def test_identifier_extraction_includes_secondary_resource_families():
    found = identifiers_in_text("cache_1 object_2 email_delivery_3")['resources']
    assert found == {"cache_1", "object_2", "email_delivery_3"}


def test_sql_reader_inventory_style(tmp_path):
    sql = """
BEGIN TRANSACTION;
CREATE TABLE customer_profiles (resource_id TEXT PRIMARY KEY, customer_reference TEXT,
  full_name TEXT, email TEXT, phone TEXT, email_hash TEXT, account_status TEXT NOT NULL,
  updated_at TEXT NOT NULL);
INSERT INTO customer_profiles VALUES ('account_001','user_01','A B','a@b.com','+1 555',
  'abc123','ACTIVE','2026-04-30T00:00:00Z');
COMMIT;
"""
    p = tmp_path / "inv.sql"
    p.write_text(sql)
    ev = _ev(path=str(p))
    obs = read_sql_file(ev, tmp_path)
    assert len(obs) == 1
    o = obs[0]
    assert o.kind == ObservationKind.RECORD_PRESENT
    assert o.system == "account_service"
    assert o.resource_id == "account_001"
    assert o.fields["email"] == "a@b.com"


def test_sql_reader_generic_replica_with_drift(tmp_path):
    sql = """
CREATE TABLE customer_data_primary (resource_id TEXT PRIMARY KEY, origin_system TEXT,
  collection_name TEXT, record_json TEXT, synced_at TEXT);
CREATE TABLE customer_data_read_replica (resource_id TEXT PRIMARY KEY, origin_system TEXT,
  collection_name TEXT, record_json TEXT, synced_at TEXT);
INSERT INTO customer_data_primary VALUES ('account_002','account_service','customer_profiles',
  '{"resource_id":"account_002","customer_reference":"user_02","email":"x@y.com"}','2026-04-30T00:00:00Z');
INSERT INTO customer_data_read_replica VALUES ('account_002','account_service','customer_profiles',
  '{"resource_id":"account_002","customer_reference":"user_02","email":"x@y.com"}','2026-04-29T00:00:00Z');
INSERT INTO customer_data_read_replica VALUES ('account_003','account_service','customer_profiles',
  '{"resource_id":"account_003","customer_reference":"user_03","email":"z@w.com"}','2026-04-29T00:00:00Z');
"""
    p = tmp_path / "replica.sql"
    p.write_text(sql)
    obs = read_sql_file(_ev(path=str(p)), tmp_path)
    by_res = {}
    for o in obs:
        by_res.setdefault(o.resource_id, []).append(o)
    assert len(by_res["account_002"]) == 2   # primary + replica (drift evidence)
    assert len(by_res["account_003"]) == 1   # replica-only ghost


def test_sql_reader_manifest_time_overrides_sql_header(tmp_path):
    sql = """-- Captured at: 2026-01-01T00:00:00Z
CREATE TABLE customer_profiles (resource_id TEXT PRIMARY KEY, email TEXT);
INSERT INTO customer_profiles VALUES ('account_001','a@b.com');
"""
    p = tmp_path / "header.sql"
    p.write_text(sql)
    obs = read_sql_file(_ev(path=str(p), captured="2026-09-17T12:00:00Z"), tmp_path)
    assert len(obs) == 1
    assert obs[0].captured_at == parse_ts("2026-09-17T12:00:00Z")


def test_json_reader_snapshot_bundle_uses_manifest_time(tmp_path):
    data = {
        "exported_at": "2026-09-17T12:00:00Z",
        "snapshots": [
            {"captured_at": "2026-09-15T12:00:00Z", "data_store": "account_service",
             "collection": "customer_profiles",
             "records": [{"resource_id": "account_009", "email": "q@r.com"}]},
            {"captured_at": "2026-09-15T12:00:00Z", "data_store": "analytics_platform",
             "collection": "customer_analytics_reports", "records": []},
        ],
    }
    p = tmp_path / "bundle.json"
    p.write_text(json.dumps(data))
    ev = _ev(file_id="evidence_02", path=str(p), captured="2026-09-17T12:00:00Z")
    obs = read_json_file(ev, tmp_path)
    present = [o for o in obs if o.kind == ObservationKind.RECORD_PRESENT]
    assert len(present) == 1
    # eligibility must key on the MANIFEST capture time
    assert present[0].captured_at == parse_ts("2026-09-17T12:00:00Z")
    assert present[0].observed_at == parse_ts("2026-09-15T12:00:00Z")
    # empty collection still yields a coverage marker
    markers = [o for o in obs if o.fields.get("collection_scanned")]
    assert len(markers) == 1


def test_json_reader_keeps_result_state_field(tmp_path):
    # lookup-style records carry the record's terminal state in `result`; the
    # field must survive so state derivation can read it.
    data = {"records": [
        {"resource_id": "backup_1668", "record_type": "BACKUP_ARCHIVE",
         "result": "ACTIVE", "subject_reference": "y@x.com"},
        {"resource_id": "account_022", "record_type": "USER_PROFILE",
         "result": "NOT_FOUND", "subject_reference": "z@w.com"},
    ]}
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(data))
    obs = read_json_file(_ev(path=str(p)), tmp_path)
    by_rid = {o.resource_id: o for o in obs if o.resource_id}
    assert by_rid["backup_1668"].kind == ObservationKind.RECORD_PRESENT
    assert by_rid["backup_1668"].fields.get("result") == "ACTIVE"
    # lookup outcomes still resolve through observation kind
    assert by_rid["account_022"].kind == ObservationKind.RECORD_ABSENT


def test_log_reader_kv_and_state(tmp_path):
    lines = [
        '2026-09-11T06:55:19Z level=DEBUG service=account_service trace_id=rb-1 resource_id=account_6070 lookup_key=ana.k6978@zoho.com event=profile_lookup_started',
        '2026-09-11T06:55:19Z level=INFO service=account_service trace_id=rb-1 resource_id=account_6070 event=profile_lookup_completed rows=0 http_status=404',
        '2026-09-11T07:28:48Z level=INFO service=security_service trace_id=rb-2 resource_id=audit_record_5710 event=audit_record_read_completed rows=1 subject_reference=user_71 retention_until=2031-12-31T23:59:59Z',
        '2026-09-11T07:00:00Z level=INFO service=integration_service resource_id=data_flow_1 event=connector_heartbeat enabled=true',
        '2026-09-11T07:00:00Z level=INFO service=backup_service resource_id=backup_1 event=restore_policy_read_completed restore_allowed=true archive_present=true',
    ]
    p = tmp_path / "trace.log"
    p.write_text("\n".join(lines))
    obs = read_log_file(_ev(path=str(p)), tmp_path)
    by = {(o.resource_id, o.kind): o for o in obs if o.resource_id}
    assert ("account_6070", ObservationKind.RECORD_ABSENT) in by
    assert ("audit_record_5710", ObservationKind.RECORD_PRESENT) in by
    assert by[("audit_record_5710", ObservationKind.RECORD_PRESENT)].fields["subject_reference"] == "user_71"
    # started line carries the identifier as a mention (linkage)
    started = [o for o in obs if o.excerpt.endswith("event=profile_lookup_started")]
    assert started and "ana.k6978@zoho.com" in started[0].excerpt


def test_log_reader_blank_lines_keep_excerpt_alignment(tmp_path):
    lines = [
        '2026-09-11T06:55:19Z level=INFO service=account_service trace_id=rb-1 resource_id=account_6070 event=profile_lookup_completed rows=1',
        '',
        '   ',
        '2026-09-11T07:28:48Z INFO service=downstream_delivery_service '
        'event=record_lookup seq=1 system="account_service" resource_id="account_022" '
        'record_type="USER_PROFILE" result="NOT_FOUND" subject_reference="z@w.com"',
    ]
    p = tmp_path / "blank.log"
    p.write_text("\n".join(lines))
    obs = read_log_file(_ev(path=str(p)), tmp_path)
    lookup = [o for o in obs if o.resource_id == "account_022"]
    assert len(lookup) == 1
    assert "account_022" in lookup[0].excerpt
    assert "record_lookup" in lookup[0].excerpt
    assert lookup[0].fields["result"] == "NOT_FOUND"


def test_log_reader_trace_correlation(tmp_path):
    lines = [
        '2026-04-19T06:58:49Z {"severity":"DEBUG","logger":"account_service","service":"account_service","trace_id":"tr-1","event":"profile_lookup_started","lookup_key":"m.khumalo88@gmail.com"}',
        '2026-04-19T06:58:59Z {"severity":"INFO","logger":"account_service","service":"account_service","trace_id":"tr-1","resource_id":"account_9205","event":"profile_lookup_completed","rows":"0","http_status":"404"}',
    ]
    p = tmp_path / "jsonl.log"
    p.write_text("\n".join(lines))
    obs = read_log_file(_ev(path=str(p)), tmp_path)
    completed = [o for o in obs if o.resource_id == "account_9205"
                 and o.kind == ObservationKind.RECORD_ABSENT]
    assert completed
    # trace context merged: the completed line inherits the lookup key
    assert "m.khumalo88@gmail.com" in (completed[0].excerpt + json.dumps(completed[0].fields))


def test_log_reader_nested_quoted_message(tmp_path):
    line = ('2026-06-08T09:54:05Z requestId=tr-1 level=INFO function=search_service '
            'message="instance=\\"search-4\\" resource_id=\\"search_1730\\" '
            'event=\\"index_query_completed\\" result=\\"hit\\" '
            'correlation_key=\\"farah-najjar@gmail.com\\""')
    p = tmp_path / "cloud.log"
    p.write_text(line)
    obs = read_log_file(_ev(path=str(p)), tmp_path)
    hit = [o for o in obs if o.resource_id == "search_1730"
           and o.kind == ObservationKind.RECORD_PRESENT]
    assert hit
    assert hit[0].fields.get("correlation_key") == "farah-najjar@gmail.com"


def test_log_reader_record_lookup_format(tmp_path):
    line = ('2026-03-15T07:00:00Z INFO service=downstream_delivery_service '
            'event=record_lookup seq=1 system="account_service" resource_id="account_022" '
            'record_type="USER_PROFILE" result="NOT_FOUND" subject_reference="z@w.com"')
    p = tmp_path / "lookup.log"
    p.write_text(line)
    obs = read_log_file(_ev(path=str(p)), tmp_path)
    assert any(o.kind == ObservationKind.RECORD_ABSENT and o.resource_id == "account_022"
               for o in obs)


def test_txt_handover_reader(tmp_path):
    text = ("CUSTOMER PLATFORM - SHIFT HANDOVER\n"
            "- 2026-10-01T12:00:00Z | account_service | account_5823 | USER_PROFILE | NOT_FOUND | aadebayo3975@fastmail.com\n"
            "- 2026-10-01T12:00:00Z | search_service | search_5575 | SEARCH_INDEX_ENTRY | FOUND | aadebayo3975@fastmail.com\n")
    p = tmp_path / "handover.txt"
    p.write_text(text)
    obs = read_txt_file(_ev(path=str(p)), tmp_path)
    kinds = {o.resource_id: o.kind for o in obs}
    assert kinds["account_5823"] == ObservationKind.RECORD_ABSENT
    assert kinds["search_5575"] == ObservationKind.RECORD_PRESENT


def test_extract_kv_inner():
    kv = _extract_kv('message="resource_id=\\"search_1\\" event=\\"x_completed\\" result=\\"hit\\""')
    assert kv.get("resource_id") == "search_1"
    assert kv.get("result") == "hit"


def test_extract_json_truncated_repair():
    truncated = '{"status": "INCOMPLETE", "resource_judgements": [{"resource_id": "a_1", "state": "PRESENT", "violated": true, "rationale": "x"'
    out = client_extract_json(truncated)
    assert out is not None
    assert out["status"] == "INCOMPLETE"
    assert out["resource_judgements"][0]["resource_id"] == "a_1"


def test_cached_text_avoids_basename_collision(tmp_path, monkeypatch):
    """Two different files sharing a basename, mtime, and size in different
    directories must not collide onto one cache entry (code review #18). The
    cache key is derived from the full resolved path, so each file gets its own
    extracted text."""
    import os
    import subprocess as _sp

    from src.ingestion import readers
    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")
    d1 = tmp_path / "dir1"
    d2 = tmp_path / "dir2"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "doc.pdf"
    f2 = d2 / "doc.pdf"
    f1.write_bytes(b"AAAA")
    f2.write_bytes(b"BBBB")
    # identical mtime and size: the old basename-based key would collide
    os.utime(f1, (1000, 1000))
    os.utime(f2, (1000, 1000))

    def fake_run(cmd, **kw):
        content = "CONTENT-1" if cmd[1] == str(f1) else "CONTENT-2"
        return _sp.CompletedProcess(cmd, 0, stdout=content, stderr="")

    monkeypatch.setattr(readers.subprocess, "run", fake_run)

    assert readers._cached_text(f1, "pdftotext", ["-layout"]) == "CONTENT-1"
    # the second file must return its OWN text, not the first file's cached entry
    assert readers._cached_text(f2, "pdftotext", ["-layout"]) == "CONTENT-2"


def test_cached_text_does_not_cache_failures(tmp_path, monkeypatch):
    """A non-zero tool exit must not be cached as a valid extraction (code review
    #20); a later run must retry the tool instead of replaying the failure."""
    import subprocess as _sp

    from src.ingestion import readers
    monkeypatch.setattr(readers, "CACHE_DIR", tmp_path / "cache")
    f = tmp_path / "doc.pdf"
    f.write_bytes(b"AAAA")

    def fail_run(cmd, **kw):
        return _sp.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    monkeypatch.setattr(readers.subprocess, "run", fail_run)
    out = readers._cached_text(f, "pdftotext", ["-layout"])
    assert "failed rc=1" in out
    # nothing was cached, so the next call must actually re-run the tool
    calls = []

    def ok_run(cmd, **kw):
        calls.append(1)
        return _sp.CompletedProcess(cmd, 0, stdout="CONTENT", stderr="")

    monkeypatch.setattr(readers.subprocess, "run", ok_run)
    assert readers._cached_text(f, "pdftotext", ["-layout"]) == "CONTENT"
    assert len(calls) == 1
