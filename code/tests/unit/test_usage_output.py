"""Unit tests for the usage ledger and output serialization/validation."""
from __future__ import annotations

import csv
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.llm.usage import UsageLedger, UsageRecord
from src.models import (CaseResult, DeletionRequest, DeletionStatus, Phase, Step)
from src.output.serializer import serialize_steps, write_output_csv
from src.output.validator import validate_output_file, validate_steps


def test_ledger_thread_safe():
    ledger = UsageLedger()
    def worker(n):
        for i in range(50):
            ledger.record(UsageRecord(case_id=f"c{n}", node="n", agent="a",
                                      provider="p", model="m", prompt_tokens=10,
                                      completion_tokens=5, success=True))
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(ledger.records) == 400
    s = ledger.summary()
    assert s["calls"] == 400
    assert s["prompt_tokens"] == 4000
    assert s["completion_tokens"] == 2000


def test_ledger_cost_and_failures():
    ledger = UsageLedger()
    ledger.record(UsageRecord(case_id="c", node="n", agent="a", provider="p",
                              model="vertex_ai/claude-sonnet-5", prompt_tokens=1_000_000,
                              completion_tokens=0, success=True))
    ledger.record(UsageRecord(case_id="c", node="n", agent="a", provider="p",
                              model="m", success=False, error="boom"))
    s = ledger.summary()
    assert s["failures"] == 1
    assert s["cost_usd"] == pytest.approx(3.0, rel=1e-6)  # 1M input @ $3/1M


def _steps():
    return [
        Step(step_no=1, phase=Phase.FINDING, system_id="search_service",
             resource_id="search_001", operation="REPORT_REMAINING_RECORD",
             state="PRESENT", evidence_id="evidence_01"),
        Step(step_no=2, phase=Phase.REMEDIATION, system_id="search_service",
             resource_id="search_001", operation="DELETE_RECORD", state="ABSENT",
             evidence_id=""),
        Step(step_no=3, phase=Phase.VERIFICATION, system_id="search_service",
             resource_id="search_001", operation="VERIFY_RECORD_ABSENT", state="ABSENT",
             evidence_id=""),
    ]


def test_serialize_steps_roundtrip():
    out = json.loads(serialize_steps(_steps()))
    assert out[0]["step_no"] == 1
    assert out[1]["evidence_id"] == ""


def test_write_output_csv_sorted_and_escaped(tmp_path):
    results = [
        CaseResult(case_id="case_02", deletion_status=DeletionStatus.NOT_APPLICABLE, steps=[]),
        CaseResult(case_id="case_01", deletion_status=DeletionStatus.INCOMPLETE,
                   steps=_steps()),
    ]
    p = tmp_path / "out.csv"
    write_output_csv(p, results)
    rows = list(csv.DictReader(open(p)))
    assert [r["case_id"] for r in rows] == ["case_01", "case_02"]
    assert rows[1]["steps_json"] == "[]"
    # CSV escaping survives round-trip (quotes in JSON)
    assert json.loads(rows[0]["steps_json"])[0]["operation"] == "REPORT_REMAINING_RECORD"


class FakeReq:
    case_id = "case_01"
    audit_at = datetime(2026, 9, 15, 12, 0, tzinfo=timezone.utc)


class FakeFile:
    def __init__(self, captured):
        self.captured_at = captured


class FakeIndex:
    def __init__(self, files):
        self.evidence_files = files


def test_validate_steps_evidence_rules():
    idx = FakeIndex({"evidence_01": FakeFile(datetime(2026, 9, 1, tzinfo=timezone.utc)),
                     "evidence_late": FakeFile(datetime(2026, 9, 20, tzinfo=timezone.utc))})
    req = FakeReq()
    steps = _steps()
    assert validate_steps("INCOMPLETE", steps, req, idx) == []
    # finding citing after-audit evidence is invalid
    bad = [Step(step_no=1, phase=Phase.FINDING, system_id="s", resource_id="r",
                operation="REPORT_REMAINING_RECORD", state="PRESENT",
                evidence_id="evidence_late")]
    problems = validate_steps("INCOMPLETE", bad, req, idx)
    assert any("late" in p for p in problems)
    # remediation with evidence is invalid for INCOMPLETE
    bad2 = [Step(step_no=1, phase=Phase.REMEDIATION, system_id="s", resource_id="r",
                 operation="DELETE_RECORD", state="ABSENT", evidence_id="evidence_01")]
    assert validate_steps("INCOMPLETE", bad2, req, idx)
    # COMPLETE verification without evidence is invalid
    bad3 = [Step(step_no=1, phase=Phase.VERIFICATION, system_id="s", resource_id="r",
                 operation="VERIFY_RECORD_ABSENT", state="ABSENT", evidence_id="")]
    assert validate_steps("COMPLETE", bad3, req, idx)
    # NOT_APPLICABLE must be empty
    assert validate_steps("NOT_APPLICABLE", _steps(), req, idx)


def test_validate_output_file_rejects_complete_with_non_verification_steps(tmp_path):
    import csv as _csv
    import json as _json
    ds = tmp_path / "dataset"
    ds.mkdir()
    req_csv = ds / "deletion_requests.csv"
    req_csv.write_text("case_id,email\ncase_a,a@a.com\n")
    steps = [{"step_no": 1, "phase": "REMEDIATION", "system_id": "s", "resource_id": "r",
              "operation": "DELETE_RECORD", "state": "ABSENT", "evidence_id": ""}]
    out = tmp_path / "out.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = _csv.writer(fh)
        wr.writerow(["case_id", "deletion_status", "steps_json"])
        wr.writerow(["case_a", "COMPLETE", _json.dumps(steps)])
    problems = validate_output_file(out, req_csv)
    assert any("non-VERIFICATION" in p for p in problems)


def test_validate_output_file_detects_problems(tmp_path):
    ds = tmp_path / "dataset"
    ds.mkdir()
    req_csv = ds / "deletion_requests.csv"
    req_csv.write_text("case_id,email\nCase_B,b@b.com\ncase_a,a@a.com\n")
    out = tmp_path / "out.csv"
    out.write_text("case_id,deletion_status,steps_json\n"
                   "case_b,BAD_STATUS,[]\n"
                   "case_a,COMPLETE,[]\n")
    problems = validate_output_file(out, req_csv)
    assert any("sorted" in p for p in problems)
    assert any("invalid status" in p for p in problems)


def _write_out(tmp_path, status, steps):
    ds = tmp_path / "dataset"
    ds.mkdir(exist_ok=True)
    req_csv = ds / "deletion_requests.csv"
    req_csv.write_text("case_id,email\ncase_a,a@a.com\n")
    out = tmp_path / "out.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["case_id", "deletion_status", "steps_json"])
        wr.writerow(["case_a", status, json.dumps(steps)])
    return out, req_csv


def test_validate_steps_secondary_ordering():
    idx = FakeIndex({"evidence_01": FakeFile(datetime(2026, 9, 1, tzinfo=timezone.utc))})
    req = FakeReq()
    # Within a phase and operation, system_id/resource_id must ascend
    bad = [
        Step(step_no=1, phase=Phase.VERIFICATION, system_id="s", resource_id="r_002",
             operation="VERIFY_RECORD_ABSENT", state="ABSENT", evidence_id="evidence_01"),
        Step(step_no=2, phase=Phase.VERIFICATION, system_id="s", resource_id="r_001",
             operation="VERIFY_RECORD_ABSENT", state="ABSENT", evidence_id="evidence_01"),
    ]
    assert any("operation order" in p for p in validate_steps("COMPLETE", bad, req, idx))
    good = [
        Step(step_no=1, phase=Phase.VERIFICATION, system_id="s", resource_id="r_001",
             operation="VERIFY_RECORD_ABSENT", state="ABSENT", evidence_id="evidence_01"),
        Step(step_no=2, phase=Phase.VERIFICATION, system_id="s", resource_id="r_002",
             operation="VERIFY_RECORD_ABSENT", state="ABSENT", evidence_id="evidence_01"),
    ]
    assert validate_steps("COMPLETE", good, req, idx) == []


def test_validate_output_file_detects_incomplete_without_finding(tmp_path):
    steps = [
        {"step_no": 1, "phase": "REMEDIATION", "system_id": "s", "resource_id": "r",
         "operation": "DELETE_RECORD", "state": "ABSENT", "evidence_id": ""},
        {"step_no": 2, "phase": "VERIFICATION", "system_id": "s", "resource_id": "r",
         "operation": "VERIFY_RECORD_ABSENT", "state": "ABSENT", "evidence_id": ""},
    ]
    out, req_csv = _write_out(tmp_path, "INCOMPLETE", steps)
    problems = validate_output_file(out, req_csv)
    assert any("no FINDING" in p for p in problems)


def test_validate_output_file_detects_invalid_phase(tmp_path):
    steps = [{"step_no": 1, "phase": "NOT_A_PHASE", "system_id": "s", "resource_id": "r",
              "operation": "DELETE_RECORD", "state": "ABSENT", "evidence_id": ""}]
    out, req_csv = _write_out(tmp_path, "INCOMPLETE", steps)
    problems = validate_output_file(out, req_csv)
    assert any("invalid" in p for p in problems)


def test_validate_output_file_detects_incomplete_remediation_with_evidence(tmp_path):
    steps = [
        {"step_no": 1, "phase": "FINDING", "system_id": "s", "resource_id": "r",
         "operation": "REPORT_REMAINING_RECORD", "state": "PRESENT",
         "evidence_id": "evidence_01"},
        {"step_no": 2, "phase": "REMEDIATION", "system_id": "s", "resource_id": "r",
         "operation": "DELETE_RECORD", "state": "ABSENT", "evidence_id": "evidence_01"},
    ]
    out, req_csv = _write_out(tmp_path, "INCOMPLETE", steps)
    problems = validate_output_file(out, req_csv)
    assert any("must have empty" in p for p in problems)


def _requests_csv(tmp_path, case_id="case_a"):
    ds = tmp_path / "dataset"
    ds.mkdir(exist_ok=True)
    req_csv = ds / "deletion_requests.csv"
    req_csv.write_text(f"case_id,email,audit_at\n{case_id},a@a.com,"
                       f"2026-09-15T00:00:00Z\n")
    return req_csv


def test_write_validated_output_promotes_on_success(tmp_path):
    """A contract-valid result is written to the submission path and no temp file
    is left behind (code review #20)."""
    from src.main import _write_validated_output
    req_csv = _requests_csv(tmp_path)
    out = tmp_path / "out.csv"
    results = [CaseResult(case_id="case_a", deletion_status=DeletionStatus.NOT_APPLICABLE,
                          steps=[])]
    assert _write_validated_output(out, results, req_csv, None) is True
    assert out.exists()
    assert not (tmp_path / "out.csv.tmp").exists()
    rows = list(csv.DictReader(open(out)))
    assert rows[0]["case_id"] == "case_a"
    assert rows[0]["deletion_status"] == "NOT_APPLICABLE"


def test_write_validated_output_does_not_promote_on_failure(tmp_path):
    """A contract-invalid result must not overwrite the submission path, and the
    temp file must be cleaned up (code review #20)."""
    from src.main import _write_validated_output
    req_csv = _requests_csv(tmp_path)
    out = tmp_path / "out.csv"
    out.write_text("PREVIOUS-CONTENT\n")
    # COMPLETE with no steps is invalid ("COMPLETE case has no steps")
    results = [CaseResult(case_id="case_a", deletion_status=DeletionStatus.COMPLETE,
                          steps=[])]
    assert _write_validated_output(out, results, req_csv, None) is False
    assert out.read_text() == "PREVIOUS-CONTENT\n"  # previous output untouched
    assert not (tmp_path / "out.csv.tmp").exists()  # temp cleaned up
