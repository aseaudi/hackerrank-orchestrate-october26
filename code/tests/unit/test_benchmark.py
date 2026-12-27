"""Unit tests for the evaluation benchmark scoring metrics."""
from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.benchmark import _match_steps, _step_key, score_against_sample
from src.models import CaseResult, DeletionStatus, Phase, Step


def _golden_row(steps):
    return {"steps_json": json.dumps(steps), "deletion_status": "INCOMPLETE"}


def _step(step_no, phase, system_id, resource_id, operation, state, evidence_id=""):
    return {"step_no": step_no, "phase": phase, "system_id": system_id,
            "resource_id": resource_id, "operation": operation, "state": state,
            "evidence_id": evidence_id}


def _write_golden(tmp_path, rows):
    ds = tmp_path / "dataset"
    ds.mkdir(exist_ok=True)
    with open(ds / "sample_output.csv", "w", newline="", encoding="utf-8") as fh:
        import csv
        wr = csv.writer(fh)
        wr.writerow(["case_id", "deletion_status", "steps_json"])
        for cid, (status, steps) in rows.items():
            wr.writerow([cid, status, json.dumps(steps)])
    return ds


def _result(cid, status, steps):
    return CaseResult(case_id=cid, deletion_status=DeletionStatus(status),
                      steps=[Step(**s) for s in steps])


def test_step_key_ignores_position_and_citation():
    a = _step(1, "FINDING", "s", "r", "REPORT_REMAINING_RECORD", "PRESENT", "evidence_01")
    b = _step(2, "FINDING", "s", "r", "REPORT_REMAINING_RECORD", "PRESENT", "evidence_02")
    assert _step_key(a) == _step_key(b)


def test_match_steps_is_key_aligned_not_positional():
    # golden: [A, B]; predicted: [X, A, B] -> A and B still match despite the shift
    g = [_step(1, "FINDING", "s", "a", "REPORT_REMAINING_RECORD", "PRESENT"),
         _step(2, "REMEDIATION", "s", "a", "DELETE_RECORD", "ABSENT")]
    p = [_step(1, "FINDING", "s", "x", "REPORT_REMAINING_RECORD", "PRESENT"),
         _step(2, "FINDING", "s", "a", "REPORT_REMAINING_RECORD", "PRESENT"),
         _step(3, "REMEDIATION", "s", "a", "DELETE_RECORD", "ABSENT")]
    pairs, unmatched = _match_steps(g, p)
    assert unmatched == 1  # the extra X step
    assert pairs[0][1] is p[1]  # golden a matched to predicted a, not x
    assert pairs[1][1] is p[2]


def test_score_reports_exact_step_and_citation_precision(tmp_path, capsys):
    g_steps = [
        _step(1, "FINDING", "account_service", "account_001",
              "REPORT_REMAINING_RECORD", "PRESENT", "evidence_01"),
        _step(2, "REMEDIATION", "account_service", "account_001",
              "DELETE_RECORD", "ABSENT", ""),
        _step(3, "VERIFICATION", "account_service", "account_001",
              "VERIFY_RECORD_ABSENT", "ABSENT", ""),
    ]
    ds = _write_golden(tmp_path, {"case_a": ("INCOMPLETE", g_steps)})

    # exact prediction
    exact = _result("case_a", "INCOMPLETE", g_steps)
    m = score_against_sample([exact], ds)
    assert m["step_exact_accuracy"] == 1.0
    assert m["sequence_accuracy"] == 1.0
    assert m["step_level_precision"] == 1.0
    assert m["step_level_recall"] == 1.0
    assert m["step_field_accuracy"] == 1.0
    assert m["citation_precision"] == 1.0
    assert m["citation_accuracy"] == 1.0

    # wrong citation on the finding -> citation precision and recall both drop,
    # but field accuracy only loses the one evidence_id field
    bad_cite = [dict(g_steps[0], evidence_id="evidence_99")] + g_steps[1:]
    m2 = score_against_sample([_result("case_a", "INCOMPLETE", bad_cite)], ds)
    assert m2["step_exact_accuracy"] == 0.0
    assert m2["citation_precision"] == 0.0
    assert m2["citation_accuracy"] == 0.0
    assert m2["step_field_accuracy"] < 1.0

    # extra step -> precision drops, recall stays 1.0
    extra = g_steps + [_step(4, "VERIFICATION", "account_service", "account_002",
                             "VERIFY_RECORD_ABSENT", "ABSENT", "")]
    m3 = score_against_sample([_result("case_a", "INCOMPLETE", extra)], ds)
    assert m3["step_level_precision"] < 1.0
    assert m3["step_level_recall"] == 1.0

    # missing step -> recall drops, precision stays 1.0
    missing = g_steps[:2]
    m4 = score_against_sample([_result("case_a", "INCOMPLETE", missing)], ds)
    assert m4["step_level_recall"] < 1.0
    assert m4["step_level_precision"] == 1.0


def test_score_handles_missing_prediction(tmp_path, capsys):
    g_steps = [_step(1, "FINDING", "s", "r", "REPORT_REMAINING_RECORD", "PRESENT",
                     "evidence_01")]
    ds = _write_golden(tmp_path, {"case_a": ("INCOMPLETE", g_steps)})
    # no prediction for case_a -> not scored (common is empty)
    m = score_against_sample([], ds)
    assert m["cases_scored"] == 0