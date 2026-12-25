"""Evaluation harness: score results against the sample golden output."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Optional

from ..models import CaseResult


def _load_golden(dataset_dir: Path) -> dict[str, dict]:
    golden = {}
    path = dataset_dir / "sample_output.csv"
    for row in csv.DictReader(open(path, encoding="utf-8")):
        golden[row["case_id"]] = {
            "status": row["deletion_status"],
            "steps": json.loads(row["steps_json"]),
        }
    return golden


def _step_key(s: dict) -> tuple:
    return (s.get("phase"), s.get("system_id"), s.get("resource_id"),
            s.get("operation"), s.get("state"))


def score_against_sample(results: list[CaseResult], dataset_dir: Path) -> dict:
    golden = _load_golden(dataset_dir)
    predicted = {r.case_id: r for r in results}
    common = [cid for cid in golden if cid in predicted]

    status_correct = 0
    false_complete = 0
    seq_exact = 0
    step_field_hits = 0
    step_field_total = 0
    cited_hits = 0
    cited_total = 0
    per_case = {}

    for cid in common:
        g = golden[cid]
        p = predicted[cid]
        p_status = p.deletion_status.value
        sc = (p_status == g["status"])
        status_correct += sc
        if (not sc) and p_status == "COMPLETE" and g["status"] != "COMPLETE":
            false_complete += 1
        g_steps = g["steps"]
        p_steps = [json.loads(s.model_dump_json()) for s in p.steps]
        # normalize to dicts with same keys
        p_steps_n = [{k: v for k, v in s.items()} for s in p_steps]
        g_keys = [_step_key(s) for s in g_steps]
        p_keys = [_step_key(s) for s in p_steps_n]
        seq = (g_keys == p_keys)
        seq_exact += seq
        # field-level: align by position
        for i in range(max(len(g_steps), len(p_steps_n))):
            gs = g_steps[i] if i < len(g_steps) else None
            ps = p_steps_n[i] if i < len(p_steps_n) else None
            if gs is None or ps is None:
                step_field_total += 7
                continue
            for f in ("phase", "system_id", "resource_id", "operation", "state",
                      "evidence_id", "step_no"):
                step_field_total += 1
                if gs.get(f) == ps.get(f):
                    step_field_hits += 1
            if gs.get("evidence_id"):
                cited_total += 1
                if gs.get("evidence_id") == ps.get("evidence_id"):
                    cited_hits += 1
        per_case[cid] = {"status_correct": sc, "sequence_exact": seq,
                         "n_golden": len(g_steps), "n_pred": len(p_steps_n)}

    n = len(common)
    metrics = {
        "cases_scored": n,
        "status_accuracy": status_correct / n if n else 0.0,
        "false_complete_rate": false_complete / n if n else 0.0,
        "sequence_accuracy": seq_exact / n if n else 0.0,
        "step_field_accuracy": step_field_hits / step_field_total if step_field_total else 0.0,
        "citation_accuracy": cited_hits / cited_total if cited_total else 0.0,
        "per_case": per_case,
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_case"}, indent=2))
    wrong = [cid for cid, m in per_case.items() if not m["status_correct"]]
    if wrong:
        print("status mismatches:", wrong)
    return metrics