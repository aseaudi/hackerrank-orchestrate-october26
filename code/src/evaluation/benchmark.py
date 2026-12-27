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
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            golden[row["case_id"]] = {
                "status": row["deletion_status"],
                "steps": json.loads(row["steps_json"]),
            }
    return golden


_STEP_FIELDS = ("phase", "system_id", "resource_id", "operation", "state",
                "evidence_id", "step_no")


def _step_key(s: dict) -> tuple:
    """Content identity of a step, independent of position and citation.

    Used to align predicted steps to golden steps so that a missing or extra
    step does not shift every later step out of positional alignment (which
    previously made field accuracy position-dependent)."""
    return (s.get("phase"), s.get("system_id"), s.get("resource_id"),
            s.get("operation"), s.get("state"))


def _match_steps(g_steps: list, p_steps: list):
    """Greedily match predicted steps to golden steps by content key.

    Returns ``(pairs, unmatched_pred)`` where ``pairs`` is a list of
    ``(golden_step, predicted_step_or_None)`` covering every golden step, and
    ``unmatched_pred`` counts predicted steps with no golden counterpart.
    Duplicate keys are matched in order, first-to-first."""
    pairs = []
    used = set()
    for gs in g_steps:
        k = _step_key(gs)
        match = None
        for i, ps in enumerate(p_steps):
            if i in used:
                continue
            if _step_key(ps) == k:
                match = i
                break
        if match is None:
            pairs.append((gs, None))
        else:
            used.add(match)
            pairs.append((gs, p_steps[match]))
    return pairs, len(p_steps) - len(used)


def score_against_sample(results: list[CaseResult], dataset_dir: Path) -> dict:
    golden = _load_golden(dataset_dir)
    predicted = {r.case_id: r for r in results}
    common = [cid for cid in golden if cid in predicted]

    status_correct = 0
    false_complete = 0
    seq_exact = 0
    step_exact = 0            # cases whose steps match exactly (all fields, in order)
    step_field_hits = 0       # field hits over key-matched steps only
    step_field_total = 0
    matched_golden = 0        # golden steps with a predicted counterpart
    total_golden = 0
    total_pred = 0
    cited_pred = 0            # predicted citations on matched steps
    cited_pred_correct = 0    # ...that equal the golden citation (precision)
    cited_golden = 0          # golden steps carrying a citation
    cited_golden_correct = 0  # ...whose matched prediction cites the same id (recall)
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

        g_keys = [_step_key(s) for s in g_steps]
        p_keys = [_step_key(s) for s in p_steps]
        seq = (g_keys == p_keys)
        seq_exact += seq
        # exact step-level: identical ordered list across every field
        exact = (len(g_steps) == len(p_steps) and
                 all(g_steps[i] == p_steps[i] for i in range(len(g_steps))))
        step_exact += exact

        # key-aligned matching: field accuracy and citation metrics are computed
        # over matched steps, so missing/extra steps no longer skew alignment
        pairs, unmatched_pred = _match_steps(g_steps, p_steps)
        total_golden += len(g_steps)
        total_pred += len(p_steps)
        for gs, ps in pairs:
            if ps is None:
                continue
            matched_golden += 1
            for f in _STEP_FIELDS:
                step_field_total += 1
                if gs.get(f) == ps.get(f):
                    step_field_hits += 1
            if gs.get("evidence_id"):
                cited_golden += 1
                if gs.get("evidence_id") == ps.get("evidence_id"):
                    cited_golden_correct += 1
            if ps.get("evidence_id"):
                cited_pred += 1
                if gs.get("evidence_id") == ps.get("evidence_id"):
                    cited_pred_correct += 1
        per_case[cid] = {"status_correct": sc, "sequence_exact": seq,
                         "step_exact": exact, "n_golden": len(g_steps),
                         "n_pred": len(p_steps), "n_unmatched_pred": unmatched_pred}

    n = len(common)
    metrics = {
        "cases_scored": n,
        "status_accuracy": status_correct / n if n else 0.0,
        "false_complete_rate": false_complete / n if n else 0.0,
        "sequence_accuracy": seq_exact / n if n else 0.0,
        "step_exact_accuracy": step_exact / n if n else 0.0,
        "step_level_precision": matched_golden / total_pred if total_pred else 0.0,
        "step_level_recall": matched_golden / total_golden if total_golden else 0.0,
        "step_field_accuracy": step_field_hits / step_field_total if step_field_total else 0.0,
        "citation_precision": cited_pred_correct / cited_pred if cited_pred else 0.0,
        "citation_accuracy": cited_golden_correct / cited_golden if cited_golden else 0.0,
        "per_case": per_case,
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_case"}, indent=2))
    wrong = [cid for cid, m in per_case.items() if not m["status_correct"]]
    if wrong:
        print("status mismatches:", wrong)
    return metrics