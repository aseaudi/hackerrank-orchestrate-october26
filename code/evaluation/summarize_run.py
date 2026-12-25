#!/usr/bin/env python3
"""Summarize a completed batch run (results JSONL + diagnostics + ledger) for reports."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT))

from src.ingestion.index import EvidenceIndex  # noqa: E402
from src.models import CaseResult  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=CODE_ROOT.parent / "logs" / "case_results.jsonl")
    ap.add_argument("--diagnostics", type=Path, default=CODE_ROOT.parent / "logs" / "case_diagnostics.jsonl")
    ap.add_argument("--dataset", type=Path, default=CODE_ROOT.parent / "dataset")
    ap.add_argument("--output", type=Path, default=CODE_ROOT.parent / "output.csv")
    ap.add_argument("--list-invalid", action="store_true",
                    help="print case ids needing a forced rerun (one per line) and exit")
    args = ap.parse_args()

    results = [CaseResult.model_validate(json.loads(l))
               for l in args.results.read_text().splitlines() if l.strip()]
    reqs = {r["case_id"]: r for r in csv.DictReader(open(args.dataset / "deletion_requests.csv"))}
    evcaps = {r["file_id"]: r["captured_at"]
              for r in csv.DictReader(open(args.dataset / "evidence_files.csv"))}

    diag = {}
    if args.diagnostics.exists():
        for line in args.diagnostics.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                diag[d["case_id"]] = d

    statuses = Counter(r.deletion_status.value for r in results)
    errors = [(r.case_id, r.error) for r in results if r.error]
    empty = [r.case_id for r in results
             if r.deletion_status.value != "NOT_APPLICABLE" and not r.steps]
    no_verify = [r.case_id for r in results
                 if r.deletion_status.value == "COMPLETE"
                 and not any(s.phase.value == "VERIFICATION" for s in r.steps)]
    nsteps = [len(r.steps) for r in results]

    if args.list_invalid:
        invalid = sorted(set(empty) | set(no_verify) | {c for c, _ in errors})
        for cid in invalid:
            print(cid)
        return 0

    # citation sanity
    bad_citations = []
    for r in results:
        audit = reqs[r.case_id]["audit_at"]
        for s in r.steps:
            ev = s.evidence_id
            if not ev:
                if r.deletion_status.value == "COMPLETE" and s.phase.value == "VERIFICATION":
                    bad_citations.append((r.case_id, s.resource_id, "missing citation"))
                continue
            if ev.startswith("evidence_"):
                cap = evcaps.get(ev)
                if cap is None:
                    bad_citations.append((r.case_id, s.resource_id, f"unknown {ev}"))
                elif cap > audit:
                    bad_citations.append((r.case_id, s.resource_id, f"late {ev}"))
            elif not ev.startswith(("activity_", "audit_")):
                bad_citations.append((r.case_id, s.resource_id, f"bad form {ev}"))

    # discrepancy/concern stats
    n_disc = sum(len((diag.get(c, {}).get("diagnostics") or {}).get("discrepancies") or [])
                 for c in reqs)
    n_concerns = sum(len((diag.get(c, {}).get("diagnostics") or {}).get("coverage_concerns") or [])
                     for c in reqs)

    summary = {
        "cases": len(results),
        "expected_cases": len(reqs),
        "statuses": dict(statuses),
        "errors": len(errors),
        "error_cases": [e[0] for e in errors][:20],
        "deletion_cases_with_empty_steps": empty,
        "complete_cases_without_verification": no_verify,
        "steps_min": min(nsteps) if nsteps else 0,
        "steps_max": max(nsteps) if nsteps else 0,
        "steps_mean": round(sum(nsteps) / len(nsteps), 2) if nsteps else 0,
        "citation_violations": len(bad_citations),
        "citation_violation_samples": bad_citations[:10],
        "llm_state_discrepancies": n_disc,
        "coverage_concerns": n_concerns,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())