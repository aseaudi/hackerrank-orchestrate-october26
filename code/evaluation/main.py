#!/usr/bin/env python3
"""Evaluation harness for the Ghost Data deletion-audit agent.

Modes:
  sample       run the pipeline over sample_deletion_requests.csv and score against
               sample_output.csv (case/step/field/sequence/citation accuracy)
  adversarial  run the synthetic adversarial scenarios through the deterministic
               pipeline (no LLM) and verify expected behavior
  custom       run the additional custom evaluation cases (documented in
               evaluation_report.md) end-to-end
  all          everything above

Usage:
  python evaluation/main.py --mode all [--real-llm] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "tests"))

from src.config import AppConfig                       # noqa: E402
from src.evaluation.benchmark import score_against_sample  # noqa: E402
from src.ingestion.index import EvidenceIndex          # noqa: E402
from src.models import CaseResult, DeletionStatus, Step  # noqa: E402

REPO_ROOT = CODE_ROOT.parent
DATASET = REPO_ROOT / "dataset"


def run_sample_mode(use_real_llm: bool) -> dict:
    """Execute the pipeline on the sample set and score vs golden."""
    import csv
    from src.batch import BatchRunner
    from src.graph.workflow import WorkflowDeps
    from src.llm.client import LLMClient
    from src.llm.usage import UsageLedger

    config = AppConfig.from_env(dataset_dir=DATASET)
    index = EvidenceIndex(DATASET).build()
    results: list[CaseResult] = []
    if use_real_llm:
        ledger = UsageLedger()
        client = LLMClient(config.llm, ledger)
        if not config.llm.enabled:
            raise SystemExit("LLM not configured; cannot run sample mode with real LLM")
        deps = WorkflowDeps(index, client, config)
        runner = BatchRunner(deps, ledger,
                             diagnostics_path=HERE / "sample_diagnostics.jsonl",
                             results_path=HERE / "sample_results.jsonl")
        reqs = index.load_requests("sample_deletion_requests.csv")
        results = runner.run(reqs, workers=1, resume=False)
        runner.close()
        summary = ledger.summary()
        usage = {"calls": summary["calls"], "failures": summary["failures"],
                 "prompt_tokens": summary["prompt_tokens"],
                 "completion_tokens": summary["completion_tokens"],
                 "cost_usd": summary["cost_usd"]}
    else:
        usage = {"note": "mock/not-run"}
    metrics = score_against_sample(results, DATASET)
    return {"mode": "sample", "usage": usage,
            "metrics": {k: v for k, v in metrics.items() if k != "per_case"},
            "mismatches": [cid for cid, m in metrics["per_case"].items()
                           if not m["status_correct"]]}


def run_adversarial_mode() -> dict:
    """Run synthetic adversarial scenarios (deterministic pipeline)."""
    import subprocess
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/adversarial", "-q", "--no-header"],
        cwd=CODE_ROOT, capture_output=True, text=True)
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    return {"mode": "adversarial", "returncode": proc.returncode, "summary": tail}


CUSTOM_CASES = [
    {"id": "CUSTOM-01", "title": "historical email + hash-only analytics ghost",
     "test": "tests/adversarial/test_adversarial.py::test_historical_identity_and_hash_linkage",
     "expected": "INCOMPLETE; finding REPORT_EXPOSED_PII on hash-linked analytics; "
                 "ANONYMIZE_RECORD remediation"},
    {"id": "CUSTOM-02", "title": "restore risk only; backup retained",
     "test": "tests/adversarial/test_adversarial.py::test_active_flow_and_restore_risk",
     "expected": "INCOMPLETE; REPORT_RESTORE_RISK + BLOCK_RESTORE; no backup deletion"},
    {"id": "CUSTOM-03", "title": "fully compliant deletion (6 resources)",
     "test": "tests/adversarial/test_adversarial.py::test_compliant_tombstone_and_retained_audit",
     "expected": "COMPLETE; six verification steps incl. tombstone REDACTED and "
                 "flow DISABLED / restore BLOCKED"},
    {"id": "CUSTOM-04", "title": "marketing opt-out (non-deletion)",
     "test": "tests/adversarial/test_adversarial.py::test_not_applicable_request_short_circuits",
     "expected": "NOT_APPLICABLE with empty steps"},
    {"id": "CUSTOM-05", "title": "replication drift vs deletion claim",
     "test": "tests/adversarial/test_adversarial.py::test_conflicting_timeline_observation_wins_over_claim",
     "expected": "INCOMPLETE; observation overrides DELETE claim"},
]


def run_custom_mode() -> dict:
    """Run only the tests that implement the declared custom evaluation cases
    (documented in evaluation_report.md), rather than the whole adversarial
    suite, so the custom mode reports on exactly those scenarios."""
    import subprocess
    nodes = [c["test"] for c in CUSTOM_CASES]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *nodes, "-q", "--no-header"],
        cwd=CODE_ROOT, capture_output=True, text=True)
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    return {"mode": "custom", "cases": CUSTOM_CASES,
            "returncode": proc.returncode, "summary": tail}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["sample", "adversarial", "custom", "all"],
                    default="all")
    ap.add_argument("--real-llm", action="store_true",
                    help="run sample mode against a live LLM endpoint")
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    args = ap.parse_args()

    out: dict = {"generated_at": datetime.now(timezone.utc).isoformat()}
    if args.mode in ("sample", "all"):
        out["sample"] = run_sample_mode(args.real_llm)
    if args.mode in ("adversarial", "all"):
        out["adversarial"] = run_adversarial_mode()
    if args.mode in ("custom", "all"):
        out["custom"] = run_custom_mode()

    args.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())