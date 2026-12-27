"""CLI entry point for the deletion-audit agent.

Examples:
  python -m src.main                      # full run over dataset/deletion_requests.csv
  python -m src.main --case-id case_33    # single case debug
  python -m src.main --limit 20 --workers 1
  python -m src.main --dry-run            # offline pipeline smoke test (no LLM)
  python -m src.main --evaluate           # run against sample goldens, print metrics
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from .batch import BatchRunner
from .config import AppConfig, REPO_ROOT
from .graph.workflow import WorkflowDeps, evaluate_timelines
from .ingestion.index import EvidenceIndex
from .llm.client import LLMClient
from .llm.usage import UsageLedger
from .output.serializer import write_output_csv
from .output.validator import validate_output_file

log = logging.getLogger("ghost.main")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ghost-data-audit", description=__doc__)
    p.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset")
    p.add_argument("--requests-file", default=None,
                   help="request CSV name inside dataset dir (default: deletion_requests.csv)")
    p.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    p.add_argument("--case-id", action="append", default=None,
                   help="process only these case ids (repeatable)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--model", default=None, help="override reasoning model")
    p.add_argument("--fast-model", default=None, help="override classification model")
    p.add_argument("--dry-run", action="store_true",
                   help="offline smoke test: index + identity + cluster + policy, no LLM")
    p.add_argument("--evaluate", action="store_true",
                   help="run against sample_deletion_requests.csv and score vs sample_output.csv")
    p.add_argument("--validate-only", action="store_true",
                   help="validate an existing output.csv and exit")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="with --case-id: re-run those cases even if results exist")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--usage-report", type=Path, default=None,
                   help="write usage report markdown to this path")
    p.add_argument("--results-file", type=Path, default=None,
                   help="JSONL resume/audit file (default: <repo>/logs/case_results.jsonl)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.validate_only:
        problems = validate_output_file(args.output, args.dataset / "deletion_requests.csv")
        if problems:
            print("VALIDATION FAILED:")
            for p in problems[:50]:
                print(" -", p)
            return 1
        print(f"OK: {args.output} satisfies the output contract")
        return 0

    config = AppConfig.from_env(dataset_dir=args.dataset, output_path=args.output)
    if args.model:
        config.llm.model = args.model
    if args.fast_model:
        config.llm.fast_model = args.fast_model
    workers = args.workers or config.workers

    log.info("building evidence index from %s ...", args.dataset)
    t0 = time.time()
    index = EvidenceIndex(args.dataset).build()
    log.info("index ready in %.1fs: %d evidence files, %d observations, %d activities",
             time.time() - t0, len(index.evidence_files), len(index.observations),
             len(index.activities))

    requests_name = args.requests_file or (
        "sample_deletion_requests.csv" if args.evaluate else "deletion_requests.csv")
    requests_path = args.dataset / requests_name
    requests = index.load_requests(requests_name)
    log.info("loaded %d requests from %s", len(requests), requests_path.name)

    if args.dry_run:
        return _dry_run(index, requests, args)

    ledger = UsageLedger()
    client = LLMClient(config.llm, ledger)
    if not config.llm.enabled:
        log.error("LLM not configured; set LLM_BASE_URL/LLM_API_KEY (or ANTHROPIC_*) env vars")
        return 2
    deps = WorkflowDeps(index, client, config)
    results_path = args.results_file or (REPO_ROOT / "logs" / "case_results.jsonl")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path = REPO_ROOT / "logs" / "case_diagnostics.jsonl"

    runner = BatchRunner(deps, ledger, diagnostics_path=diagnostics_path,
                         results_path=results_path)
    case_ids = set(args.case_id) if args.case_id else None

    def progress(done: int, total: int, result) -> None:
        if done % 10 == 0 or done == total:
            log.info("progress %d/%d (last: %s=%s)", done, total,
                     result.case_id, result.deletion_status.value)
            # periodically flush the usage ledger so interrupted runs keep accounting
            ledger.to_jsonl(REPO_ROOT / "logs" / "usage_ledger.jsonl")

    t0 = time.time()
    results = runner.run(requests, case_ids=case_ids, limit=args.limit,
                         workers=workers, resume=not args.no_resume,
                         force=args.force, progress=progress)
    runner.close()
    elapsed = time.time() - t0

    if args.evaluate:
        from .evaluation.benchmark import score_against_sample
        score_against_sample(results, args.dataset)

    ok = _write_validated_output(args.output, results, requests_path, index)

    ledger.to_jsonl(REPO_ROOT / "logs" / "usage_ledger.jsonl")
    summary = ledger.summary()
    log.info("run finished in %.1fs | calls=%d failures=%d tokens(in/out)=%d/%d cost≈$%.4f",
             elapsed, summary["calls"], summary["failures"], summary["prompt_tokens"],
             summary["completion_tokens"], summary["cost_usd"])

    if args.usage_report:
        from .evaluation.reports import write_usage_report
        write_usage_report(args.usage_report, ledger, summary, elapsed, len(results))
    return 0 if ok else 1


def _write_validated_output(output_path: Path, results, requests_path: Path,
                            index) -> bool:
    """Write results to a temp path and promote it to the submission path only when
    validation passes, so a contract-invalid file is never left at output.csv (code
    review #20). On failure the temp file is removed and any previous output is left
    untouched. Returns True when the output was promoted (validation passed)."""
    tmp_output = output_path.with_name(output_path.name + ".tmp")
    write_output_csv(tmp_output, results)
    problems = validate_output_file(tmp_output, requests_path, index)
    if problems:
        log.error("output validation problems: %s", problems[:20])
        tmp_output.unlink(missing_ok=True)
        return False
    tmp_output.replace(output_path)
    log.info("output.csv validated: %d rows", len(results))
    return True


def _dry_run(index: EvidenceIndex, requests, args) -> int:
    """Offline smoke test: deterministic pipeline only (no LLM calls)."""
    from .identity.resolver import IdentityResolver
    from .policies.engine import PolicyEngine
    from .temporal.reconstructor import TemporalReconstructor

    resolver = IdentityResolver(index)
    engine = PolicyEngine(index.load_rules())
    recon = TemporalReconstructor(index)
    selected = requests
    if args.case_id:
        selected = [r for r in requests if r.case_id in set(args.case_id)]
    if args.limit:
        selected = selected[:args.limit]
    stats = {"resolved": 0, "unresolved": 0, "empty_cluster": 0, "violations": 0,
             "clusters": 0}
    for req in selected:
        ident = resolver.resolve(req.email, audit_at=req.audit_at)
        if ident.user_id:
            stats["resolved"] += 1
        else:
            stats["unresolved"] += 1
            continue
        rec = recon.discover_cluster(ident, req.audit_at)
        if not rec.timelines:
            stats["empty_cluster"] += 1
        stats["clusters"] += len(rec.timelines)
        for ev in evaluate_timelines(engine, rec, req.audit_at).values():
            if not ev.satisfied and ev.violation:
                stats["violations"] += 1
    print(json.dumps(stats, indent=2))
    print(f"dry-run complete for {len(selected)} cases (no LLM calls)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
