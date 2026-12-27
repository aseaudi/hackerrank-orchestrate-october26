"""Concurrent batch runner with per-case isolation, resume and diagnostics."""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from .graph.workflow import WorkflowDeps, build_graph, run_case
from .llm.usage import UsageLedger
from .models import CaseResult, DeletionRequest, DeletionStatus

log = logging.getLogger("ghost.batch")


class BatchRunner:
    def __init__(self, deps: WorkflowDeps, ledger: UsageLedger,
                 diagnostics_path: Optional[Path] = None,
                 results_path: Optional[Path] = None):
        self.graph = build_graph(deps)
        self.deps = deps
        self.ledger = ledger
        self.diagnostics_path = diagnostics_path
        self.results_path = results_path
        self._lock = threading.Lock()
        self._diag_fh = open(diagnostics_path, "a", encoding="utf-8") if diagnostics_path else None

    # ------------------------------------------------------------------ resume

    def load_completed(self, retry_errors: bool = True) -> dict[str, CaseResult]:
        done: dict[str, CaseResult] = {}
        if self.results_path and self.results_path.exists():
            for line in self.results_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    res = CaseResult.model_validate(row)
                except Exception as exc:  # corrupt resume line — ignore, rerun the case
                    log.warning("skipping bad resume line: %s", exc)
                    continue
                if retry_errors and res.error:
                    continue  # errored cases are retried on the next resume
                done[res.case_id] = res
        return done

    # ------------------------------------------------------------------ run

    def run_case(self, req: DeletionRequest) -> CaseResult:
        t0 = time.time()
        try:
            result, graph_diagnostics = run_case(self.graph, self.deps, req)
        except Exception as exc:  # per-case isolation: never kill the batch
            log.exception("case %s crashed", req.case_id)
            result, graph_diagnostics = CaseResult(
                case_id=req.case_id,
                deletion_status=DeletionStatus.INCOMPLETE,
                steps=[], error=f"case_crashed: {exc}"), {}
        row = self._collect_diagnostics(req, result, graph_diagnostics)
        row["latency_s"] = round(time.time() - t0, 2)
        self._write_diagnostics(row)
        return result

    def _collect_diagnostics(self, req: DeletionRequest, result: CaseResult,
                             graph_diagnostics: dict) -> dict:
        diags = dict(graph_diagnostics)
        return {
            "case_id": req.case_id,
            "status": result.deletion_status.value,
            "error": result.error,
            "steps": [s.model_dump() for s in result.steps],
            "diagnostics": {k: v for k, v in diags.items()
                            if k not in ("policy",)},  # keep policy out (large)
            "policy_summary": diags.get("policy"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _write_diagnostics(self, row: dict) -> None:
        if not self._diag_fh:
            return
        with self._lock:
            self._diag_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._diag_fh.flush()

    def run(self, requests: list[DeletionRequest],
            case_ids: Optional[set[str]] = None,
            limit: Optional[int] = None,
            workers: int = 1,
            resume: bool = True,
            force: bool = False,
            progress: Callable[[int, int, CaseResult], None] = lambda *a: None) -> list[CaseResult]:
        selected = [r for r in requests if case_ids is None or r.case_id in case_ids]
        if limit is not None:
            selected = selected[:limit]
        done = self.load_completed() if resume else {}
        if force and case_ids:
            done = {k: v for k, v in done.items() if k not in case_ids}
        todo = [r for r in selected if r.case_id not in done]
        # Only case ids present in the request file being processed may appear in
        # the returned set. Stale rows in the results JSONL (from a different
        # request file, a subset, or an earlier dataset) must not leak in, so the
        # output holds exactly one row per requested case (code review #17).
        valid_ids = {r.case_id for r in requests}
        results: dict[str, CaseResult] = {cid: res for cid, res in done.items()
                                          if cid in valid_ids}
        total = len(selected)
        completed = total - len(todo)
        log.info("batch: %d selected, %d resumed, %d to run, workers=%d",
                 total, completed, len(todo), workers)
        if todo:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = {pool.submit(self.run_case, r): r for r in todo}
                for fut in as_completed(futures):
                    req = futures[fut]
                    try:
                        result = fut.result()
                    except Exception as exc:  # pragma: no cover
                        result = CaseResult(case_id=req.case_id,
                                            deletion_status=DeletionStatus.INCOMPLETE,
                                            steps=[], error=f"future_crashed: {exc}")
                    results[result.case_id] = result
                    completed += 1
                    progress(completed, total, result)
                    if self.results_path:
                        with self._lock:
                            with open(self.results_path, "a", encoding="utf-8") as fh:
                                fh.write(result.model_dump_json() + "\n")
        ordered = sorted(results.values(), key=lambda r: r.case_id)
        return ordered

    def close(self) -> None:
        if self._diag_fh:
            self._diag_fh.close()
            self._diag_fh = None