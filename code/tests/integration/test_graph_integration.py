"""Integration tests: full LangGraph workflow + batch runner with a mocked LLM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.batch import BatchRunner
from src.config import AppConfig
from src.graph.workflow import WorkflowDeps, build_graph, run_case
from src.ingestion.index import EvidenceIndex
from src.models import DeletionStatus, Phase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conftest import MockLLM  # noqa: E402

REAL = Path(__file__).resolve().parents[3] / "dataset"


@pytest.fixture(scope="module")
def index():
    return EvidenceIndex(REAL).build()


@pytest.fixture
def deps(index, mock_llm):
    cfg = AppConfig.from_env(dataset_dir=REAL)
    return WorkflowDeps(index, mock_llm, cfg)


def test_graph_incomplete_with_deterministic_violation(deps, index, mock_llm):
    """case_05: account_005 survives in a failover replica despite a deletion claim.
    The deterministic violation must survive even when the mock LLM says COMPLETE."""
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    ops = {(s.phase.value, s.resource_id): s.operation for s in result.steps}
    assert ops[("FINDING", "account_005")] == "REPORT_REMAINING_RECORD"
    assert ops[("REMEDIATION", "account_005")] == "DELETE_RECORD"
    assert ops[("VERIFICATION", "account_005")] == "VERIFY_RECORD_ABSENT"
    finding = [s for s in result.steps if s.phase == Phase.FINDING][0]
    assert finding.evidence_id  # evidence-backed finding


def test_graph_not_applicable(deps, index, mock_llm):
    """case_540: invoice-copy request -> NOT_APPLICABLE with empty steps."""
    req = [r for r in index.load_requests() if r.case_id == "case_540"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.NOT_APPLICABLE
    assert result.steps == []


def test_graph_llm_failure_records_error(deps, index, mock_llm):
    """Investigation provider failure must be recorded, not fabricated."""
    mock_llm.raise_on = {"investigate"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.error and "investigation_failed" in result.error
    # deterministic violation still produced a contract-valid plan
    assert any(s.phase == Phase.FINDING for s in result.steps)


def test_graph_classification_failure_continues(deps, index, mock_llm):
    """Classification failure is recorded; investigation can still judge applicability."""
    mock_llm.raise_on = {"classify_request"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert any("classification_failed" in e for e in (result.error or "").split("; "))


def test_graph_classification_parse_error_continues(deps, index, mock_llm):
    """LLMParseError (unparseable/off-schema output) must not crash the case:
    it is recorded and the investigator re-checks applicability instead."""
    mock_llm.parse_error_on = {"classify_request"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert "case_crashed" not in (result.error or "")
    assert any("classification_failed" in e for e in (result.error or "").split("; "))
    # the intended fallback ran: the investigator re-assessed the case
    assert any(c["node"] == "investigate" for c in mock_llm.calls)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    assert any(s.phase == Phase.FINDING for s in result.steps)


def test_graph_investigation_parse_error_records_error(deps, index, mock_llm):
    """A parse failure during investigation is recorded, not raised out of the graph."""
    mock_llm.parse_error_on = {"investigate"}
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert "case_crashed" not in (result.error or "")
    assert result.error and "investigation_failed" in result.error
    assert any(s.phase == Phase.FINDING for s in result.steps)


def test_batch_runner_resume_and_isolation(deps, index, mock_llm, tmp_path):
    results_file = tmp_path / "results.jsonl"
    diag_file = tmp_path / "diag.jsonl"
    runner = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                         results_path=results_file)
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_01", "case_05")]
    # first run
    results = runner.run(reqs, workers=1, resume=False)
    assert len(results) == 2
    assert results_file.exists()
    first_run_lines = len(results_file.read_text().splitlines())
    # second run with resume -> everything skipped
    runner2 = BatchRunner(deps, mock_llm.ledger, diagnostics_path=diag_file,
                          results_path=results_file)
    results2 = runner2.run(reqs, workers=1, resume=True)
    assert len(results2) == 2
    assert len(results_file.read_text().splitlines()) == first_run_lines
    runner.close()
    runner2.close()


def test_batch_runner_force_rerun_keeps_full_set(deps, index, mock_llm, tmp_path):
    """A targeted --force rerun must return the full known set, not just the rerun."""
    results_file = tmp_path / "results.jsonl"
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_01", "case_05")]
    runner = BatchRunner(deps, mock_llm.ledger,
                         diagnostics_path=tmp_path / "d.jsonl",
                         results_path=results_file)
    first = runner.run(reqs, workers=1, resume=False)
    assert {r.case_id for r in first} == {"case_01", "case_05"}
    lines_after_first = len(results_file.read_text().splitlines())

    runner2 = BatchRunner(deps, mock_llm.ledger,
                          diagnostics_path=tmp_path / "d.jsonl",
                          results_path=results_file)
    forced = runner2.run(reqs, case_ids={"case_01"}, workers=1, resume=True, force=True)
    # full known set is preserved so output.csv is never clobbered by a subset
    assert {r.case_id for r in forced} == {"case_01", "case_05"}
    # the forced case was re-run and appended (last-wins on reload)
    assert len(results_file.read_text().splitlines()) == lines_after_first + 1
    runner.close()
    runner2.close()


def test_batch_runner_case_isolation(deps, index, mock_llm, tmp_path):
    """A crashing case must not stop the batch."""
    calls = {"n": 0}
    orig = deps.investigator.investigate

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash")
        return orig(*a, **kw)

    deps.investigator.investigate = flaky
    reqs = [r for r in index.load_requests("sample_deletion_requests.csv")
            if r.case_id in ("case_01", "case_05")]
    runner = BatchRunner(deps, mock_llm.ledger,
                         diagnostics_path=tmp_path / "d.jsonl",
                         results_path=tmp_path / "r.jsonl")
    results = runner.run(reqs, workers=1, resume=False)
    by_id = {r.case_id: r for r in results}
    assert len(by_id) == 2
    crashed = [r for r in results if r.error]
    ok = [r for r in results if not r.error]
    assert len(crashed) == 1 and len(ok) == 1
    runner.close()
    deps.investigator.investigate = orig