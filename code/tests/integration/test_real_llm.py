"""Real-model integration tests (opt-in).

Run with: RUN_REAL_LLM=1 pytest -m real_llm
Requires .env / environment configuration for the LLM endpoint.
These tests are excluded from the default suite.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from src.config import AppConfig
from src.graph.workflow import WorkflowDeps, build_graph, run_case
from src.ingestion.index import EvidenceIndex
from src.llm.client import LLMClient
from src.llm.usage import UsageLedger
from src.models import DeletionStatus, Phase

REAL = Path(__file__).resolve().parents[3] / "dataset"

pytestmark = pytest.mark.real_llm

requires_real_llm = pytest.mark.skipif(
    os.environ.get("RUN_REAL_LLM") != "1" or not (REAL / "deletion_requests.csv").exists(),
    reason="set RUN_REAL_LLM=1 to run real-model integration tests")


@pytest.fixture(scope="module")
def real_deps():
    config = AppConfig.from_env(dataset_dir=REAL)
    if not config.llm.enabled:
        pytest.skip("LLM not configured")
    index = EvidenceIndex(REAL).build()
    ledger = UsageLedger()
    client = LLMClient(config.llm, ledger)
    return WorkflowDeps(index, client, config), index


@requires_real_llm
def test_real_case_05_incomplete(real_deps):
    deps, index = real_deps
    req = [r for r in index.load_requests("sample_deletion_requests.csv")
           if r.case_id == "case_05"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.INCOMPLETE
    ops = {(s.phase.value, s.resource_id): s.operation for s in result.steps}
    assert ("FINDING", "account_005") in ops
    assert result.steps


@requires_real_llm
def test_real_case_540_not_applicable(real_deps):
    deps, index = real_deps
    req = [r for r in index.load_requests() if r.case_id == "case_540"][0]
    graph = build_graph(deps)
    result, diags = run_case(graph, deps, req)
    assert result.deletion_status == DeletionStatus.NOT_APPLICABLE
    assert result.steps == []