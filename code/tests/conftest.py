"""Shared pytest fixtures: mock LLM client and helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "code"))

from src.agents.classifier import Classification          # noqa: E402
from src.agents.investigator import InvestigationJudgement  # noqa: E402
from src.config import LLMConfig                          # noqa: E402
from src.llm.client import LLMResponse                    # noqa: E402
from src.llm.usage import UsageLedger                     # noqa: E402


class MockLLM:
    """Deterministic stand-in for LLMClient in tests.

    - classify_request -> self.classification (or heuristic from request text)
    - structured(...)  -> self.structured_fn(node, schema, user_prompt) or a default
    """

    def __init__(self, ledger: Optional[UsageLedger] = None):
        self.config = LLMConfig(base_url="mock://", api_key="mock", provider="mock")
        self.ledger = ledger or UsageLedger()
        self.provider = "mock"
        self.classification: Optional[Classification] = None
        self.classify_fn: Optional[Callable[[str], Classification]] = None
        self.structured_fn: Optional[Callable] = None
        self.calls: list[dict] = []
        self.raise_on: set = set()  # node names to fail on (LLMProviderError)
        self.parse_error_on: set = set()  # node names to fail on (LLMParseError)

    def _record(self, node: str, agent: str, prompt_tokens: int, completion_tokens: int):
        from src.llm.usage import UsageRecord
        import time
        self.calls.append({"node": node, "agent": agent})
        self.ledger.record(UsageRecord(
            case_id="mock", node=node, agent=agent, provider="mock", model="mock",
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_s=0.0, retries=0, success=True, timestamp=time.time()))

    def chat(self, *, case_id, node, agent, model, messages, json_mode=False,
             max_tokens=None, temperature=None) -> LLMResponse:
        if node in self.raise_on:
            from src.llm.client import LLMProviderError
            raise LLMProviderError(f"mock failure at {node}")
        self._record(node, agent, 10, 10)
        return LLMResponse(content="{}", model=model, prompt_tokens=10,
                           completion_tokens=10, reasoning_tokens=0, cached_tokens=0,
                           usage_available=True, latency_s=0.0, retries=0)

    def structured(self, *, case_id, node, agent, model, system_prompt, user_prompt,
                   schema, max_tokens=None):
        if node in self.raise_on:
            from src.llm.client import LLMProviderError
            raise LLMProviderError(f"mock failure at {node}")
        if node in self.parse_error_on:
            from src.llm.client import LLMParseError
            raise LLMParseError(f"mock parse failure at {node}")
        self._record(node, agent, 100, 50)
        if node == "classify_request":
            if self.classify_fn is not None:
                return self.classify_fn(user_prompt)
            if self.classification is not None:
                return self.classification
            # default heuristic: deletion keywords
            text = user_prompt.lower()
            auth = any(k in text for k in ("delete", "erase", "close my account",
                                           "remove my account", "permanent deletion"))
            return Classification(authorizes_deletion=auth, request_type="mock",
                                  rationale="mock")
        if node == "investigate":
            if self.structured_fn is not None:
                out = self.structured_fn(node, schema, user_prompt)
                if out is not None:
                    return out
            # default: fully compliant judgement (no violations, COMPLETE)
            return schema(authorizes_deletion=True, status="COMPLETE",
                          status_rationale="mock compliant", resource_judgements=[],
                          coverage_concerns=[], evidence_requests=[])
        return schema()


@pytest.fixture
def mock_llm() -> MockLLM:
    return MockLLM()


@pytest.fixture
def real_dataset() -> Path:
    return REPO_ROOT / "dataset"


def pytest_configure(config):
    config.addinivalue_line("markers", "real_llm: test requires a live LLM endpoint")