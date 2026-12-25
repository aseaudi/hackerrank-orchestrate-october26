"""Thread-safe token/cost ledger for every LLM invocation."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional


# USD per 1M tokens (input, output). Estimates for reporting; override via env.
DEFAULT_PRICING = {
    "vertex_ai/claude-sonnet-5": (3.0, 15.0),
    "vertex_ai/claude-haiku-4-5": (1.0, 5.0),
    "vertex_ai/gemini-3.5-flash": (0.30, 2.50),
    "openai/gpt-4.1-mini": (0.40, 1.60),
}


@dataclass
class UsageRecord:
    case_id: str
    node: str
    agent: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    latency_s: float = 0.0
    retries: int = 0
    success: bool = True
    error: str = ""
    timestamp: float = 0.0

    def cost_usd(self, pricing: Optional[dict] = None) -> float:
        pricing = pricing or DEFAULT_PRICING
        pin, pout = pricing.get(self.model, (3.0, 15.0))
        return ((self.prompt_tokens + self.reasoning_tokens) / 1e6 * pin
                + self.completion_tokens / 1e6 * pout)


class UsageLedger:
    def __init__(self, pricing: Optional[dict] = None):
        self._lock = threading.Lock()
        self._records: list[UsageRecord] = []
        self.pricing = pricing or dict(DEFAULT_PRICING)

    def record(self, rec: UsageRecord) -> None:
        with self._lock:
            self._records.append(rec)

    @property
    def records(self) -> list[UsageRecord]:
        with self._lock:
            return list(self._records)

    def summary(self) -> dict:
        recs = self.records
        by_model: dict[str, dict] = {}
        total_cost = 0.0
        total_in = total_out = total_reason = total_cached = 0
        failures = 0
        for r in recs:
            m = by_model.setdefault(r.model, {
                "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "reasoning_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0, "failures": 0})
            m["calls"] += 1
            m["prompt_tokens"] += r.prompt_tokens
            m["completion_tokens"] += r.completion_tokens
            m["reasoning_tokens"] += r.reasoning_tokens
            m["cached_tokens"] += r.cached_tokens
            c = r.cost_usd(self.pricing)
            m["cost_usd"] += c
            total_cost += c
            total_in += r.prompt_tokens
            total_out += r.completion_tokens
            total_reason += r.reasoning_tokens
            total_cached += r.cached_tokens
            if not r.success:
                m["failures"] += 1
                failures += 1
        return {
            "calls": len(recs),
            "failures": failures,
            "prompt_tokens": total_in,
            "completion_tokens": total_out,
            "reasoning_tokens": total_reason,
            "cached_tokens": total_cached,
            "total_tokens": total_in + total_out,
            "cost_usd": round(total_cost, 4),
            "by_model": by_model,
        }

    def per_case(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for r in self.records:
            c = out.setdefault(r.case_id, {"calls": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "cost_usd": 0.0})
            c["calls"] += 1
            c["prompt_tokens"] += r.prompt_tokens
            c["completion_tokens"] += r.completion_tokens
            c["cost_usd"] += r.cost_usd(self.pricing)
        return out

    def to_jsonl(self, path) -> None:
        with self._lock:
            data = [asdict(r) for r in self._records]
        with open(path, "w", encoding="utf-8") as fh:
            for row in data:
                fh.write(json.dumps(row) + "\n")