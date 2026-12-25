"""Render the usage report markdown from the actual execution ledger."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ..llm.usage import UsageLedger


def write_usage_report(path: Path, ledger: UsageLedger, summary: dict,
                       elapsed_s: float, n_cases: int) -> None:
    lines = []
    lines.append("# Usage Report — final full-dataset run")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"Cases processed: {n_cases}")
    lines.append(f"Wall-clock time: {elapsed_s:.1f}s")
    lines.append("")
    lines.append("## Provider and models")
    lines.append("")
    lines.append("| Model | Calls | Prompt tokens | Completion tokens | Reasoning tokens | "
                 "Cached tokens | Est. cost (USD) | Failures |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for model, m in sorted(summary["by_model"].items()):
        lines.append(
            f"| {model} | {m['calls']} | {m['prompt_tokens']:,} | {m['completion_tokens']:,} | "
            f"{m['reasoning_tokens']:,} | {m['cached_tokens']:,} | ${m['cost_usd']:.4f} | "
            f"{m['failures']} |")
    lines.append("")
    lines.append("## Totals")
    lines.append("")
    lines.append(f"- Model calls: {summary['calls']} (failures: {summary['failures']})")
    lines.append(f"- Input tokens: {summary['prompt_tokens']:,}")
    lines.append(f"- Output tokens: {summary['completion_tokens']:,}")
    lines.append(f"- Reasoning tokens: {summary['reasoning_tokens']:,}")
    lines.append(f"- Cached input tokens: {summary['cached_tokens']:,}")
    lines.append(f"- Total tokens: {summary['total_tokens']:,}")
    if n_cases:
        lines.append(f"- Average tokens per request: "
                     f"{summary['total_tokens'] / n_cases:,.0f}")
        lines.append(f"- Average calls per request: {summary['calls'] / n_cases:.2f}")
    lines.append(f"- Estimated total cost: ${summary['cost_usd']:.4f}")
    if n_cases:
        lines.append(f"- Estimated cost per request: ${summary['cost_usd'] / n_cases:.4f}")
    lines.append("")
    lines.append("Costs are estimates using configurable per-1M-token price tables "
                 "(see `src/llm/usage.py`); provider-reported usage counts are used when "
                 "available and marked unavailable otherwise.")
    lines.append("")
    per_case = ledger.per_case()
    if per_case:
        lines.append("## Per-case usage (top 20 by cost)")
        lines.append("")
        lines.append("| case_id | calls | prompt tokens | completion tokens | est. cost |")
        lines.append("|---|---|---|---|---|")
        top = sorted(per_case.items(), key=lambda kv: -kv[1]["cost_usd"])[:20]
        for cid, c in top:
            lines.append(f"| {cid} | {c['calls']} | {c['prompt_tokens']:,} | "
                         f"{c['completion_tokens']:,} | ${c['cost_usd']:.4f} |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")