# Usage Report — final full-dataset run

Generated: 2026-12-25T20:24:22.689881+00:00
Cases processed: 518
Wall-clock time: 22206.8s

## Provider and models

| Model | Calls | Prompt tokens | Completion tokens | Reasoning tokens | Cached tokens | Est. cost (USD) | Failures |
|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | 1031 | 1,789,935 | 795,283 | 561,799 | 0 | $18.9844 | 42 |

## Totals

- Model calls: 1031 (failures: 42)
- Input tokens: 1,789,935
- Output tokens: 795,283
- Reasoning tokens: 561,799
- Cached input tokens: 0
- Total tokens: 2,585,218
- Average tokens per request: 4,991
- Average calls per request: 1.99
- Estimated total cost: $18.9844
- Estimated cost per request: $0.0366

Costs are estimates using configurable per-1M-token price tables (see `src/llm/usage.py`); provider-reported usage counts are used when available and marked unavailable otherwise.

## Per-case usage (top 20 by cost)

| case_id | calls | prompt tokens | completion tokens | est. cost |
|---|---|---|---|---|
| case_442 | 3 | 6,410 | 17,837 | $0.3388 |
| case_180 | 3 | 8,712 | 13,358 | $0.2631 |
| case_71 | 2 | 3,266 | 10,182 | $0.1916 |
| case_324 | 2 | 4,302 | 9,932 | $0.1899 |
| case_140 | 3 | 9,380 | 8,710 | $0.1804 |
| case_404 | 3 | 12,844 | 7,980 | $0.1780 |
| case_277 | 2 | 3,789 | 8,980 | $0.1716 |
| case_139 | 2 | 3,478 | 8,660 | $0.1647 |
| case_226 | 2 | 2,864 | 8,709 | $0.1646 |
| case_63 | 3 | 5,694 | 7,836 | $0.1556 |
| case_273 | 2 | 3,312 | 8,078 | $0.1541 |
| case_55 | 3 | 6,094 | 7,433 | $0.1500 |
| case_323 | 2 | 3,231 | 7,503 | $0.1436 |
| case_340 | 2 | 3,227 | 7,504 | $0.1435 |
| case_227 | 2 | 3,513 | 7,317 | $0.1410 |
| case_484 | 2 | 3,061 | 7,095 | $0.1363 |
| case_258 | 2 | 3,679 | 7,000 | $0.1356 |
| case_491 | 2 | 3,298 | 6,792 | $0.1312 |
| case_430 | 3 | 5,580 | 6,494 | $0.1308 |
| case_175 | 3 | 8,907 | 5,871 | $0.1286 |
