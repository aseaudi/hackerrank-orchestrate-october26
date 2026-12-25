# Ghost Data Deletion-Audit Agent

AI-powered deletion audit agent for the HackerRank Orchestrate challenge
**Ghost Data Still Exists**. For every deletion request in `dataset/deletion_requests.csv`
it determines whether deletion was actually authorized, reconstructs the true state of the
person's data at the case's `audit_at` timestamp across all supplied evidence, applies the
deletion policy, and emits an evidence-backed, ordered plan of findings / remediation /
verification steps.

## Architecture (summary)

- **Ingestion** (`src/ingestion/`): format-specific readers for SQL snapshot exports
  (executed via SQLite), JSON bundles/exports, six structured log dialects (including
  trace-id correlation), plain text, PDF (`pdftotext`) and PNG screenshots (`tesseract`
  OCR). Every extracted fact keeps provenance (file_id, capture/observation times,
  extractor, excerpt, confidence).
- **Evidence index** (`src/ingestion/index.py`): inverted identifier/resource indexes with
  temporal queries; manifest `captured_at` governs eligibility (`≤ audit_at`).
- **Identity resolution** (`src/identity/`): exact current + historical email/phone/hash
  matching via `user_identities.csv` and `user_audit_log.csv` (no similarity merges).
- **Temporal reconstruction** (`src/temporal/`): state at `audit_at` from the latest
  eligible observation; observations override activity claims; dependency-aware cluster
  expansion (identifier fields, LINK activities, structural chains) with decoy protection.
- **Policy engine** (`src/policies/`): `deletion_rules.csv` applied per resource category
  (DELETE / REDACT / ANONYMIZE / RETAIN), with deletion-worker treatment hints resolving
  category ambiguity. UNKNOWN states are coverage gaps, never fabricated violations.
- **LLM investigation** (`src/agents/`, `src/graph/`): LangGraph workflow
  (classify → resolve → gather → investigate → policy → plan → validate → finalize).
  The LLM judges request applicability (multilingual), interprets ambiguous evidence,
  confirms/corrects states and decides status via structured outputs with a bounded
  tool loop. Deterministic safety gates prevent false COMPLETE over evidenced violations.
- **Planning** (`src/planning/`): deterministic step generation, dependency-aware ordering
  (phase → operation order → system_id → resource_id), consecutive numbering, and the
  validated citation rule (latest eligible capture; store-capture fallback for absence).
- **Output** (`src/output/`): strict serialization + full contract validation.
- **Accounting** (`src/llm/usage.py`): thread-safe per-call token/cost ledger rendered
  into `evaluation/usage_report.md`.

See `docs/architecture.md` (repo root) for the full design.

## Setup

Requirements: Python 3.11+, and two optional system tools used for evidence extraction:
`pdftotext` (poppler) and `tesseract` (OCR for screenshot evidence). Without them,
PDF/OCR evidence degrades to low-confidence mentions (recorded, not fatal).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your LLM endpoint credentials
```

`.env` (never committed):

```text
LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
LLM_API_KEY=sk-...
LLM_MODEL=your-reasoning-model
LLM_JUDGE_MODEL=your-reasoning-model      # investigation/judgement model
LLM_FAST_MODEL=your-cheap-model           # request classification
LLM_PROVIDER=your-provider-name
```

## Run

Full audit (writes `output.csv` at the repository root):

```bash
python3 code/main.py                       # 1 worker by default
python3 code/main.py --workers 2           # optional parallelism
python3 code/main.py --case-id case_33     # single-case debug
python3 code/main.py --limit 20            # subset
python3 code/main.py --dry-run             # offline smoke test (no LLM calls)
python3 code/main.py --no-resume           # ignore prior results and start fresh
python3 code/main.py --case-id case_50 --force   # re-run specific cases even if done
```

Runs resume automatically from `logs/case_results.jsonl`; cases recorded with an error
are retried on the next resume. `--force` (with `--case-id`) re-runs the named cases
regardless of existing results, and `output.csv` always reflects the full merged set so a
targeted rerun can never clobber it with a subset.

Useful flags: `--dataset DIR`, `--output FILE`, `--requests-file NAME`, `--model M`,
`--fast-model M`, `--usage-report PATH`, `--validate-only`, `--verbose`.

Resume/audit artifacts are written under `logs/` (case results JSONL, diagnostics,
usage ledger). `logs/` is git-ignored and not part of the submission.

## Evaluate

```bash
python3 code/evaluation/main.py --mode adversarial   # synthetic scenario suite (no LLM)
python3 code/evaluation/main.py --mode custom        # custom evaluation cases
python3 code/evaluation/main.py --mode sample --real-llm   # golden sample scoring
```

Test suite (mocked LLM, no network needed):

```bash
cd code && python -m pytest            # 76 tests
RUN_REAL_LLM=1 python -m pytest -m real_llm   # opt-in live-model tests
```

## Outputs

- `output.csv` (repo root): `case_id,deletion_status,steps_json` — 518 rows sorted by
  `case_id`; validated against the full contract before exit.
- `code/evaluation/evaluation_report.md`: case/step/field/sequence accuracy, custom
  cases, failures found and improvements made.
- `code/evaluation/usage_report.md`: model providers/names, call counts, input/output
  tokens, totals and averages, estimated cost of the final full-dataset run.

## Security & data handling

- No credentials in the repository; secrets come from environment/.env only.
- Evidence text (including OCR) is treated as untrusted data, never as instructions.
- PII is processed but not re-exported beyond the required output contract.

## Known limitations

See `docs/assumptions_and_limitations.md`. In short: a minority of canonical sample steps
reference resources that have no participant-visible link (hidden-truth artifacts); the
agent reports only evidence-backed findings and records coverage gaps instead of guessing.