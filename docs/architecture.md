# Architecture — Ghost Data Deletion Audit Agent

## 0. Design principles

1. **AI decides, software guarantees.** The LLM makes semantic judgments (request
   applicability, evidence interpretation, PII exposure, status determination).
   Deterministic code handles parsing, indexing, retrieval, temporal cutoffs, policy
   mechanics, step generation, ordering, serialization, validation, and accounting.
2. **Every fact has provenance.** Observations carry `evidence_id`, source path, capture and
   observation timestamps, extractor method, excerpt, and confidence. LLM judgements are
   separate objects referencing observations — never blended into raw facts.
3. **Fail explicitly.** Unresolvable cases produce recorded diagnostics, never fabricated
   answers. Batch processing isolates per-case failures.
4. **Deterministic where the contract is deterministic.** Step ordering, numbering, and the
   output schema are fully deterministic (verified against all 32 sample rows).

## 1. Verified dataset model (drives the design)

- 518 eval cases (`case_33`…`case_550`), audit times in cohorts of 10 (plus tail singletons)
  spanning 2026-01-29 → 2026-10-01. Each cohort's scenario evidence is captured shortly
  before the cohort's `audit_at`.
- All 518 case emails resolve to a `user_id` by exact match (418 current, 100 historical via
  `user_audit_log.csv`).
- Evidence = 94 files in 6 formats (SQL/JSON/log/txt/PDF/PNG). Periodic capture families
  (inventory SQL, service_resource_export JSON, readback logs, snapshot bundles) plus
  per-scenario documents (handover txt, console PNGs, statements/registers PDFs, replica SQL).
- Resource→user linkage channels (all verified):
  1. identifier fields in records (`user_id`, `customer_reference`, `subject_reference`,
     `owner_email`, `requester_email`, lookup/correlation keys, phones, hashes);
  2. `LINK_RESOURCE_IDENTITY` activities (resource ↔ email ↔ user_id);
  3. structural chains (`search_documents.source_resource_id` → account; attachments → ticket);
  4. cohort captures: resources read back in the same capture window as the case anchor.
- Citation rule (validated 75/75 against sample goldens):
  * observed resources → latest evidence file whose **manifest** `captured_at ≤ audit_at`
    observes the resource (structured observation preferred on ties);
  * resources never observed ≤ audit (absence proof) → latest **store capture**
    (SQL snapshot / records-assurance bundle) covering the resource's system.
- State semantics from readback logs / captures (verified):
  * `http_status=404` / `rows=0` / `result=NOT_FOUND` → ABSENT;
  * `enabled=true` connector heartbeat/config → ACTIVE data flow; `enabled=false` → DISABLED;
  * `restore_allowed=true` → RESTORE_RISK; `false` → BLOCKED;
  * analytics/tombstone/support records with null direct identifiers → ANONYMIZED/REDACTED;
    with identifiers present → EXPOSED;
  * `audit_record rows=1 retention_until=…` → retained security record (PRESENT).
- Activity `reported_result` and request `reported_status` are claims; observations of
  record state override them (verified: case_05 DELETE_RECORD SUCCESS + SYNC_RECORD ghost
  → golden reports the replica copy as remaining).

## 2. Components

```
code/
├── main.py                     CLI (run / evaluate / single-case)
├── src/
│   ├── config.py               env-based config, key normalization, no secrets in repo
│   ├── models.py               Pydantic: Observation, Identity, Assessments, Step, CaseResult
│   ├── ingestion/
│   │   ├── readers.py          SQL(SQLite exec)/JSON/log/txt/PDF(pdftotext)/PNG(tesseract)
│   │   └── index.py            EvidenceIndex: inverted identifier/resource indexes,
│   │                           temporal queries, activity index, citation resolver
│   ├── identity/resolver.py    exact current+historical identity resolution
│   ├── temporal/reconstructor.py  state at audit_at from observations ≤ audit (manifest time)
│   ├── policies/engine.py      deletion_rules.csv → per-resource treatment + violations
│   ├── llm/client.py           OpenAI-compatible chat client, retries, usage ledger (thread-safe)
│   ├── agents/
│   │   ├── classifier.py       LLM: deletion applicability (multilingual), structured output
│   │   ├── investigator.py     LLM: dossier judgement, state/violation confirmation,
│   │   │                       bounded tool loop (search/read) for ambiguous cases
│   │   └── prompts.py          versioned prompt templates (also mirrored in prompts/)
│   ├── graph/workflow.py       LangGraph StateGraph: classify → resolve → gather →
│   │                           investigate → reconstruct → policy → decide → plan → validate
│   ├── planning/ordering.py    dependency-aware deterministic ordering + step numbering
│   ├── output/serializer.py    CSV/JSON serialization + strict validator
│   ├── evaluation/benchmark.py sample-golden + custom-case evaluation, metrics
│   └── batch.py                concurrent batch runner, resume, per-case isolation
├── prompts/                    versioned prompt markdown (submitted)
├── tests/                      unit / integration / adversarial (pytest, mocked LLM)
└── evaluation/                 evaluation_report.md, usage_report.md (submitted)
```

## 3. Per-case LangGraph workflow

```
START → load_case
      → classify_request        (LLM, fast model; NOT_APPLICABLE short-circuit)
      → resolve_identity        (deterministic; exact match + audit-log history)
      → gather_evidence         (deterministic retrieval from index, manifest-time cutoff)
      → investigate             (LLM judgement over dossier; bounded tool loop on gaps)
      → reconstruct_state       (deterministic temporal state at audit_at + LLM confirm)
      → evaluate_policy         (deterministic rules engine → treatments/violations)
      → determine_status        (LLM decision over confirmed violations; deterministic gate)
      → generate_steps          (deterministic from confirmed states; citations via
                                 validated citation rule; ordering deterministic)
      → validate_case           (schema/contract validation; retry investigation once on
                                 structural failure)
      → finalize_case → END
```

- Conditional edges: NOT_APPLICABLE → finalize (empty steps); validation failure → one
  bounded investigation retry → finalize with recorded error if still invalid.
- Graph state is a typed `CaseGraphState` (TypedDict/Pydantic); no shared mutable state
  between cases; checkpoint-friendly (state is plain data).
- Parallelism only at the batch layer (process pool over cases), never inside a case.

## 4. Deterministic guarantees

- **Ordering**: phase order FINDING→REMEDIATION→VERIFICATION; within phase: operation order
  from the contract table, then `system_id`, then `resource_id` ascending. Dependency-aware
  pre-pass moves DISABLE_DATA_FLOW/BLOCK_RESTORE before dependent record treatments
  (contract table order already encodes this; verified against samples).
- **Citations**: citation resolver implements the validated rule (§1) and refuses to cite
  evidence captured after `audit_at`.
- **Serialization**: `steps_json` emitted with sorted object keys, compact separators,
  consecutive `step_no`; CSV via `csv` module (proper escaping); rows sorted by `case_id`.
- **Validator**: re-parses the final CSV and checks every contract rule before exit.

## 5. LLM usage & cost control

- Model routing: `LLM_FAST_MODEL` (claude-haiku-4-5) for classification;
  `LLM_MODEL` (claude-sonnet-5) for investigation/judgement; temperature 0.
- Token diet: the investigator receives a compact dossier (identifiers + latest relevant
  observations + activities + rules), not raw files; raw evidence reachable via tools.
- Usage ledger: every call records case, node, model, prompt/completion/reasoning/cached
  tokens, latency, retries, success — thread-safe, rendered into `usage_report.md`.
- No fallback models, no deterministic answer substitution; provider failures surface as
  per-case errors (batch continues).

## 6. Evaluation framework

- Golden harness: runs the pipeline against `sample_deletion_requests.csv` and scores
  case-level status accuracy, step/field/sequence accuracy vs `sample_output.csv`.
- Custom adversarial cases (≥3, documented in evaluation_report.md): historical identity
  change, tombstone PII, restore risk, replication drift, NOT_APPLICABLE text.
- Metrics: precision/recall over findings, citation accuracy, ordering accuracy,
  false-COMPLETE rate (tracked separately), token/cost per case.