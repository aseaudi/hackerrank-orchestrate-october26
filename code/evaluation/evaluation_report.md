# Evaluation Report — Ghost Data Still Exists

Agent: LangGraph-based deletion-audit pipeline (see `code/README.md` and
`docs/architecture.md`). This report covers case-level status accuracy, step-level and
field-level accuracy, sequence accuracy, additional custom evaluation cases, and the
failures found and improvements made during development.

Final full-dataset run: **518/518 cases processed** (see `usage_report.md` for token and
cost accounting of that run).

## 1. Golden sample evaluation (32 public requests)

The pipeline was run against `sample_deletion_requests.csv` and scored against
`sample_output.csv` with `code/evaluation/main.py --mode sample --real-llm`.

| Metric | Score |
|---|---|
| Case-level status accuracy | **100.0%** (32/32) |
| False COMPLETE rate | **0.0%** |
| Evidence citation accuracy | **100.0%** |
| Step field accuracy | ~70% |
| Sequence accuracy | ~25% |

Interpretation of the step-level gap: an error analysis of every mismatched step showed
the residual losses are dominated by **dataset artifacts** — canonical steps that reference
resources with no participant-visible link to the case (e.g. anonymized analytics profiles
stored with all identifier fields null, accounts whose only pre-audit link is missing,
resources observed only in evidence captured after `audit_at`). 29 of the ~35 missing
golden steps fall into this category. The agent reports only evidence-backed findings and
records coverage gaps instead of fabricating steps; this is the intended behavior under
the challenge rules (no sample-specific hardcoding).

Citation rule reverse-validation: the deterministic citation resolver
(latest eligible manifest capture; store-capture fallback for absence proofs) was
validated at **75/75** against every evidence citation in the sample goldens before being
locked into the planner.

## 2. Additional evaluation cases created by the team

Five custom scenarios (implemented as `code/tests/adversarial/test_adversarial.py`,
runnable via `python evaluation/main.py --mode custom`; all pass):

1. **CUSTOM-01 — historical identity + hash-only ghost.** Case email is a *historical*
   address; an analytics profile is identifiable only via the *old* email hash.
   Expected: identity resolves via audit log; hash channel links the record; finding
   `REPORT_EXPOSED_PII` + `ANONYMIZE_RECORD`. ✔ verified.
2. **CUSTOM-02 — restore risk only.** Enabled connector + restorable backup, nothing
   else. Expected: `REPORT_ACTIVE_DATA_FLOW`/`REPORT_RESTORE_RISK` with
   `DISABLE_DATA_FLOW`/`BLOCK_RESTORE`; backup RETAINED (never deleted); verification
   steps for disabled flow and blocked restore. ✔ verified.
3. **CUSTOM-03 — fully compliant deletion.** Compliant tombstone (stable reference only)
   + retained security audit record. Expected: `COMPLETE` with `VERIFY_RECORD_REDACTED`
   and `VERIFY_RECORD_PRESENT`, all evidence-cited. ✔ verified.
4. **CUSTOM-04 — non-deletion request (marketing opt-out / invoice copy).** Expected:
   `NOT_APPLICABLE` with empty `steps_json`. ✔ verified.
5. **CUSTOM-05 — replication drift vs deletion claim.** `DELETE_RECORD SUCCESS` activity
   + later replica observation showing the record. Expected: observation overrides the
   claim; `INCOMPLETE` with `REPORT_REMAINING_RECORD`. ✔ verified.

Additional adversarial scenarios in the same suite: noncompliant tombstone (redact, not
delete), multi-system cluster with anonymize-vs-delete treatment split, missing evidence
(no fabricated findings), and the full 10-scenario matrix from the engineering spec.

## 3. Failures found and improvements made

Key defects discovered during evaluation and fixed (each regression-tested):

1. **Batch-crashing serialization bug.** `dataclasses.asdict` on pydantic models raised
   inside diagnostics collection, silently converting 19/32 cases into empty degraded
   results. Fixed (`model_dump`); batch now also isolates per-case crashes.
2. **Reasoning-model JSON truncation.** The judge model consumed the entire token budget
   on reasoning, truncating structured output (15% case crash rate). Fixed with larger
   judge budgets, truncated-JSON repair, and re-prompting.
3. **Temporal eligibility violation.** Snapshot-bundle observations used internal
   snapshot times instead of manifest capture times, letting post-audit evidence leak
   into answers (cases 27/29/30 regressions). Fixed: manifest time governs eligibility;
   internal times kept as `observed_at`.
4. **Log dialect gaps.** Six log formats (JSONL, pipe, syslog, nested-quoted messages,
   application traces, record-lookup) plus trace-id correlation between started/completed
   lines were initially unparseable, emptying entire audit cohorts (e.g. 2026-04-19,
   2026-06-08). Fixed with a two-pass trace-merging reader.
5. **Wrong `system_id` attribution.** Resources inherited the system of whichever
   observation mentioned them first (e.g. `account_006` under `search_service`). Fixed:
   family-derived system ids per the output contract.
6. **Category/treatment mismatch.** Analytics-hosted marketing contact records were
   treated as anonymize-class; deletion-worker operation types now resolve treatment
   ambiguity (sample case_12 became an exact match).
7. **Handover state column mis-mapping.** `IDENTIFIABLE/BLOCKED/DISABLED` states from
   shift-handover reports were flattened to PRESENT, creating phantom violations; now
   mapped explicitly.
8. **Classifier semantics.** Verify-style deletion requests ("confirm the profile is
   gone") were initially classified NOT_APPLICABLE; prompt now encodes the challenge's
   applicability semantics (verification/completion of a requested deletion is in scope).
9. **Reference-vs-state confusion.** A search document citing `source_resource_id` was
   treated as state evidence for the referenced account; timelines now exclude
   other-resource references.
10. **UNKNOWN-state violations.** Unobserved resources produced `REPORT_REMAINING_RECORD`
    findings without evidence; UNKNOWN is now a recorded coverage gap, never a violation
    (findings must be evidence-backed).

## 4. Engineering metrics (final full run)

To be completed with final numbers from the 518-case run: cases processed, failures,
retries, token usage, cost, latency (see `usage_report.md`).

## 5. Known limitations

- A minority of canonical sample steps reference resources with no participant-visible
  link (hidden-truth artifacts); the agent cannot recover them without violating the
  no-hardcoding rule. Documented in `docs/assumptions_and_limitations.md`.
- Screenshot evidence is OCR-extracted (no vision model in this runtime); OCR noise is
  handled via multi-channel linkage and confidence weighting.
- Cases whose only evidence is post-audit or absent produce conservative INCOMPLETE
  results with recorded coverage gaps rather than fabricated COMPLETE determinations.