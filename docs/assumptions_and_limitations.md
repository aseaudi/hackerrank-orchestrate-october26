# Assumptions and Limitations

## Assumptions (each grounded in verified dataset behavior)

1. **Manifest capture time governs temporal eligibility.** An evidence file may only be used
   for a case when its manifest `captured_at ≤ audit_at`. Internal per-record timestamps may
   be earlier, but the file's publication time (manifest) is what the citation rule and the
   "no later evidence" constraint key on. Validated: sample cases 21–30 cite
   `evidence_92` (manifest 2026-09-15T11:44:55Z) rather than `evidence_02` (manifest
   2026-09-17) despite identical internal snapshot times.
2. **Observations override activity claims.** A `DELETE_RECORD SUCCESS` activity does not
   prove absence if a capture ≤ audit_at still shows the record (verified: sample case_05).
   Conversely, an explicit negative lookup (`404`, `rows=0`, `NOT_FOUND`) is treated as
   proof of absence at that capture time.
3. **Absence proof by store capture.** When a resource is never observed in any eligible
   evidence, the latest store capture (SQL snapshot / records-assurance bundle) covering the
   resource's system is cited as the absence proof (validated 75/75 on sample citations).
4. **Cohort captures define scenario scope.** For audit cohorts, the readback/capture files
   captured shortly before `audit_at` enumerate the case's resource cluster; linkage to the
   case user runs through identifier fields, LINK_RESOURCE_IDENTITY activities, and
   structural chains.
5. **OCR text is lower-confidence.** PNG screenshots are OCR'd (no vision model available in
   this runtime); OCR text is used for linkage and state hints but structured sources win on
   conflict. Tesseract noise (e.g. `l`→`t`) means OCR-derived identifier matching is
   supplemented by LINK activities and fuzzy fallbacks.
6. **Rule conditions are evaluated from evidence.** e.g. rule_05 (SUPPORT_MESSAGE REDACT)
   applies when the conversation carries shared context that must be retained; rule_12/13
   (RETAIN) apply when a retention period / legal hold is evidenced (retention_until fields,
   legal retention register).
7. **`NOT_APPLICABLE` ⇒ `steps_json = []`** and no evidence requirements (contract).
8. **One output row per case, always.** Cases whose investigation fails still get a row;
   the failure is recorded in diagnostics (and the row carries the best contract-valid
   determination the evidence supports, with the failure logged — never a fabricated
   "success" rationale).

## Limitations / risks

1. **Unlinked cohort resources.** A minority of sample-cohort resources (e.g.
   `account_6440`, `analytics_5335` for sample case_21) have no participant-visible link to
   the case user. Eval cohorts observed so far are well-linked; where links are missing the
   agent reports what evidence supports and records a coverage gap instead of guessing.
2. **Edge cases with no eligible evidence** (e.g. case_55, case_61 depend on LINK activities
   and OCR'd images rather than identifier-bearing records). The agent uses all linkage
   channels, but such cases carry higher uncertainty; diagnostics record the gap.
3. **OCR imperfection** may drop or distort identifiers in screenshots; mitigated by
   multi-channel linkage and by treating OCR as hints, not proof.
4. **Hidden canonical answers** may encode scenario intents not fully derivable from
   participant data (as seen in a few sample-cohort steps). The design optimizes for
   defensible, evidence-backed answers; scoring is expected to be partly credit-based.
5. **LLM non-determinism** is minimized via temperature 0, structured outputs, and
   deterministic post-processing (ordering/serialization never depend on model output).
6. **Runtime dependencies**: `pdftotext` (poppler) and `tesseract` binaries must be present
   for PDF/OCR extraction; the pipeline records extraction failures per file instead of
   crashing.
7. **No vision model** in this runtime; image evidence is text-extracted only.