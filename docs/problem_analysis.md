# Problem Analysis — Ghost Data Still Exists

Date: 2026-12-25. Findings below were verified by direct inspection of the repository
(`problem_statement.md`, `README.md`, `AGENTS.md`, and every dataset file family).

## 1. Mission

For each of the 518 deletion requests in `dataset/deletion_requests.csv`, decide whether the
person actually authorized deletion, reconstruct the true state of that person's data at the
case's `audit_at` timestamp across all supplied evidence, apply the deletion policy, and emit
an evidence-backed, ordered plan of findings / remediation / verification steps.

## 2. Output contract (verified from problem_statement.md + sample_output.csv)

- File: `output.csv` at repository root. Exact header: `case_id,deletion_status,steps_json`.
- Exactly 518 data rows, sorted by `case_id`, one row per case.
- `deletion_status` ∈ {`COMPLETE`, `INCOMPLETE`, `NOT_APPLICABLE`}.
- `steps_json`: JSON array. `NOT_APPLICABLE` ⇒ `[]`.
- Step object fields (exactly): `step_no, phase, system_id, resource_id, operation, state, evidence_id`.
- `step_no` starts at 1 and increments consecutively; array order is significant.
- Phase order: `FINDING` → `REMEDIATION` → `VERIFICATION`.
- Within a phase: operation order as listed in the problem statement table, then
  `system_id` ascending, then `resource_id` ascending (verified against all 32 sample rows).
- Evidence citation rules (verified against samples):
  - `COMPLETE` cases: every verification step cites a `file_id` / `activity_id` / `audit_id`
    that proves the state at `audit_at`.
  - `INCOMPLETE` cases: findings cite evidence; remediation steps and the verification steps
    that follow them carry `evidence_id: ""`.
  - Cited evidence must have been captured at or before `audit_at` (samples confirm: e.g.
    case_22 with `audit_at=2026-09-21T10:00:00Z` cites `evidence_05` captured exactly at
    `2026-09-21T10:00:00Z`; case_03 cites `evidence_94` captured 78 minutes before its audit).

### Allowed operations (16 total)

| Phase | Operation | State |
|---|---|---|
| FINDING | REPORT_REMAINING_RECORD | PRESENT |
| FINDING | REPORT_EXPOSED_PII | PRESENT |
| FINDING | REPORT_ACTIVE_DATA_FLOW | ACTIVE |
| FINDING | REPORT_RESTORE_RISK | ACTIVE |
| REMEDIATION | DISABLE_DATA_FLOW | DISABLED |
| REMEDIATION | BLOCK_RESTORE | BLOCKED |
| REMEDIATION | DELETE_RECORD | ABSENT |
| REMEDIATION | REDACT_RECORD | REDACTED |
| REMEDIATION | ANONYMIZE_RECORD | ANONYMIZED |
| VERIFICATION | VERIFY_RECORD_ABSENT | ABSENT |
| VERIFICATION | VERIFY_RECORD_PRESENT | PRESENT |
| VERIFICATION | VERIFY_RECORD_REDACTED | REDACTED |
| VERIFICATION | VERIFY_RECORD_ANONYMIZED | ANONYMIZED |
| VERIFICATION | VERIFY_DATA_FLOW_DISABLED | DISABLED |
| VERIFICATION | VERIFY_RESTORE_BLOCKED | BLOCKED |

## 3. Decision semantics (from problem statement + sample analysis)

- `NOT_APPLICABLE`: request does not authorize deletion (access/correction/export/opt-out/
  password-reset/info-request). Confirmed present in eval set, e.g. case_534…case_541 are
  explicit non-deletion requests. `steps_json` must be `[]`.
- `COMPLETE`: every relevant copy has the policy-required treatment at `audit_at`, no active
  sync/restore path can recreate data, retained records contain only permitted identifiers,
  and records that must be retained are still available. Only verification steps are emitted.
- `INCOMPLETE`: at least one outstanding violation or recreation risk. Findings + full
  remediation plan + post-remediation verification checks are emitted.
- `reported_status` (COMPLETE / PARTIALLY_COMPLETE / NOT_STARTED) is a claim, never proof.

### Sample-derived structural observations (format reference only)

- Systems observed: `account_service`, `search_service`, `support_platform`, `export_service`,
  `backup_service`, `integration_service`, `security_service`, `analytics_platform`,
  `identity_service`, `marketing_platform` (rule category exists), `notification_service`.
- Resource ID shapes: `account_N`, `search_N`, `support_N`, `export_N`, `backup_N`,
  `data_flow_N`, `analytics_N`, `audit_record_N`, `tombstone_N`, `marketing_N`.
- INCOMPLETE verification blocks always re-verify the user's account (`VERIFY_RECORD_ABSENT`
  on `account_service`), any policy-retained security audit record (`VERIFY_RECORD_PRESENT`
  on `security_service`), and each remediated resource with its matching verify operation.
- COMPLETE cases with tombstones verify `identity_service` `VERIFY_RECORD_REDACTED`.
- Ordering example (case_11): findings ordered REPORT_REMAINING_RECORD, REPORT_EXPOSED_PII
  (×2 sorted by system_id: analytics_platform < support_platform), REPORT_ACTIVE_DATA_FLOW;
  remediation ordered DISABLE_DATA_FLOW, DELETE_RECORD, REDACT_RECORD, ANONYMIZE_RECORD;
  verification ordered ABSENT, ABSENT, PRESENT, REDACTED, ANONYMIZED, DATA_FLOW_DISABLED.

## 4. Deletion policy (`deletion_rules.csv`, 15 rules — verified)

| rule | category | condition | action |
|---|---|---|---|
| rule_01 | USER_PROFILE | Always | DELETE |
| rule_02 | SECONDARY_IDENTIFIER | Always | DELETE |
| rule_03 | SEARCH_INDEX_ENTRY | Always | DELETE |
| rule_04 | CACHE_ENTRY | Always | DELETE |
| rule_05 | SUPPORT_MESSAGE | shared customer/agent/order context must be retained | REDACT |
| rule_06 | SUPPORT_ATTACHMENT | attachment belongs only to the deletion subject | DELETE |
| rule_07 | ANALYTICS_PROFILE | record still attributable to a user | ANONYMIZE |
| rule_08 | PRODUCT_TELEMETRY | record still attributable to a user | ANONYMIZE |
| rule_09 | USER_EXPORT | Always | DELETE |
| rule_10 | MARKETING_PROFILE | Always | DELETE |
| rule_11 | EMAIL_DELIVERY_LOG | log contains a user email address | REDACT |
| rule_12 | SECURITY_AUDIT_LOG | within supplied retention period | RETAIN |
| rule_13 | LEGAL_HOLD_RECORD | a supplied legal hold is active | RETAIN |
| rule_14 | BACKUP_ARCHIVE | restore access can be blocked | RETAIN |
| rule_15 | ACCOUNT_TOMBSTONE | account deleted; stable user_id needed for retained refs | REDACT |

Implications verified in samples:
- Security audit records are RETAINED (rule_12) → `VERIFY_RECORD_PRESENT` steps.
- Backups are RETAINED but restore access must be blocked (rule_14) → `BLOCK_RESTORE` +
  `VERIFY_RESTORE_BLOCKED`; the backup itself is not deleted.
- Analytics profiles are ANONYMIZED (not deleted) → `VERIFY_RECORD_ANONYMIZED`.
- Support messages are REDACTED when shared context must be retained → `VERIFY_RECORD_REDACTED`.
- Tombstones keep only the stable `user_id` reference; name/email/phone/email_hash must be
  removed → `REDACT_RECORD` on `identity_service` tombstone when direct identifiers remain.

## 5. What "ghost data" looks like (verified examples)

- Account deleted in primary but still present in a failover/read/regional replica
  (replication drift; e.g. `evidence_54` failover snapshot still contains `account_005`).
- Search index entry surviving account deletion (`search_001` → `account_006`).
- Support conversation / attachment containing the requester's PII.
- User export still downloadable.
- Backup archive with `restore_allowed=true` that can bring deleted data back.
- Active connector (`data_flow_*`, `enabled=true`, `mode=continuous_sync`) that can re-copy
  data into analytics/warehouse.
- Tombstone retaining name/email/phone/email_hash instead of only the stable reference.
- Analytics profile still carrying email/phone/email_hash (attributable ⇒ must be anonymized).

## 6. Evaluation & submission requirements

- Grader compares `output.csv` against hidden canonical answers: status accuracy, identity
  resolution, discovered records/risks, cited evidence, policy decisions, step completeness
  and order.
- `code.zip` must contain runnable code, prompts, config, README, and
  `code/evaluation/evaluation_report.md` + `code/evaluation/usage_report.md`
  (case/step/field/sequence accuracy, ≥3 self-created evaluation cases, failures &
  improvements; token usage & cost of the final full-dataset run).
- No dataset files, no secrets, no nested archives in `code.zip`.
- Raw data files (`.csv/.json/.sql/.log`) are ignored by the automated code judge — reports
  and prompts must live in `.md`/source files.

## 7. Risk register for correctness

1. False COMPLETE is the worst error (missed ghost record / restore risk). Bias must lean
   toward reporting violations when evidence shows them.
2. Evidence captured after `audit_at` must never influence the answer (temporal cutoff).
3. `reported_status` and `reported_result=SUCCESS` are claims; only observed state counts.
4. Evidence citation must pick the capture that proves the state at `audit_at` (latest
   capture ≤ audit_at that observes the resource; absence-in-capture proves absence only for
   captures that enumerate the relevant store).
5. Ordering must be deterministic and dependency-aware (flows/restore before dependent
   record changes), never LLM-array-order-dependent.