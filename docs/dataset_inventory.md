# Dataset Inventory — verified facts

All facts below were produced by direct inspection of `dataset/` (no organizer-only data).

## 1. Top-level CSVs

| File | Rows | Verified details |
|---|---|---|
| `deletion_requests.csv` | 518 | `case_33`…`case_550` (non-contiguous), unique. Columns: `case_id,email,requested_at,reported_status,reported_at,audit_at,request_text`. `audit_at` range 2026-01-29 → 2026-10-01. `reported_status`: COMPLETE 254, PARTIALLY_COMPLETE 152, NOT_STARTED 112. `request_text` is multilingual (EN, ES, FR, …); some rows are explicit non-deletion requests (case_534…case_541 verified). |
| `sample_deletion_requests.csv` | 32 | `case_01`…`case_32`; format reference only. |
| `sample_output.csv` | 32 | Golden samples: 10 COMPLETE, 22 INCOMPLETE, 0 NOT_APPLICABLE. Used only to validate serialization/ordering semantics. |
| `user_identities.csv` | 850 | `user_id,name,email,phone,email_hash,updated_at`. Emails unique. 64-char sha256-style hashes. |
| `user_audit_log.csv` | 306 | `audit_id,user_id,event_time,field_name,old_value,new_value`. Fields: email 107, email_hash 107, phone 92. Time range 2024-12-14 → 2026-06-03. 105 users have email history; a few have multiple sequential email changes (chains). |
| `system_activity.csv` | 4011 | `activity_id,event_time,event_type,source_system,target_system,resource_id,reported_result,details`. 2026-01-04 → 2026-10-01. Event types: DELETE_RECORD 890, UPDATE_RECORD 672, SYNC_RECORD 447, INDEX_RECORD 400, SEND_EMAIL 368, REFRESH_CACHE 284, RETAIN_RECORD 206, ANONYMIZE_RECORD 204, REDACT_RECORD 173, CREATE_EXPORT 155, CHECK_DATA_FLOW 89, DISABLE_DATA_FLOW 36, BLOCK_RESTORE 36, CHECK_RESTORE_ACCESS 28, LINK_RESOURCE_IDENTITY 12, CLASSIFY_REQUEST 10, RESTORE_BACKUP 1. Results: SUCCESS 2914, FAILED 721, PARTIAL 376 (claims only). |
| `deletion_rules.csv` | 15 | See problem_analysis.md §4. |
| `evidence_files.csv` | 94 | `file_id,file_path,origin,captured_at`. Capture range 2026-01-29 → 2026-10-01. |
| `output.csv` | 518 | Blank template (`case_id,deletion_status,steps_json` + empty rows). |

Identity resolution check (deterministic, exact match): all 518 eval case emails resolve to a
`user_id` — 418 via current email, 100 via historical email values in `user_audit_log.csv`.

## 2. Evidence manifest (94 files, ~4.8 MB)

| Format | Count | Notes |
|---|---|---|
| `.sql` | 24 | SQLite-compatible text exports (must be executed, not opened as binary DBs). |
| `.json` | 28 | Records bundles, exports, ledgers, reports. |
| `.log` | 26 | Structured operational logs (key=value and pipe formats). |
| `.png` | 11 | Console screenshots; **no embedded text metadata** — require OCR (tesseract verified working). |
| `.pdf` | 4 | Business documents; text-extractable via `pdftotext` (verified). |
| `.txt` | 1 | Shift handover report (evidence_03). |

### 2.1 SQL snapshots (24)

- `customer_data_inventory_*.sql` (11, 2026-02-13 → 2026-09-16): full multi-store snapshot.
  Tables: `snapshot_scope`, `customer_profiles`, `customer_search_documents`,
  `customer_analytics_profiles`, `support_records`, `customer_exports`,
  `connector_subscriptions`, `backup_restore_entries`, `security_audit_records`.
- `customer_data_read_replica_*.sql` (5): generic `customer_data_primary` +
  `customer_data_read_replica` tables, columns `(resource_id, origin_system, collection_name,
  record_json, <ts>)` — drift comparison between primary and replica.
- `customer_data_regional_replicas_*.sql` (3): `customer_data_primary` +
  `customer_data_replica_ap_south` + `customer_data_replica_eu_west`.
- `customer_data_reporting_replica_*.sql` (2): primary + reporting replica.
- `customer_data_failover_replica_*.sql` (1) and `customer_accounts_failover_replica_*.sql`
  (1): failover snapshots (accounts file has typed profile tables
  `customer_profiles_primary` / `customer_profiles_failover_replica`).
- `customer_search_primary_*.sql` (1): `search_documents_primary`
  `(resource_id, display_name, email, source_resource_id, indexed_at)` — links search docs to
  source accounts.

Record JSON inside `record_json` columns carries `resource_id`, system/collection-specific
fields (`customer_reference`, `subject_reference`, emails, phones, hashes, `enabled`,
`restore_allowed`, `event_code`, `retention_until`, message text, attachment metadata, …).

### 2.2 JSON records (28)

- `customer_data_snapshot_bundle_*.json` (12): `snapshots[]` per `data_store`/`collection`
  (account_service customer_profiles, identity_service deleted_customer_references/tombstones,
  security_service security_audit_events, support, …) with `captured_at`.
- `service_resource_export_*.json` (11): per-service readbacks — `account_service.profile_lookups`
  (`status_code` 200/404 + profile fields or null), `analytics_platform.profiles`,
  `backup_service.restore_entries` (`restore_allowed`, `archive_key`), support tickets,
  connectors, exports.
- `customer_export_manifest_*.json`, `connector_configurations_*.json`,
  `security_audit_ledger_*.json`: `records[]` with `resource_id`, `record_type`,
  `result` (FOUND/NOT_FOUND), `subject_reference` (email or user_id).
- `customer_export_jobs_*.json`: export jobs (`owner_email`, `download_available`,
  `created_at`, `expires_at`, `included_sections`).
- `customer_analytics_report_*.json`: analytics profiles (`user_id`, `email`, `phone`,
  `email_hash`, metrics) — null identifiers ⇒ anonymized state.

### 2.3 Logs (26)

- `resource_lookup_trace_*.log` (11): structured readback traces; `event=*_completed` lines
  carry `resource_id`, results (`rows=0/1`, `http_status=404`, `enabled=`, `restore_allowed=`,
  `result=hit/miss`, requester fields, `subject_reference`, `event_code`).
- `service_events_*.log` (3), `syslog_archive_*.log` (2), `application_trace_*.log` (2),
  `operations_stream_*.log` (2), `cloud_runtime_export_*.log` (2),
  `structured_service_events_*.log` (2): noisy multi-service logs; relevant lines carry
  `resource_id`, `correlation_key`/`lookup_key`/`owner_key`/`match_key` (emails),
  `result=hit/miss`, index names. Decoy noise (DNS, leases, queue lag) present.
- `search_index_diagnostic_*.log`, `notification_delivery_*.log`: `record_lookup` lines with
  `system`, `resource_id`, `record_type`, `result=FOUND/NOT_FOUND`, `subject_reference`.
- `support_replica.log`: support replica queries incl. `deletion_marker_check`
  (`marker_found=`, `last_write=`).

### 2.4 Images (11 PNG, OCR required)

Admin console (account view: user_id, account_id, email, phone, orders), search index
inspector, backup/restore console (archive ids, owner emails, restore state), connector
management console (data_flow ids, destinations, selectors), export console (export ids,
owners, status, created/expires), deleted-account reference registry (tombstone-style
customer key + linked records), analytics profile view (user_id, analytics_id, email),
marketing profile console (marketing_id, email, phone, opt-in), object storage browser
(support-attachments bucket, file names), support ticket console (ticket, conversation,
requester email/phone), security audit explorer (subject filter user_id, event list).

OCR quality note: tesseract output contains occasional character noise (e.g. `O` for `0`);
extraction must be tolerant and never treat OCR text as more reliable than structured
sources for identifiers it contradicts.

### 2.5 PDFs (4)

- `account_history_report_*.pdf`: customer statement (name, user_id, email, order, payment,
  delivery address) — order/export artifact containing PII.
- `legal_retention_register_*.pdf`: disputed orders & tax records register (retention).
- `security_retention_extract.pdf`: compliance journal extract (retention evidence).
- `delivery_correction_attachment.pdf`: support attachment (support_001, requester PII).

### 2.6 Text (1)

- `customer_account_handover_*.txt` (evidence_03): shift handover; per-line
  `timestamp | system | resource_id | record_type | state | identifier`.

## 3. Resource universe (observed across evidence + activity)

| Prefix | In evidence | In activity |
|---|---|---|
| account | 600 | 989 |
| search | 314 | 689 |
| audit_record | 461 | 197 |
| analytics | 206 | 565 |
| support | 197 | 424 |
| data_flow | 156 | 156 |
| export | 35 | 188 |
| backup | 69 | 65 |
| tombstone | 10 | 11 |
| marketing | 0 | 1 |

Resource→user linkage channels observed:
1. Direct fields in records: `user_id`, `customer_reference`, `subject_reference`,
   `owner_email`, `requester_email`, `customer_email`, `subject_selector`, correlation/lookup
   keys (emails), phones, email hashes.
2. Structural links: `search_documents_primary.source_resource_id` → account;
   `LINK_RESOURCE_IDENTITY` activities (data_catalog links resource ↔ email ↔ user_id);
   support ticket attachments → support conversation; export statement IDs.
3. Temporal: repeated captures of the same resource across the periodic families
   (inventory / service_resource_export / readback logs, ~monthly Feb→Oct 2026).

## 4. Temporal landscape

- Evidence captures: 2026-01-29 → 2026-10-01 (94 points).
- Activity events: 2026-01-04 → 2026-10-01 (4011).
- Case `audit_at`: 2026-01-29 → 2026-10-01.
- Identity audit history predates everything (2024-12 → 2026-06).
- 11 eval cases have no identifier-bearing evidence captured ≤ their `audit_at`
  (case_55, case_61, case_534…case_541). The last eight are explicit non-deletion requests
  (NOT_APPLICABLE, no evidence needed). case_55/case_61 are deletion requests whose evidence
  situation must be handled explicitly (see assumptions doc).

## 5. Known dataset quirks (verified)

- Case emails may be current or historical; historical emails appear only via
  `user_audit_log.csv` (old_value/new_value).
- Some evidence rows are deliberate decoys: similar-but-different identities
  (e.g. `ingrid.berg@gmail.com` vs case email `ingrid.dahl@outlook.com`;
  `nielsen.ingrid@gmail.com`), unrelated business records, and case_28-style warnings that
  "a search result with a similar email belongs to someone else".
- `reported_result=SUCCESS/FAILED/PARTIAL` in activity and `reported_status` in requests are
  claims; several SUCCESS deletions coexist with surviving copies in later captures.
- Email casing varies in evidence (uppercase emails present); matching must be
  case-insensitive. Phone formatting varies (spaces); normalize before matching.
- SQL evidence files are text scripts; they must be executed into SQLite to query.
- The model/runtime environment has no vision capability; PNG evidence must be OCR'd
  (tesseract verified) and treated as lower-confidence than structured sources.