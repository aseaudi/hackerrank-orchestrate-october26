"""Synthetic mini-dataset builder for adversarial tests.

Builds small, self-contained datasets that exercise general investigation
mechanisms (identity history, hash linkage, flows, restores, tombstones,
conflicts, missing evidence, retention, drift) without touching the real
dataset or any sample-specific pattern.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

RULES_CSV = """rule_id,data_category,condition,required_action
rule_01,USER_PROFILE,Always,DELETE
rule_02,SECONDARY_IDENTIFIER,Always,DELETE
rule_03,SEARCH_INDEX_ENTRY,Always,DELETE
rule_04,CACHE_ENTRY,Always,DELETE
rule_05,SUPPORT_MESSAGE,"Conversation contains shared customer, agent, or order context that must be retained",REDACT
rule_06,SUPPORT_ATTACHMENT,Attachment belongs only to the deletion subject,DELETE
rule_07,ANALYTICS_PROFILE,Record is still attributable to a user,ANONYMIZE
rule_08,PRODUCT_TELEMETRY,Record is still attributable to a user,ANONYMIZE
rule_09,USER_EXPORT,Always,DELETE
rule_10,MARKETING_PROFILE,Always,DELETE
rule_11,EMAIL_DELIVERY_LOG,Log contains a user email address,REDACT
rule_12,SECURITY_AUDIT_LOG,Record is within the supplied retention period,RETAIN
rule_13,LEGAL_HOLD_RECORD,A supplied legal hold is active,RETAIN
rule_14,BACKUP_ARCHIVE,Restore access can be blocked,RETAIN
rule_15,ACCOUNT_TOMBSTONE,Account is deleted and only a stable internal user_id is needed to preserve references to retained records,REDACT
"""


class MiniDataset:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "evidence").mkdir(exist_ok=True)
        self.requests: list[dict] = []
        self.identities: list[dict] = []
        self.audit_log: list[dict] = []
        self.activity: list[dict] = []
        self.evidence_files: list[dict] = []
        self._ev_seq = 0
        self._act_seq = 0

    # -- builders ---------------------------------------------------------

    def add_request(self, case_id, email, requested_at, reported_status, reported_at,
                    audit_at, request_text):
        self.requests.append(dict(case_id=case_id, email=email, requested_at=requested_at,
                                  reported_status=reported_status, reported_at=reported_at,
                                  audit_at=audit_at, request_text=request_text))

    def add_identity(self, user_id, name, email, phone, email_hash, updated_at):
        self.identities.append(dict(user_id=user_id, name=name, email=email, phone=phone,
                                    email_hash=email_hash, updated_at=updated_at))

    def add_identity_change(self, audit_id, user_id, event_time, field_name, old_value,
                            new_value):
        self.audit_log.append(dict(audit_id=audit_id, user_id=user_id, event_time=event_time,
                                   field_name=field_name, old_value=old_value,
                                   new_value=new_value))

    def add_activity(self, event_time, event_type, source_system, target_system,
                     resource_id, reported_result, details):
        self._act_seq += 1
        aid = f"activity_{self._act_seq:04d}"
        self.activity.append(dict(activity_id=aid, event_time=event_time,
                                  event_type=event_type, source_system=source_system,
                                  target_system=target_system, resource_id=resource_id,
                                  reported_result=reported_result, details=details))
        return aid

    def add_evidence(self, relpath, origin, captured_at, content: str):
        self._ev_seq += 1
        fid = f"evidence_{self._ev_seq:02d}"
        p = self.root / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        self.evidence_files.append(dict(file_id=fid, file_path=relpath, origin=origin,
                                        captured_at=captured_at))
        return fid

    def add_sql_evidence(self, relname, origin, captured_at, statements):
        header = (f"-- Ghost Data Still Exists: point-in-time database snapshot\n"
                  f"-- Dialect: SQLite-compatible SQL\n-- Captured at: {captured_at}\n"
                  f"-- Database topology: test\n\nBEGIN TRANSACTION;\n")
        return self.add_evidence(f"evidence/databases/{relname}", origin, captured_at,
                                 header + "\n".join(statements) + "\nCOMMIT;\n")

    # -- write -------------------------------------------------------------

    def write(self):
        def wcsv(name, rows, fields):
            with open(self.root / name, "w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=fields)
                wr.writeheader()
                for r in rows:
                    wr.writerow(r)

        wcsv("deletion_requests.csv", self.requests,
             ["case_id", "email", "requested_at", "reported_status", "reported_at",
              "audit_at", "request_text"])
        wcsv("user_identities.csv", self.identities,
             ["user_id", "name", "email", "phone", "email_hash", "updated_at"])
        wcsv("user_audit_log.csv", self.audit_log,
             ["audit_id", "user_id", "event_time", "field_name", "old_value", "new_value"])
        wcsv("system_activity.csv", self.activity,
             ["activity_id", "event_time", "event_type", "source_system", "target_system",
              "resource_id", "reported_result", "details"])
        with open(self.root / "deletion_rules.csv", "w", encoding="utf-8") as fh:
            fh.write(RULES_CSV)
        wcsv("evidence_files.csv", self.evidence_files,
             ["file_id", "file_path", "origin", "captured_at"])
        return self.root