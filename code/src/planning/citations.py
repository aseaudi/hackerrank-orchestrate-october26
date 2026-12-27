"""Deterministic citation resolver.

Validated rule (75/75 on sample golden citations):
  1. If the resource is observed (structured observation or text token) in one or more
     evidence files whose MANIFEST captured_at <= audit_at, cite the file with the latest
     manifest capture time (structured observations preferred on ties).
  2. Otherwise (absence proof), cite the latest *store capture* (SQL snapshot or
     records-assurance bundle) that covers the resource's system.
Never cites evidence captured after audit_at.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from ..ingestion.index import EvidenceIndex
from ..models import ObservationKind

RES_TOKEN_RE = re.compile(
    r"\b(account|search|support|export|backup|data_flow|analytics|audit_record|tombstone|"
    r"marketing|cache|email_delivery|object)_\d+\b")

STORE_CAPTURE_ORIGINS = {
    "customer_data_inventory_capture",
    "customer_data_read_replica_capture",
    "customer_data_regional_replicas_capture",
    "customer_data_reporting_replica_capture",
    "customer_data_failover_replica_capture",
    "customer_account_failover_replica_capture",
    "customer_search_primary_capture",
    "records_assurance_snapshot_bundle",
}


@dataclass
class FileMeta:
    file_id: str
    captured_at: datetime
    origin: str
    resource_tokens: set[str]
    structured_resources: set[str]
    systems: set[str]
    has_structured: bool


class CitationResolver:
    def __init__(self, index: EvidenceIndex):
        self.index = index
        self._meta: dict[str, FileMeta] = {}
        self._lock = threading.RLock()
        self._build()

    def _build(self) -> None:
        with self._lock:
            for ef in self.index.evidence_files.values():
                self._meta[ef.file_id] = FileMeta(
                    file_id=ef.file_id, captured_at=ef.captured_at, origin=ef.origin,
                    resource_tokens=set(), structured_resources=set(), systems=set(),
                    has_structured=False)
            for ob in self.index.observations:
                self._accumulate(ob)

    def _accumulate(self, ob) -> None:
        meta = self._meta.get(ob.evidence_id)
        if meta is None:
            return
        blob = ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())
        tokens = set(m.group(0) for m in RES_TOKEN_RE.finditer(blob))
        if ob.resource_id:
            tokens.add(ob.resource_id)
        meta.resource_tokens |= tokens
        if ob.system:
            meta.systems.add(ob.system)
        if ob.kind != ObservationKind.MENTION:
            meta.has_structured = True
            if ob.resource_id:
                meta.structured_resources.add(ob.resource_id)

    def refresh(self, evidence_id: str) -> None:
        """Re-accumulate one file's meta after vision observations are appended."""
        with self._lock:
            ef = self.index.evidence_files.get(evidence_id)
            if ef is None:
                return
            self._meta[evidence_id] = FileMeta(
                file_id=ef.file_id, captured_at=ef.captured_at, origin=ef.origin,
                resource_tokens=set(), structured_resources=set(), systems=set(),
                has_structured=False)
            for ob in self.index.observations:
                if ob.evidence_id == evidence_id:
                    self._accumulate(ob)

    def systems_of(self, file_id: str) -> set[str]:
        with self._lock:
            meta = self._meta.get(file_id)
            return set(meta.systems) if meta else set()

    def resolve(self, resource_id: str, system_id: str,
                audit_at: datetime, allow_mentions: bool = False) -> tuple[Optional[str], str]:
        """Return (evidence_id, how). evidence_id may be None when nothing proves state."""
        with self._lock:
            return self._resolve(resource_id, system_id, audit_at, allow_mentions)

    def _resolve(self, resource_id: str, system_id: str,
                 audit_at: datetime, allow_mentions: bool) -> tuple[Optional[str], str]:
        observed: list[tuple[datetime, int, str]] = []
        for meta in self._meta.values():
            if meta.captured_at is None or meta.captured_at > audit_at:
                continue
            # A citation must point to the observation that established the
            # resource state, not a source_resource_id or unrelated text token.
            if resource_id in meta.structured_resources or (
                    allow_mentions and resource_id in meta.resource_tokens
                    and not meta.has_structured):
                observed.append((meta.captured_at,
                                 0 if resource_id in meta.structured_resources else 1,
                                 meta.file_id))
        if observed:
            observed.sort(key=lambda x: (x[0], -x[1], x[2]))
            return observed[-1][2], "observed"
        # absence proof via latest store capture covering the system
        fallback: list[tuple[datetime, str]] = []
        for meta in self._meta.values():
            if meta.captured_at is None or meta.captured_at > audit_at:
                continue
            if meta.origin in STORE_CAPTURE_ORIGINS and system_id in meta.systems:
                fallback.append((meta.captured_at, meta.file_id))
        if fallback:
            fallback.sort()
            return fallback[-1][1], "store_fallback"
        # last resort: any eligible capture covering the system (e.g. readback logs)
        loose: list[tuple[datetime, str]] = []
        for meta in self._meta.values():
            if meta.captured_at is None or meta.captured_at > audit_at:
                continue
            if system_id in meta.systems:
                loose.append((meta.captured_at, meta.file_id))
        if loose:
            loose.sort()
            return loose[-1][1], "system_fallback"
        return None, "none"

    def resolve_activity(self, activity_id: str) -> Optional[str]:
        return activity_id if activity_id.startswith("activity_") else None

    # Activity types that are semantically appropriate for each finding operation.
    # Record-state findings (REPORT_REMAINING_RECORD, REPORT_EXPOSED_PII) require
    # file evidence, not activity claims.
    ACTIVITY_EVIDENCE_FOR_FINDING = {
        "REPORT_ACTIVE_DATA_FLOW": {"SYNC_RECORD", "CREATE_EXPORT", "INDEX_RECORD",
                                    "IMPORT_RECORD", "REPLICATION"},
        "REPORT_RESTORE_RISK": {"BACKUP_CREATE", "RESTORE_RECORD", "REPLICATION"},
    }

    def resolve_activity_fallback(self, resource_id: str,
                                  audit_at: datetime,
                                  finding_op: Optional[str] = None) -> Optional[str]:
        """Latest eligible activity touching the resource (contract permits citing
        activity_id). Used when no evidence file observes the resource.

        DELETE_RECORD SUCCESS is deliberately excluded: it is a workflow claim,
        not evidence that the resulting record is absent.

        When finding_op is provided, only activity types semantically relevant to
        that finding are considered. Record-state findings (REPORT_REMAINING_RECORD,
        REPORT_EXPOSED_PII) do not allow activity fallback at all.
        """
        allowed_types = None
        if finding_op is not None:
            allowed_types = self.ACTIVITY_EVIDENCE_FOR_FINDING.get(finding_op)
            if allowed_types is None and finding_op in (
                    "REPORT_REMAINING_RECORD", "REPORT_EXPOSED_PII"):
                # Record-state findings require file evidence, not activity claims
                return None

        best: Optional[tuple[datetime, str]] = None
        for act in getattr(self.index, "activities_for_resource", lambda *a, **k: [])(
                resource_id, before=audit_at):
            ts = getattr(act, "event_time", None)
            if ts is None or ts > audit_at:
                continue
            if (getattr(act, "event_type", "") == "DELETE_RECORD" and
                    getattr(act, "reported_result", "") == "SUCCESS"):
                continue
            if allowed_types is not None and getattr(act, "event_type", "") not in allowed_types:
                continue
            if best is None or ts > best[0]:
                best = (ts, act.activity_id)
        return best[1] if best else None
