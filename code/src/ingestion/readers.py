"""Format-specific readers producing grounded Observation objects.

Supported formats (all verified present in dataset/):
  CSV, SQL (SQLite text exports), JSON, structured logs, plain text,
  PDF (pdftotext), PNG screenshots (tesseract OCR).

Every reader keeps provenance: evidence_id, source path, capture/observation times,
extractor method, and a traceable excerpt.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from ..models import (EvidenceFile, Extractor, Observation, ObservationKind,
                      SYSTEM_RECORD_TYPE)

# --------------------------------------------------------------------- time utils

def parse_ts(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    v = value.strip()
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(v)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def as_bool(v) -> Optional[bool]:
    """Parse a field value into a tri-state boolean (code review review-3 #4).

    Returns True/False for genuine boolean evidence (bool, 0/1, "true"/"false",
    "yes"/"no", ...) and None when the value is not interpretable as a boolean
    (lists, dicts, arbitrary strings, None). Callers use None to keep their
    conservative default instead of guessing, so an unrelated non-boolean value
    can never silently flip a policy condition.
    """
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return None


# --------------------------------------------------------------------- text utils

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+\d[\d\s\-().]{6,}\d")
USER_RE = re.compile(r"\buser_\d+\b")
RES_RE = re.compile(
    r"\b(account|search|support|export|backup|data_flow|analytics|audit_record|tombstone|"
    r"marketing|cache|email_delivery|object)_\d+\b"
)

def norm_email(v: str) -> str:
    return v.strip().lower()

def norm_phone(v: str) -> str:
    return re.sub(r"[^\d]", "", v or "")

def identifiers_in_text(text: str) -> dict[str, set[str]]:
    """Extract normalized identifier forms from free text."""
    out: dict[str, set[str]] = {"emails": set(), "phones": set(), "users": set(), "resources": set()}
    for m in EMAIL_RE.finditer(text):
        out["emails"].add(norm_email(m.group(0)))
    for m in PHONE_RE.finditer(text):
        out["phones"].add(norm_phone(m.group(0)))
    for m in USER_RE.finditer(text):
        out["users"].add(m.group(0))
    for m in RES_RE.finditer(text):
        out["resources"].add(m.group(0))
    return out


# --------------------------------------------------------------------- external tools

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "extract"

# Per-cache-key locks so concurrent batch workers do not duplicate (paid)
# extraction for the same file while one of them is already producing it, and so
# the check-then-fill of the disk cache is atomic (code review #18). The dict
# grows one lock per distinct cache path and is never pruned; that is bounded in
# practice by the evidence-file count (code review review-3 #5). A bounded lock
# pool was rejected: it would make two distinct files share a lock, serializing
# multi-second vision/OCR calls that are independent of each other.
_cache_locks: dict = {}
_cache_locks_guard = threading.Lock()


def _cache_lock_for(key: str) -> threading.Lock:
    with _cache_locks_guard:
        lock = _cache_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _cache_locks[key] = lock
        return lock


def _path_key(path: Path) -> str:
    """Collision-resistant cache-key component: hash of the full resolved path.

    Keying on the basename alone (as before) let two different files in different
    directories that happened to share a name, mtime, and size collide onto a
    single cache entry and return each other's extracted text."""
    return hashlib.md5(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def _cached_text(path: Path, tool: str, args: list[str]) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stat = path.stat()
    key = f"{tool}_{_path_key(path)}_{int(stat.st_mtime)}_{stat.st_size}.txt"
    cache_file = CACHE_DIR / key
    with _cache_lock_for(str(cache_file)):
        if cache_file.exists():
            cached = cache_file.read_text(encoding="utf-8", errors="replace")
            if cached.strip():
                return cached
        proc = subprocess.run([tool, str(path), "-", *args], capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            # A failed tool run must not be cached as a valid extraction; return a
            # diagnostic and let a later run retry (code review #20).
            return (f"[{tool} failed rc={proc.returncode}: "
                    f"{(proc.stderr or '').strip()[:200]}]")
        text = proc.stdout or ""
        if not text.strip():
            # Succeeded but empty: an empty result is not worth caching (the
            # cache-read path ignores blank entries anyway).
            return f"[{tool} produced no output rc={proc.returncode}]"
        cache_file.write_text(text, encoding="utf-8")
        return text


def pdf_to_text(path: Path) -> str:
    return _cached_text(path, "pdftotext", ["-layout"])


def ocr_image(path: Path) -> str:
    return _cached_text(path, "tesseract", [])


def pdf_to_images(path: Path, max_pages: int = 3) -> list[Path]:
    """Render PDF pages to PNG images (pdftoppm, 150 DPI); disk-cached. Returns image paths."""
    cache_dir = CACHE_DIR / "pdf_pages"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stat = path.stat()
    prefix = cache_dir / f"{_path_key(path)}_{int(stat.st_mtime)}_{stat.st_size}"
    with _cache_lock_for(str(prefix)):
        existing = sorted(cache_dir.glob(f"{prefix.name}*.png"))
        if existing:
            return existing[:max_pages]
        try:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "150", str(path), str(prefix)],
                capture_output=True, timeout=180)
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []
        return sorted(cache_dir.glob(f"{prefix.name}*.png"))[:max_pages]


def image_to_base64(path: Path) -> str:
    """Encode an image file as base64 for the vision-model API."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# --------------------------------------------------------------------- table mapping

# table-name fragment -> (system_id, record_type)
TABLE_MAP: list[tuple[str, str, str]] = [
    ("customer_profiles", "account_service", "USER_PROFILE"),
    ("search_documents", "search_service", "SEARCH_INDEX_ENTRY"),
    ("customer_search_documents", "search_service", "SEARCH_INDEX_ENTRY"),
    ("analytics_profiles", "analytics_platform", "ANALYTICS_PROFILE"),
    ("support_conversations", "support_platform", "SUPPORT_MESSAGE"),
    ("support_records", "support_platform", "SUPPORT_MESSAGE"),
    ("ticket_attachments", "support_platform", "SUPPORT_ATTACHMENT"),
    ("customer_exports", "export_service", "USER_EXPORT"),
    ("export_jobs", "export_service", "USER_EXPORT"),
    ("connector_subscriptions", "integration_service", "DATA_FLOW"),
    ("connector_configurations", "integration_service", "DATA_FLOW"),
    ("backup_restore_entries", "backup_service", "BACKUP_ARCHIVE"),
    ("security_audit_records", "security_service", "SECURITY_AUDIT_LOG"),
    ("security_audit_events", "security_service", "SECURITY_AUDIT_LOG"),
    ("deleted_customer_references", "identity_service", "ACCOUNT_TOMBSTONE"),
]

# Record type per system. Aliased to the canonical mapping in models.py so the
# reader view and the reconstructor's category view cannot drift apart.
RECORD_TYPE_BY_SYSTEM = SYSTEM_RECORD_TYPE


def _map_table(table: str) -> tuple[str, str]:
    t = table.lower()
    for frag, system, rtype in TABLE_MAP:
        if frag in t:
            return system, rtype
    return "", ""


# --------------------------------------------------------------------- SQL reader

def read_sql_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    path = root / ev.file_path
    text = path.read_text(encoding="utf-8", errors="replace")
    # The manifest capture time is authoritative for temporal eligibility; an
    # internal SQL header timestamp is a file claim and must not override it.
    capture = ev.captured_at
    obs: list[Observation] = []
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(text)
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            if table == "snapshot_scope":
                continue
            cols = [c[1] for c in con.execute(f"PRAGMA table_info('{table}')")]
            if not cols:
                continue
            # generic replica shape: resource_id, origin_system, collection_name, record_json, ts
            if {"resource_id", "record_json"} <= set(cols):
                ts_col = next((c for c in cols if c in ("synced_at", "updated_at", "captured_at")), None)
                for row in con.execute(f"SELECT * FROM '{table}'"):
                    rec = dict(zip(cols, row))
                    try:
                        payload = json.loads(rec.get("record_json") or "{}")
                    except json.JSONDecodeError:
                        payload = {}
                    rid = rec.get("resource_id") or payload.get("resource_id")
                    system = rec.get("origin_system") or payload.get("origin_system") or ""
                    collection = rec.get("collection_name") or payload.get("collection") or ""
                    rtype = RECORD_TYPE_BY_SYSTEM.get(system, collection or "")
                    fields = {k: v for k, v in payload.items() if k != "resource_id"}
                    ts = parse_ts(rec.get(ts_col)) if ts_col else None
                    obs.append(Observation(
                        evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                        captured_at=capture, observed_at=ts,
                        kind=ObservationKind.RECORD_PRESENT, extractor=Extractor.SQL,
                        system=system or None, resource_id=rid, record_type=rtype or None,
                        fields=fields,
                        excerpt=json.dumps(payload, ensure_ascii=False)[:800],
                    ))
                continue
            # typed table shape
            system, rtype = _map_table(table)
            ts_col = next((c for c in cols if c in ("updated_at", "indexed_at", "created_at")), None)
            for row in con.execute(f"SELECT * FROM '{table}'"):
                rec = dict(zip(cols, row))
                rid = rec.get("resource_id")
                if rid is None:
                    continue
                fields = {k: v for k, v in rec.items() if k != "resource_id" and v is not None}
                ts = parse_ts(str(rec[ts_col])) if ts_col and rec.get(ts_col) else None
                obs.append(Observation(
                    evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                    captured_at=capture, observed_at=ts,
                    kind=ObservationKind.RECORD_PRESENT, extractor=Extractor.SQL,
                    system=system or None, resource_id=str(rid), record_type=rtype or None,
                    fields={k: v for k, v in fields.items()},
                    excerpt=json.dumps(fields, ensure_ascii=False, default=str)[:800],
                ))
    finally:
        con.close()
    return obs


# --------------------------------------------------------------------- JSON reader

# Valid data_store names, as an identity whitelist. Derived from the canonical
# system->record-type mapping in models.py so the accepted set stays in sync.
STORE_SYSTEM = {s: s for s in SYSTEM_RECORD_TYPE}


def _json_records_to_obs(ev: EvidenceFile, records: Iterable[dict], *, captured_at: Optional[datetime],
                         system: Optional[str], record_type: Optional[str],
                         observed_at_key: str = "observed_at",
                         default_observed_at: Optional[datetime] = None) -> list[Observation]:
    obs: list[Observation] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rid = rec.get("resource_id")
        result = str(rec.get("result", "")).upper()
        status = rec.get("status_code")
        sys_ = system or STORE_SYSTEM.get(str(rec.get("system", "")), rec.get("system")) or None
        rtype = record_type or rec.get("record_type") or None
        if result == "NOT_FOUND" or status == 404 or rec.get("profile", "x") is None and status == 404:
            kind = ObservationKind.RECORD_ABSENT
        elif result == "FOUND" or status == 200 or rid:
            kind = ObservationKind.RECORD_PRESENT
        else:
            kind = ObservationKind.MENTION
        # `result` is kept in the fields: lookup-style records (export manifests,
        # connector configurations, snapshot bundles) carry the record's terminal
        # state there (ACTIVE/BLOCKED/DISABLED/IDENTIFIABLE/ANONYMIZED/REDACTED),
        # which _derive_state must be able to read. FOUND/NOT_FOUND remain lookup
        # outcomes resolved by observation kind.
        fields = {k: v for k, v in rec.items()
                  if k not in ("resource_id", "system", "record_type", "status_code")}
        if isinstance(fields.get("profile"), dict):
            fields.update({f"p_{k}": v for k, v in fields["profile"].items()})
            fields.pop("profile", None)
        ts = (parse_ts(str(rec.get(observed_at_key) or rec.get("recorded_at")
                          or rec.get("created_at") or ""))
              or default_observed_at)
        obs.append(Observation(
            evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
            captured_at=captured_at, observed_at=ts,
            kind=kind, extractor=Extractor.JSON,
            system=sys_, resource_id=str(rid) if rid else None, record_type=rtype,
            fields=fields, excerpt=json.dumps(rec, ensure_ascii=False, default=str)[:800],
        ))
    return obs


def read_json_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    path = root / ev.file_path
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return [Observation(
            evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
            captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.JSON,
            excerpt="[unparseable JSON]", confidence=0.3)]
    obs: list[Observation] = []

    if isinstance(data, dict) and "snapshots" in data:
        for snap in data["snapshots"]:
            system = STORE_SYSTEM.get(str(snap.get("data_store", "")), snap.get("data_store"))
            coll = snap.get("collection", "")
            # eligibility is governed by the MANIFEST capture time of the file; the
            # internal per-snapshot time is kept as observed_at (record-level time)
            snap_capture = parse_ts(str(snap.get("captured_at") or ""))
            records = snap.get("records", [])
            if not records:
                # collection was scanned and found empty — coverage marker, not a record
                obs.append(Observation(
                    evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                    captured_at=ev.captured_at, observed_at=snap_capture,
                    kind=ObservationKind.MENTION,
                    extractor=Extractor.JSON, system=system, record_type=coll or None,
                    fields={"collection_scanned": True, "record_count": 0},
                    excerpt=f"[collection {system}/{coll} scanned: 0 records]",
                    confidence=0.9))
                continue
            obs += _json_records_to_obs(
                ev, records, captured_at=ev.captured_at,
                system=system, record_type=coll or None,
                default_observed_at=snap_capture)
        return obs

    if isinstance(data, dict) and "service_exports" in data:
        for system, collections in data["service_exports"].items():
            if not isinstance(collections, dict):
                continue
            for coll, records in collections.items():
                if not isinstance(records, list):
                    continue
                if not records:
                    obs.append(Observation(
                        evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                        captured_at=ev.captured_at, kind=ObservationKind.MENTION,
                        extractor=Extractor.JSON,
                        system=STORE_SYSTEM.get(system, system), record_type=coll,
                        fields={"collection_scanned": True, "record_count": 0},
                        excerpt=f"[collection {system}/{coll} scanned: 0 records]",
                        confidence=0.9))
                    continue
                obs += _json_records_to_obs(
                    ev, records, captured_at=ev.captured_at,
                    system=STORE_SYSTEM.get(system, system), record_type=coll)
        return obs

    if isinstance(data, dict) and "records" in data:
        obs += _json_records_to_obs(ev, data["records"], captured_at=ev.captured_at,
                                    system=None, record_type=None)
        return obs

    if isinstance(data, dict) and "collections" in data:
        for coll in data["collections"]:
            obs += _json_records_to_obs(
                ev, coll.get("records", []), captured_at=ev.captured_at,
                system=STORE_SYSTEM.get(str(coll.get("data_store", ""))),
                record_type=coll.get("collection"))
        return obs

    # fallback: treat whole doc as a mention
    text = json.dumps(data, ensure_ascii=False)
    obs.append(Observation(
        evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
        captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.JSON,
        excerpt=text[:2000]))
    return obs


# --------------------------------------------------------------------- log reader

KV_RE = re.compile(r'(\w+(?:\.\w+)*)=("([^"\\]*(?:\\.[^"\\]*)*)"|(\S+))')
INNER_KV_RE = re.compile(r'([\w.]+)=\\"([^"\\]*?)\\"')
LOOKUP_LINE_RE = re.compile(
    r'system="(?P<system>[^"]+)"\s+resource_id="(?P<rid>[^"]+)"\s+record_type="(?P<rt>[^"]+)"\s+'
    r'result="(?P<result>FOUND|NOT_FOUND)"\s+subject_reference="(?P<subj>[^"]*)"')
APP_TRACE_RE = re.compile(r'^\S+\s+\[\w+\]\s+\[([^\]]+)\]\s+\[(?P<trace>[\w-]+)\]\s+'
                          r'(?P<event>[\w.]+):')
PIPE_RE = re.compile(r'^\S+\s+\|\s+(?P<level>\w+)\s+\|\s+(?P<service>[\w.-]+)\s+\|\s*'
                     r'(?P<trace>[\w-]+)\s*\|\s*(?P<event>[\w.]+)\s*\|')

STATE_FIELDS = ("rows", "http_status", "result", "enabled", "restore_allowed",
                "archive_present", "eligible", "deletion_block", "marker_found",
                "account_status", "status", "available", "download_available",
                "integrity_check", "last_delivery_status", "decision")
LINK_FIELDS = ("customer_email", "customer_reference", "requester_email", "requester_name",
               "requester_phone", "subject_reference", "subject_ref", "subject_key",
               "email", "lookup_key", "match_key", "owner_key", "correlation_key",
               "matched_value", "event_code", "connector_name", "index", "file_name",
               "attachment", "message_excerpt", "message_text", "last_write", "detector",
               "policy")
STATE_EVENTS = ("completed", "lookup", "query", "read", "check", "scan", "heartbeat",
                "evaluated", "marker", "verified", "sync")


def _extract_kv(line: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    # nested escaped-quote payloads (cloud_runtime_export message="...\"k\":\"v\"...")
    for m in INNER_KV_RE.finditer(line):
        kv[m.group(1)] = m.group(2)
    for m in KV_RE.finditer(line):
        key = m.group(1)
        val = m.group(3) if m.group(3) is not None else m.group(4)
        if val is not None:
            kv.setdefault(key, val.replace('\\"', '"'))
    return kv


def read_log_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    path = root / ev.file_path
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    # ---- pass 1: parse non-blank lines, collect trace_id -> identifier context
    parsed: list[tuple[str, Optional[datetime], dict]] = []
    trace_ids: dict[str, dict[str, str]] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        ts = parse_ts(line.split(" ", 1)[0]) if re.match(r"\d{4}-\d{2}-\d{2}T", line) else None
        body = line[len(line.split(" ", 1)[0]):].strip() if ts else line
        kv: dict[str, str] = {}
        if body.startswith("{"):
            try:
                payload = json.loads(body)
                if isinstance(payload, dict):
                    kv = {str(k): str(v) for k, v in payload.items()
                          if isinstance(v, (str, int, float, bool))}
            except json.JSONDecodeError:
                pass
        if not kv:
            kv = _extract_kv(line)
            m = APP_TRACE_RE.match(line)
            if m:
                kv.setdefault("service", m.group(1))
                kv.setdefault("trace_id", m.group("trace"))
                kv.setdefault("event", m.group("event"))
            p = PIPE_RE.match(line)
            if p:
                kv.setdefault("service", p.group("service"))
                kv.setdefault("trace_id", p.group("trace"))
                kv.setdefault("event", p.group("event"))
        if not (kv.get("trace_id") or kv.get("requestId")):
            gm = re.search(r'\btr-\d+\b', line)
            if gm:
                kv["trace_id"] = gm.group(0)
        parsed.append((line, ts, kv))
        trace = kv.get("trace_id") or kv.get("requestId")
        if trace:
            ctx = trace_ids.setdefault(trace, {})
            for fld in ("lookup_key", "subject_key", "subject_ref", "match_key",
                        "owner_key", "correlation_key", "matched_value"):
                if kv.get(fld) and fld not in ctx:
                    ctx[fld] = kv[fld]

    # ---- pass 2: build observations, merging trace identifier context
    obs: list[Observation] = []
    for line, ts, kv in parsed:
        if not kv:
            continue
        rid = kv.get("resource_id")
        service = kv.get("service") or kv.get("logger") or kv.get("function")
        event = kv.get("event", "")
        system = STORE_SYSTEM.get(service or "", service)
        trace = kv.get("trace_id") or kv.get("requestId")
        ctx = trace_ids.get(trace, {}) if trace else {}

        m = LOOKUP_LINE_RE.search(line)
        if m:
            kind = (ObservationKind.RECORD_ABSENT if m.group("result") == "NOT_FOUND"
                    else ObservationKind.RECORD_PRESENT)
            obs.append(Observation(
                evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                captured_at=ev.captured_at, observed_at=ts, kind=kind, extractor=Extractor.LOG,
                system=STORE_SYSTEM.get(m.group("system"), m.group("system")),
                resource_id=m.group("rid"), record_type=m.group("rt"),
                fields={"subject_reference": m.group("subj"), "result": m.group("result")},
                excerpt=line[:600]))
            continue

        # merge trace-level identifier context into this line's fields
        fields = {k: v for k, v in kv.items() if k in STATE_FIELDS or k in LINK_FIELDS}
        has_own_id = any(k in kv for k in ("lookup_key", "subject_key", "subject_ref",
                                           "match_key", "owner_key", "correlation_key",
                                           "matched_value", "subject_reference",
                                           "customer_email", "customer_reference",
                                           "requester_email", "email"))
        if not has_own_id:
            for k, v in ctx.items():
                fields.setdefault(k, v)

        state_vals = {k: kv[k] for k in STATE_FIELDS if k in kv}
        is_started = event.endswith("_started")
        # completed read/query/lookup lines carry the record state in their fields
        # (identifier fields, retention_until, enabled, ...) even without rows/result
        is_completed = event.endswith("_completed") or event == "message_read"
        has_state = (bool(state_vals) and not is_started) or is_completed

        if rid and has_state:
            READ_EVENT_SUFFIXES = ("_read_completed", "_query_completed",
                                   "_lookup_completed", "_scan_completed")
            kind = ObservationKind.RECORD_PRESENT
            if (kv.get("http_status") == "404" or kv.get("rows") == "0"
                    or kv.get("result") in ("miss", "NOT_FOUND")):
                kind = ObservationKind.RECORD_ABSENT
            elif not any(event.endswith(suf) for suf in READ_EVENT_SUFFIXES) and \
                    not any(k in kv for k in ("rows", "http_status", "result", "enabled",
                                              "restore_allowed", "state", "available",
                                              "download_available", "message_text")):
                # lifecycle lines (heartbeat, evaluated, policy check, authorization)
                # carry a single state attribute rather than a record description
                kind = ObservationKind.FIELD_VALUE
            obs.append(Observation(
                evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                captured_at=ev.captured_at, observed_at=ts, kind=kind, extractor=Extractor.LOG,
                system=system, resource_id=rid, record_type=kv.get("record_type"),
                fields=fields, excerpt=line[:600], confidence=0.95))
            continue

        if rid or fields or EMAIL_RE.search(line) or USER_RE.search(line):
            obs.append(Observation(
                evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                captured_at=ev.captured_at, observed_at=ts, kind=ObservationKind.MENTION,
                extractor=Extractor.LOG, system=system, resource_id=rid,
                fields=fields, excerpt=line[:600], confidence=0.85))
    return obs


# --------------------------------------------------------------------- text / handover

def read_txt_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    path = root / ev.file_path
    text = path.read_text(encoding="utf-8", errors="replace")
    obs: list[Observation] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        body = line[2:]
        parts = [p.strip() for p in body.split("|")]
        if len(parts) >= 6:
            ts, system, rid, rtype, state, ident = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            st = state.strip().upper()
            kind_map = {
                "NOT_FOUND": ObservationKind.RECORD_ABSENT,
                "ABSENT": ObservationKind.RECORD_ABSENT,
                "DELETED": ObservationKind.RECORD_ABSENT,
            }
            kind = kind_map.get(st, ObservationKind.RECORD_PRESENT)
            obs.append(Observation(
                evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                captured_at=ev.captured_at, observed_at=parse_ts(ts),
                kind=kind, extractor=Extractor.TXT,
                system=STORE_SYSTEM.get(system, system), resource_id=rid, record_type=rtype,
                fields={"state": st, "identifier": ident}, excerpt=body[:600], confidence=0.9))
        else:
            obs.append(Observation(
                evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
                captured_at=ev.captured_at, kind=ObservationKind.MENTION,
                extractor=Extractor.TXT, excerpt=body[:600], confidence=0.8))
    return obs


# --------------------------------------------------------------------- PDF / OCR

VISION_PROMPT = """Extract ALL text visible in this document page or screenshot, preserving \
the layout as closely as plain text allows. Pay special attention to:
- identifiers: emails, phone numbers, user ids (user_NNN), resource ids \
(account_NNN, search_NNN, support_NNN, export_NNN, backup_NNN, data_flow_NNN, \
analytics_NNN, audit_record_NNN, tombstone_NNN, marketing_NNN, cache_NNN, \
email_delivery_NNN, object_NNN)
- record states/statuses (e.g. ACTIVE, DELETED, Ready, Blocked, enabled)
- timestamps and dates
Output the text verbatim. Do not summarize, do not add commentary."""


def vision_extract_text(image_path: Path, llm_client, llm_config, *,
                        case_id: str, node: str, agent: str,
                        prompt: str = VISION_PROMPT,
                        max_chars: int = 20000) -> Optional[str]:
    """Extract text from one image via the vision model; disk-cached per image+prompt.

    Returns None when the vision model is not configured; raises on extraction failure
    so callers can surface a diagnostic (the LLM tool reports it back to the model).
    """
    if not llm_config or not llm_config.vision_model:
        return None
    stat = image_path.stat()
    prompt_tag = hashlib.md5(prompt.encode("utf-8")).hexdigest()[:8]
    # The cache key includes the configured model/provider (code review
    # review-3 #5): re-running with a different LLM_VISION_MODEL / LLM_PROVIDER
    # must not reuse the previous model's cached extraction for the same
    # image+prompt, so results stay reproducible across configuration changes.
    model_tag = hashlib.md5(
        f"{llm_config.provider}/{llm_config.vision_model}".encode("utf-8")
    ).hexdigest()[:8]
    cache_file = (CACHE_DIR / "vision" /
                  f"{_path_key(image_path)}_{int(stat.st_mtime)}_{stat.st_size}"
                  f"_{prompt_tag}_{model_tag}.txt")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with _cache_lock_for(str(cache_file)):
        if cache_file.exists():
            cached = cache_file.read_text(encoding="utf-8", errors="replace")
            if cached.strip():
                return cached[:max_chars]
        response = llm_client.vision(
            case_id=case_id, node=node, agent=agent,
            model=llm_config.vision_model,
            image_base64=image_to_base64(image_path),
            prompt=prompt, max_tokens=4096)
        text = response.content or ""
        if text.strip():
            cache_file.write_text(text, encoding="utf-8")
        return text[:max_chars]


def read_pdf_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    path = root / ev.file_path
    try:
        text = pdf_to_text(path)
    except Exception as exc:  # pragma: no cover - tool availability
        return [Observation(
            evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
            captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.PDF,
            excerpt=f"[pdf extraction failed: {exc}]", confidence=0.0)]
    return [Observation(
        evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
        captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.PDF,
        excerpt=re.sub(r"\n{2,}", "\n", text)[:20000], confidence=0.9)]


def read_image_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    path = root / ev.file_path
    try:
        text = ocr_image(path)
    except Exception as exc:  # pragma: no cover
        return [Observation(
            evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
            captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.OCR,
            excerpt=f"[ocr failed: {exc}]", confidence=0.0)]
    return [Observation(
        evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
        captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.OCR,
        excerpt=re.sub(r"\n{2,}", "\n", text)[:20000], confidence=0.7)]


# --------------------------------------------------------------------- dispatcher

def read_evidence_file(ev: EvidenceFile, root: Path) -> list[Observation]:
    ext = Path(ev.file_path).suffix.lower()
    if ext == ".sql":
        return read_sql_file(ev, root)
    if ext == ".json":
        return read_json_file(ev, root)
    if ext == ".log":
        return read_log_file(ev, root)
    if ext == ".txt":
        return read_txt_file(ev, root)
    if ext == ".pdf":
        return read_pdf_file(ev, root)
    if ext in (".png", ".jpg", ".jpeg"):
        return read_image_file(ev, root)
    return [Observation(
        evidence_id=ev.file_id, source_path=ev.file_path, origin=ev.origin,
        captured_at=ev.captured_at, kind=ObservationKind.MENTION, extractor=Extractor.CSV,
        excerpt=f"[unsupported format {ext}]", confidence=0.0)]
