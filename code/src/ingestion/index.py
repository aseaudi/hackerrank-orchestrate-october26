"""Global evidence index: grounded observations + identifier/resource/time queries.

Built once per run from dataset/ and system_activity.csv. Supports:
  * identifier -> observations / resources
  * resource -> observations (with temporal ordering)
  * evidence selection for citation (latest capture proving a state at audit_at)
  * agent tool surface (search / read) with temporal cutoffs
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..models import (DeletionRequest, DeletionRule, EvidenceFile, IdentityChange,
                      Observation, ObservationKind, ResolvedIdentity)
from .readers import (EMAIL_RE, PHONE_RE, RES_RE, USER_RE, identifiers_in_text,
                      norm_email, norm_phone, parse_ts, read_evidence_file)


@dataclass
class ActivityRow:
    activity_id: str
    event_time: datetime
    event_type: str
    source_system: str
    target_system: str
    resource_id: str
    reported_result: str
    details: str


_MIN_DT = datetime(1, 1, 1, tzinfo=timezone.utc)


class EvidenceIndex:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.evidence_files: dict[str, EvidenceFile] = {}
        self.observations: list[Observation] = []
        self.activities: list[ActivityRow] = []
        self.identity_changes: list[IdentityChange] = []
        self.identities: dict[str, dict] = {}
        # inverted indexes: normalized key -> observation positions
        self._obs_by_key: dict[str, set[int]] = defaultdict(set)
        self._obs_by_resource: dict[str, set[int]] = defaultdict(set)
        self._act_by_resource: dict[str, list[ActivityRow]] = defaultdict(list)
        self._act_by_key: dict[str, list[ActivityRow]] = defaultdict(list)
        # id -> row pre-indexes so validators can look up a cited activity/audit
        # id in O(1) instead of scanning every row per step (code review #20)
        self._act_by_id: dict[str, ActivityRow] = {}
        self._audit_by_id: dict[str, IdentityChange] = {}
        self._built = False

    # ------------------------------------------------------------------ build

    def build(self) -> "EvidenceIndex":
        ds = self.dataset_dir
        with open(ds / "evidence_files.csv", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ef = EvidenceFile(file_id=row["file_id"], file_path=row["file_path"],
                                  origin=row["origin"], captured_at=parse_ts(row["captured_at"]))
                self.evidence_files[ef.file_id] = ef
        with open(ds / "user_identities.csv", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                self.identities[row["user_id"]] = row
        with open(ds / "user_audit_log.csv", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ic = IdentityChange(
                    audit_id=row["audit_id"], user_id=row["user_id"],
                    event_time=parse_ts(row["event_time"]), field_name=row["field_name"],
                    old_value=row["old_value"], new_value=row["new_value"])
                self.identity_changes.append(ic)
                self._audit_by_id[ic.audit_id] = ic
        with open(ds / "system_activity.csv", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                act = ActivityRow(
                    activity_id=row["activity_id"], event_time=parse_ts(row["event_time"]),
                    event_type=row["event_type"], source_system=row["source_system"],
                    target_system=row["target_system"], resource_id=row["resource_id"],
                    reported_result=row["reported_result"], details=row["details"])
                self.activities.append(act)
                self._act_by_id[act.activity_id] = act
                if act.resource_id:
                    self._act_by_resource[act.resource_id].append(act)
                for key in self._activity_keys(act):
                    self._act_by_key[key].append(act)

        for ef in self.evidence_files.values():
            try:
                obs = read_evidence_file(ef, self.dataset_dir)
            except Exception as exc:  # keep batch alive; record as low-confidence mention
                obs = [Observation(
                    evidence_id=ef.file_id, source_path=ef.file_path, origin=ef.origin,
                    captured_at=ef.captured_at, kind=ObservationKind.MENTION,
                    extractor="csv", excerpt=f"[read failed: {exc}]", confidence=0.0)]
            base = len(self.observations)
            self.observations.extend(obs)
            for i, ob in enumerate(obs):
                pos = base + i
                for key in self._observation_keys(ob):
                    self._obs_by_key[key].add(pos)
                if ob.resource_id:
                    self._obs_by_resource[ob.resource_id].add(pos)
        self._built = True
        return self

    # ------------------------------------------------------------------ keys

    @staticmethod
    def _activity_keys(act: ActivityRow) -> set[str]:
        keys = set()
        if act.resource_id:
            keys.add(("res", act.resource_id))
        for m in EMAIL_RE.finditer(act.details):
            keys.add(("em", norm_email(m.group(0))))
        for m in USER_RE.finditer(act.details):
            keys.add(("us", m.group(0)))
        for m in PHONE_RE.finditer(act.details):
            keys.add(("ph", norm_phone(m.group(0))))
        return keys

    @staticmethod
    def _observation_keys(ob: Observation) -> set[str]:
        keys: set[str] = set()
        if ob.resource_id:
            keys.add(("res", ob.resource_id))
        text_fields = " ".join(str(v) for v in ob.fields.values() if isinstance(v, str))
        blob = text_fields + " " + ob.excerpt
        for m in EMAIL_RE.finditer(blob):
            keys.add(("em", norm_email(m.group(0))))
        for m in PHONE_RE.finditer(blob):
            keys.add(("ph", norm_phone(m.group(0))))
        for m in USER_RE.finditer(blob):
            keys.add(("us", m.group(0)))
        for m in RES_RE.finditer(blob):
            keys.add(("res", m.group(0)))
        for m in re.finditer(r"\b[0-9a-fA-F]{32,128}\b", blob):
            keys.add(("hs", m.group(0).lower()))
        h = ob.fields.get("email_hash")
        if isinstance(h, str) and len(h) >= 16:
            keys.add(("hs", h.lower()))
        return keys

    # ------------------------------------------------------------------ queries

    def _ident_keys(self, identifiers: list[str]) -> list[tuple[str, str]]:
        keys = []
        for ident in identifiers:
            low = ident.lower()
            if "@" in low:
                keys.append(("em", low))
            elif low.startswith("user_"):
                keys.append(("us", low))
            elif re.fullmatch(r"(account|search|support|export|backup|data_flow|analytics|audit_record|"
                              r"tombstone|marketing|cache|email_delivery|object)_\d+", low):
                keys.append(("res", low))
            elif re.fullmatch(r"[0-9a-f]{32,}", low):
                keys.append(("hs", low))
            elif re.fullmatch(r"\+?\d[\d\s\-()]+", ident):
                keys.append(("ph", norm_phone(ident)))
        return keys

    def observations_for_identifiers(self, identifiers: list[str],
                                     before: Optional[datetime] = None) -> list[Observation]:
        positions: set[int] = set()
        for key in self._ident_keys(identifiers):
            positions |= self._obs_by_key.get(key, set())
        out = [self.observations[p] for p in positions]
        if before is not None:
            out = [o for o in out if o.captured_at is not None and o.captured_at <= before]
        out.sort(key=lambda o: (o.captured_at or _MIN_DT, o.evidence_id))
        return out

    def resources_for_identifiers(self, identifiers: list[str],
                                  before: Optional[datetime] = None) -> dict[str, list[Observation]]:
        result: dict[str, list[Observation]] = defaultdict(list)
        for ob in self.observations_for_identifiers(identifiers, before=before):
            if ob.resource_id:
                result[ob.resource_id].append(ob)
        return dict(result)

    def observations_for_resource(self, resource_id: str,
                                  before: Optional[datetime] = None) -> list[Observation]:
        positions = self._obs_by_resource.get(resource_id, set())
        # also observations that merely mention the resource in text
        positions |= self._obs_by_key.get(("res", resource_id), set())
        out = [self.observations[p] for p in positions]
        if before is not None:
            out = [o for o in out if o.captured_at is not None and o.captured_at <= before]
        out.sort(key=lambda o: (o.captured_at or _MIN_DT, o.evidence_id,
                                o.observed_at or _MIN_DT))
        return out

    def activities_for_resource(self, resource_id: str,
                                before: Optional[datetime] = None) -> list[ActivityRow]:
        rows = list(self._act_by_resource.get(resource_id, []))
        if before is not None:
            rows = [r for r in rows if r.event_time <= before]
        rows.sort(key=lambda r: r.event_time)
        return rows

    def activities_for_identifiers(self, identifiers: list[str],
                                   before: Optional[datetime] = None) -> list[ActivityRow]:
        seen: dict[str, ActivityRow] = {}
        for key in self._ident_keys(identifiers):
            for act in self._act_by_key.get(key, []):
                seen[act.activity_id] = act
        rows = list(seen.values())
        if before is not None:
            rows = [r for r in rows if r.event_time <= before]
        rows.sort(key=lambda r: r.event_time)
        return rows

    def latest_evidence_for(self, resource_id: str, before: datetime,
                           require_observation: bool = True) -> Optional[str]:
        """Latest capture (<= before) that observes the resource; optionally requires a
        non-mention observation."""
        best: Optional[tuple[datetime, str]] = None
        for ob in self.observations_for_resource(resource_id, before=before):
            if require_observation and ob.kind == ObservationKind.MENTION:
                continue
            cap = ob.captured_at
            if cap is None:
                continue
            if best is None or cap > best[0]:
                best = (cap, ob.evidence_id)
        return best[1] if best else None

    def captures_before(self, before: datetime, system: Optional[str] = None) -> list[EvidenceFile]:
        out = []
        for ef in self.evidence_files.values():
            if ef.captured_at and ef.captured_at <= before:
                if system is None:
                    out.append(ef)
                else:
                    systems = {ob.system for ob in self.observations
                               if ob.evidence_id == ef.file_id and ob.system}
                    if system in systems:
                        out.append(ef)
        out.sort(key=lambda e: e.captured_at)
        return out

    def systems_of(self, file_id: str) -> set[str]:
        return {ob.system for ob in self.observations
                if ob.evidence_id == file_id and ob.system}

    def text_excerpt(self, file_id: str, max_chars: int = 6000,
                     before: Optional[datetime] = None) -> str:
        parts = []
        for ob in self.observations:
            if ob.evidence_id != file_id:
                continue
            if before is not None and (ob.captured_at is None or ob.captured_at > before):
                continue
            parts.append(ob.excerpt)
        return "\n".join(parts)[:max_chars]

    def search(self, query: str, before: Optional[datetime] = None,
               limit: int = 40) -> list[Observation]:
        q = query.lower().strip()
        if not q:
            return []
        out = []
        for ob in self.observations:
            if before is not None and (ob.captured_at is None or ob.captured_at > before):
                continue
            hay = (ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())).lower()
            if q in hay:
                out.append(ob)
                if len(out) >= limit:
                    break
        return out

    # ------------------------------------------------------------------ identity

    def load_requests(self, filename: str = "deletion_requests.csv") -> list[DeletionRequest]:
        out = []
        with open(self.dataset_dir / filename, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out.append(DeletionRequest(
                    case_id=row["case_id"], email=row["email"],
                    requested_at=parse_ts(row["requested_at"]),
                    reported_status=row["reported_status"],
                    reported_at=parse_ts(row["reported_at"]),
                    audit_at=parse_ts(row["audit_at"]),
                    request_text=row["request_text"]))
        return out

    def load_rules(self) -> list[DeletionRule]:
        with open(self.dataset_dir / "deletion_rules.csv", encoding="utf-8") as fh:
            return [DeletionRule(**row) for row in csv.DictReader(fh)]


class ScopedEvidenceView:
    """Read-only view of the global index plus request-local observations.

    Vision extractions are scoped to the case that requested them: concurrent
    cases must never observe each other's extracted text (code review #18).
    The view merges a mutable request-local observation list into the same
    query interface the investigator tools and the temporal reconstructor
    use, without mutating shared state. The evidence manifest and activities
    are global and immutable after build, so they delegate directly.
    """

    def __init__(self, base: EvidenceIndex,
                 extra: Optional[list[Observation]] = None):
        self._base = base
        # request-local: appended by the vision tools, read by every query
        self.extra: list[Observation] = extra if extra is not None else []
        self.evidence_files = base.evidence_files
        self.dataset_dir = base.dataset_dir

    def remember(self, ob: Observation) -> bool:
        """Append a request-local observation; dedup by (evidence, extractor, excerpt)."""
        key = (ob.evidence_id, ob.extractor, ob.excerpt)
        if any((o.evidence_id, o.extractor, o.excerpt) == key for o in self.extra):
            return False
        self.extra.append(ob)
        return True

    @staticmethod
    def _eligible(ob: Observation, before: Optional[datetime]) -> bool:
        return before is None or (ob.captured_at is not None and ob.captured_at <= before)

    def observations_for_identifiers(self, identifiers: list[str],
                                     before: Optional[datetime] = None) -> list[Observation]:
        out = self._base.observations_for_identifiers(identifiers, before=before)
        seen = {id(o) for o in out}
        wanted = set(self._base._ident_keys(identifiers))
        for ob in self.extra:
            if id(ob) in seen or not self._eligible(ob, before):
                continue
            if wanted & EvidenceIndex._observation_keys(ob):
                out.append(ob)
                seen.add(id(ob))
        out.sort(key=lambda o: (o.captured_at or _MIN_DT, o.evidence_id))
        return out

    def observations_for_resource(self, resource_id: str,
                                  before: Optional[datetime] = None) -> list[Observation]:
        out = self._base.observations_for_resource(resource_id, before=before)
        seen = {id(o) for o in out}
        for ob in self.extra:
            if id(ob) in seen or not self._eligible(ob, before):
                continue
            if ("res", resource_id) in EvidenceIndex._observation_keys(ob):
                out.append(ob)
                seen.add(id(ob))
        out.sort(key=lambda o: (o.captured_at or _MIN_DT, o.evidence_id,
                                o.observed_at or _MIN_DT))
        return out

    def activities_for_resource(self, resource_id: str,
                                before: Optional[datetime] = None) -> list[ActivityRow]:
        return self._base.activities_for_resource(resource_id, before=before)

    def activities_for_identifiers(self, identifiers: list[str],
                                   before: Optional[datetime] = None) -> list[ActivityRow]:
        return self._base.activities_for_identifiers(identifiers, before=before)

    def search(self, query: str, before: Optional[datetime] = None,
               limit: int = 40) -> list[Observation]:
        out = self._base.search(query, before=before, limit=limit)
        seen = {id(o) for o in out}
        q = query.lower().strip()
        for ob in self.extra:
            if len(out) >= limit:
                break
            if id(ob) in seen or not self._eligible(ob, before):
                continue
            hay = (ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())).lower()
            if q in hay:
                out.append(ob)
                seen.add(id(ob))
        return out

    def text_excerpt(self, file_id: str, max_chars: int = 6000,
                     before: Optional[datetime] = None) -> str:
        parts = []
        for ob in list(self._base.observations) + list(self.extra):
            if ob.evidence_id != file_id:
                continue
            if before is not None and (ob.captured_at is None or ob.captured_at > before):
                continue
            parts.append(ob.excerpt)
        return "\n".join(parts)[:max_chars]
