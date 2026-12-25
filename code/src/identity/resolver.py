"""Evidence-based identity resolution.

Exact matching only for merges (emails case-insensitive, phones digit-normalized,
hashes/user_ids verbatim). Historical identifiers come from user_audit_log.csv.
Nothing is merged on superficial similarity.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from ..ingestion.index import EvidenceIndex
from ..models import ResolvedIdentity
from ..ingestion.readers import norm_email, norm_phone


class IdentityResolver:
    def __init__(self, index: EvidenceIndex):
        self.index = index
        self._email_to_user: dict[str, str] = {}
        current_candidates: dict[str, list[tuple[datetime, str]]] = {}
        for uid, row in index.identities.items():
            updated = self._parse_time(row.get("updated_at"))
            current_candidates.setdefault(norm_email(row["email"]), []).append((updated, uid))
        for email, candidates in current_candidates.items():
            self._email_to_user[email] = max(candidates, key=lambda item: (item[0], item[1]))[1]
        self._changes_by_user: dict[str, list] = {}
        for ch in index.identity_changes:
            self._changes_by_user.setdefault(ch.user_id, []).append(ch)

    @staticmethod
    def _parse_time(value: Optional[str]) -> datetime:
        if not value:
            return datetime.min.replace(tzinfo=timezone.utc)
        text = str(value).replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return datetime.min.replace(tzinfo=timezone.utc)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)

    def resolve(self, email: str, audit_at: Optional[datetime] = None) -> ResolvedIdentity:
        email_l = norm_email(email)
        uid = self._email_to_user.get(email_l)
        how = "current"
        if uid is None:
            # historical email (old or new value in the audit log)
            candidates = []
            for ch in self.index.identity_changes:
                if audit_at is not None and ch.event_time > audit_at:
                    continue
                if norm_email(ch.old_value) == email_l or norm_email(ch.new_value) == email_l:
                    candidates.append(ch)
            if candidates:
                latest = max(candidates, key=lambda ch: (ch.event_time, ch.user_id, ch.audit_id))
                uid = latest.user_id
                how = "historical"
        if uid is None:
            return ResolvedIdentity(user_id="", resolution_how="unresolved",
                                    historical_emails=[email_l])
        row = self.index.identities[uid]
        all_changes = self._changes_by_user.get(uid, [])
        changes = [ch for ch in all_changes
                   if audit_at is None or ch.event_time <= audit_at]
        changes.sort(key=lambda c: c.event_time)
        as_of = {
            "email": norm_email(row["email"]),
            "phone": norm_phone(row["phone"]),
            "email_hash": row["email_hash"].lower(),
        }
        if audit_at is not None:
            # Roll the snapshot back over changes made after the cutoff so
            # post-audit identifier values never leak into the investigation.
            later = sorted((ch for ch in all_changes if ch.event_time > audit_at),
                           key=lambda c: c.event_time, reverse=True)
            for ch in later:
                if ch.field_name == "email":
                    as_of["email"] = norm_email(ch.old_value)
                elif ch.field_name == "phone":
                    as_of["phone"] = norm_phone(ch.old_value)
                elif ch.field_name == "email_hash":
                    as_of["email_hash"] = ch.old_value.lower()
        hist_emails: list[str] = []
        hist_phones: list[str] = []
        hist_hashes: list[str] = []
        for ch in changes:
            if ch.field_name == "email":
                for v in (ch.old_value, ch.new_value):
                    if v and norm_email(v) not in hist_emails:
                        hist_emails.append(norm_email(v))
            elif ch.field_name == "phone":
                for v in (ch.old_value, ch.new_value):
                    if v and norm_phone(v) not in hist_phones:
                        hist_phones.append(norm_phone(v))
            elif ch.field_name == "email_hash":
                for v in (ch.old_value, ch.new_value):
                    if v and v.lower() not in hist_hashes:
                        hist_hashes.append(v.lower())
        # The requested email itself may be historical and differ from current.
        # Only admit it as an audit-time identifier when it was valid at
        # audit_at — never a value first adopted after the cutoff.
        if email_l not in hist_emails and (audit_at is None or email_l == as_of["email"]):
            hist_emails.append(email_l)
        identifiers = {
            as_of["email"],
            as_of["phone"],
            as_of["email_hash"],
            uid,
        }
        identifiers.update(hist_emails)
        identifiers.update(hist_phones)
        identifiers.update(hist_hashes)
        return ResolvedIdentity(
            user_id=uid,
            name=row["name"],
            current_email=as_of["email"],
            current_phone=as_of["phone"],
            current_email_hash=as_of["email_hash"],
            historical_emails=hist_emails,
            historical_phones=hist_phones,
            historical_email_hashes=hist_hashes,
            changes=changes,
            resolution_how=how,
            all_identifiers=sorted(x for x in identifiers if x),
        )
