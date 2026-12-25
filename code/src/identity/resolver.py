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
        changes = [ch for ch in self._changes_by_user.get(uid, [])
                   if audit_at is None or ch.event_time <= audit_at]
        changes.sort(key=lambda c: c.event_time)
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
        # the requested email itself may be historical and differ from current
        if email_l not in hist_emails:
            hist_emails.append(email_l)
        identifiers = {
            norm_email(row["email"]),
            norm_phone(row["phone"]),
            row["email_hash"].lower(),
            uid,
        }
        identifiers.update(hist_emails)
        identifiers.update(hist_phones)
        identifiers.update(hist_hashes)
        return ResolvedIdentity(
            user_id=uid,
            name=row["name"],
            current_email=norm_email(row["email"]),
            current_phone=norm_phone(row["phone"]),
            current_email_hash=row["email_hash"].lower(),
            historical_emails=hist_emails,
            historical_phones=hist_phones,
            historical_email_hashes=hist_hashes,
            changes=changes,
            resolution_how=how,
            all_identifiers=sorted(x for x in identifiers if x),
        )
