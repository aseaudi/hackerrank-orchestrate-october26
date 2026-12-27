"""Temporal reconstruction of resource state at a case's audit_at.

Core rules (validated against sample goldens):
  * only evidence with manifest captured_at <= audit_at may inform the answer;
  * the latest eligible observation of a resource determines its state;
  * activity rows are claims: they inform context but never override an observation;
  * cluster expansion follows user references and LINK activities only — never
    arbitrary emails found inside records (decoy protection).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from ..ingestion.index import ActivityRow, EvidenceIndex
from ..models import (Observation, ObservationKind, ResolvedIdentity, ResourceState,
                      SYSTEM_BY_FAMILY)

USER_REF_RE = re.compile(r"\buser_\d+\b")
RES_TOKEN_RE = re.compile(
    r"\b(account|search|support|export|backup|data_flow|analytics|audit_record|tombstone|"
    r"marketing|cache|email_delivery|object)_\d+\b")


def resource_tokens(ob: Observation) -> set[str]:
    """Resource ids referenced by an observation: structured field + text tokens."""
    tokens = set()
    if ob.resource_id:
        tokens.add(ob.resource_id)
    blob = ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())
    tokens.update(m.group(0) for m in RES_TOKEN_RE.finditer(blob))
    return tokens


LINK_WINDOW = 200


def text_linked_resources(ob: Observation, identifiers: list[str]) -> set[str]:
    """Resource tokens appearing within ±LINK_WINDOW chars of a case identifier in an
    observation's text. Used for MENTION-only sources (documents/OCR) to avoid pulling
    unrelated resources from multi-record documents."""
    blob = ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())
    low = blob.lower()
    tokens: set[str] = set()
    for ident in identifiers:
        if not ident:
            continue
        start = 0
        needle = ident.lower()
        while True:
            pos = low.find(needle, start)
            if pos < 0:
                break
            window = blob[max(0, pos - LINK_WINDOW):pos + LINK_WINDOW]
            tokens.update(m.group(0) for m in RES_TOKEN_RE.finditer(window))
            start = pos + len(needle)
    return tokens

# resource families that participate in cluster expansion via user references
REFERENCE_FIELDS = ("customer_reference", "subject_reference", "user_id",
                    "customer_email", "owner_email", "requester_email",
                    "subject_selector", "subject_key")

RISK_ACTIVITY_TYPES = {
    "SYNC_RECORD", "CHECK_DATA_FLOW", "CHECK_RESTORE_ACCESS",
    "RESTORE_BACKUP", "DISABLE_DATA_FLOW", "BLOCK_RESTORE",
}

# A deletion-worker / service operation type records the treatment class the
# platform's policy assigned to a resource (the policy-intent override described
# in PolicyEngine.evaluate). Control ops (CHECK_*, DISABLE_DATA_FLOW,
# BLOCK_RESTORE) belong to the DATA_FLOW / BACKUP_ARCHIVE lifecycle logic and are
# deliberately absent: they are not treatment classes.
POLICY_INTENT_TREATMENT = {
    "DELETE_RECORD": "DELETE",
    "REDACT_RECORD": "REDACT",
    "ANONYMIZE_RECORD": "ANONYMIZE",
    "RETAIN_RECORD": "RETAIN",
}

CATEGORY_BY_SYSTEM = {
    "account_service": "USER_PROFILE",
    "search_service": "SEARCH_INDEX_ENTRY",
    "analytics_platform": "ANALYTICS_PROFILE",
    "support_platform": "SUPPORT_MESSAGE",
    "export_service": "USER_EXPORT",
    "integration_service": "DATA_FLOW",
    "backup_service": "BACKUP_ARCHIVE",
    "security_service": "SECURITY_AUDIT_LOG",
    "identity_service": "ACCOUNT_TOMBSTONE",
    "marketing_platform": "MARKETING_PROFILE",
}

CATEGORY_BY_FAMILY = {
    "object": "SUPPORT_ATTACHMENT",
    "cache": "CACHE_ENTRY",
    "email_delivery": "EMAIL_DELIVERY_LOG",
}

IDENTITY_FIELDS_BY_CATEGORY = {
    "USER_PROFILE": ("full_name", "email", "phone", "email_hash", "p_full_name", "p_email",
                     "p_phone", "p_email_hash"),
    "SEARCH_INDEX_ENTRY": ("display_name", "email", "phone", "email_hash"),
    "ANALYTICS_PROFILE": ("email", "phone", "email_hash", "customer_reference", "user_id"),
    "PRODUCT_TELEMETRY": ("email", "phone", "email_hash", "customer_reference", "user_id"),
    "ACCOUNT_TOMBSTONE": ("name", "email", "phone", "email_hash"),
    "SUPPORT_MESSAGE": ("requester_name", "requester_email", "requester_phone", "email",
                        "customer_reference"),
    "SUPPORT_ATTACHMENT": ("uploaded_by", "email", "customer_reference"),
    "MARKETING_PROFILE": ("name", "email", "phone", "email_hash"),
    "USER_EXPORT": ("owner_email", "owner_phone"),
    "CACHE_ENTRY": ("email", "phone", "email_hash", "user_id"),
    "EMAIL_DELIVERY_LOG": ("email", "recipient_email"),
    "LEGAL_HOLD_RECORD": ("subject_reference", "email", "user_id"),
    "USER_PROFILE_EXTRA": (),
}


def family_of(resource_id: str) -> str:
    for p in ("data_flow", "audit_record", "account", "search", "support", "export",
              "backup", "analytics", "tombstone", "marketing", "cache", "email_delivery",
              "object"):
        if resource_id.startswith(p + "_"):
            return p
    return ""


def system_of_resource(resource_id: str) -> str:
    fam = family_of(resource_id)
    return SYSTEM_BY_FAMILY.get(fam, fam or "unknown")


def _as_bool(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        if v.lower() in ("true", "1", "yes"):
            return True
        if v.lower() in ("false", "0", "no"):
            return False
    return None


def _non_null_identifiers(fields: dict, category: str) -> list[str]:
    names = IDENTITY_FIELDS_BY_CATEGORY.get(category, ())
    out = []
    for name in names:
        v = fields.get(name)
        if v is not None and str(v).strip().lower() not in ("", "null", "none"):
            out.append(name)
    return out


def _terminal_state(st: str, fields: dict,
                    category: str) -> Optional[tuple[ResourceState, list[str]]]:
    """Map a terminal state-column value to a resource state.

    FOUND/NOT_FOUND and other lookup outcomes are not terminal states (they are
    resolved by observation kind and the per-category field heuristics) and
    return None.
    """
    if st == "IDENTIFIABLE":
        return ResourceState.PRESENT, _non_null_identifiers(fields, category) or ["identifier"]
    if st == "ANONYMIZED":
        return ResourceState.ANONYMIZED, []
    if st == "REDACTED":
        return ResourceState.REDACTED, []
    if st == "BLOCKED":
        return ResourceState.BLOCKED, []
    if st == "DISABLED":
        return ResourceState.DISABLED, []
    if st == "ACTIVE":
        return ResourceState.ACTIVE, []
    return None


@dataclass
class ResourceTimeline:
    resource_id: str
    system_id: str
    category: str
    observations: list[Observation] = field(default_factory=list)   # eligible, sorted
    mentions: list[Observation] = field(default_factory=list)       # eligible mentions
    later_mentions: list[Observation] = field(default_factory=list)  # after audit (context only)
    activities: list[ActivityRow] = field(default_factory=list)
    state: ResourceState = ResourceState.UNKNOWN
    exposed_fields: list[str] = field(default_factory=list)
    latest_observation: Optional[Observation] = None
    state_evidence_id: str = ""
    conflict: bool = False
    policy_intent: Optional[str] = None   # treatment class from worker/service op-type
    notes: list[str] = field(default_factory=list)


@dataclass
class ReconstructedCase:
    identity: ResolvedIdentity
    audit_at: datetime
    timelines: dict[str, ResourceTimeline] = field(default_factory=dict)
    expansion_notes: list[str] = field(default_factory=list)


class TemporalReconstructor:
    def __init__(self, index: EvidenceIndex):
        self.index = index

    # ------------------------------------------------------------------ discovery

    def discover_cluster(self, identity: ResolvedIdentity,
                         audit_at: datetime) -> ReconstructedCase:
        result = ReconstructedCase(identity=identity, audit_at=audit_at)
        idents = [i for i in identity.all_identifiers if i]
        seed_obs = self.index.observations_for_identifiers(idents, before=audit_at)

        # resources mentioned after audit are recorded as context only
        all_obs = self.index.observations_for_identifiers(idents)
        for ob in all_obs:
            if ob.captured_at and ob.captured_at > audit_at and ob.resource_id:
                result.expansion_notes.append(
                    f"{ob.resource_id} appears only in evidence captured after audit_at "
                    f"({ob.evidence_id}); excluded from state.")

        # LINK activities are identity facts (ownership), used regardless of timing
        link_acts = [a for a in self.index.activities_for_identifiers(idents, before=audit_at)
                     if a.event_type == "LINK_RESOURCE_IDENTITY"]
        link_resources = {a.resource_id for a in link_acts if a.resource_id}

        # seed resources from eligible observations:
        #  - structured observations: structured + full-text tokens
        #  - mentions (documents/OCR): only tokens co-located with case identifiers
        seeds: set[str] = set()
        for ob in seed_obs:
            if ob.kind == ObservationKind.MENTION:
                seeds |= text_linked_resources(ob, idents)
            else:
                seeds |= resource_tokens(ob)
        seeds |= link_resources

        # Activity rows can identify flow/restore resources that have no direct
        # identifier in the initial evidence search. Real activity details never
        # carry user identifiers, so risk activities are tied to the case through
        # the resources already established above (evidence seeds or LINK rows):
        # the resources they act on, plus downstream resources they reference
        # ("connector repopulated search_X"), are discovery hints only. A
        # timeline still requires its own eligible evidence or risk-activity
        # state, and only activities at or before audit_at may inform discovery.
        activity_resources: set[str] = set()
        for rid in sorted(seeds):
            for act in self.index.activities_for_resource(rid, before=audit_at):
                if act.event_type not in RISK_ACTIVITY_TYPES:
                    continue
                if act.resource_id:
                    activity_resources.add(act.resource_id)
                activity_resources.update(m.group(0) for m in RES_TOKEN_RE.finditer(act.details))
        seeds |= activity_resources

        # expansion pass 1: user references and case emails inside eligible observations
        known_users = {identity.user_id} if identity.user_id else set()
        known_emails = {identity.current_email} | set(identity.historical_emails)
        frontier = set(seeds)
        for _ in range(3):
            expanded = False
            for rid in list(frontier):
                for ob in self.index.observations_for_resource(rid, before=audit_at):
                    blob_fields = {k: str(v) for k, v in ob.fields.items()}
                    text = " ".join(blob_fields.values()) + " " + ob.excerpt
                    users = set(USER_REF_RE.findall(text))
                    emails = set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
                                            text.lower()))
                    # Only the resolved subject's user reference is trusted here.
                    # Do not promote every user_N mentioned by a seed record into
                    # known_users: multi-record evidence commonly contains decoys.
                    # resources referencing the resolved user or a case email
                    for ob2 in self._observations_referencing(users & known_users,
                                                              emails & known_emails,
                                                              audit_at):
                        if ob2.resource_id and ob2.resource_id not in seeds:
                            seeds.add(ob2.resource_id)
                            expanded = True
            if not expanded:
                break
            frontier = set(seeds)

        # structural chain: search docs -> source account
        for rid in list(seeds):
            if rid.startswith("search_"):
                for ob in self.index.observations_for_resource(rid, before=audit_at):
                    src = ob.fields.get("source_resource_id")
                    if src and src not in seeds:
                        seeds.add(src)
                        result.expansion_notes.append(f"{rid} links to source {src}.")

        # build timelines
        for rid in sorted(seeds):
            tl = self._build_timeline(rid, audit_at)
            if tl is not None:
                result.timelines[rid] = tl
        for a in link_acts:
            if a.resource_id and a.resource_id not in result.timelines:
                tl = self._build_timeline(a.resource_id, audit_at)
                if tl is not None:
                    tl.notes.append(f"Linked via {a.activity_id}: {a.details[:120]}")
                    result.timelines[a.resource_id] = tl

        # artifact-reference linkage: LINK activity details often name the linked
        # artifact (e.g. "export_1842 (NST-2026-0718-1842)", "object_19
        # (delivery_confirmation_19.pdf)"). Eligible evidence containing that
        # artifact reference is attached to the resource timeline as context.
        self._attach_artifact_evidence(result, link_acts, audit_at)
        return result

    def _attach_artifact_evidence(self, result: "ReconstructedCase",
                                  link_acts, audit_at: datetime) -> None:
        import re as _re
        for a in link_acts:
            tl = result.timelines.get(a.resource_id or "")
            if tl is None:
                continue
            m = _re.search(r"\(([^)]{4,120})\)", a.details)
            if not m:
                continue
            ref = m.group(1).strip()
            refs = [ref]
            # OCR-tolerant variant: underscores/dots often render as spaces
            if "_" in ref or "." in ref:
                alt = ref.replace("_", " ").replace(".", " ")
                if alt not in refs:
                    refs.append(alt)
            hits = []
            seen_ids = set()
            for r in refs:
                try:
                    for ob in self.index.search(r, before=audit_at, limit=8):
                        if ob.evidence_id not in seen_ids:
                            seen_ids.add(ob.evidence_id)
                            hits.append(ob)
                except Exception:
                    continue
            attached = 0
            for ob in hits:
                if ob.evidence_id in {o.evidence_id for o in tl.observations} | \
                        {o.evidence_id for o in tl.mentions}:
                    continue
                if ob.resource_id and ob.resource_id != a.resource_id:
                    continue
                tl.mentions.append(ob)
                attached += 1
                if attached >= 4:
                    break
            if attached:
                tl.notes.append(
                    f"{attached} eligible evidence item(s) reference the linked "
                    f"artifact '{ref}' named in {a.activity_id}")

    def _observations_referencing(self, users: set[str], emails: set[str],
                                  audit_at: datetime) -> list[Observation]:
        out = []
        seen = set()
        for u in users:
            for ob in self.index.observations_for_identifiers([u], before=audit_at):
                if id(ob) not in seen:
                    seen.add(id(ob))
                    out.append(ob)
        for e in emails:
            for ob in self.index.observations_for_identifiers([e], before=audit_at):
                if id(ob) not in seen:
                    seen.add(id(ob))
                    out.append(ob)
        return out

    # ------------------------------------------------------------------ ownership gate

    def subject_grounded(self, resource_id: str, timeline: "ResourceTimeline",
                         identity: ResolvedIdentity, audit_at: datetime) -> bool:
        """Ownership gate for resources the investigator's tool loop discovered.

        search_evidence results are global, multi-user data: the LLM can name a
        resource that has eligible evidence but belongs to another user. Admit
        such a resource only when the subject owns it:
          * a LINK_RESOURCE_IDENTITY activity at or before audit_at ties the
            resource to one of the subject's identifiers, or
          * one of the resource's own eligible observations contains one of the
            subject's identifiers (email, phone, hash, or user reference).
        Eligibility uses the same identifier lookups as cluster seeding, so
        normalization (emails, phones, hashes) stays consistent.
        """
        idents = [i for i in identity.all_identifiers if i]
        for act in self.index.activities_for_identifiers(idents, before=audit_at):
            if act.event_type == "LINK_RESOURCE_IDENTITY" and act.resource_id == resource_id:
                return True
        subject_obs = {id(ob) for ob in
                       self.index.observations_for_identifiers(idents, before=audit_at)}
        if not subject_obs:
            return False
        for ob in list(timeline.observations) + list(timeline.mentions):
            if id(ob) in subject_obs:
                return True
        return False

    # ------------------------------------------------------------------ timelines

    def _build_timeline(self, resource_id: str, audit_at: datetime) -> Optional[ResourceTimeline]:
        all_obs = self.index.observations_for_resource(resource_id)
        # An observation belongs to this resource only if it IS the resource
        # (structured resource_id match) or it is an unattributed document mention
        # whose text references it. Observations of OTHER resources that merely
        # reference this one (e.g. a search doc citing source_resource_id) are
        # linkage evidence, not state evidence.
        obs = []
        for ob in all_obs:
            if ob.resource_id == resource_id:
                obs.append(ob)
            elif ob.resource_id is None and resource_id in resource_tokens(ob):
                obs.append(ob)
        eligible = [o for o in obs if o.captured_at and o.captured_at <= audit_at]
        later = [o for o in obs if o.captured_at and o.captured_at > audit_at]
        if not eligible and not later:
            # still keep a timeline if activities exist
            acts = [a for a in self.index.activities_for_resource(resource_id)
                    if a.event_time <= audit_at]
            if not acts:
                return None
            fam0 = family_of(resource_id)
            sys0 = SYSTEM_BY_FAMILY.get(fam0, "") or "unknown"
            tl = ResourceTimeline(resource_id=resource_id, system_id=sys0,
                                  category=CATEGORY_BY_FAMILY.get(
                                      fam0, CATEGORY_BY_SYSTEM.get(sys0, "")))
            tl.activities = acts
            tl.policy_intent = self._policy_intent(acts)
            activity_state = self._risk_state_from_activities(
                resource_id, tl.category, acts, None)
            if activity_state is not None:
                tl.state, tl.state_evidence_id = activity_state
            # Activity results are claims, not observations of the resulting state.
            # In particular, DELETE_RECORD SUCCESS must not establish ABSENT: a
            # replica, log, export, or backup may still contain the record.
            tl.notes.append("no eligible evidence observations; activity claims only")
            return tl
        # system_id is derived from the resource family (output contract), not from
        # whichever observation happened to mention the resource first
        fam = family_of(resource_id)
        system = SYSTEM_BY_FAMILY.get(fam, "")
        if not system:
            system = next((o.system for o in eligible if o.system), None) or (fam or "unknown")
        category = self._category_for(eligible, system, resource_id)
        tl = ResourceTimeline(resource_id=resource_id, system_id=system, category=category)
        tl.activities = self.index.activities_for_resource(resource_id, before=audit_at)
        # policy-intent hint from deletion-worker activity operation types
        tl.policy_intent = self._policy_intent(tl.activities)
        states = []
        for ob in eligible:
            if ob.kind == ObservationKind.MENTION:
                tl.mentions.append(ob)
                continue
            tl.observations.append(ob)
            st, exposed = self._derive_state(ob, category)
            if st == ResourceState.UNKNOWN:
                continue  # stateless observation: keep for context, never overrides state
            states.append((ob, st, exposed))
        tl.later_mentions = later
        if states:
            latest_ob, latest_state, latest_exposed = states[-1]
            tl.latest_observation = latest_ob
            tl.state = latest_state
            tl.exposed_fields = latest_exposed
            if len({s for _, s, _ in states}) > 1:
                tl.conflict = True
                tl.notes.append("observations disagree across captures; latest eligible wins")
        else:
            # No eligible structured observation: mentions and activity results
            # provide context only, never a resulting resource state.
            tl.notes.append("only mentions available; state not directly observed")
            activity_state = self._risk_state_from_activities(
                resource_id, category, tl.activities, None)
            if activity_state is not None:
                tl.state, tl.state_evidence_id = activity_state
        return tl

    @staticmethod
    def _policy_intent(activities: list[ActivityRow]) -> Optional[str]:
        """The treatment class the platform assigned, from the latest activity whose
        operation type carries a treatment (DELETE/REDACT/ANONYMIZE/RETAIN_RECORD).
        Activities are already audit-cutoff filtered by the caller; control ops are
        excluded by POLICY_INTENT_TREATMENT."""
        latest_time: Optional[datetime] = None
        treatment: Optional[str] = None
        for act in activities:
            mapped = POLICY_INTENT_TREATMENT.get(act.event_type)
            if mapped is None:
                continue
            if latest_time is None or act.event_time > latest_time:
                latest_time = act.event_time
                treatment = mapped
        return treatment

    @staticmethod
    def _risk_state_from_activities(resource_id: str, category: str,
                                    activities: list[ActivityRow],
                                    latest_observation: Optional[Observation]) \
            -> Optional[tuple[ResourceState, str]]:
        """Derive explicit risk states from eligible activity checks.

        Activity checks are usable signals for the challenge's flow/restore
        controls. A later eligible observation remains authoritative.
        """
        candidates = []
        for act in activities:
            if act.reported_result not in ("SUCCESS", "PARTIAL"):
                continue
            if latest_observation is not None and latest_observation.captured_at \
                    and latest_observation.captured_at >= act.event_time:
                continue
            if category == "DATA_FLOW":
                if act.event_type == "CHECK_DATA_FLOW":
                    candidates.append((act.event_time, ResourceState.ACTIVE, act.activity_id))
                elif act.event_type == "DISABLE_DATA_FLOW":
                    candidates.append((act.event_time, ResourceState.DISABLED, act.activity_id))
            elif category == "BACKUP_ARCHIVE":
                if act.event_type in ("CHECK_RESTORE_ACCESS", "RESTORE_BACKUP"):
                    candidates.append((act.event_time, ResourceState.ACTIVE, act.activity_id))
                elif act.event_type == "BLOCK_RESTORE":
                    candidates.append((act.event_time, ResourceState.BLOCKED, act.activity_id))
            elif act.event_type == "SYNC_RECORD":
                prior_delete = any(
                    other.event_type == "DELETE_RECORD"
                    and other.event_time < act.event_time
                    and other.reported_result in ("SUCCESS", "PARTIAL")
                    for other in activities)
                if prior_delete:
                    candidates.append((act.event_time, ResourceState.PRESENT, act.activity_id))
        if not candidates:
            return None
        _, state, evidence_id = max(candidates, key=lambda item: item[0])
        return state, evidence_id

    def _category_for(self, eligible: list[Observation], system: str,
                      resource_id: str) -> str:
        for ob in eligible:
            # The analytics->marketing signals are log/event vocabulary carried by
            # structured observations (bounded log-line excerpts or fields). Never
            # scan the full text of unstructured mention documents, and skip blob
            # building entirely for other systems.
            if system == "analytics_platform" and ob.kind != ObservationKind.MENTION:
                blob = (ob.excerpt + " " + " ".join(str(v) for v in ob.fields.values())).lower()
                if ("contact_lookup" in blob or "contact record" in blob or
                        "email_opt_in" in blob):
                    return "MARKETING_PROFILE"
            rt = (ob.record_type or "").upper()
            if rt in ("USER_PROFILE", "SEARCH_INDEX_ENTRY", "ANALYTICS_PROFILE",
                      "SUPPORT_MESSAGE", "SUPPORT_ATTACHMENT", "USER_EXPORT", "DATA_FLOW",
                      "BACKUP_ARCHIVE", "SECURITY_AUDIT_LOG", "ACCOUNT_TOMBSTONE",
                      "MARKETING_PROFILE", "CACHE_ENTRY", "EMAIL_DELIVERY_LOG",
                      "PRODUCT_TELEMETRY", "LEGAL_HOLD_RECORD"):
                return rt
            rt_lower = (ob.record_type or "").lower()
            if rt_lower in ("customer_profiles",):
                return "USER_PROFILE"
            if rt_lower in ("customer_search_documents", "search_documents_primary"):
                return "SEARCH_INDEX_ENTRY"
            if rt_lower in ("customer_analytics_profiles", "customer_analytics_reports", "profiles"):
                return "ANALYTICS_PROFILE"
            if rt_lower in ("support_conversations", "support_records", "tickets"):
                return "SUPPORT_MESSAGE"
            if rt_lower in ("ticket_attachments",):
                return "SUPPORT_ATTACHMENT"
            if rt_lower in ("customer_exports", "customer_export_jobs", "exports"):
                return "USER_EXPORT"
            if rt_lower in ("connector_subscriptions", "connector_configurations", "connectors"):
                return "DATA_FLOW"
            if rt_lower in ("backup_restore_entries", "backup_catalog", "restore_entries"):
                return "BACKUP_ARCHIVE"
            if rt_lower in ("security_audit_records", "security_audit_events", "audit_records"):
                return "SECURITY_AUDIT_LOG"
            if rt_lower in ("deleted_customer_references",):
                return "ACCOUNT_TOMBSTONE"
            if ob.fields.get("file_name") or ob.fields.get("attachment"):
                return "SUPPORT_ATTACHMENT"
        family = family_of(resource_id)
        return CATEGORY_BY_FAMILY.get(family, CATEGORY_BY_SYSTEM.get(system, family or "UNKNOWN"))

    # ------------------------------------------------------------------ state derivation

    def _derive_state(self, ob: Observation, category: str) -> tuple[ResourceState, list[str]]:
        f = ob.fields
        if ob.kind == ObservationKind.RECORD_ABSENT:
            return ResourceState.ABSENT, []
        if ob.kind == ObservationKind.FIELD_VALUE:
            # e.g. connector heartbeat / restore evaluation lines
            en = _as_bool(f.get("enabled"))
            if en is not None:
                return (ResourceState.ACTIVE if en else ResourceState.DISABLED), []
            ra = _as_bool(f.get("restore_allowed"))
            if ra is not None:
                return (ResourceState.ACTIVE if ra else ResourceState.BLOCKED), []
            decision = str(f.get("decision", "")).lower()
            if decision in ("deny", "denied", "blocked"):
                return ResourceState.BLOCKED, []
            if decision in ("allow", "approved", "granted"):
                return ResourceState.ACTIVE, []
            eligible = _as_bool(f.get("eligible"))
            block = _as_bool(f.get("deletion_block"))
            if eligible is not None:
                return (ResourceState.ACTIVE if (eligible and not block) else ResourceState.BLOCKED), []
            if str(f.get("message_text", "")).strip() == "[REDACTED]":
                return ResourceState.REDACTED, []
            if "message_text" in f:
                return ResourceState.PRESENT, []
            if f.get("state"):
                st = str(f["state"]).upper()
                if st in ("NOT_FOUND", "ABSENT", "DELETED"):
                    return ResourceState.ABSENT, []
                if st == "FOUND":
                    return ResourceState.PRESENT, _non_null_identifiers(f, category)
                if st == "IDENTIFIABLE":
                    return ResourceState.PRESENT, ["identifier"]
                if st == "ANONYMIZED":
                    return ResourceState.ANONYMIZED, []
                if st == "REDACTED":
                    return ResourceState.REDACTED, []
                if st == "BLOCKED":
                    return ResourceState.BLOCKED, []
                if st == "DISABLED":
                    return ResourceState.DISABLED, []
                if st == "ACTIVE":
                    return ResourceState.ACTIVE, []
            if "available" in f or "download_available" in f:
                avail = _as_bool(f.get("available"))
                dl = _as_bool(f.get("download_available"))
                if avail is False or dl is False:
                    return ResourceState.ABSENT, []
                return ResourceState.PRESENT, _non_null_identifiers(f, category)
            return ResourceState.UNKNOWN, []

        # RECORD_PRESENT
        # an explicit state column (e.g. handover reports: IDENTIFIABLE / BLOCKED /
        # DISABLED / ANONYMIZED / REDACTED) takes precedence over field heuristics
        if f.get("state"):
            st = str(f["state"]).upper()
            if st in ("NOT_FOUND", "ABSENT", "DELETED"):
                return ResourceState.ABSENT, []
            if st == "FOUND":
                return ResourceState.PRESENT, _non_null_identifiers(f, category)
            mapped = _terminal_state(st, f, category)
            if mapped is not None:
                return mapped
        elif f.get("result"):
            # Lookup-style sources (export manifests, connector configurations,
            # record_lookup diagnostics) carry the same terminal-state vocabulary
            # in a `result` column. Treating it as the record state prevents an
            # established restore/flow state from collapsing to PRESENT and
            # becoming a phantom coverage gap instead of a grounded finding.
            mapped = _terminal_state(str(f["result"]).upper(), f, category)
            if mapped is not None:
                return mapped
        if category == "DATA_FLOW":
            en = _as_bool(f.get("enabled"))
            if en is True:
                return ResourceState.ACTIVE, []
            if en is False:
                return ResourceState.DISABLED, []
            return ResourceState.PRESENT, []
        if category == "BACKUP_ARCHIVE":
            ra = _as_bool(f.get("restore_allowed"))
            if ra is True:
                return ResourceState.ACTIVE, []   # restorable => restore risk
            if ra is False:
                return ResourceState.BLOCKED, []
            return ResourceState.PRESENT, []
        if category == "USER_EXPORT":
            avail = _as_bool(f.get("available"))
            dl = _as_bool(f.get("download_available"))
            if avail is False or dl is False:
                return ResourceState.ABSENT, []
            exposed = _non_null_identifiers(f, category)
            return ResourceState.PRESENT, exposed
        if category == "SECURITY_AUDIT_LOG":
            return ResourceState.PRESENT, []
        exposed = _non_null_identifiers(f, category)
        if category in ("ANALYTICS_PROFILE", "PRODUCT_TELEMETRY"):
            # Both are "attributable" categories: a record with no live
            # identifiers has already been anonymized; one with any identifier
            # is still present and exposing PII.
            if not exposed:
                return ResourceState.ANONYMIZED, []
            return ResourceState.PRESENT, exposed
        if category in ("ACCOUNT_TOMBSTONE",):
            if not exposed:
                return ResourceState.REDACTED, []
            return ResourceState.PRESENT, exposed
        if category in ("SUPPORT_MESSAGE",):
            # attachments handled elsewhere; conversations are redacted when all
            # direct identifier fields are null. customer_reference is a stable
            # internal reference preserved after redaction (like a tombstone's
            # user_id), not exposed PII — but a remaining email or requester
            # field means the record is still present and exposing identifiers.
            direct = [x for x in exposed if x != "customer_reference"]
            if not direct:
                return ResourceState.REDACTED, []
            return ResourceState.PRESENT, exposed
        if category in ("SEARCH_INDEX_ENTRY", "USER_PROFILE", "MARKETING_PROFILE"):
            return ResourceState.PRESENT, exposed
        return ResourceState.PRESENT, exposed
