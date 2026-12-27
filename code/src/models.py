"""Canonical, strongly-typed models for the deletion-audit agent.

Provenance rule: every Observation keeps its source (file_id / activity_id / audit_id),
extraction method, timestamps and raw excerpt. LLM interpretations are stored separately
as *judgements* that reference observations — never mixed into raw facts.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- enums

class ObservationKind(str, Enum):
    RECORD_PRESENT = "RECORD_PRESENT"    # a record was observed with the given fields
    RECORD_ABSENT = "RECORD_ABSENT"      # explicit negative lookup (NOT_FOUND / 404 / rows=0)
    FIELD_VALUE = "FIELD_VALUE"          # a single field of a record (enabled, restore_allowed, ...)
    MENTION = "MENTION"                  # free-text mention (logs, documents, OCR)
    ACTIVITY = "ACTIVITY"                # system_activity.csv row
    IDENTITY_CHANGE = "IDENTITY_CHANGE"  # user_audit_log.csv row


class Extractor(str, Enum):
    CSV = "csv"
    SQL = "sql"
    JSON = "json"
    LOG = "log"
    TXT = "txt"
    PDF = "pdf"
    OCR = "ocr"
    VISION = "vision"
    ACTIVITY = "activity"
    AUDIT_LOG = "audit_log"
    LLM = "llm"


class ResourceState(str, Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    ANONYMIZED = "ANONYMIZED"
    REDACTED = "REDACTED"
    ACTIVE = "ACTIVE"
    DISABLED = "DISABLED"
    BLOCKED = "BLOCKED"
    UNKNOWN = "UNKNOWN"


class Phase(str, Enum):
    FINDING = "FINDING"
    REMEDIATION = "REMEDIATION"
    VERIFICATION = "VERIFICATION"


class DeletionStatus(str, Enum):
    COMPLETE = "COMPLETE"
    INCOMPLETE = "INCOMPLETE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


FINDING_OPERATIONS = {
    "REPORT_REMAINING_RECORD": "PRESENT",
    "REPORT_EXPOSED_PII": "PRESENT",
    "REPORT_ACTIVE_DATA_FLOW": "ACTIVE",
    "REPORT_RESTORE_RISK": "ACTIVE",
}
REMEDIATION_OPERATIONS = {
    "DISABLE_DATA_FLOW": "DISABLED",
    "BLOCK_RESTORE": "BLOCKED",
    "DELETE_RECORD": "ABSENT",
    "REDACT_RECORD": "REDACTED",
    "ANONYMIZE_RECORD": "ANONYMIZED",
}
VERIFICATION_OPERATIONS = {
    "VERIFY_RECORD_ABSENT": "ABSENT",
    "VERIFY_RECORD_PRESENT": "PRESENT",
    "VERIFY_RECORD_REDACTED": "REDACTED",
    "VERIFY_RECORD_ANONYMIZED": "ANONYMIZED",
    "VERIFY_DATA_FLOW_DISABLED": "DISABLED",
    "VERIFY_RESTORE_BLOCKED": "BLOCKED",
}
PHASE_ORDER = {Phase.FINDING: 0, Phase.REMEDIATION: 1, Phase.VERIFICATION: 2}
FINDING_OP_ORDER = {
    "REPORT_REMAINING_RECORD": 0,
    "REPORT_EXPOSED_PII": 1,
    "REPORT_ACTIVE_DATA_FLOW": 2,
    "REPORT_RESTORE_RISK": 3,
}
REMEDIATION_OP_ORDER = {
    "DISABLE_DATA_FLOW": 0,
    "BLOCK_RESTORE": 1,
    "DELETE_RECORD": 2,
    "REDACT_RECORD": 3,
    "ANONYMIZE_RECORD": 4,
}
VERIFICATION_OP_ORDER = {
    "VERIFY_RECORD_ABSENT": 0,
    "VERIFY_RECORD_PRESENT": 1,
    "VERIFY_RECORD_REDACTED": 2,
    "VERIFY_RECORD_ANONYMIZED": 3,
    "VERIFY_DATA_FLOW_DISABLED": 4,
    "VERIFY_RESTORE_BLOCKED": 5,
}

# system_id used per resource family in the output contract
SYSTEM_BY_FAMILY = {
    "account": "account_service",
    "search": "search_service",
    "support": "support_platform",
    "export": "export_service",
    "backup": "backup_service",
    "data_flow": "integration_service",
    "analytics": "analytics_platform",
    "audit_record": "security_service",
    "tombstone": "identity_service",
    "marketing": "marketing_platform",
    "object": "support_platform",
    "cache": "account_service",
    "email_delivery": "notification_service",
}

# Canonical system_id -> record type / category mapping. This is the single
# source of truth consumed by the SQL/JSON readers (as ``record_type``) and the
# temporal reconstructor (as ``category``); defining it once here keeps the two
# views from drifting apart.
SYSTEM_RECORD_TYPE = {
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

DIRECT_IDENTIFIER_FIELDS = {"full_name", "name", "display_name", "requester_name",
                            "email", "requester_email", "owner_email", "customer_email",
                            "phone", "requester_phone", "email_hash"}


# --------------------------------------------------------------------------- evidence

class Observation(BaseModel):
    """One grounded fact extracted from a source, with full provenance."""

    evidence_id: str                      # file_id | activity_id | audit_id
    source_path: str = ""
    origin: str = ""
    captured_at: Optional[datetime] = None
    observed_at: Optional[datetime] = None
    kind: ObservationKind
    extractor: Extractor
    system: Optional[str] = None
    resource_id: Optional[str] = None
    record_type: Optional[str] = None     # USER_PROFILE, SEARCH_INDEX_ENTRY, ...
    fields: dict[str, Any] = Field(default_factory=dict)
    excerpt: str = ""
    confidence: float = 1.0               # 1.0 direct parse; lower for OCR/LLM

    model_config = {"frozen": False}


class DeletionRequest(BaseModel):
    case_id: str
    email: str
    requested_at: datetime
    reported_status: str
    reported_at: datetime
    audit_at: datetime
    request_text: str


class EvidenceFile(BaseModel):
    file_id: str
    file_path: str
    origin: str
    captured_at: datetime


# --------------------------------------------------------------------------- identity

class IdentityChange(BaseModel):
    audit_id: str
    user_id: str
    event_time: datetime
    field_name: str
    old_value: str
    new_value: str


class ResolvedIdentity(BaseModel):
    user_id: str
    name: str = ""
    current_email: str = ""
    current_phone: str = ""
    current_email_hash: str = ""
    historical_emails: list[str] = Field(default_factory=list)
    historical_phones: list[str] = Field(default_factory=list)
    historical_email_hashes: list[str] = Field(default_factory=list)
    changes: list[IdentityChange] = Field(default_factory=list)
    resolution_how: str = "current"       # current | historical | unresolved
    # every identifier string (lowercased email, space-stripped phone, hash, user_id)
    all_identifiers: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- policy

class DeletionRule(BaseModel):
    rule_id: str
    data_category: str
    condition: str
    required_action: str  # DELETE | REDACT | ANONYMIZE | RETAIN


class PolicyDecision(BaseModel):
    rule_id: str
    data_category: str
    required_action: str
    resource_id: str
    system_id: str
    observed_state: ResourceState
    needed_action: Optional[str] = None   # None when satisfied / retained-and-clean
    rationale: str = ""
    violations: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- case state

class ResourceAssessment(BaseModel):
    """Policy evaluation of one resource relevant to a case."""

    resource_id: str
    system_id: str
    record_type: str = ""
    category: str = ""                    # deletion-rule data_category when applicable
    state_at_audit: ResourceState = ResourceState.UNKNOWN
    identifiers_exposed: list[str] = Field(default_factory=list)
    decision: Optional[PolicyDecision] = None
    observations: list[Observation] = Field(default_factory=list, exclude=True)
    evidence_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class CaseInvestigation(BaseModel):
    case_id: str
    identity: Optional[ResolvedIdentity] = None
    authorizes_deletion: Optional[bool] = None
    classification_rationale: str = ""
    assessments: list[ResourceAssessment] = Field(default_factory=list)
    active_flows: list[str] = Field(default_factory=list)
    restore_risks: list[str] = Field(default_factory=list)
    status: Optional[DeletionStatus] = None
    status_rationale: str = ""
    errors: list[str] = Field(default_factory=list)
    coverage_gaps: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- steps

class Step(BaseModel):
    step_no: int
    phase: Phase
    system_id: str
    resource_id: str
    operation: str
    state: str
    evidence_id: str = ""

    @field_validator("operation")
    @classmethod
    def _known_operation(cls, v: str) -> str:
        if v not in set(FINDING_OPERATIONS) | set(REMEDIATION_OPERATIONS) | set(VERIFICATION_OPERATIONS):
            raise ValueError(f"unknown operation {v!r}")
        return v

    @field_validator("state")
    @classmethod
    def _state_matches_operation(cls, v: str, info) -> str:
        op = info.data.get("operation")
        allowed = (
            FINDING_OPERATIONS.get(op)
            or REMEDIATION_OPERATIONS.get(op)
            or VERIFICATION_OPERATIONS.get(op)
        )
        if allowed is not None and v != allowed:
            raise ValueError(f"state {v!r} invalid for operation {op!r} (expected {allowed!r})")
        return v


class CaseResult(BaseModel):
    case_id: str
    deletion_status: DeletionStatus
    steps: list[Step] = Field(default_factory=list)
    investigation: Optional[CaseInvestigation] = None
    error: Optional[str] = None