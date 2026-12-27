"""Investigation agent: dossier construction, bounded tool loop, LLM judgement."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from ..ingestion.index import EvidenceIndex, ScopedEvidenceView
from ..ingestion.readers import pdf_to_images, vision_extract_text
from ..llm.client import LLMClient
from ..models import (DeletionRequest, DeletionRule, Extractor, Observation,
                      ObservationKind, ResolvedIdentity, ResourceState)
from ..policies.engine import Evaluation, PolicyEngine
from ..temporal.reconstructor import ReconstructedCase, ResourceTimeline
from .prompts import INVESTIGATOR_SYSTEM, INVESTIGATOR_USER

log = logging.getLogger("ghost.investigator")

MAX_TOOL_ROUNDS = 3
MAX_MENTION_LINES = 8
MENTION_CONTEXT_CHARS = 700
VISION_TOOL_MAX_CHARS = 9000
VISION_PAGE_MAX_CHARS = 3000
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


class ResourceJudgement(BaseModel):
    resource_id: str
    system_id: str = ""
    category: str = ""
    state: str = "UNKNOWN"
    violated: bool = False
    treatment: str = ""   # DELETE|REDACT|ANONYMIZE|DISABLE|BLOCK when violated
    rationale: str = ""
    evidence_id: str = ""


class EvidenceRequest(BaseModel):
    tool: str
    argument: str = ""


class InvestigationJudgement(BaseModel):
    authorizes_deletion: Optional[bool] = None
    resource_judgements: list[ResourceJudgement] = Field(default_factory=list)
    status: str = "INCOMPLETE"
    status_rationale: str = ""
    coverage_concerns: list[str] = Field(default_factory=list)
    evidence_requests: list[EvidenceRequest] = Field(default_factory=list)


# --------------------------------------------------------------------- dossier

def _fmt_obs(ob, audit_at: datetime) -> str:
    cap = ob.captured_at.isoformat() if ob.captured_at else "?"
    fields = {k: v for k, v in ob.fields.items()
              if k not in ("excerpt",) and v is not None}
    fs = json.dumps(fields, ensure_ascii=False, default=str)
    if len(fs) > 400:
        fs = fs[:400] + "..."
    return (f"    - [{ob.evidence_id}] captured {cap} kind={ob.kind.value} "
            f"system={ob.system} type={ob.record_type} fields={fs}")


def _mention_context(ob, tokens: list[str], radius: int = MENTION_CONTEXT_CHARS) -> str:
    """Return text around a grounded identifier instead of an arbitrary prefix."""
    text = ob.excerpt.replace("\n", " ")
    low = text.lower()
    positions = [low.find(token.lower()) for token in tokens if token and low.find(token.lower()) >= 0]
    if not positions:
        return text[:radius * 2]
    pos = min(positions)
    start = max(0, pos - radius)
    end = min(len(text), pos + radius)
    prefix = "..." if start else ""
    suffix = "..." if end < len(text) else ""
    return prefix + text[start:end] + suffix


def build_dossier(req: DeletionRequest, identity: ResolvedIdentity,
                  rec: ReconstructedCase, evaluations: dict[str, Evaluation],
                  rules: list[DeletionRule], audit_at: datetime) -> str:
    lines: list[str] = []
    lines.append("=== CASE ===")
    lines.append(f"case_id: {req.case_id}")
    lines.append(f"email: {req.email}")
    lines.append(f"requested_at: {req.requested_at.isoformat()}")
    lines.append(f"reported_status (CLAIM): {req.reported_status} at {req.reported_at.isoformat()}")
    lines.append(f"audit_at (temporal cutoff): {audit_at.isoformat()}")
    lines.append(f"request_text: {req.request_text}")
    lines.append("")
    lines.append("=== IDENTITY ===")
    lines.append(f"user_id: {identity.user_id or '(unresolved)'}  name: {identity.name}")
    lines.append(f"current email: {identity.current_email}  phone: {identity.current_phone}")
    if identity.historical_emails:
        lines.append(f"historical emails: {identity.historical_emails}")
    if identity.historical_phones:
        lines.append(f"historical phones: {identity.historical_phones}")
    if identity.changes:
        for ch in identity.changes:
            lines.append(f"  identity change {ch.event_time.isoformat()} {ch.field_name}: "
                         f"{ch.old_value!r} -> {ch.new_value!r} ({ch.audit_id})")
    lines.append("")
    lines.append("=== POLICY RULES ===")
    for r in rules:
        lines.append(f"- {r.rule_id} {r.data_category} [{r.condition}] => {r.required_action}")
    lines.append("")
    lines.append("=== RESOURCE TIMELINES (latest eligible observation first) ===")
    if not rec.timelines:
        lines.append("(no resources linked to this identity in evidence eligible at audit_at)")
    for rid, tl in sorted(rec.timelines.items()):
        lines.append(f"* {rid}  system={tl.system_id}  category={tl.category}")
        if tl.latest_observation is not None:
            lines.append(f"  DERIVED STATE AT AUDIT: {tl.state.value}"
                         + (f"  exposed_fields={tl.exposed_fields}" if tl.exposed_fields else ""))
            lines.append(_fmt_obs(tl.latest_observation, audit_at))
        else:
            lines.append("  DERIVED STATE AT AUDIT: UNKNOWN (no eligible structured observation)")
        earlier = tl.observations[:-1]
        for ob in earlier[-3:]:
            lines.append(_fmt_obs(ob, audit_at) + "   (earlier)")
        if tl.conflict:
            lines.append("  NOTE: observations conflict across captures")
        for a in tl.activities[-6:]:
            lines.append(f"  activity claim [{a.activity_id}] {a.event_time.isoformat()} "
                         f"{a.event_type} -> {a.target_system} result={a.reported_result} "
                         f"(CLAIM): {a.details[:140]}")
        mention_tokens = [rid, *identity.all_identifiers]
        for m in tl.mentions[-MAX_MENTION_LINES:]:
            exc = _mention_context(m, mention_tokens)
            lines.append(f"  mention [{m.evidence_id}] captured "
                         f"{m.captured_at.isoformat() if m.captured_at else '?'}: {exc}")
        # NOTE: observations captured after audit_at are deliberately NOT shown —
        # evidence created after the cutoff must never influence the answer.
        for n in tl.notes:
            lines.append(f"  note: {n}")
        ev = evaluations.get(rid)
        if ev is not None:
            lines.append(f"  POLICY: required={ev.required_action} satisfied={ev.satisfied} "
                         f"verify_op={ev.verify_op} rationale={ev.rationale}")
        lines.append("")
    if rec.expansion_notes:
        lines.append("=== EXPANSION NOTES ===")
        for n in rec.expansion_notes[:10]:
            lines.append(f"- {n}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------- agent

class InvestigatorAgent:
    def __init__(self, client: LLMClient, index: EvidenceIndex, engine: PolicyEngine):
        self.client = client
        self.index = index
        self.engine = engine

    def investigate(self, req: DeletionRequest, identity: ResolvedIdentity,
                    rec: ReconstructedCase, evaluations: dict[str, Evaluation],
                    rules: list[DeletionRule], model: str,
                    prior_observations: Optional[list[Observation]] = None,
                    ) -> tuple[InvestigationJudgement, list[str], ScopedEvidenceView]:
        audit_at = req.audit_at
        dossier = build_dossier(req, identity, rec, evaluations, rules, audit_at)
        # append metadata for every evidence file referenced by the timelines so the
        # investigator can judge document provenance (origin, path, capture time)
        meta_lines: list[str] = []
        seen: set[str] = set()
        for tl in rec.timelines.values():
            for ob in (list(tl.observations) + list(tl.mentions) + list(tl.later_mentions)):
                fid = ob.evidence_id
                if fid and fid not in seen:
                    seen.add(fid)
                    ef = self.index.evidence_files.get(fid)
                    if ef is not None:
                        meta_lines.append(
                            f"- {ef.file_id}: origin={ef.origin} path={ef.file_path} "
                            f"captured_at={ef.captured_at.isoformat() if ef.captured_at else '?'}")
        if meta_lines:
            dossier += ("\n=== EVIDENCE FILES REFERENCED (provenance) ===\n"
                        + "\n".join(meta_lines))
        tool_log: list[str] = []
        # Vision extractions are request-local (code review #18): the scoped
        # view merges them into this case's queries without mutating the
        # shared index, so concurrent cases never observe each other's text.
        # A reinvestigation of the same case seeds the view with the prior
        # pass's request-local observations (code review review-3 #2), so the
        # second pass's tools still see the first pass's vision extractions
        # and the reconstruction does not discard vision-only resources.
        view = ScopedEvidenceView(self.index, extra=list(prior_observations or []))
        judgement: Optional[InvestigationJudgement] = None
        for round_i in range(MAX_TOOL_ROUNDS + 1):
            tool_note = ""
            if round_i < MAX_TOOL_ROUNDS:
                tool_note = ("\nIf you need more evidence, include up to 3 items in "
                             "'evidence_requests'; they will be executed and you will be "
                             "asked again. Otherwise leave it empty.")
            user = INVESTIGATOR_USER.format(dossier=dossier, tool_note=tool_note)
            out = self.client.structured(
                case_id=req.case_id, node="investigate", agent="investigator", model=model,
                system_prompt=INVESTIGATOR_SYSTEM, user_prompt=user,
                schema=InvestigationJudgement,
                max_tokens=self.client.config.judge_max_tokens)
            if out.evidence_requests and round_i < MAX_TOOL_ROUNDS:
                extra = self._run_tools(out.evidence_requests, audit_at, tool_log,
                                        req.case_id, view)
                if extra:
                    dossier += "\n\n=== ADDITIONAL EVIDENCE (requested) ===\n" + extra
                    continue
            judgement = out
            break
        if judgement is None:  # pragma: no cover
            raise RuntimeError("investigator produced no judgement")
        return judgement, tool_log, view

    def _run_tools(self, requests: list[EvidenceRequest], audit_at: datetime,
                   tool_log: list[str], case_id: str,
                   view: ScopedEvidenceView) -> str:
        parts: list[str] = []
        for er in requests[:3]:
            try:
                if er.tool == "search_evidence":
                    obs = view.search(er.argument, before=audit_at, limit=15)
                    body = "\n".join(
                        f"[{o.evidence_id}] {o.captured_at.isoformat() if o.captured_at else '?'} "
                        f"{o.kind.value} {o.system} {o.resource_id}: {o.excerpt[:200]}"
                        for o in obs) or "(no eligible results)"
                elif er.tool == "read_evidence":
                    ef = view.evidence_files.get(er.argument)
                    if ef is None:
                        body = f"(unknown evidence_id {er.argument!r})"
                    elif ef.captured_at is None or ef.captured_at > audit_at:
                        body = (f"(evidence {er.argument} captured_at="
                                f"{ef.captured_at.isoformat() if ef.captured_at else 'unknown'} "
                                f"is not eligible at audit_at {audit_at.isoformat()}; "
                                f"post-cutoff evidence must not influence the answer)")
                    else:
                        body = view.text_excerpt(
                            er.argument, max_chars=5000, before=audit_at) or "(not found)"
                elif er.tool == "resource_timeline":
                    obs = view.observations_for_resource(er.argument, before=audit_at)
                    body = "\n".join(_fmt_obs(o, audit_at) for o in obs[-20:]) or "(none)"
                elif er.tool == "extract_pdf_vision":
                    body = self._vision_extract_tool(er.argument, audit_at, case_id,
                                                     want_pdf=True, view=view)
                elif er.tool == "extract_image_vision":
                    body = self._vision_extract_tool(er.argument, audit_at, case_id,
                                                     want_pdf=False, view=view)
                else:
                    body = f"(unknown tool {er.tool})"
            except Exception as exc:  # tool failures must not kill the case
                body = f"(tool error: {exc})"
            tool_log.append(f"{er.tool}({er.argument!r})")
            parts.append(f"-- {er.tool}({er.argument!r}) --\n{body}")
        return "\n".join(parts)

    def _vision_extract_tool(self, file_id: str, audit_at: datetime, case_id: str,
                             want_pdf: bool, view: ScopedEvidenceView) -> str:
        """On-demand vision-model extraction for one PDF or image evidence file.

        Guards: file_id must exist, extension must match the tool, the file's manifest
        captured_at must be <= audit_at (temporal eligibility), and a vision model must
        be configured. Returns the extracted text (truncated) or a diagnostic message.
        """
        ef = view.evidence_files.get(file_id)
        if ef is None:
            return (f"(unknown evidence_id {file_id!r}; pick a file_id from the dossier's "
                    f"EVIDENCE FILES REFERENCED list)")
        ext = Path(ef.file_path).suffix.lower()
        tool_name = "extract_pdf_vision" if want_pdf else "extract_image_vision"
        if want_pdf and ext != ".pdf":
            return (f"({tool_name}: {ef.file_path} is not a PDF"
                    + ("; use extract_image_vision for images)" if ext in IMAGE_EXTS else ")"))
        if not want_pdf and ext not in IMAGE_EXTS:
            return (f"({tool_name}: {ef.file_path} is not an image"
                    + ("; use extract_pdf_vision for PDFs)" if ext == ".pdf" else ")"))
        if ef.captured_at is None or ef.captured_at > audit_at:
            cap = ef.captured_at.isoformat() if ef.captured_at else "unknown"
            return (f"(evidence {file_id} captured_at={cap} is not eligible at audit_at "
                    f"{audit_at.isoformat()}; post-cutoff evidence must not influence the answer)")
        cfg = self.client.config
        if not cfg.vision_model:
            return ("(vision model not configured; set LLM_VISION_MODEL to enable visual "
                    "extraction — the indexed OCR/text excerpt remains available via read_evidence)")
        path = self.index.dataset_dir / ef.file_path
        if not path.exists():
            return f"(file missing on disk: {ef.file_path})"
        if want_pdf:
            images = pdf_to_images(path)
            if not images:
                return "(pdf page rendering failed; pdftoppm unavailable or PDF unreadable)"
            page_texts = []
            errors = []
            for i, img in enumerate(images, 1):
                try:
                    text = vision_extract_text(img, self.client, cfg, case_id=case_id,
                                               node="investigate", agent="investigator")
                except Exception as exc:
                    log.warning("%s: vision extraction failed for %s page %d: %s",
                                case_id, file_id, i, exc)
                    errors.append(f"page {i}: {type(exc).__name__}: {exc}")
                    continue
                if text:
                    page_texts.append(f"[page {i}]\n{text[:VISION_PAGE_MAX_CHARS]}")
            body = "\n\n".join(page_texts)
            self._remember_vision_text(ef, body, view)
            if errors:
                body += "\n(vision extraction errors: " + "; ".join(errors) + ")"
            if not body.strip():
                return "(vision extraction failed for all pages)"
            return body[:VISION_TOOL_MAX_CHARS]
        try:
            text = vision_extract_text(path, self.client, cfg, case_id=case_id,
                                       node="investigate", agent="investigator")
        except Exception as exc:
            log.warning("%s: vision extraction failed for %s: %s", case_id, file_id, exc)
            return (f"(vision extraction failed for {file_id}: "
                    f"{type(exc).__name__}: {exc})")[:VISION_TOOL_MAX_CHARS]
        if not text or not text.strip():
            return "(vision extraction failed: empty response)"
        self._remember_vision_text(ef, text, view)
        return text[:VISION_TOOL_MAX_CHARS]

    @staticmethod
    def _remember_vision_text(ef, text: str, view: ScopedEvidenceView) -> None:
        """Record vision-extracted text as a request-local MENTION observation.

        The observation is scoped to the requesting case (code review #18):
        it is never added to the shared EvidenceIndex, so concurrent cases
        cannot observe each other's extracted text. Dedup by
        (evidence_id, extractor, excerpt) keeps repeated extractions of the
        same file from accumulating duplicates within the case.
        """
        excerpt = re.sub(r"\n{2,}", "\n", text)[:20000]
        if not excerpt.strip() or ef.captured_at is None:
            return
        view.remember(Observation(
            evidence_id=ef.file_id, source_path=ef.file_path, origin=ef.origin,
            captured_at=ef.captured_at, kind=ObservationKind.MENTION,
            extractor=Extractor.VISION, excerpt=excerpt, confidence=0.85))
