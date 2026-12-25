"""LLM request-applicability classification (multilingual, structured output)."""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..llm.client import LLMClient
from ..models import DeletionRequest
from .prompts import CLASSIFIER_SYSTEM, CLASSIFIER_USER


class Classification(BaseModel):
    authorizes_deletion: bool
    request_type: str = ""
    rationale: str = ""


def classify_request(client: LLMClient, req: DeletionRequest, model: str,
                     case_id: str) -> Classification:
    user = CLASSIFIER_USER.format(case_id=req.case_id, request_text=req.request_text)
    out = client.structured(case_id=case_id, node="classify_request", agent="classifier",
                            model=model, system_prompt=CLASSIFIER_SYSTEM,
                            user_prompt=user, schema=Classification,
                            max_tokens=client.config.classifier_max_tokens)
    return out