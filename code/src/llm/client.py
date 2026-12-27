"""OpenAI-compatible LLM client with retries, structured-output helpers and usage capture.

No fallback models and no deterministic answer substitution: provider failures raise
LLMProviderError and surface as per-case errors.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError

from ..config import LLMConfig
from .usage import UsageLedger, UsageRecord


class LLMProviderError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


class LLMParseError(RuntimeError):
    pass


_API_ROOT_TAILS = {"v1", "v2", "v3", "v1beta", "openai", "api", "anthropic", "compatible"}


def _chat_endpoint(base_url: str) -> str:
    """Resolve the chat/completions URL from a configurable base URL."""
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    tail = base.rsplit("/", 1)[-1].lower()
    if tail in _API_ROOT_TAILS:
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    usage_available: bool
    latency_s: float
    retries: int


class LLMClient:
    def __init__(self, config: LLMConfig, ledger: UsageLedger):
        self.config = config
        self.ledger = ledger
        self.provider = config.provider or "openai-compatible"
        self._json_mode_supported: Optional[bool] = None

    # ------------------------------------------------------------------ core call

    def _do_request(self, url: str, payload: bytes) -> dict:
        cfg = self.config
        req = urllib.request.Request(
            url, data=payload,
            headers={"authorization": f"Bearer {cfg.api_key}",
                     "content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
            return json.loads(resp.read().decode())

    def chat(self, *, case_id: str, node: str, agent: str, model: str,
             messages: list[dict[str, str]], json_mode: bool = False,
             max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> LLMResponse:
        cfg = self.config
        if not cfg.enabled:
            raise LLMProviderError("LLM not configured (set LLM_BASE_URL/LLM_API_KEY)")
        url = _chat_endpoint(cfg.base_url)

        def build_body(use_json: bool) -> bytes:
            body: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens or cfg.max_tokens,
                "temperature": cfg.temperature if temperature is None else temperature,
            }
            if use_json:
                body["response_format"] = {"type": "json_object"}
            return json.dumps(body).encode()

        last_err: Optional[Exception] = None
        t0 = time.time()
        retries = 0
        use_json = json_mode and (self._json_mode_supported is not False)
        for attempt in range(cfg.max_retries + 1):
            try:
                data = self._do_request(url, build_body(use_json))
                latency = time.time() - t0
                if json_mode and self._json_mode_supported is None:
                    self._json_mode_supported = True
                content = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
                usage_available = bool(usage) and "prompt_tokens" in usage
                self.ledger.record(UsageRecord(
                    case_id=case_id, node=node, agent=agent, provider=self.provider,
                    model=model, prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens, reasoning_tokens=reasoning,
                    cached_tokens=cached, latency_s=latency, retries=retries,
                    success=True, timestamp=t0))
                return LLMResponse(content=content, model=model, prompt_tokens=prompt_tokens,
                                   completion_tokens=completion_tokens,
                                   reasoning_tokens=reasoning, cached_tokens=cached,
                                   usage_available=usage_available, latency_s=latency,
                                   retries=retries)
            except urllib.error.HTTPError as exc:
                last_err = exc
                status = exc.code
                if status == 400 and use_json:
                    # provider may not support response_format; retry without it
                    self._json_mode_supported = False
                    use_json = False
                    continue
                if status in (401, 403, 404):
                    break  # auth/model errors are not retryable
                if status == 429 or status >= 500:
                    retries += 1
                    time.sleep(cfg.retry_backoff_s * (2 ** min(attempt, 4)))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                retries += 1
                time.sleep(cfg.retry_backoff_s * (2 ** min(attempt, 4)))
                continue
            except (KeyError, IndexError, json.JSONDecodeError) as exc:
                last_err = exc
                break
        latency = time.time() - t0
        self.ledger.record(UsageRecord(
            case_id=case_id, node=node, agent=agent, provider=self.provider, model=model,
            latency_s=latency, retries=retries, success=False,
            error=str(last_err)[:300], timestamp=t0))
        raise LLMProviderError(f"LLM call failed after {retries} retries: {last_err}",
                               status=getattr(last_err, "code", None))

    # ------------------------------------------------------------------ vision model

    def vision(self, *, case_id: str, node: str, agent: str, model: str,
               image_base64: str, prompt: str,
               max_tokens: Optional[int] = None) -> LLMResponse:
        """Call vision model with a base64-encoded image and text prompt."""
        cfg = self.config
        if not cfg.enabled:
            raise LLMProviderError("LLM not configured (set LLM_BASE_URL/LLM_API_KEY)")
        
        url = _chat_endpoint(cfg.base_url)
        
        # OpenAI-compatible vision message format
        # Detect MIME from base64 header (PNG: iVBOR, JPEG: /9j/).
        mime = "image/png"
        if image_base64.startswith("/9j/"):
            mime = "image/jpeg"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{image_base64}"}
                    }
                ]
            }
        ]
        
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or cfg.max_tokens,
            "temperature": cfg.temperature,
        }
        
        last_err: Optional[Exception] = None
        t0 = time.time()
        retries = 0
        
        for attempt in range(cfg.max_retries + 1):
            try:
                data = self._do_request(url, json.dumps(body).encode())
                latency = time.time() - t0
                content = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
                usage_available = bool(usage) and "prompt_tokens" in usage
                
                self.ledger.record(UsageRecord(
                    case_id=case_id, node=node, agent=agent, provider=self.provider,
                    model=model, prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens, reasoning_tokens=reasoning,
                    cached_tokens=cached, latency_s=latency, retries=retries,
                    success=True, timestamp=t0))
                
                return LLMResponse(content=content, model=model, prompt_tokens=prompt_tokens,
                                   completion_tokens=completion_tokens,
                                   reasoning_tokens=reasoning, cached_tokens=cached,
                                   usage_available=usage_available, latency_s=latency,
                                   retries=retries)
            except urllib.error.HTTPError as exc:
                last_err = exc
                status = exc.code
                if status in (401, 403, 404):
                    break
                if status == 429 or status >= 500:
                    retries += 1
                    time.sleep(cfg.retry_backoff_s * (2 ** min(attempt, 4)))
                    continue
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                retries += 1
                time.sleep(cfg.retry_backoff_s * (2 ** min(attempt, 4)))
                continue
            except (KeyError, IndexError, json.JSONDecodeError) as exc:
                last_err = exc
                break
        
        latency = time.time() - t0
        self.ledger.record(UsageRecord(
            case_id=case_id, node=node, agent=agent, provider=self.provider, model=model,
            latency_s=latency, retries=retries, success=False,
            error=str(last_err)[:300], timestamp=t0))
        raise LLMProviderError(f"Vision LLM call failed after {retries} retries: {last_err}",
                               status=getattr(last_err, "code", None))

    # ------------------------------------------------------------------ structured output

    def structured(self, *, case_id: str, node: str, agent: str, model: str,
                   system_prompt: str, user_prompt: str, schema: Type[BaseModel],
                   max_tokens: Optional[int] = None) -> BaseModel:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            resp = self.chat(case_id=case_id, node=node, agent=agent, model=model,
                             messages=messages, json_mode=True, max_tokens=max_tokens)
            parsed = _extract_json(resp.content)
            if parsed is None:
                last_exc = LLMParseError("no JSON object in model output")
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content":
                                 "Your previous reply was not valid JSON (it may have been "
                                 "truncated). Reply again with ONLY a single valid JSON object "
                                 "matching the required schema. Do not include reasoning, "
                                 "explanations, or markdown. Keep every rationale field to one "
                                 "short sentence."})
                continue
            try:
                return schema.model_validate(parsed)
            except ValidationError as exc:
                last_exc = exc
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content":
                                 f"Your JSON did not match the required schema: {exc}. "
                                 "Reply again with only a corrected valid JSON object."})
                continue
        raise LLMParseError(f"structured output failed after retries: {last_exc}")


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _repair_truncated_json(text: str) -> Optional[dict]:
    """Best-effort repair of JSON cut off mid-generation."""
    start = text.find("{")
    if start < 0:
        return None
    frag = text[start:]
    # find the last comma outside strings/escapes
    in_str = False
    esc = False
    last_comma = -1
    for i, ch in enumerate(frag):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == ",":
            last_comma = i
    if last_comma <= 0:
        return None
    frag = frag[:last_comma]
    # drop a trailing incomplete key or "key": fragment
    frag = re.sub(r',\s*"[^"]*"\s*:?\s*$', '', frag)
    frag = re.sub(r',\s*$', '', frag)
    # close open containers
    opens: list[str] = []
    in_str = False
    esc = False
    for ch in frag:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            opens.append("}")
        elif ch == "[":
            opens.append("]")
        elif ch in "}]":
            if opens:
                opens.pop()
    frag += "".join(reversed(opens))
    try:
        obj = json.loads(frag)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text.strip())
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # last complete {...} block wins (models sometimes prepend prose)
    for m in reversed(list(_JSON_BLOCK_RE.finditer(text))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return _repair_truncated_json(text)