"""Runtime configuration.

All secrets come from environment variables (or an uncommitted .env file).
Nothing here may hardcode credentials.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_OUTPUT = REPO_ROOT / "output.csv"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency required). Never overrides real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    provider: str = "openai-compatible"
    model: str = "vertex_ai/claude-sonnet-5"
    fast_model: str = "vertex_ai/claude-haiku-4-5"
    judge_model: str = ""
    vision_model: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    judge_max_tokens: int = 16000
    classifier_max_tokens: int = 1200
    timeout_s: float = 120.0
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    concurrency: int = 4

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key)

    @property
    def effective_judge_model(self) -> str:
        return self.judge_model or self.model


@dataclass
class AppConfig:
    dataset_dir: Path = DATASET_DIR
    output_path: Path = DEFAULT_OUTPUT
    llm: LLMConfig = field(default_factory=LLMConfig)
    workers: int = 4
    verbose: bool = False

    @staticmethod
    def from_env(dataset_dir: Path | None = None, output_path: Path | None = None) -> "AppConfig":
        _load_dotenv(REPO_ROOT / ".env")
        _load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        base_url = os.environ.get("LLM_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL", "")
        api_key = (
            os.environ.get("LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
        )
        # The Orange LiteLLM proxy rejects keys with a stray "xxx" prefix; normalize only
        # when the raw key fails the expected "sk-" shape (recorded in usage report).
        key_note = ""
        if api_key and not api_key.startswith("sk-") and api_key.startswith("xxx") and api_key[3:].startswith("sk-"):
            api_key = api_key[3:]
            key_note = "stripped stray 'xxx' prefix from LLM key"
        cfg = AppConfig(
            dataset_dir=dataset_dir or DATASET_DIR,
            output_path=output_path or DEFAULT_OUTPUT,
            llm=LLMConfig(
                base_url=base_url.rstrip("/"),
                api_key=api_key,
                provider=os.environ.get("LLM_PROVIDER", "openai-compatible"),
                model=os.environ.get("LLM_MODEL", "vertex_ai/claude-sonnet-5"),
                fast_model=os.environ.get("LLM_FAST_MODEL")
                or os.environ.get("LLM_MODEL", "vertex_ai/claude-haiku-4-5"),
                judge_model=os.environ.get("LLM_JUDGE_MODEL", ""),
                vision_model=os.environ.get("LLM_VISION_MODEL", ""),
                temperature=float(os.environ.get("LLM_TEMPERATURE", "0")),
                max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "4096")),
                judge_max_tokens=int(os.environ.get("LLM_JUDGE_MAX_TOKENS", "16000")),
                classifier_max_tokens=int(os.environ.get("LLM_CLASSIFIER_MAX_TOKENS", "1200")),
                timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "180")),
                concurrency=int(os.environ.get("LLM_CONCURRENCY", "1")),
            ),
            workers=int(os.environ.get("BATCH_WORKERS", "1")),
        )
        if key_note and os.environ.get("GHOST_DEBUG"):
            print(f"[config] {key_note}")
        return cfg