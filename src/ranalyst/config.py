"""Central settings. Override any value with an environment variable (or a .env file).

Provider choice (ANALYST_PROVIDER):
  auto (default) -> Gemini if GEMINI_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set, else none
  gemini         -> Google Gemini API (free tier)
  anthropic      -> Claude API (paid)
  none           -> no model: the plan comes from templates, findings are extracted sentences, the report is
                    assembled from verified quotes. Every search, check and score still runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PACKAGE_DIR = Path(__file__).parent
DEMO_DIR = PACKAGE_DIR / "demo"

ALL_SOURCES = ("web", "news", "wikipedia", "arxiv", "openalex", "scholar", "library")


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def _flag(name: str, default: str) -> bool:
    return _env(name, default).strip().lower() not in ("0", "false", "no", "off")


def _detect_provider() -> str:
    p = _env("ANALYST_PROVIDER", "auto").lower()
    if p != "auto":
        return p
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "none"


def _list(name: str, default: str) -> tuple[str, ...]:
    return tuple(s.strip().lower() for s in _env(name, default).split(",") if s.strip())


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=_detect_provider)

    # Claude
    model: str = field(default_factory=lambda: _env("ANALYST_MODEL", "claude-opus-5-5"))

    # Gemini free tier: researchers, the critic, the faithfulness judge and the editor use the light model (bigger
    # daily quota); the planner and the writer use the stronger one (falls back to the light one when its quota ends).
    gemini_model: str = field(default_factory=lambda: _env("ANALYST_GEMINI_MODEL", "gemini-3.6-flash"))
    gemini_fast_model: str = field(default_factory=lambda: _env("ANALYST_GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"))
    gemini_rpm: int = field(default_factory=lambda: int(_env("ANALYST_GEMINI_RPM", "8")))
    gemini_thinking: str = field(default_factory=lambda: _env("ANALYST_GEMINI_THINKING", "low").lower())
    gemini_timeout_s: int = field(default_factory=lambda: int(_env("ANALYST_GEMINI_TIMEOUT", "150")))

    data_dir: Path = field(default_factory=lambda: Path(_env("ANALYST_DATA_DIR", "data")))
    cache_enabled: bool = field(default_factory=lambda: _flag("ANALYST_CACHE", "1"))
    max_calls: int = field(default_factory=lambda: int(_env("ANALYST_MAX_CALLS", "18")))  # model calls per report

    # Planning and research
    sources: tuple[str, ...] = field(default_factory=lambda: _list("ANALYST_SOURCES",
                                                                   "web,news,wikipedia,arxiv,openalex,library"))
    max_subquestions: int = field(default_factory=lambda: int(_env("ANALYST_MAX_SUBQUESTIONS", "5")))
    max_rounds: int = field(default_factory=lambda: int(_env("ANALYST_MAX_ROUNDS", "2")))  # research rounds
    results_per_query: int = field(default_factory=lambda: int(_env("ANALYST_RESULTS_PER_QUERY", "4")))
    max_pages_per_subq: int = field(default_factory=lambda: int(_env("ANALYST_MAX_PAGES", "6")))
    passages_per_subq: int = field(default_factory=lambda: int(_env("ANALYST_PASSAGES", "10")))
    fetch_timeout_s: int = field(default_factory=lambda: int(_env("ANALYST_FETCH_TIMEOUT", "20")))
    # "Enough" thresholds per sub-question (coverage.py): verified claims, independent sites, rounds without news.
    min_claims: int = field(default_factory=lambda: int(_env("ANALYST_MIN_CLAIMS", "3")))
    min_domains: int = field(default_factory=lambda: int(_env("ANALYST_MIN_DOMAINS", "2")))
    review_plan: bool = field(default_factory=lambda: _flag("ANALYST_REVIEW_PLAN", "0"))
    retrieval: str = field(default_factory=lambda: _env("ANALYST_RETRIEVAL", "hybrid").lower())  # hybrid | bm25
    embed_model: str = field(default_factory=lambda: _env("ANALYST_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))

    # Writing and checking
    min_faithfulness: float = field(default_factory=lambda: float(_env("ANALYST_MIN_FAITHFULNESS", "0.6")))
    judge: bool = field(default_factory=lambda: _flag("ANALYST_JUDGE", "1"))  # model-based support check (+1 call)
    editor_passes: int = field(default_factory=lambda: int(_env("ANALYST_EDITOR_PASSES", "1")))

    user_agent: str = field(default_factory=lambda: _env(
        "ANALYST_USER_AGENT", "Mozilla/5.0 (compatible; research-analyst/0.1; +https://example.invalid/bot)"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "analyst.sqlite"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "llm_cache"

    @property
    def pages_dir(self) -> Path:
        return self.data_dir / "pages"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def usage_path(self) -> Path:
        return self.data_dir / "usage.json"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.cache_dir, self.pages_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
