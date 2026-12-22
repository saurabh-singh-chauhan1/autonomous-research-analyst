"""LLM providers shared by every agent (copied from the other portfolio projects, not imported; this copy is the
medical-report-explainer version: model fallback on quota/503, patient retries, per-run call budget).

Agents depend only on the `LLM` protocol (`structured(...)` returning a Pydantic
object), so the provider can be swapped without touching agent code:

- GeminiLLM  - Google Gemini API, works on the free tier
- ClaudeLLM  - Anthropic Claude API
- CachedLLM  - wraps either one; saves responses to disk so repeat runs use no quota

`effort` is the agents' way of saying how hard a step is. Claude uses it directly;
Gemini maps low/medium to the fast model and high+ to the stronger model.

Every call can also be counted against a per-request budget (`BudgetLLM`), so one request can never burn the
whole free-tier day.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError

from .config import Settings, settings as default_settings

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger(__name__)
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMError(RuntimeError):
    pass


class LLMRefusal(LLMError):
    pass


class QuotaExhausted(LLMError):
    pass


class ModelUnavailable(LLMError):
    """Model overloaded (503) or too slow - worth trying another model."""


class Image(BaseModel):
    """An image sent with a prompt (for example a figure from an uploaded PDF)."""

    data: bytes
    mime: str = "image/png"


class LLM(Protocol):
    def structured(
        self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000,
        images: list[Image] | None = None,
    ) -> T: ...


# --------------------------------------------------------------------------- usage
class UsageTracker:
    """Counts calls per model per day. Gemini's daily quotas reset at midnight Pacific time."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    @staticmethod
    def today() -> str:
        return datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()

    def _read(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def record(self, model: str, cached: bool = False) -> None:
        with self._lock:
            data = self._read()
            day = data.setdefault(self.today(), {})
            key = f"{model} (cached)" if cached else model
            day[key] = day.get(key, 0) + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def get_today(self) -> dict[str, int]:
        return self._read().get(self.today(), {})


# --------------------------------------------------------------------------- Gemini
class _Throttle:
    """Keeps each model under its requests-per-minute limit."""

    def __init__(self, rpm: int):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._next: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, model: str) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(model, 0.0))
            self._next[model] = start + self.interval
        if start > now:
            time.sleep(start - now)


class GeminiLLM:
    FAST_EFFORTS = {"low", "medium"}

    def __init__(self, cfg: Settings | None = None, client=None, usage: UsageTracker | None = None,
                 max_retries: int = 3):
        self.cfg = cfg or default_settings
        if client is None:
            from google import genai
            from google.genai import types

            # reads GEMINI_API_KEY (or GOOGLE_API_KEY); timeout is in milliseconds
            client = genai.Client(http_options=types.HttpOptions(timeout=self.cfg.gemini_timeout_s * 1000))
        self.client = client
        self.usage = usage
        self.max_retries = max_retries
        self.throttle = _Throttle(self.cfg.gemini_rpm)
        self._no_thinking_cfg: set[str] = set()  # models that rejected a thinking level
        self._exhausted: set[str] = set()        # models whose daily free quota ran out in this session

    def _thinking(self, model: str):
        from google.genai import types

        level = self.cfg.gemini_thinking
        if level in ("", "default") or model in self._no_thinking_cfg:
            return None
        return types.ThinkingConfig(thinking_level=level.upper())

    def model_for(self, effort: Effort) -> str:
        return self.cfg.gemini_fast_model if effort in self.FAST_EFFORTS else self.cfg.gemini_model

    def structured(
        self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000,
        images: list[Image] | None = None,
    ) -> T:
        contents = prompt
        if images:
            from google.genai import types

            contents = [types.Part.from_bytes(data=im.data, mime_type=im.mime) for im in images] + [prompt]
        return self._with_backup(self.model_for(effort),
                                 lambda m: self._call(m, system, contents, schema, max_tokens))


    BUSY_WAITS = (20, 45, 90)  # seconds; free-tier 503 spikes usually pass within a minute or two

    def _patient(self, model: str, run, first: Exception):
        """The only model with quota left is overloaded: wait and retry it instead of giving up."""
        for wait in self.BUSY_WAITS:
            log.warning("%s is busy and the other model has no quota left; retrying in %ss", model, wait)
            time.sleep(wait)
            try:
                return run(model)
            except ModelUnavailable:
                continue
        raise ModelUnavailable(f"{model} stayed overloaded and the other model's daily quota is used up. "
                               "Finished steps are saved; try again in a few minutes.") from first

    def _with_backup(self, model: str, run):
        backup = self.cfg.gemini_fast_model if model == self.cfg.gemini_model else self.cfg.gemini_model
        if model in self._exhausted and backup not in self._exhausted:
            model, backup = backup, model
        try:
            return run(model)
        except QuotaExhausted:
            # Free-tier daily quotas are per model (the stronger one is small): finish the job on the other one.
            self._exhausted.add(model)
            if backup == model or backup in self._exhausted:
                raise
            log.warning("Daily quota for %s is used up; continuing on %s.", model, backup)
            try:
                return run(backup)
            except ModelUnavailable as busy:
                return self._patient(backup, run, busy)
        except ModelUnavailable as first:
            if backup == model:
                raise
            if backup in self._exhausted:
                return self._patient(model, run, first)
            log.warning("%s unavailable (%s); retrying on %s", model, first, backup)
            try:
                return run(backup)
            except QuotaExhausted:
                self._exhausted.add(backup)
                return self._patient(model, run, first)
            except ModelUnavailable as second:
                raise ModelUnavailable(f"Both Gemini models are unavailable right now ({first}). "
                                       "Free-tier demand spikes are usually short - try again in a few minutes.") from second

    def _call(self, model: str, system: str, prompt, schema: type[T], max_tokens: int) -> T:
        """One request with retries; returns a parsed `schema` object. `prompt` may be a list (file + text)."""
        from google.genai import errors, types

        def make_config():
            return types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                max_output_tokens=max_tokens,
                thinking_config=self._thinking(model),
            )

        config = make_config()
        for attempt in range(self.max_retries + 1):
            self.throttle.wait(model)
            try:
                resp = self.client.models.generate_content(model=model, contents=prompt, config=config)
                break
            except errors.APIError as e:
                if e.code == 400 and "thinking" in str(e.message).lower() and model not in self._no_thinking_cfg:
                    # This model doesn't accept that thinking level; fall back to its default.
                    self._no_thinking_cfg.add(model)
                    config = make_config()
                    continue
                if e.code == 429:
                    detail = json.dumps(e.details) if not isinstance(e.details, str) else e.details
                    if "PerDay" in detail or "per_day" in detail.lower():
                        raise QuotaExhausted(
                            f"Daily free-tier quota for {model} is used up (it resets at midnight Pacific time). "
                            "Cached results still work; or set ANALYST_GEMINI_MODEL / ANALYST_GEMINI_FAST_MODEL "
                            "to another free model."
                        ) from e
                    if attempt < self.max_retries:
                        m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', detail)
                        time.sleep(float(m.group(1)) + 1 if m else 15 * (attempt + 1))
                        continue
                    raise LLMError(f"Rate limited on {model}; wait a minute and retry.") from e
                if e.code in (401, 403) or (e.code == 400 and "API key" in str(e.message)):
                    raise LLMError("Gemini rejected the API key - check GEMINI_API_KEY in .env.") from e
                if e.code == 404:
                    raise LLMError(f"Gemini model '{model}' not found - check the model name in .env.") from e
                if e.code >= 500:
                    # One quick retry, then let _with_backup switch to the other model (free-tier 503s
                    # usually last minutes, so long waits on the same model just stall the plan).
                    if attempt < min(1, self.max_retries):
                        time.sleep(5 * (attempt + 1))
                        continue
                    raise ModelUnavailable(f"{model} is overloaded (HTTP {e.code})") from e
                raise LLMError(f"Gemini API error {e.code}: {e.message}") from e
            except ValueError as e:  # raised by the SDK when no key is configured
                if "api key" in str(e).lower() or "api_key" in str(e).lower():
                    raise LLMError("No Gemini API key found - set GEMINI_API_KEY in .env.") from e
                raise
            except Exception as e:
                if "timeout" not in type(e).__name__.lower() and "timed out" not in str(e).lower():
                    raise
                raise ModelUnavailable(
                    f"{model} took longer than {self.cfg.gemini_timeout_s}s (raise ANALYST_GEMINI_TIMEOUT "
                    "or set ANALYST_GEMINI_THINKING=minimal in .env)"
                ) from e

        if self.usage:
            self.usage.record(model)
        return self._parse(resp, schema, model)

    @staticmethod
    def _check_finish(resp, model: str) -> None:
        feedback = getattr(resp, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LLMRefusal(f"Gemini blocked the prompt ({feedback.block_reason}).")
        candidate = (resp.candidates or [None])[0]
        reason = str(getattr(candidate, "finish_reason", "") or "")
        if "SAFETY" in reason or "PROHIBITED" in reason or "BLOCKLIST" in reason:
            raise LLMRefusal(f"Gemini stopped the response for safety reasons ({reason}).")
        if "MAX_TOKENS" in reason:
            raise LLMError(f"{model} hit its output limit before finishing; try again or use a shorter input.")

    @classmethod
    def _parse(cls, resp, schema: type[T], model: str) -> T:
        cls._check_finish(resp, model)
        if isinstance(resp.parsed, schema):
            return resp.parsed
        try:
            return schema.model_validate_json(resp.text or "")
        except ValidationError as e:
            raise LLMError(f"{model} returned output that did not match {schema.__name__}: {e.errors()[:2]}") from e


# --------------------------------------------------------------------------- Claude
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeLLM:
    @staticmethod
    def _content(prompt: str, images: list[Image] | None):
        if not images:
            return prompt
        import base64

        blocks = [{"type": "image", "source": {"type": "base64", "media_type": im.mime,
                                               "data": base64.b64encode(im.data).decode()}} for im in images]
        return blocks + [{"type": "text", "text": prompt}]

    def __init__(self, model: str | None = None, client=None, usage: UsageTracker | None = None):
        import anthropic

        self.model = model or default_settings.model
        # Credentials resolve from ANTHROPIC_API_KEY (or an `ant auth login` profile).
        self.client = client or anthropic.Anthropic()
        self.usage = usage

    def structured(
        self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000,
        images: list[Image] | None = None,
    ) -> T:
        import anthropic

        try:
            resp = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=max_tokens,
                # Each agent's system prompt is stable, so cache it.
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": self._content(prompt, images)}],
                output_format=schema,
                output_config={"effort": effort},
                # If Claude declines for policy reasons, the API retries on Anthropic's recommended substitute.
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic authentication failed - check ANTHROPIC_API_KEY in .env.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Rate limited by the Anthropic API - wait a minute and retry.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API - check your connection.") from e
        except TypeError as e:  # raised by the SDK when no credentials are configured at all
            if "authentication" not in str(e).lower():
                raise
            raise LLMError("No API key found - set GEMINI_API_KEY (free) or ANTHROPIC_API_KEY in .env.") from e

        if self.usage:
            self.usage.record(self.model)
        if resp.stop_reason == "refusal":
            category = resp.stop_details.category if resp.stop_details else None
            raise LLMRefusal(f"The model declined this request (category: {category}).")
        if resp.stop_reason == "max_tokens":
            raise LLMError("Response hit max_tokens before finishing; raise max_tokens for this agent.")
        if resp.parsed_output is None:
            raise LLMError("Model returned no structured output.")
        return resp.parsed_output


# --------------------------------------------------------------------------- cache
class CachedLLM:
    """Disk cache keyed on (provider id, schema, effort, system, prompt).

    Same input -> same saved answer, with zero API calls. Delete data/llm_cache/ to force fresh answers.
    """

    def __init__(self, inner: LLM, cache_dir: Path, namespace: str, usage: UsageTracker | None = None):
        self.inner = inner
        self.dir = cache_dir
        self.namespace = namespace
        self.usage = usage
        self.dir.mkdir(parents=True, exist_ok=True)

    def _key(self, system: str, prompt: str, schema: type, effort: str, images: list[Image] | None = None) -> Path:
        schema_sig = json.dumps(schema.model_json_schema(), sort_keys=True)
        pics = [hashlib.sha256(im.data).hexdigest() for im in images or []]
        raw = "\x1f".join([self.namespace, schema.__name__, schema_sig, effort, system, prompt, *pics])
        return self.dir / f"{schema.__name__}-{hashlib.sha256(raw.encode()).hexdigest()[:24]}.json"

    def structured(
        self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000,
        images: list[Image] | None = None,
    ) -> T:
        path = self._key(system, prompt, schema, effort, images)
        if path.exists():
            try:
                result = schema.model_validate_json(path.read_text(encoding="utf-8"))
                if self.usage:
                    self.usage.record(self.namespace, cached=True)
                return result
            except ValidationError:
                path.unlink(missing_ok=True)
        result = self.inner.structured(system=system, prompt=prompt, schema=schema, effort=effort, max_tokens=max_tokens,
                                     images=images)
        path.write_text(result.model_dump_json(), encoding="utf-8")
        return result



class BudgetExceeded(LLMError):
    """The run used all the model calls it was allowed (its agents' calls plus a few retries)."""


class BudgetLLM:
    """Counts real API calls (it sits under the cache, so cached answers are free) and stops at `limit`."""

    def __init__(self, inner: LLM, limit: int):
        self.inner, self.limit, self.used = inner, limit, 0
        self._lock = threading.Lock()

    def structured(
        self, *, system: str, prompt: str, schema: type[T], effort: Effort = "medium", max_tokens: int = 16000,
        images: list[Image] | None = None,
    ) -> T:
        with self._lock:
            if self.limit and self.used >= self.limit:
                raise BudgetExceeded(f"This run reached its budget of {self.limit} model calls. "
                                     "Finished steps are saved; run `analyst resume <run_id>` to continue.")
            self.used += 1
        return self.inner.structured(system=system, prompt=prompt, schema=schema, effort=effort, max_tokens=max_tokens,
                                     images=images)


def make_llm(cfg: Settings | None = None, max_calls: int = 0) -> LLM | None:
    """The configured provider, with a per-run call budget (0 = none) under the disk cache.

    Returns None when no provider is configured (ANALYST_PROVIDER=none or no key): the pipeline then runs in
    extractive mode (template plan, extracted sentences, report assembled from verified quotes), with no model calls."""
    cfg = cfg or default_settings
    usage = UsageTracker(cfg.usage_path)
    if cfg.provider == "none":
        return None
    if cfg.provider == "gemini":
        llm: LLM = GeminiLLM(cfg, usage=usage)
        namespace = f"gemini:{cfg.gemini_fast_model}/{cfg.gemini_model}"
    elif cfg.provider == "anthropic":
        llm = ClaudeLLM(cfg.model, usage=usage)
        namespace = f"anthropic:{cfg.model}"
    else:
        raise LLMError(f"Unknown ANALYST_PROVIDER '{cfg.provider}' (use gemini or anthropic).")
    if max_calls:
        llm = BudgetLLM(llm, max_calls)
    return CachedLLM(llm, cfg.cache_dir, namespace, usage) if cfg.cache_enabled else llm
