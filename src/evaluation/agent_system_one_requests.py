"""
src/evaluation/agent_system_one_requests.py
─────────────────────────────────────────
The request side of the System One benchmark (src/evaluation/agent_system_one.py):
the response cache, the provider settings, --check, and classify_rows, which
asks the model about every row and handles failures by what they say.

Every response is cached (CachedEvaluator), keyed by provider, model, state,
and questions. A run that is interrupted, or in which some rows failed, is
resumed by running the same command again: answered rows are not requested a
second time, and a finished run can be re-scored without any request.

Failures are handled by what they say (classify_rows): a rate limit, an
overloaded or unreachable server and a timeout are waited out, as the
providers' API references ask; a request the provider refuses as it is fails
its row without a second attempt; and a refusal that would be the same for
every row: a wrong key, URL or model name, an account with no balance,
stops the run.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import httpx
import numpy as np

from lib.resilience import CircuitBreakerOpen
from lib.system_one_client import SystemOneClient, _unwrap
from lib.system_one_llm_adapter import ADAPTER_TEMPLATE_VERSION
from src.config.app import cfg
from src.evaluation.agent_system_one_scoring import Rows, score
from src.model.system_one_classifier import (
    TEMPLATE_VERSION,
    Classification,
    Evaluator,
    SystemOneClassifier,
)
from src.schema.app_config import SystemOneConfig
from src.schema.system_one import (
    LLM_ADAPTER_PROVIDER,
    ChoiceQuestion,
    NoulQuestion,
    Question,
    SystemOneResponse,
    questions_to_wire,
)

_API_KEY_ENV = "SYSTEM_ONE_API_KEY"
# Seconds per request when --timeout is not given. config.yaml's own timeout is
# the agent's, a few seconds; a model served on a CPU can take far longer.
DEFAULT_TIMEOUT_S = 120.0
# Rows requested at once, attempts per row for failures that waiting can cure,
# and the first wait between two attempts (doubled per attempt, _retry_wait).
DEFAULT_CONCURRENCY = 4
DEFAULT_MAX_ATTEMPTS = 6
_RETRY_WAIT_S = 1.0

# What --check asks: a made-up ticket, once with every option described by a
# sentence and once with options described by objects.
_CHECK_STATE = {"ticket": "I was charged twice this month. Please refund the second payment."}
_CHECK_PLAIN: dict[str, Question] = {
    "refund": NoulQuestion(instructions="Does the customer in `ticket` ask for a refund?"),
    "team": ChoiceQuestion(
        instructions="Which team should handle `ticket`?",
        criteria={"billing": "Billing", "technical": "Technical support"},
    ),
}
_CHECK_OBJECTS: dict[str, Question] = {
    "team": ChoiceQuestion(
        instructions="Which team should handle `ticket`?",
        criteria={
            "billing": {"name": "Billing", "examples": ["My invoice shows the wrong amount."]},
            "technical": {
                "name": "Technical support",
                "examples": ["The app closes when I log in."],
            },
        },
    ),
}

# Statuses that would be the same for every row - the key, the permission, the
# URL or the model name is wrong, or the account has no balance left (402:
# Cloudflare bills this model from prepaid AI Gateway credits) - so the run
# stops instead of trying them all. Rows answered before a balance ran out
# stay in the cache; the same command resumes after a top-up.
_STOP_STATUSES = frozenset({401, 402, 403, 404})
# Statuses worth waiting on, next to every 5xx: a request timeout and a rate
# limit. (TypeSafe answers 529 when overloaded; its API reference asks for a
# backoff on 429 and 529.)
_WAIT_STATUSES = frozenset({408, 429})
# A run stops once this many rows have failed and none has been answered.
_STOP_AFTER_FAILURES = 20
_MAX_RETRY_WAIT_S = 20.0
# The longest a provider's Retry-After header is obeyed for.
_MAX_RETRY_AFTER_S = 300.0


# ── Response cache ────────────────────────────────────────────────────────────


class CachedEvaluator:
    """A client wrapper that answers a repeated request from disk.

    One JSON object per line: {"key", "response"}. The key is a hash of the
    provider, the requested model, the state, and the questions exactly as
    they go on the wire, order included, so a change to any of them is a
    different request. The order matters: the same options listed in another
    order are what --option-shift measures, and must never be answered from
    the unshifted run's responses. `hits`, `misses`, and `latencies_ms` (of
    the requests that were actually made) describe one run."""

    def __init__(self, inner: Evaluator, path: Path, *, provider: str, model: str) -> None:
        self._inner = inner
        self._path = path
        self._identity = {"provider": provider, "model": model}
        self._responses: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0
        self.latencies_ms: list[float] = []
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        self._responses[record["key"]] = record["response"]

    def key(self, state: Any, questions: Mapping[str, Question]) -> str:
        """SHA-256 hex digest of the request: provider, model, `state` and `questions` as they go on
        the
        wire, key order kept (see the class docstring)."""
        request = {**self._identity, "state": state, "questions": questions_to_wire(questions)}
        # No sort_keys: key order is part of the request (see class docstring).
        serialised = json.dumps(request, ensure_ascii=False)
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()

    async def evaluate(self, *, state: Any, questions: Mapping[str, Question]) -> SystemOneResponse:
        """The cached response to this request, or a call to the wrapped evaluator, timed and
        appended
        to the cache file. Same signature as the Evaluator protocol."""
        key = self.key(state, questions)
        cached = self._responses.get(key)
        if cached is not None:
            self.hits += 1
            return SystemOneResponse.model_validate(cached)

        start = time.perf_counter()
        response = await self._inner.evaluate(state=state, questions=questions)
        self.latencies_ms.append((time.perf_counter() - start) * 1000)
        self.misses += 1

        record = response.model_dump(mode="json")
        self._responses[key] = record
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "response": record}, ensure_ascii=False) + "\n")
        return response


# ── Classification ────────────────────────────────────────────────────────────


def _failure_kind(exc: BaseException) -> str:
    """What classify_rows does about a failed attempt: "stop" (no row can
    succeed), "wait" (trying again later may), or "skip" (this row's request
    is refused as it stands: a text longer than the model's context window,
    an answer that does not fit its question)."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in _STOP_STATUSES:
            return "stop"
        return "wait" if status in _WAIT_STATUSES or status >= 500 else "skip"
    if isinstance(exc, (httpx.TransportError, CircuitBreakerOpen)):
        return "wait"
    return "skip"


def _retry_wait(exc: BaseException, attempt: int, base: float) -> float:
    """Seconds before the next attempt: `base` doubled per attempt up to
    _MAX_RETRY_WAIT_S, or what the provider's Retry-After header asks for
    when that is longer."""
    wait = min(base * 2**attempt, _MAX_RETRY_WAIT_S)
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            asked = float(exc.response.headers.get("retry-after", ""))
        except ValueError:  # absent, or an HTTP date
            asked = 0.0
        wait = max(wait, min(asked, _MAX_RETRY_AFTER_S))
    return wait


async def classify_rows(
    classifier: SystemOneClassifier,
    texts: Sequence[str],
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_wait: float = _RETRY_WAIT_S,
    progress_every: int = 0,
) -> tuple[list[Optional[Classification]], list[Optional[str]], Optional[str]]:
    """One Classification per text, in order, or None where the row failed,
    with its failure in the second list at the same index. The third value
    says why the run stopped early, if it did.

    Only a failure that waiting can cure is tried again, up to max_attempts
    times, after retry_wait doubled each time (_failure_kind, _retry_wait).
    The run stops, leaving the remaining rows unrequested, on a refusal that
    holds for every row, or once _STOP_AFTER_FAILURES rows have failed before
    any was answered. `progress_every` > 0 reports on stderr every that many
    finished rows."""
    results: list[Optional[Classification]] = [None] * len(texts)
    errors: list[Optional[str]] = [None] * len(texts)
    semaphore = asyncio.Semaphore(concurrency)
    answered = failed = 0
    stopped: Optional[str] = None

    async def classify(index: int) -> None:
        nonlocal answered, failed, stopped
        async with semaphore:
            for attempt in range(max_attempts):
                if stopped is not None:
                    if errors[index] is None:
                        errors[index] = f"not requested: {stopped}"
                    return
                try:
                    results[index] = await classifier.predict(texts[index])
                except Exception as exc:  # noqa: BLE001 -- one row must not end the run
                    errors[index] = f"{type(exc).__name__}: {exc}"
                    kind = _failure_kind(exc)
                    if kind == "stop":
                        stopped = f"the provider refuses every request ({errors[index]})"
                    elif kind == "wait" and attempt + 1 < max_attempts:
                        await asyncio.sleep(_retry_wait(exc, attempt, retry_wait))
                        continue
                    failed += 1
                    if stopped is None and answered == 0 and failed >= _STOP_AFTER_FAILURES:
                        stopped = (
                            f"{failed} rows failed and none was answered, the last with "
                            f"{errors[index]}"
                        )
                    break
                else:
                    errors[index] = None
                    answered += 1
                    break
            finished = answered + failed
            if progress_every > 0 and finished % progress_every == 0:
                print(
                    f"  {finished}/{len(texts)} rows: {answered} answered, {failed} failed",
                    file=sys.stderr,
                    flush=True,
                )

    await asyncio.gather(*(classify(index) for index in range(len(texts))))
    return results, errors, stopped


# ── Provider ──────────────────────────────────────────────────────────────────


def provider_config(args: argparse.Namespace) -> SystemOneConfig:
    """config.yaml's system_one: block with the command line's overrides
    applied. The API key can also come from the SYSTEM_ONE_API_KEY environment
    variable, so that naming another provider on the command line does not
    require putting its key in the file. The timeout is the command line's or
    DEFAULT_TIMEOUT_S, never the file's."""
    overrides = {
        "provider": args.provider,
        "base_url": args.base_url.rstrip("/") if args.base_url else None,
        "account_id": args.account_id,
        "model": args.model,
        "timeout": args.timeout if args.timeout is not None else DEFAULT_TIMEOUT_S,
        "api_key": os.environ.get(_API_KEY_ENV),
    }
    config = dataclasses.replace(
        cfg.system_one, **{key: value for key, value in overrides.items() if value is not None}
    )
    if not config.provider or not config.model:
        raise SystemExit(
            "No System One provider or model configured: set config.yaml's system_one: block, "
            "or pass --provider, --base-url and --model."
        )
    if config.provider == "cloudflare" and not (config.account_id and config.api_key):
        # Without them the first row fails with a 404 or a 401 that names neither.
        raise SystemExit(
            "The cloudflare provider needs an account id and an API token: set account_id and "
            f"api_key in config.yaml's system_one: block, or pass --account-id and {_API_KEY_ENV}."
        )
    return config


def cache_model_identity(config: SystemOneConfig) -> str:
    """The model part of the response cache's key. For a generative LLM
    through the adapter it also names the adapter's template version: the
    same model asked through other prompt text is another request, and must
    never be answered from the earlier one's responses."""
    if config.provider == LLM_ADAPTER_PROVIDER:
        return f"{config.model}+adapter-{ADAPTER_TEMPLATE_VERSION}"
    return config.model


def _envelope(body: Any) -> str:
    """Where the System One payload sits in a response body, in words."""
    path: list[str] = []
    candidate = body
    while isinstance(candidate, dict) and "answers" not in candidate and "result" in candidate:
        path.append("result")
        candidate = candidate["result"]
    return "at the top level" if not path else f"inside {'.'.join(path)}"


async def check(config: SystemOneConfig) -> int:
    """--check: ask the configured provider about a made-up ticket and print
    what came back. Returns the process's exit status: 1 when the plain
    request failed, 0 otherwise: a route that refuses options described by
    objects still works, with --description-format text."""
    client = SystemOneClient(config, retry=False)
    print(f"Provider {config.provider}, model {config.model}, {config.base_url}")
    try:
        try:
            body = await client.evaluate_body(state=_CHECK_STATE, questions=_CHECK_PLAIN)
            response = SystemOneResponse.model_validate(_unwrap(body))
        except Exception as exc:  # noqa: BLE001 -- reported, whatever it is
            print(f"Request failed: {type(exc).__name__}: {exc}")
            return 1
        keys = sorted(body) if isinstance(body, dict) else type(body).__name__
        print(f"Answered. Top-level keys of the body: {keys}; payload {_envelope(body)}.")
        print(f"Served model: {response.model}")
        if response.usage is not None:
            print(
                f"Usage: {response.usage.input_tokens} input tokens, "
                f"{response.usage.output_tokens} output tokens (one state, "
                f"{len(_CHECK_PLAIN)} questions)"
            )
        for key, answer in response.answers.items():
            print(f"  {key}: {answer.model_dump(exclude_none=True)}")

        try:
            body = await client.evaluate_body(state=_CHECK_STATE, questions=_CHECK_OBJECTS)
            SystemOneResponse.model_validate(_unwrap(body))
        except Exception as exc:  # noqa: BLE001 -- reported, whatever it is
            print(
                f"Options described by objects: refused ({type(exc).__name__}: {exc}). "
                "Use --description-format text with --descriptions."
            )
        else:
            print("Options described by objects: accepted.")
        return 0
    finally:
        await client.aclose()


# ── Driver ────────────────────────────────────────────────────────────────────


async def run(
    classifier: SystemOneClassifier,
    rows: Rows,
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_wait: float = _RETRY_WAIT_S,
    progress_every: int = 0,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Classify `rows` and score them. The summary additionally records what
    the run cost in requests and tokens, which model version(s) answered, up
    to five of the failures, and why the run stopped early if it did."""
    results, errors, stopped = await classify_rows(
        classifier,
        rows.texts,
        concurrency=concurrency,
        max_attempts=max_attempts,
        retry_wait=retry_wait,
        progress_every=progress_every,
    )
    summary, predictions = score(rows, results, classifier)
    done = [result for result in results if result is not None]
    summary.update(
        {
            "corpus": classifier.corpus,
            "template_version": TEMPLATE_VERSION,
            "heads_asked": list(classifier.heads),
            "first_request": list(classifier.first_step),
            "second_request": list(classifier.second_step),
            "max_options": classifier.max_options,
            "option_shift": classifier.option_shift,
            "beam_width": classifier.beam_width,
            "catch_all": classifier.catch_all,
            "descriptions": (
                None
                if classifier.descriptions is None
                else {
                    "name": classifier.descriptions.name,
                    "sha256": classifier.descriptions.sha256,
                    "format": classifier.description_format,
                    "source": dict(classifier.descriptions.source),
                }
            ),
            "complete": bool(done) and len(done) == len(results),
            "stopped_early": stopped,
            "models_resolved": dict(Counter(result.model for result in done)),
            "requests": sum(result.requests for result in done),
            "input_tokens": sum(result.input_tokens for result in done),
            "output_tokens": sum(result.output_tokens for result in done),
            "failures": [error for error in errors if error][:5],
        }
    )
    # Per head asked within its parent's classes: the mean share of probability
    # that reached none of the head's classes (Classification.unassigned).
    unassigned = {
        head: [result.unassigned[head] for result in done if head in result.unassigned]
        for head in classifier.second_step
    }
    if any(unassigned.values()):
        summary["mean_unassigned"] = {
            head: float(np.mean(shares)) for head, shares in unassigned.items() if shares
        }
    return summary, predictions
