"""
agent/settings.py
──────────────────
The agent's fixed limits, head groups and process-wide clients, in one place.

What an evaluation sweeps or a deployment changes lives in config.yaml (cfg.agent and the
other sections, src/schema/app_config.py); what is here is a design constant of the agent,
named once and read by every module that needs it. Wording (prompts and the messages a
customer reads) is in agent/prompts.py; the closed-question target names are part of the
chat contract (src/schema/chat.py).

The clients and strategies at the bottom are read as module attributes at call time
(`settings.llm_client`, `settings.DISTILLATION_STRATEGY`), so a test or the KPI harness
replaces them here once for every module.
"""

from __future__ import annotations

from typing import Literal

from lib.llm_client import LLMClient
from lib.squid_client import SquidClient
from src.config.app import cfg
from utils.paths import ROOT_DIR

# ── Conversation ──────────────────────────────────────────────────────────────

# Stands in for a missing session id in logs and caches.
UNKNOWN_SESSION = "unknown"
# CreateIncidentRequest's only strictly required field.
MANDATORY_FIELDS = ("short_description",)
# A description counts as complete from this many characters AND this many words: length
# alone let a long single "word" (filler, a pasted token) pass with nothing a person would
# call a description behind it.
MIN_DESCRIPTION_CHARS = 20
MIN_DESCRIPTION_WORDS = 4
# A message shorter than this does not set or change the conversation's language: short
# replies ("ok", "I don't know") are where language detection is least reliable.
MIN_LANGUAGE_CHARS = 20
# The languages the assistant decides in: the helpdesk corpus' five
# (src/config/etl.py::GLOBAL_LANG_VOCAB) and Italian. langdetect knows some fifty languages
# and reads a short English line as Afrikaans or Dutch now and then ("Printer not working."
# gave 'af'), which then fixed the reply language for the whole conversation.
SUPPORTED_LANGUAGES = ("de", "en", "es", "fr", "it", "pt")
DEFAULT_LANGUAGE = "en"

# ── Description and ticket ────────────────────────────────────────────────────

# A bound on what is stored and sent, not the classifier's window: how much of the
# description the model reads is its token window, which /predict reports and
# description.fit_description keeps the description inside. (Until 2026-10-11 this was 900
# characters cut from the END, which dropped exactly the text a customer added in answer to
# a question.)
MAX_DESCRIPTION_CHARS = 6000
# Share of the token window fit_description aims for, so that a description estimated to
# fit does fit.
FIT_MARGIN = 0.9
# Joins the parts of the description, one per turn.
DESCRIPTION_JOINER = ". "
# The ticket title (short_description) is cut to this length.
TITLE_MAX_CHARS = 160
# A generated clarifying question is cut to this length.
QUESTION_MAX_CHARS = 200
# The Incident REST API's channel enum is "monitoring" (internal event monitoring) or
# "vendor" (external vendor system); neither describes this chatbot, and "vendor" was agreed
# with the project owner during the ITSM-integration contract migration.
INCIDENT_CHANNEL = "vendor"

# ── Language-model calls (output budget in tokens) ────────────────────────────

QUESTION_MAX_TOKENS = 100
DELTA_MAX_TOKENS = 400
FIT_MAX_TOKENS = 400
TITLE_MAX_TOKENS = 60
REPLY_MAX_TOKENS = 200
TRANSLATION_MAX_TOKENS = 400

# ── Heads ─────────────────────────────────────────────────────────────────────

# The model-serving contract's backward-compatible primary and routing heads: the first of
# each list the prediction has. docker/model_service/app.py applies the same rule to compute
# predicted_category / predicted_assignment_group; it is a separate deployable that does not
# import this package, so keep the two definitions identical if either changes.
PRIMARY_HEAD_CANDIDATES = ("type", "l1", "queue", "priority")
ROUTING_HEAD_CANDIDATES = ("queue", "l2")
# The product (l1) and component (l2) heads that make a routing pair.
PAIR_HEADS = ("l1", "l2")
# Heads that only restate others: the same list as
# src/model/system_one_classifier.py::DERIVED_HEADS (tests/agent/test_routing_check.py pins it).
DERIVED_HEADS = ("flattened",)

# ── Knowledge ─────────────────────────────────────────────────────────────────

# Articles asked from each knowledge source, observed by System One and shown in the
# self-help offer.
KB_TOP_K = 5

# ── Routing pair (Squid routing table, agent/routing.py) ──────────────────────

# Squid's client default (900 s, meant for large exports) is far too long inside a turn: a
# routing check that has not answered in this time is treated as unavailable.
ROUTING_TIMEOUT_SECONDS = 5.0
# Valid pairs the routing record keeps (best first): enough for the options of a question
# and the assignment group of whichever is chosen.
ROUTING_KEPT_PAIRS = 10
# Conversations whose routing rows are cached; the oldest are dropped beyond this.
ROUTING_CACHE_SESSIONS = 512
# Components shown as a hint next to each product of a product question.
PRODUCT_HINTS = 2

# ── Reading replies (agent/answers.py) ────────────────────────────────────────

# A System One answer below this probability is treated as "cannot tell".
MIN_ANSWER_PROBABILITY = 0.5
# A System One call whose answer is acted on is repeated once, after this pause, when it
# fails. A locally served model was seen to drop about one request in fifty while its runner
# restarted, and came back within seconds.
ANSWER_RETRY_PAUSE_SECONDS = 2.0
# A reply shorter than this that chose no option is not worth adding to the description
# ("ok", "yes", "?").
MIN_DETAIL_WORDS = 4

# ── Gateway ───────────────────────────────────────────────────────────────────

# GET /chat/backends asks the model service which backends it serves; a slow answer means
# no choice is offered.
BACKENDS_TIMEOUT_SECONDS = 3.0
# Label candidates per head on the demo trace panel (GET /chat/{id}/trace).
TRACE_CANDIDATES = 3

# ── Logs (used when config.yaml leaves the path empty) ────────────────────────

_DATA_DIR = ROOT_DIR / "data"
FEEDBACK_LOG_DEFAULT = _DATA_DIR / "feedback_events.jsonl"
TIMING_LOG_DEFAULT = _DATA_DIR / "timing_events.jsonl"
SYSTEM_ONE_LOG_DEFAULT = _DATA_DIR / "system_one_events.jsonl"
# The postgres feedback sink's table (in cfg.feedback.postgres_schema).
FEEDBACK_TABLE = "feedback_events"

# ── Process-wide clients and strategies ───────────────────────────────────────

# One language-model client for every use (turn distillation, questions, ticket title, reply
# reading, translation), so one circuit breaker guards the provider. Always constructed: it
# is harmless with an empty provider (LLMConfig), so the strategies below can switch to the
# LLM-backed ones through config alone.
llm_client = LLMClient(cfg.llm)
# Squid's routing table, read by agent/routing.py.
squid_client = SquidClient(cfg.squid, timeout=ROUTING_TIMEOUT_SECONDS)

DistillationStrategy = Literal["raw_append", "llm_summarize"]
ClarificationStrategy = Literal["templated", "llm_question"]
# How a turn joins the description and how an open question is worded
# (agent/description.py, agent/questions.py). Config-driven: the LLM-backed strategies
# activate once config.yaml's llm: block names a provider; each falls back to its
# deterministic sibling on any failure.
DISTILLATION_STRATEGY: DistillationStrategy = "llm_summarize" if cfg.llm.provider else "raw_append"
CLARIFICATION_STRATEGY: ClarificationStrategy = "llm_question" if cfg.llm.provider else "templated"
