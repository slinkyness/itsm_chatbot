"""src/schema/app_config.py: the typed sections of config.yaml.

Plain dataclasses, one per top-level YAML key, built by src/config/app.py and read by the
clients in lib/ and the agent. Every default is written here once: the loader reads a key
that config.yaml leaves out from these defaults, so an older file still loads. The gateway's
wire contracts (Pydantic models) are in src/schema/app.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# A circuit breaker (lib/resilience.py::CircuitBreaker) opens after this many consecutive
# failed calls (each already retried once by lib/resilience.py::with_retry) and stays open
# for this many seconds before trying again.
_BREAKER_MAX_FAILURES = 5
_BREAKER_COOLDOWN_SECONDS = 30.0


@dataclass
class AuthConfig:
    """Credentials of one upstream service. Every client that takes an AuthConfig sends HTTP
    Basic built from username/password; `type` ("basic" | "bearer" in config.yaml) is only
    echoed by the gateway's health endpoint and `token` is unused. Unset fields are ""."""

    type: str = "basic"
    username: str = ""
    password: str = ""
    token: str = ""


@dataclass
class TicketsConfig:
    """The ticketing system's Incident REST API (lib/tickets_client.py)."""

    base_url: str = ""
    auth: AuthConfig = field(default_factory=AuthConfig)
    # Our own partner identity with the ticketing system, agreed upon with the
    # ticketing-system team -- sent as `partnerId` on every Incident REST API call.
    partner_id: str = ""


@dataclass
class ModelConfig:
    """The classification model service (docker/model_service, or the mock), called by
    agent/tools.py::predict_ticket over POST {base_url}/predict."""

    base_url: str = ""
    api_key: str = ""
    # Backends a chat session may pick (POST /chat/{id}/message `backend`), for a model
    # service that serves several (docker/model_service MODEL_MANIFEST_DIR mode). Empty: no
    # choice is offered and /predict requests name no backend.
    backends: list[str] = field(default_factory=list)


@dataclass
class KnowledgeConfig:
    """The ticketing system's knowledge-base API (sn_km_api, lib/knowledge_client.py). sn_km_api
    supports Basic/OAuth/session auth; Basic, like tickets and squid, since all three contracts
    agree on it."""

    base_url: str = ""
    auth: AuthConfig = field(default_factory=AuthConfig)
    circuit_breaker_max_failures: int = _BREAKER_MAX_FAILURES
    circuit_breaker_cooldown_seconds: float = _BREAKER_COOLDOWN_SECONDS


@dataclass
class ExternalRagConfig:
    """The genuinely external RAG source (the agent roadmap's RAG/KB query item), a
    SharePoint-shaped stub, kept separate from KnowledgeConfig (the ITSM-contract sn_km_api
    lookup). Basic auth is optional: the mock (docker/mock-external-rag/) does not enforce it,
    a real SharePoint instance would."""

    base_url: str = ""
    auth: AuthConfig = field(default_factory=AuthConfig)
    circuit_breaker_max_failures: int = _BREAKER_MAX_FAILURES
    circuit_breaker_cooldown_seconds: float = _BREAKER_COOLDOWN_SECONDS


@dataclass
class SquidConfig:
    """The Squid lookup service (lib/squid_client.py): routing verification and group lists."""

    base_url: str = ""
    auth: AuthConfig = field(default_factory=AuthConfig)
    # Squid configName of the L1/L2 routing table (agent/routing.py); "" turns the check off.
    routing_config_name: str = ""
    # Squid configName for the group-list lookup that replaces TicketsClient.get_groups().
    group_config_name: str = ""


@dataclass
class LLMConfig:
    """Backs lib/llm_client.py::LLMClient (agent/settings.py::llm_client): turn distillation,
    clarifying questions, ticket titles, reply reading and translation.

    provider is one of "local" | "anthropic" | "openai" | "gemini" | "copilot". "anthropic"
    speaks the Messages API; every other value speaks the OpenAI-compatible chat/completions
    shape (which local servers such as Ollama, OpenAI itself, and Gemini's/Copilot's
    compatibility layers support), see LLMClient.complete() for the two adapters. Empty
    provider means "no LLM configured": the agent falls back to the deterministic
    raw_append/templated strategies with zero network calls.

    reasoning_effort is sent as the OpenAI-compatible request's reasoning_effort field only
    when set (e.g. "none" for a model that reasons by default and would otherwise spend the
    short max_tokens budget on reasoning and return no content); empty sends nothing."""

    provider: str = ""
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: float = 30.0
    reasoning_effort: str = ""
    circuit_breaker_max_failures: int = _BREAKER_MAX_FAILURES
    circuit_breaker_cooldown_seconds: float = _BREAKER_COOLDOWN_SECONDS


@dataclass
class SystemOneConfig:
    """Backs lib/system_one_client.py::SystemOneClient and agent/system_one.py::
    system_one_evaluate: typed, probabilistic answers to fixed questions about a conversation
    turn (src/schema/system_one.py), as opposed to LLMConfig's generated text.

    mode is "off" (no call is ever made: the default), "observe" (each answer is recorded next
    to the outcome of the node's existing rule, agent/system_one_log.py, and nothing changes),
    or "decide" (answers are recorded the same way and two batteries act: REPLY, reading a
    reply to a closed question, agent/answers.py, and ROUTING_PAIR, settling a near-tie between
    valid routing pairs, agent/routing.py).

    provider selects the wire adapter:
      "ollama" | "typesafe" -> POST {base_url}/v1/systemone
      "cloudflare"          -> POST {base_url}/accounts/{account_id}/ai/run
      "llm_adapter"         -> POST {base_url}/api/chat: a generative LLM served by Ollama
                               answers the same questions (lib/system_one_llm_adapter.py)
    An empty provider means nothing is configured, whatever mode says. "ollama" is a local
    server, so no text leaves the machine; "cloudflare" and "typesafe" are external services:
    only text that may leave the deployment should reach them."""

    mode: str = "off"  # "off" | "observe" | "decide"
    provider: str = ""  # "" | "ollama" | "cloudflare" | "typesafe" | "llm_adapter"
    base_url: str = ""
    account_id: str = ""  # used when provider == "cloudflare"
    api_key: str = ""
    model: str = ""
    timeout: float = 5.0
    circuit_breaker_max_failures: int = _BREAKER_MAX_FAILURES
    circuit_breaker_cooldown_seconds: float = _BREAKER_COOLDOWN_SECONDS
    log_path: str = ""  # "" -> agent/settings.py::SYSTEM_ONE_LOG_DEFAULT


@dataclass
class MlflowConfig:
    """The MLflow tracking URI the gateway/model_service side should use, see
    src/tracking/mlflow_db.py::resolve_tracking_uri(). "" by default: training-side code
    connects directly via src/tracking/mlflow_db.py::build_pg_uri()/.env. Once MLflow runs in
    its own container, set it here (e.g. "http://mlflow:5000") and resolve_tracking_uri()
    prefers it; no other caller needs to change."""

    tracking_uri: str = ""


@dataclass
class CheckpointerConfig:
    """The LangGraph checkpointer backend of agent/graph.py's compiled graph.
    memory/sqlite/postgres are NOT interchangeable once more than one conversation can be in
    flight at the same time."""

    kind: str = "memory"  # "memory" | "sqlite" | "postgres"
    sqlite_path: str = "data/checkpoints.sqlite"  # used when kind == "sqlite"
    # Used when kind == "postgres": its own schema, not colocated with MLflow's tables.
    postgres_schema: str = "langgraph_checkpoints"


@dataclass
class FeedbackConfig:
    """Where agent/feedback_log.py's FeedbackEvent sink lives: a plain file log by default
    (chosen over logging the events to MLflow); postgres deployments
    (cfg.checkpointer.kind == "postgres") use postgres_schema instead of log_path, since a
    shared local JSONL file is the wrong sink once several processes write."""

    log_path: str = ""  # "" -> agent/settings.py::FEEDBACK_LOG_DEFAULT (file backend)
    postgres_schema: str = "agent_feedback"  # used only when cfg.checkpointer.kind == "postgres"
    # PII redaction of any text stored for retraining (src/tracking/pii.py). On by default;
    # pii_names switches only the (heuristic) person-name step.
    pii_redaction: bool = True
    pii_names: bool = True
    # Guarded second pass with a LOCAL model (src/tracking/pii.py::PIIScrubber.scrub_llm), used
    # by the training export since 2026-10-18. Default: the CPU-only compose Ollama
    # (docker-compose.yml `ollama`, host port 11435), so it does not compete with training for
    # the GPU. "" = off (export then needs --pattern-only).
    pii_llm_model: str = "llama3.2:3b"
    pii_llm_base_url: str = "http://localhost:11435/v1"
    pii_llm_timeout: float = 120.0


@dataclass
class TimingConfig:
    """Where agent/timing_log.py's append-only TimingEvent JSONL log lives (per-node latency)."""

    log_path: str = ""  # "" -> agent/settings.py::TIMING_LOG_DEFAULT


@dataclass
class VoiceConfig:
    """Selects the speech provider behind agent/voice.py. provider "" (the default) leaves voice
    mode off: agent/graph.py then compiles exactly the text graph and never imports
    agent/voice.py. "stub" is the deterministic, fixture-backed provider (no speech model): its
    transcripts come from `stub_fixtures`, a JSON object {audio_ref: transcript}."""

    provider: str = ""  # "" (off) | "stub"
    stub_fixtures: str = ""  # JSON fixture file of the stub provider


@dataclass
class GatewayConfig:
    """Auth/CORS posture for app/main.py's FastAPI gateway: every router there creates real
    ITSM tickets or drives the orchestrator, so this is not optional hardening. api_key empty
    means auth is disabled (dev/test default); app/auth.py logs a loud warning at startup then.
    allowed_origins defaults to the local dev UI's own origin, not "*"."""

    api_key: str = ""  # "" -> auth disabled (dev/test only - see app/auth.py)
    allowed_origins: list[str] = field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )
    # Hard wall-clock budget for one POST .../message|review|self-help call (agent/chat.py
    # wraps graph.ainvoke in asyncio.wait_for). The backstop for a hang the circuit
    # breaker/retry layer did not catch; the checkpointer persists after each completed node,
    # so a timed-out turn's session_id is safe to retry.
    turn_deadline_seconds: float = 20.0
    # GET /chat/{id}/trace (agent/chat.py): the session's node path, per-head candidates and
    # gate values for the demo page's trace panel. Off by default: it exposes the internal
    # state of every conversation to anyone who knows a session id.
    demo_trace: bool = False


# The targets where a wrong label costs twice another wrong label (a wrong queue on the helpdesk,
# a wrong component on the bug reports): AgentBehaviorConfig.question_cost_factors' default
# scales their question cost by SEVERE_COST_FACTOR.
SEVERE_HEADS: tuple[str, ...] = ("queue", "l2")
SEVERE_COST_FACTOR = 0.5


@dataclass
class AgentBehaviorConfig:
    """The agent's gate and dialogue settings: configuration rather than module constants so
    the KPI evaluation harness (src/evaluation/agent_kpi.py) can sweep them without editing
    source. The agent's fixed design constants are in agent/settings.py."""

    # route_after_clarification (agent/graph.py) escalates once turn_count reaches this.
    max_clarification_turns: int = 5
    # Chow's cost rule, the agent's only gate (agent/state.py::confidence_threshold): the cost
    # of one question relative to one wrong label. A head is accepted when its
    # temperature-scaled top probability reaches 1 - question_cost x factor. Must be above 0.
    question_cost: float = 0.5
    # Per-head multiplier of question_cost (a head not listed takes 1): 0.5 states that a wrong
    # label on that head costs twice a wrong label elsewhere (here: a wrong queue on the
    # helpdesk corpus, a wrong component on bug reports). A factor of 1 / question_cost or
    # more gives threshold 0: the head is never asked.
    question_cost_factors: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(SEVERE_HEADS, SEVERE_COST_FACTOR)
    )
    # Temperature per classifier and head (agent/uncertainty.py::calibrated_response), keyed
    # "<corpus>/<backend>" (e.g. "multi_lang/xlmr"; the model family for a single-model
    # service), then head; the key "*" applies to any classifier without an entry of its own.
    # A head without a temperature keeps its probabilities (T = 1).
    calibration_temperatures: dict[str, dict[str, float]] = field(default_factory=dict)
    # A description shorter than this many words is asked to be filled out, once, before any
    # closed question (agent/nodes.py::classification_node). On scripted customers who open
    # with one sentence, queue accuracy was 0.48 without this step against 0.64 on the whole
    # ticket.
    min_words_before_options: int = 30
    # How many of a head's most probable labels a closed question offers
    # (agent/questions.py::closed_questions).
    question_options: int = 3
    # Self-help is offered only for articles scored at or above this. The mock knowledge
    # services score between about 0.40 and 0.58, so the default is a placeholder until real
    # scores exist.
    self_help_min_relevance: float = 0.5
    # Who reads a customer's reply to a closed question, in order of preference
    # (agent/answers.py): "system_one" (system_one: block in mode "decide"), "llm" (the llm:
    # block), "match" (the option's own text, no model). A reader that is not configured or
    # fails is skipped. System One is first by decision, until data shows another reader to
    # be better.
    answer_readers: tuple[str, ...] = ("system_one", "llm", "match")
