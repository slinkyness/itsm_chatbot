"""
src/config/app.py
─────────
Loads config.yaml once at import time into `cfg`, an AgentConfig of typed sections
(src/schema/app_config.py). Runtime modules (agent/, lib/, app/) import from here and never
read the file themselves; so do the agent-facing evaluations (src/evaluation/agent_kpi.py,
system_one_benchmark.py) and, lazily, mlflow_db.resolve_tracking_uri and
pii.PIIScrubber.from_config.

Every default lives on the section dataclasses: a key that config.yaml leaves out takes the
dataclass default, so an older file still loads and no default is written twice.

Import-time hazard: importing this module reads config.yaml, which holds real credentials,
unless the ITSM_CONFIG environment variable points the loader at another file (the test
suite uses it to load config.yaml.example). Code that must not read the real settings sets
ITSM_CONFIG before the first import; code that only needs different values patches `cfg`
before importing `agent.*`.

Usage:
    from src.config.app import cfg
    url = cfg.tickets.base_url
"""

from __future__ import annotations

import os
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

from src.schema.app_config import (
    AgentBehaviorConfig,
    AuthConfig,
    CheckpointerConfig,
    ExternalRagConfig,
    FeedbackConfig,
    GatewayConfig,
    KnowledgeConfig,
    LLMConfig,
    MlflowConfig,
    ModelConfig,
    SquidConfig,
    SystemOneConfig,
    TicketsConfig,
    TimingConfig,
    VoiceConfig,
)
from src.schema.system_one import LLM_ADAPTER_PROVIDER
from utils.paths import ROOT_DIR

SYSTEM_ONE_MODES = ("off", "observe", "decide")
SYSTEM_ONE_PROVIDERS = ("", "ollama", "cloudflare", "typesafe", LLM_ADAPTER_PROVIDER)
VOICE_PROVIDERS = ("", "stub")
CONFIG_ENV_VAR = "ITSM_CONFIG"

_Section = TypeVar("_Section")


@dataclass
class AgentConfig:
    """The whole parsed config.yaml: one typed section per top-level YAML key."""

    tickets: TicketsConfig
    model: ModelConfig
    # The real generic tf/sh/uh serving stub (docker/model_service/), distinct from `model`
    # (the mock at docker/mock-model/). Parsed so config.yaml's model_service: block does not
    # silently vanish, but nothing routes to it: point cfg.model.base_url at model_service's
    # own URL to switch over (lib/model_client.py).
    model_service: ModelConfig
    knowledge: KnowledgeConfig
    external_rag: ExternalRagConfig
    squid: SquidConfig
    llm: LLMConfig
    system_one: SystemOneConfig
    mlflow: MlflowConfig
    feedback: FeedbackConfig
    timing: TimingConfig
    checkpointer: CheckpointerConfig
    gateway: GatewayConfig
    agent: AgentBehaviorConfig
    # Optional, last: voice mode is off unless config.yaml has a voice: block naming a provider.
    voice: VoiceConfig = field(default_factory=VoiceConfig)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _repo_path(value: str) -> str:
    """A relative file path from config.yaml, anchored at the repo root, so that a log lands in
    the same place whichever directory the process was started from. "" stays "" (each
    module's own built-in default), absolute paths are kept."""
    if not value or Path(value).is_absolute():
        return value
    return str(ROOT_DIR / value)


def _config_path() -> Path:
    """$ITSM_CONFIG if set (relative paths anchored at the repo root), else ROOT_DIR/config.yaml."""
    value = os.environ.get(CONFIG_ENV_VAR, "")
    if not value:
        return ROOT_DIR / "config.yaml"
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


def _default(f: Any) -> Any:
    return f.default_factory() if f.default is MISSING else f.default


def _coerced(value: Any, default: Any) -> Any:
    """A YAML scalar as the type of the field's default (bool before int: bool is an int)."""
    for kind in (bool, int, float):
        if isinstance(default, kind):
            return kind(value)
    return value


def _section(cls: type[_Section], raw: dict, **computed: Any) -> _Section:
    """`cls` from a config.yaml block: every field takes `computed`'s value if given, else the
    block's value coerced to the default's type, else the dataclass default."""
    values = {}
    for f in fields(cls):  # type: ignore[arg-type]
        if f.name in computed:
            values[f.name] = computed[f.name]
        elif f.name in raw:
            values[f.name] = _coerced(raw[f.name], _default(f))
        else:
            values[f.name] = _default(f)
    return cls(**values)


def _url(raw: dict, required: bool = False) -> str:
    """A base URL without its trailing "/"; KeyError when required and missing."""
    return (raw["base_url"] if required else raw.get("base_url", "")).rstrip("/")


def _basic_auth(raw: dict) -> AuthConfig:
    """Basic credentials of a block's auth: sub-block (the type is always basic, no token)."""
    auth = raw.get("auth", {})
    return AuthConfig(username=auth.get("username", ""), password=auth.get("password", ""))


def _system_one(raw: dict) -> SystemOneConfig:
    """The system_one: block, with mode and provider checked against the known values."""
    # YAML 1.1 reads a bare `off` as the boolean False: `mode: off` means "off".
    mode = raw.get("mode", "off")
    mode = "off" if mode is False else mode
    provider = raw.get("provider", "")
    if mode not in SYSTEM_ONE_MODES:
        raise ValueError(f"system_one.mode must be one of {SYSTEM_ONE_MODES}, got {mode!r}")
    if provider not in SYSTEM_ONE_PROVIDERS:
        raise ValueError(f"system_one.provider must be one of {SYSTEM_ONE_PROVIDERS}, got {provider!r}")
    return _section(
        SystemOneConfig,
        raw,
        mode=mode,
        provider=provider,
        base_url=_url(raw),
        log_path=_repo_path(raw.get("log_path", "")),
    )


def _voice(raw: dict) -> VoiceConfig:
    provider = raw.get("provider", "") or ""
    if provider not in VOICE_PROVIDERS:
        raise ValueError(f"voice.provider must be one of {VOICE_PROVIDERS}, got {provider!r}")
    return VoiceConfig(provider=provider, stub_fixtures=_repo_path(raw.get("stub_fixtures", "")))


def _feedback(raw: dict) -> FeedbackConfig:
    defaults = FeedbackConfig()
    return _section(
        FeedbackConfig,
        raw,
        log_path=_repo_path(raw.get("log_path", "")),
        # An empty value turns the local-model pass off; an empty URL keeps the default.
        pii_llm_model=raw.get("pii_llm_model", defaults.pii_llm_model) or "",
        pii_llm_base_url=(raw.get("pii_llm_base_url") or defaults.pii_llm_base_url).rstrip("/"),
    )


def _agent(raw: dict) -> AgentBehaviorConfig:
    defaults = AgentBehaviorConfig()
    question_cost = float(raw.get("question_cost", defaults.question_cost))
    if question_cost <= 0:
        raise ValueError(f"agent.question_cost must be above 0 (Chow's cost rule is the only gate), got {question_cost}")
    return _section(
        AgentBehaviorConfig,
        raw,
        question_cost=question_cost,
        question_cost_factors={
            head: float(value)
            for head, value in (raw.get("question_cost_factors") or defaults.question_cost_factors).items()
        },
        calibration_temperatures={
            key: {head: float(t) for head, t in (heads or {}).items()}
            for key, heads in (raw.get("calibration_temperatures") or {}).items()
        },
        answer_readers=tuple(raw.get("answer_readers", defaults.answer_readers)),
    )


# ── Loader ────────────────────────────────────────────────────────────────────


def _load(path: Path | None = None) -> AgentConfig:
    """Parse a config YAML (default `_config_path()`) into an AgentConfig.

    Required sections: tickets (base_url, partner_id), model (base_url), knowledge
    (base_url), squid (base_url); a missing one raises KeyError. Unknown sections (e.g. a
    leftover virtual_agent: block) are ignored. Every other key falls back to its dataclass
    default (src/schema/app_config.py). Base URLs lose their trailing "/", relative
    log/sqlite paths are anchored at the repo root (`_repo_path`).

    Raises:
        KeyError: a required section or key is missing.
        ValueError: system_one.mode, system_one.provider or voice.provider is not a known value.
    """
    raw = yaml.safe_load((path or _config_path()).read_text(encoding="utf-8"))
    tickets, model, knowledge, squid = raw["tickets"], raw["model"], raw["knowledge"], raw["squid"]
    model_service, external_rag = raw.get("model_service", {}), raw.get("external_rag", {})
    llm, checkpointer = raw.get("llm", {}), raw.get("checkpointer", {})

    return AgentConfig(
        tickets=TicketsConfig(
            base_url=_url(tickets, required=True),
            auth=_section(AuthConfig, tickets.get("auth", {})),
            partner_id=tickets["partner_id"],
        ),
        model=_section(
            ModelConfig, model, base_url=_url(model, required=True), backends=list(model.get("backends") or [])
        ),
        # The model_service: block offers no backend choice.
        model_service=_section(ModelConfig, model_service, base_url=_url(model_service), backends=[]),
        knowledge=_section(
            KnowledgeConfig, knowledge, base_url=_url(knowledge, required=True), auth=_basic_auth(knowledge)
        ),
        external_rag=_section(
            ExternalRagConfig, external_rag, base_url=_url(external_rag), auth=_basic_auth(external_rag)
        ),
        squid=_section(SquidConfig, squid, base_url=_url(squid, required=True), auth=_basic_auth(squid)),
        llm=_section(LLMConfig, llm, base_url=_url(llm)),
        system_one=_system_one(raw.get("system_one", {})),
        mlflow=_section(MlflowConfig, raw.get("mlflow", {})),
        feedback=_feedback(raw.get("feedback", {})),
        timing=TimingConfig(log_path=_repo_path(raw.get("timing", {}).get("log_path", ""))),
        checkpointer=_section(
            CheckpointerConfig,
            checkpointer,
            sqlite_path=_repo_path(checkpointer.get("sqlite_path", CheckpointerConfig().sqlite_path)),
        ),
        gateway=_section(GatewayConfig, raw.get("gateway", {})),
        agent=_agent(raw.get("agent", {})),
        voice=_voice(raw.get("voice") or {}),
    )


cfg: AgentConfig = _load()
