"""
tests/src/config/test_app.py
─────────────────────────────
src/config/app.py::_load()'s agent: block parsing (src/schema/app.py::
AgentBehaviorConfig), which moves the agent's cost-rule gate and turn cap
into configuration. Exercises _load()
directly against a temp YAML file (not the real config.yaml singleton
already bound to `cfg`), so both the no-agent-block default path and an
explicit override can be checked independently. The system_one: block
(SystemOneConfig) is covered the same way at the end of this file.
"""

from pathlib import Path

import yaml

from src.config.app import SYSTEM_ONE_MODES, SYSTEM_ONE_PROVIDERS, _load, _repo_path
from tests.conftest import checked

# The documented agent defaults: the tracked config.yaml.example, never config.yaml (that
# file holds real credentials). The code defaults must match what the example documents.
_EXAMPLE_AGENT: dict = yaml.safe_load(
    (Path(__file__).resolve().parents[3] / "config.yaml.example").read_text(encoding="utf-8")
)["agent"]

_MINIMAL_REQUIRED_YAML = """
tickets:
  base_url: http://localhost:8001
  partner_id: test-partner
model:
  base_url: http://localhost:8002
knowledge:
  base_url: http://localhost:8004
squid:
  base_url: http://localhost:8005
"""


def _check_agent_fields(violations: list[str], agent, expected: dict, invariant: str) -> None:
    for field, want in expected.items():
        with checked(violations, field):
            got = getattr(agent, field)
            if isinstance(got, tuple) and isinstance(want, list):
                want = tuple(want)  # YAML gives a list where the config dataclass holds a tuple
            if got != want:
                violations.append(f"{field}: {invariant}, expected {want!r}, got {got!r}")


def test_agent_block_absent_matches_previous_hardcoded_defaults(tmp_path):
    """A config.yaml with no agent: block gets the code defaults, and those must be exactly
    what config.yaml.example documents. Read from the example rather than restated, so
    a change to either side without the other fails here."""
    violations: list[str] = []
    path = tmp_path / "config.yaml"
    path.write_text(_MINIMAL_REQUIRED_YAML)

    agent = _load(path).agent

    # calibration_temperatures is fitted data, not a default: the example documents the
    # fitted table, and a config without it calibrates nothing. Checked against the example in the next test.
    _check_agent_fields(
        violations,
        agent,
        {k: v for k, v in _EXAMPLE_AGENT.items() if k != "calibration_temperatures"},
        "a config.yaml with no agent: block must load the default config.yaml.example documents",
    )
    with checked(violations, "calibration_temperatures"):
        if agent.calibration_temperatures != {}:
            violations.append(
                "calibration_temperatures: a config.yaml with no agent: block must carry no temperatures, "
                f"got {agent.calibration_temperatures!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _load (agent defaults) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_agent_block_overrides_defaults(tmp_path):
    violations: list[str] = []
    path = tmp_path / "config.yaml"
    path.write_text(
        _MINIMAL_REQUIRED_YAML
        + """
agent:
  question_cost: 0.3
  max_clarification_turns: 3
  confidence_thresholds:
    type: 0.8
  entropy_threshold: 0.9
  margin_threshold: 0.25
"""
    )

    agent = _load(path).agent

    _check_agent_fields(
        violations,
        agent,
        {"question_cost": 0.3, "max_clarification_turns": 3},
        "an explicit agent: block value must override the default",
    )
    with checked(violations, "former_threshold_rule_keys_ignored"):
        # Chow's cost rule is the only gate: a config.yaml still carrying the former threshold
        # rule's keys loads, and the keys do not reach the config.
        left = {"confidence_thresholds", "entropy_threshold", "margin_threshold"} & set(vars(agent))
        if left:
            violations.append(f"former_threshold_rule_keys_ignored: expected none of them on the config, got {sorted(left)}")

    if violations:
        raise AssertionError(
            f"Validation def _load (agent overrides) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_agent_block_rejects_a_question_cost_of_zero(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(_MINIMAL_REQUIRED_YAML + "\nagent:\n  question_cost: 0.0\n")
    try:
        _load(path)
    except ValueError:
        return
    raise AssertionError("question_cost 0 must be rejected: Chow's cost rule is the only gate")

def test_agent_block_reads_the_cost_rule(tmp_path):
    """question_cost, its per-head factors and the temperature table load from an explicit
    agent: block; the table is the one config.yaml.example documents, read back as floats."""
    violations: list[str] = []
    path = tmp_path / "config.yaml"
    block = {
        "question_cost": 0.4,
        "question_cost_factors": {"queue": 0.25},
        "calibration_temperatures": _EXAMPLE_AGENT["calibration_temperatures"],
    }
    path.write_text(_MINIMAL_REQUIRED_YAML + yaml.safe_dump({"agent": block}))

    agent = _load(path).agent

    _check_agent_fields(
        violations,
        agent,
        {
            "question_cost": block["question_cost"],
            "question_cost_factors": block["question_cost_factors"],
            "calibration_temperatures": {
                key: {head: float(t) for head, t in heads.items()}
                for key, heads in block["calibration_temperatures"].items()
            },
        },
        "an explicit cost-rule setting must override the default",
    )
    with checked(violations, "temperatures_are_positive"):
        bad = {f"{k}/{h}": t for k, heads in agent.calibration_temperatures.items() for h, t in heads.items() if t <= 0}
        if bad:
            violations.append(f"temperatures_are_positive: config.yaml.example documents non-positive temperatures {bad}")

    if violations:
        raise AssertionError(
            f"Validation def _load (cost rule) failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_agent_block_partial_override_falls_back_per_field(tmp_path):
    violations: list[str] = []
    path = tmp_path / "config.yaml"
    path.write_text(
        _MINIMAL_REQUIRED_YAML
        + """
agent:
  max_clarification_turns: 8
"""
    )

    agent = _load(path).agent

    _check_agent_fields(
        violations, agent, {"max_clarification_turns": 8}, "the one overridden field must take the new value"
    )
    _check_agent_fields(
        violations,
        agent,
        {
            "question_cost": _EXAMPLE_AGENT["question_cost"],
            "question_cost_factors": _EXAMPLE_AGENT["question_cost_factors"],
        },
        "a field not present in a partial agent: block must keep its full default",
    )

    if violations:
        raise AssertionError(
            f"Validation def _load (partial agent block) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── system_one: block (src/schema/app.py::SystemOneConfig) ────────────────────


def test_system_one_block_absent_means_off(tmp_path):
    violations: list[str] = []
    path = tmp_path / "config.yaml"
    path.write_text(_MINIMAL_REQUIRED_YAML)

    system_one = _load(path).system_one

    with checked(violations, "mode_off"):
        if system_one.mode != "off":
            violations.append(
                f"mode_off: a config.yaml written before the system_one: block existed must load with "
                f"the component off, got {system_one.mode!r}"
            )

    with checked(violations, "no_provider"):
        if system_one.provider != "":
            violations.append(
                f"no_provider: no system_one: block must mean no provider is configured, got {system_one.provider!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _load (system_one absent) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_system_one_block_is_parsed(tmp_path):
    violations: list[str] = []
    path = tmp_path / "config.yaml"
    path.write_text(
        _MINIMAL_REQUIRED_YAML
        + """
system_one:
  mode: observe
  provider: cloudflare
  base_url: https://api.cloudflare.test/client/v4/
  account_id: acct-1
  api_key: token-1
  model: typesafe/jev
  timeout: 3
  circuit_breaker_max_failures: 2
  circuit_breaker_cooldown_seconds: 10
  log_path: /tmp/system_one.jsonl
"""
    )

    system_one = _load(path).system_one

    expected = {
        "mode": "observe",
        "provider": "cloudflare",
        "base_url": "https://api.cloudflare.test/client/v4",  # trailing slash stripped
        "account_id": "acct-1",
        "api_key": "token-1",
        "model": "typesafe/jev",
        "timeout": 3.0,
        "circuit_breaker_max_failures": 2,
        "circuit_breaker_cooldown_seconds": 10.0,
        "log_path": "/tmp/system_one.jsonl",
    }
    for field, value in expected.items():
        with checked(violations, field):
            actual = getattr(system_one, field)
            if actual != value:
                violations.append(
                    f"{field}: must be read from the system_one: block as {value!r}, got {actual!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def _load failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_system_one_mode_written_as_bare_off_is_read_as_off(tmp_path):
    # YAML 1.1 parses an unquoted `off` as the boolean False.
    path = tmp_path / "config.yaml"
    path.write_text(_MINIMAL_REQUIRED_YAML + "\nsystem_one:\n  mode: off\n  provider: ollama\n")

    assert _load(path).system_one.mode == "off", (
        "`mode: off` and `mode: \"off\"` must mean the same thing"
    )


def test_system_one_unknown_mode_or_provider_is_rejected(tmp_path):
    violations: list[str] = []

    cases = {
        "unknown_mode": ("mode: obsrve\n  provider: ollama", SYSTEM_ONE_MODES),
        "unknown_provider": ("mode: observe\n  provider: openai", SYSTEM_ONE_PROVIDERS),
    }
    for label, (block, allowed) in cases.items():
        with checked(violations, label):
            path = tmp_path / f"{label}.yaml"
            path.write_text(_MINIMAL_REQUIRED_YAML + f"\nsystem_one:\n  {block}\n")
            try:
                _load(path)
            except ValueError as exc:
                if str(allowed) not in str(exc):
                    violations.append(
                        f"{label}: the error must list the allowed values {allowed!r}, got {exc!s}"
                    )
            else:
                violations.append(
                    f"{label}: a misspelt value must fail at load time rather than silently "
                    "disable the component, got no error"
                )

    if violations:
        raise AssertionError(
            f"Validation def _load failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_repo_path_anchors_relative_log_paths_at_the_repo_root():
    """A relative log path from config.yaml must not follow the working
    directory of whoever started the process."""
    from utils.paths import ROOT_DIR

    violations: list[str] = []
    absolute = str(Path(ROOT_DIR.anchor) / "var" / "log" / "feedback.jsonl")
    cases = {
        "relative": ("data/agent/feedback", str(ROOT_DIR / "data" / "agent" / "feedback")),
        "empty_keeps_builtin_default": ("", ""),
        "absolute_kept": (absolute, absolute),
    }
    for label, (value, expected) in cases.items():
        with checked(violations, label):
            got = _repo_path(value)
            if got != expected:
                violations.append(f"{label}: _repo_path({value!r}) = {got!r}, expected {expected!r}")

    if violations:
        raise AssertionError(
            f"Validation def _repo_path failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
