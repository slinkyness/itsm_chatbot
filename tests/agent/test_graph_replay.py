"""
Classification-only replay smoke test: feeds real multi_lang ticket text
(sampled via agent/replay.py::sample_corpus_rows) through
clarification_node -> classification_node against the offline tiny ByT5
fixture (tests/agent/conftest.py::model_service_app), with zero network
access and zero LLM tokens: each test explicitly monkeypatches
agent.settings.DISTILLATION_STRATEGY/CLARIFICATION_STRATEGY back to
"raw_append"/"templated" so this holds regardless of whatever cfg.llm.provider
resolves those module-load-time defaults to globally (see agent/replay.py's
own module docstring).

This is a wiring/shape check, not an accuracy check: the tiny fixture model
is randomly initialized, so its predictions are meaningless. It exists to
catch "the plumbing broke" (contract mismatch, corpus/head-set drift,
undefined _base bugs like the one this whole pass started from), not "the
model is wrong": real accuracy is what src/hpo/hpo_stage_*.py's
TF4Stage/SH4Stage/UH4Stage already measure on the held-out test split.
"""

import pytest


import agent.settings as settings
from agent.replay import replay_classification, sample_corpus_rows
from tests.conftest import checked
from utils.paths import CLEANED_DATA

_MULTI_LANG_TEST_PARQUET = CLEANED_DATA / "multi_lang" / "test.parquet"


async def test_replay_classification_handles_adversarial_text(patched_predict_ticket, monkeypatch):
    """replay_classification's only input is raw chat text -- no corpus load
    needed, so unlike the shape test above this doesn't require the
    gitignored real data and always runs. Null bytes, control chars, and an
    oversized string must flow through clarification_node ->
    classification_node without crashing the plumbing (the tiny fixture
    model's predictions are meaningless -- this only checks it doesn't blow
    up and still returns the full head set)."""
    # Preserve this module's zero-network, zero-token guarantee regardless of
    # what agent/settings.py's module-load-time defaults resolved to globally,
    # see agent/replay.py's own module docstring.
    monkeypatch.setattr(settings, "DISTILLATION_STRATEGY", "raw_append")
    monkeypatch.setattr(settings, "CLARIFICATION_STRATEGY", "templated")

    violations: list[str] = []
    cases = {
        "null_byte": "vpn broken\x00after null byte",
        "control_chars": "".join(chr(c) for c in range(0x01, 0x09)) + "control chars",
        "oversized_payload": "cannot connect " * 50_000,  # ~750KB oversized payload
    }

    for case, adversarial_text in cases.items():
        with checked(violations, case):
            predictions = await replay_classification(adversarial_text)
            keys = set(predictions.keys())
            if keys != {"type", "priority", "queue"}:
                violations.append(f"{case}: expected keys {{'type', 'priority', 'queue'}}, got {keys!r}")
            for head, pred in predictions.items():
                if not isinstance(pred.class_id, int):
                    violations.append(
                        f"{case}: {head} class_id must be an int, got {type(pred.class_id).__name__}"
                    )

    if violations:
        raise AssertionError(
            f"Validation def replay_classification failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.skipif(
    not _MULTI_LANG_TEST_PARQUET.exists(),
    reason="data/cleaned/ is gitignored (real training data) — not present in this checkout",
)
async def test_replay_classification_shape(patched_predict_ticket, monkeypatch):
    monkeypatch.setattr(settings, "DISTILLATION_STRATEGY", "raw_append")
    monkeypatch.setattr(settings, "CLARIFICATION_STRATEGY", "templated")

    violations: list[str] = []
    rows = sample_corpus_rows(corpus="multi_lang", head="type", n=3, seed=0)
    with checked(violations, "rows_sampled"):
        if not rows:
            violations.append("rows_sampled: expected at least one sampled row to replay")

    for i, row in enumerate(rows):
        case = f"row_{i}"
        with checked(violations, case):
            predictions = await replay_classification(row.text)

            keys = set(predictions.keys())
            if keys != {"type", "priority", "queue"}:
                violations.append(f"{case}: expected keys {{'type', 'priority', 'queue'}}, got {keys!r}")
            for head, pred in predictions.items():
                if not pred.label:
                    violations.append(f"{case}: {head} prediction must carry a non-empty label")
                if not isinstance(pred.class_id, int):
                    violations.append(
                        f"{case}: {head} class_id must be an int, got {type(pred.class_id).__name__}"
                    )

    if violations:
        raise AssertionError(
            f"Validation def replay_classification failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
