"""
agent/replay.py: feed real labeled ticket text through the agent's
classification step, without a compiled graph or a human in the loop.

Why this exists: the only real dependency for exercising classification is a
running model_service instance (real inference compute, not LLM tokens),
draft_node/dispatch_node/escalation_node are plain string/object
construction, never reached here at all. This module lets you replay sampled
rows from the same corpora used for model HPO (src/schema/data_models_transformers.py::TFIDFDataset
- same loader src/hpo/hpo_stage_tfidf.py's TfidfHPOStage/TF3Stage/TF4Stage use)
through clarification_node -> classification_node directly, bypassing the
compiled graph's checkpointer, interrupt_before=["self_help_review",
"human_review"] pauses, and enrichment_node/draft_node (which would
otherwise also require a knowledge service running): this is a
classification-only check, not a full dispatch replay.

Since the LLM summarisation boundary wired an LLM client in,
clarification_node/classification_node are async, and (if cfg.llm.provider is
set) clarification_node's DISTILLATION_STRATEGY/CLARIFICATION_STRATEGY
default to their LLM-backed variants: replay_classification is therefore
also async now. tests/agent/test_graph_replay.py explicitly monkeypatches
those two module constants back to "raw_append"/"templated" for its own run,
preserving this module's zero-network, zero-token guarantee regardless of
what's configured globally.

Shared by two consumers:
  tests/agent/test_graph_replay.py: pytest regression test against the
    offline tiny-model fixture (tests/model_service/conftest.py's
    tiny_byt5_dir): a wiring/shape check, zero network, zero tokens.
  eda/agent_replay.py: a marimo notebook for manually validating a real
    deployed model's predictions against sampled data, once one is chosen.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import cast

from agent.nodes import clarification_node, classification_node
from agent.state import AgentState
from src.config.model import CORPUS_HEAD_MAP
from src.schema.app import ConversationTurn, HeadPrediction
from src.schema.data_models_tfidf import TFIDFDataset
from utils.logging_setup import load_all_vocabs
from utils.paths import CLEANED_DATA


@dataclass(frozen=True)
class ReplayRow:
    """One sampled split row: its ticket text and the gold label string of the sampled head."""

    text: str
    true_label: str


def sample_corpus_rows(
    corpus: str,
    head: str,
    n: int,
    seed: int = 0,
    split: str = "test",
) -> list[ReplayRow]:
    """Sample n rows for `head` from `corpus`'s `split`, decoded to the same
    label strings model_service's own _decode_head would produce (so
    replay_classification's output can be compared string-to-string, not
    id-to-id: the deployed model's own vocab is the correct decode source
    for a real check, but the training corpus's vocab is the same file and a
    reasonable stand-in for sampling/sanity purposes here)."""
    ds = TFIDFDataset.load(corpus=corpus, split=split)
    if not ds.is_trainable(head):
        raise ValueError(
            f"Head {head!r} is not trainable for corpus {corpus!r} (see TFIDFDataset.is_trainable)"
        )

    idx, labels = ds.valid_indices(head)
    if len(idx) == 0:
        raise ValueError(f"No valid rows for head {head!r} in corpus {corpus!r} split {split!r}")

    vocab = load_all_vocabs(CLEANED_DATA / corpus)
    head_vocab = vocab.get(CORPUS_HEAD_MAP.get(head, head), {})

    rng = random.Random(seed)
    sample_size = min(n, len(idx))
    sampled = rng.sample(list(range(len(idx))), sample_size)

    return [
        ReplayRow(
            text=ds.texts[idx[i]],
            true_label=head_vocab.get(int(labels[i]), str(int(labels[i]))),
        )
        for i in sampled
    ]


async def replay_classification(text: str) -> dict[str, HeadPrediction]:
    """Run `text` through clarification_node -> classification_node directly
    (no compiled graph) and return the resulting predictions dict: exactly
    what agent/state.py::AgentState["predictions"] would hold after one turn."""
    state: dict = {
        "chat_log": [
            ConversationTurn(
                timestamp=datetime.now(timezone.utc).isoformat(),
                speaker="user",
                message=text,
            )
        ],
        "problem_description": "",
        "turn_count": 0,
    }
    state.update(await clarification_node(cast(AgentState, state)))
    state.update(await classification_node(cast(AgentState, state)))
    return state["predictions"]
