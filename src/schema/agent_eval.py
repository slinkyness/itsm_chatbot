"""
src/schema/agent_eval.py
──────────────────────────
Scenario/instruction-variant contract for the KPI evaluation harness
(src/evaluation/agent_kpi.py, `scripts/build_eval_data.py scenarios`): the scenario
set and the harness that drives it.

AgentScenario is a Pydantic model, not a plain dataclass, following the same
JSONL-round-trip convention src/schema/feedback.py::FeedbackEvent and
src/schema/timing.py::TimingEvent already use (model_dump_json()/
model_validate_json() per line): `scripts/build_eval_data.py scenarios` writes
one of these per line to data/agent_eval/scenarios.jsonl.

Gold labels come from data/cleaned/<corpus>/test.parquet: the SAME
test-split parquet TFIDFDataset.load(..., split="test") reads (see
agent/replay.py::sample_corpus_rows, which this module's generator reuses
the decoding approach of), never the train split.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from src.schema.chat import PAIR_SEPARATOR

# The targets KPI 3 scores and the assistant asks about: multi_lang's full head set.
KPI_HEADS = ("type", "priority", "queue")
# The same per corpus. linux_bugs' derived `flattened` head restates l1 and l2 and is not a
# target of the assistant (agent/routing.py drops it), so it is not scored.
_KPI_HEADS_BY_CORPUS: dict[str, tuple[str, ...]] = {
    "multi_lang": KPI_HEADS,
    "linux_bugs": ("priority", "l1", "l2"),
}
# What a ticket is routed by, which stratifies the scenario sample and breaks the KPI summary
# down: (name, the targets whose gold labels make it). The queue; on linux_bugs the pair of
# product and component, the routing target (src/schema/chat.py::ROUTING_TARGET).
_KPI_GROUP_BY_CORPUS: dict[str, tuple[str, tuple[str, ...]]] = {
    "multi_lang": ("queue", ("queue",)),
    "linux_bugs": ("pair", ("l1", "l2")),
}


def kpi_heads(corpus: str) -> tuple[str, ...]:
    """The targets the assistant asks about and KPI 3 scores on `corpus`, in report order.
    Raises ValueError for a corpus the harness does not support."""
    if corpus not in _KPI_HEADS_BY_CORPUS:
        raise ValueError(f"the KPI harness supports {sorted(_KPI_HEADS_BY_CORPUS)}, got {corpus!r}")
    return _KPI_HEADS_BY_CORPUS[corpus]


def kpi_group_head(corpus: str) -> str:
    """The name of what `corpus`'s tickets are routed by, which stratifies its scenarios and
    breaks its KPI summary down ("queue"; "pair" on linux_bugs). Raises ValueError like
    kpi_heads."""
    kpi_heads(corpus)
    return _KPI_GROUP_BY_CORPUS[corpus][0]


def kpi_group_heads(corpus: str) -> tuple[str, ...]:
    """The targets whose gold labels make kpi_group_head(corpus): ("queue",); ("l1", "l2") on
    linux_bugs. Raises ValueError like kpi_heads."""
    kpi_heads(corpus)
    return _KPI_GROUP_BY_CORPUS[corpus][1]


def kpi_group_label(corpus: str, labels: dict[str, str]) -> str:
    """The group value of one ticket from its per-target labels: the queue; on linux_bugs
    "product > component". A missing target reads as an empty string."""
    return PAIR_SEPARATOR.join(labels.get(h, "") for h in kpi_group_heads(corpus))


class InstructionVariant(str, Enum):
    """A scripted user persona controlling how much of a scenario's ticket
    text is released per turn, see
    src/evaluation/agent_simulated_user.py::SimulatedUser, which applies one of
    these to an AgentScenario's `text` to produce the deterministic sequence
    of user messages for one run.

    COMPLETE: the full ticket text in turn 1 (today's implicit behavior).
    TERSE: a short opening line, with the remainder released only when the
      agent asks a clarifying question.
    DRIP: the text released across up to 3 turns, one chunk per clarifying
      question.

    Deviation from the scenario set's original
    "subject line only" / "3 turns" framing: data/cleaned/<corpus>/
    test.parquet's `full` column is the already-joined subject+body text,
    the ETL pipeline does not preserve a separate subject column through to
    the cleaned split (src/config/etl.py's BODY_SUBJECT_SEPARATOR marker is
    consumed before this stage). TERSE/DRIP therefore chunk `full` by
    sentence boundary instead of a true subject/body split, see
    SimulatedUser's docstring for the exact chunking rule.
    """

    COMPLETE = "complete"
    TERSE = "terse"
    DRIP = "drip"


class AgentScenario(BaseModel):
    """One sampled ticket from a corpus's test split, with its gold labels
    decoded to the same label strings agent/state.py's `predictions` dict
    holds (HeadPrediction.label), so src/evaluation/agent_kpi.py can diff
    predicted vs. gold directly, string-to-string."""

    scenario_id: (
        str  # stable id, e.g. f"{corpus}-{row_index}" - used as the harness's thread_id seed
    )
    corpus: str  # "multi_lang" or "linux_bugs" (kpi_heads lists each one's targets)
    language: str  # ISO-639-1 code (en/de/es/fr/pt), decoded from language_encoded
    text: str  # full ticket text (data/cleaned/<corpus>/test.parquet's "full" column)
    gold: dict[str, str] = Field(
        description="Per-head gold label, keyed by abstract head name (kpi_heads(corpus): "
        "type/priority/queue, or priority/l1/l2 on linux_bugs), "
        "decoded via the corpus's own *_vocab.json files -- the same decode source "
        "agent/replay.py::sample_corpus_rows uses."
    )
