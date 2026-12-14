"""
agent/answers.py
─────────────────
Reads a customer's reply to the closed questions classification_node asks
(agent/questions.py::closed_questions): one question per prediction target the
classifier was not sure of, each offering the classifier's most probable
labels as options.

A reply is read into three things (Reading, below):

  labels   target -> the option the customer chose. Used as the label itself:
           the classifier is not asked again about a target the customer has
           settled.
  unclear  targets the reply leaves open: the customer did not know, or
           answered something else.
  detail   what the reply adds to the description of the problem, in the
           customer's own words ("" when it only chooses options or says "I
           don't know"). Only this part is merged into the classified text.

Three readers produce a Reading; cfg.agent.answer_readers gives their order
(config.yaml's agent: block), and the first one that is configured and
answers decides:

  "llm"         the language model of config.yaml's llm: block, asked for a
                small JSON object.
  "system_one"  a typed decision model (config.yaml's system_one: block): one
                choice question per target, whose options are "cannot tell"
                and the offered labels, asked twice with the labels in
                opposite orders, and one yes/no question for `detail`.
                Decides only in mode "decide"; in mode "observe" its answer
                is recorded and the next reader decides.
  "match"       no model: an option counts as chosen when the reply contains
                its text and no other option of the same target.

Whenever System One is configured its answer is recorded next to what the
other readers read (agent/system_one.py::REPLY, system_one_events.jsonl), so
the readers can be compared on the same replies whichever of them decided.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from agent.system_one import (
    REPLY,
    REPLY_CANNOT_TELL,
    REPLY_DETAIL,
    is_deciding,
    is_observing,
    system_one_evaluate,
)
from agent import prompts, settings
from src.config.app import cfg
from src.schema.chat import PAIR_SEPARATOR
from src.schema.system_one import ChoiceAnswer, NoulAnswer

_logger = logging.getLogger("agent")

# The option System One may choose when the reply settles nothing.
CANNOT_TELL = REPLY_CANNOT_TELL

# Replies that say the customer cannot answer, in the languages of the
# helpdesk corpus. The model-backed readers do not need this list; "match"
# has nothing else to go on.
_NON_ANSWERS = re.compile(
    r"^\W*("
    r"i\s+(do\s*n[o']?t|don'?t)\s+know|no\s+idea|not\s+sure|i'?m\s+not\s+sure|unsure|"
    r"(das\s+)?(ich\s+)?wei(ß|ss)\s+(ich\s+)?(es\s+)?nicht|keine\s+ahnung|"
    r"no\s+(lo\s+)?s[eé]|ni\s+idea|"
    r"je\s+ne\s+sais\s+pas|aucune\s+id[eé]e|"
    r"n[aã]o\s+sei|sem\s+ideia"
    r")\W*$",
    re.IGNORECASE,
)


def is_non_answer(message: str) -> bool:
    """True for a message that only says the customer cannot answer."""
    return _NON_ANSWERS.match(message) is not None


_WORD = re.compile(r"\w+")


def only_stated(text: str, source: str) -> bool:
    """True when every word of `text` occurs in `source` (case-insensitive): a
    model's rendering of the customer's message that adds no word of its own.
    A translation ("I don't know" for "Je ne sais pas"), a paraphrase or an
    inferred detail fails it; dropping greetings and sign-offs passes."""
    said = {w.casefold() for w in _WORD.findall(source)}
    return all(w.casefold() in said for w in _WORD.findall(text))


@dataclass(frozen=True)
class Reading:
    """One reader's interpretation of a customer reply to closed questions.

    Attributes:
        labels: {target head: chosen option label}, only options that were offered.
        unclear: Asked targets the reply did not settle.
        detail: Problem description the reply added beyond the choice ("" if none).
        reader: Which reader produced it: "system_one" | "llm" | "match".
    """

    labels: dict[str, str] = field(default_factory=dict)
    unclear: tuple[str, ...] = ()
    detail: str = ""
    reader: str = "match"

    def as_record(self) -> dict[str, Any]:
        """Log form: labels, unclear, and whether detail was found (never its text)."""
        return {"labels": dict(self.labels), "unclear": list(self.unclear), "detail": bool(self.detail)}


def _reading(labels: Mapping[str, str], options: Mapping[str, list[str]], detail: str, reader: str) -> Reading:
    """A Reading over exactly the asked targets: a label that is not one of a
    target's offered options is dropped, whatever produced it."""
    kept = {h: label for h, label in labels.items() if label in options.get(h, [])}
    return Reading(
        labels=kept,
        unclear=tuple(h for h in options if h not in kept),
        detail=detail.strip(),
        reader=reader,
    )


# ── "match": no model ─────────────────────────────────────────────────────────


def _mentions(reply: str, option: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(option)}(?!\w)", reply, re.IGNORECASE) is not None


def read_by_match(reply: str, options: Mapping[str, list[str]]) -> Reading:
    """An option is chosen when the reply contains its text and no other
    option of the same target. A reply that chose nothing and is not a plain
    "I don't know" is kept as detail, since it may describe the problem."""
    labels: dict[str, str] = {}
    for head, offered in options.items():
        hits = [o for o in offered if _mentions(reply, o)]
        # A routing pair ("Drivers > USB", agent/questions.py::closed_questions) is
        # usually answered with one of its parts: the component first, since
        # the offered pairs often share their area.
        for part in (-1, 0):
            if hits:
                break
            hits = [
                o
                for o in offered
                if PAIR_SEPARATOR in o and _mentions(reply, o.split(PAIR_SEPARATOR)[part])
            ]
        # "Support" inside "IT Support" inside a longer option: keep the longest.
        hits = [o for o in hits if not any(o != p and o.lower() in p.lower() for p in hits)]
        if len(hits) == 1:
            labels[head] = hits[0]
    words = len(reply.split())
    detail = "" if labels or _NON_ANSWERS.match(reply) or words < settings.MIN_DETAIL_WORDS else reply
    return _reading(labels, options, detail, "match")


# ── "llm" ─────────────────────────────────────────────────────────────────────


def _first_json_object(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply reader's output")
    return json.loads(text[start : end + 1])


async def read_by_llm(
    reply: str, options: Mapping[str, list[str]], questions: Mapping[str, str]
) -> Reading:
    """The "llm" reader: the configured LLM (settings.llm_client, cfg.llm) reads `reply` against the closed
    questions. `options` maps each asked target head to its offered labels, `questions` maps it to
    the question text (the head name when absent). The model answers one JSON object
    {"answers": {head: label or null}, "new_detail": str}; a label that was not offered is dropped
    and a null leaves the target unclear (_reading). Raises ValueError when the output holds no
    JSON object, or the client's own error; read_reply then skips this reader."""
    asked = "\n".join(
        prompts.REPLY_QUESTION_LINE.format(
            head=head, question=questions.get(head, head), options=json.dumps(offered, ensure_ascii=False)
        )
        for head, offered in options.items()
    )
    raw = await settings.llm_client.complete(
        system=prompts.REPLY_SYSTEM,
        user=prompts.REPLY_USER.format(asked=asked, reply=reply),
        max_tokens=settings.REPLY_MAX_TOKENS,
    )
    parsed = _first_json_object(raw)
    answers = parsed.get("answers") or {}
    labels = {h: v for h, v in answers.items() if isinstance(v, str)}
    detail = parsed.get("new_detail") or ""
    detail = detail if isinstance(detail, str) else ""
    # The detail joins the classified text, so it must be the customer's own:
    # one with a word the reply does not contain, or a bare "I don't know",
    # gives way to what the match reader keeps of the reply.
    if detail and (is_non_answer(detail) or not only_stated(detail, reply)):
        detail = read_by_match(reply, options).detail
    return _reading(labels, options, detail, "llm")


# ── "system_one" ──────────────────────────────────────────────────────────────


def label_from_choice(answer: Any) -> Optional[str]:
    """The label a System One choice answer settles on, or None: "cannot tell",
    or a label below settings.MIN_ANSWER_PROBABILITY."""
    if not isinstance(answer, ChoiceAnswer) or answer.choice == CANNOT_TELL:
        return None
    probability = answer.probabilities.get(answer.choice, answer.confidence or 0.0)
    return answer.choice if probability >= settings.MIN_ANSWER_PROBABILITY else None


async def _ask_system_one(battery: Any, **kwargs: Any) -> Any:
    """system_one_evaluate, repeated once after a failure (None while System
    One is on means the call failed and was recorded as such)."""
    response = await system_one_evaluate(battery, **kwargs)
    if response is None and is_observing():
        await asyncio.sleep(settings.ANSWER_RETRY_PAUSE_SECONDS)
        response = await system_one_evaluate(battery, **kwargs)
    return response


async def read_by_system_one(
    reply: str,
    options: Mapping[str, list[str]],
    questions: Mapping[str, str],
    graph_state: Mapping[str, Any],
    other_readings: Mapping[str, Reading],
) -> Optional[Reading]:
    """One target per request, asked twice with the labels in opposite orders;
    a label counts only when both orders return it (agent/system_one.py::REPLY
    says why). Returns None when System One is off or a call failed twice
    - the next reader then decides. Every call is recorded next to what the
    other readers read."""
    recorded = {name: r.as_record() for name, r in other_readings.items()}
    labels: dict[str, str] = {}
    for head, offered in options.items():
        if len(offered) < 2:
            continue
        votes: list[Optional[str]] = []
        for order in (list(offered), list(reversed(offered))):
            response = await _ask_system_one(
                REPLY,
                node="clarification",
                graph_state=graph_state,
                rule_outcome={"target": head, "order": order, **recorded},
                reply=reply,
                question=questions.get(head, head),
                offered=order,
            )
            if response is None:
                return None
            votes.append(label_from_choice(response.answers.get("choice")))
        if votes[0] is not None and votes[0] == votes[1]:
            labels[head] = votes[0]

    response = await _ask_system_one(
        REPLY_DETAIL,
        node="clarification",
        graph_state=graph_state,
        rule_outcome=recorded,
        reply=reply,
        questions=[questions.get(head, head) for head in options],
        options=options,
    )
    if response is None:
        return None
    adds = response.answers.get("adds_detail")
    detail = reply if isinstance(adds, NoulAnswer) and adds.noul >= settings.MIN_ANSWER_PROBABILITY else ""
    return _reading(labels, options, detail, "system_one")


# ── Entry point ───────────────────────────────────────────────────────────────


async def read_reply(
    reply: str,
    options: Mapping[str, list[str]],
    questions: Mapping[str, str],
    graph_state: Mapping[str, Any],
) -> Reading:
    """Read `reply` against the options offered per asked target. Never
    raises: a reader that fails is skipped, and "match" cannot fail."""
    readings: dict[str, Reading] = {"match": read_by_match(reply, options)}

    if cfg.llm.provider and "llm" in cfg.agent.answer_readers:
        try:
            readings["llm"] = await read_by_llm(reply, options, questions)
        except Exception as exc:  # noqa: BLE001 -- a reader that fails is skipped
            _logger.warning("LLM reply reader failed (%s) — next reader decides", exc)

    # Asked whenever System One is on, and recorded next to what the other
    # readers read; it decides only in mode "decide".
    if is_observing():
        system_one = await read_by_system_one(reply, options, questions, graph_state, readings)
        if system_one is not None and is_deciding() and "system_one" in cfg.agent.answer_readers:
            readings["system_one"] = system_one

    for name in cfg.agent.answer_readers:
        if name in readings:
            return readings[name]
    return readings["match"]


def describe(reading: Optional[Reading]) -> str:
    """One line for logs."""
    if reading is None:
        return "no reading"
    return f"{reading.reader}: labels={reading.labels} unclear={list(reading.unclear)} detail={bool(reading.detail)}"
