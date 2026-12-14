"""
agent/routing.py
─────────────────
The (l1, l2) routing pair, checked against Squid's routing table, and the labels a ticket
finally carries.

l1 (product) and l2 (component) are predicted by two heads, so their argmax pair can be a
combination the support organisation does not route at all. Neither head is assumed to be the
wrong one: every pair of their most probable labels is scored by p(l1) * p(l2), the pairs
Squid's routing table does not list are dropped, and the best remaining pair is the routing
prediction. For a cascade l2 head (conditioned_on), p(l2) is conditioned on the argmax l1, so
the product is an approximation for the other l1 candidates.

The pair is "open" (asked about) when no candidate pair is valid or the best valid pair scores
below the l2 cost-rule threshold (agent/state.py::confidence_threshold). Squid unreachable: the argmax labels are kept,
a warning is logged, and nothing waits on it.

An open pair is asked as one of two targets (the routing dialogue, src/schema/chat.py): when
the product is settled (the customer chose it, or l1 clears its threshold) and the table lists components under it, COMPONENT_TARGET names the product and
offers its most likely valid components, plus DIFFERENT_PRODUCT when the product was the
classifier's own; otherwise PRODUCT_TARGET offers the most likely products that have valid
pairs. DIFFERENT_PRODUCT excludes that product and reopens the product; a chosen product
reopens the component question. The questions themselves are worded in agent/questions.py.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any

import httpx

from agent import settings
from agent.answers import label_from_choice
from agent.state import AgentState, confidence_threshold
from agent.system_one import ROUTING_PAIR, is_deciding, is_observing, system_one_evaluate
from src.config.app import cfg
from src.schema.app import HeadPrediction, PredictResponse
from src.schema.chat import (
    COMPONENT_TARGET,
    DIFFERENT_PRODUCT,
    NONE_OF_THESE,
    PAIR_SEPARATOR,
    PRODUCT_TARGET,
    ROUTING_TARGET,
    ROUTING_TARGETS,
)

_logger = logging.getLogger("agent")

# Routing rows per conversation: session_id -> l1 -> {l2: routing row}. The table changes
# rarely and a conversation is classified several times, so each l1 value is fetched once per
# conversation; the oldest conversations are dropped beyond settings.ROUTING_CACHE_SESSIONS.
_ROUTING_CACHE: OrderedDict[str, dict[str, dict[str, dict]]] = OrderedDict()
_ROUTING_ERRORS = (httpx.HTTPError, ValueError, KeyError)


def routing_pair_label(l1: str, l2: str) -> str:
    """One option label for an (l1, l2) routing pair, joined by PAIR_SEPARATOR."""
    return f"{l1}{PAIR_SEPARATOR}{l2}"


def split_routing_pair(label: str) -> dict[str, str]:
    """Inverse of routing_pair_label: {"l1": ..., "l2": ...} ("" for a missing part)."""
    l1, _, l2 = label.partition(PAIR_SEPARATOR)
    return {"l1": l1, "l2": l2}


def touches_open_pair(head: str, open_heads: list[str]) -> bool:
    """True for l1 or l2 while a routing target is still open."""
    return head in settings.PAIR_HEADS and any(t in open_heads for t in ROUTING_TARGETS)


def without_derived_heads(response: PredictResponse) -> PredictResponse:
    """The response without derived heads (unchanged when it has none). A derived head (the
    bug-report corpus's `flattened` product-and-component pair) restates l1 and l2, which are
    decided through the routing check, so it is neither a target nor a label of the ticket."""
    if not any(head in response.predictions for head in settings.DERIVED_HEADS):
        return response
    kept = {h: pred for h, pred in response.predictions.items() if h not in settings.DERIVED_HEADS}
    return response.model_copy(update={"predictions": kept})


# ── The customer's answers ────────────────────────────────────────────────────


def _decided_by_customer(state: AgentState, label: str) -> dict:
    return {
        **(state.get("routing") or {}),
        "status": "valid",
        "labels": split_routing_pair(label),
        "decided_by": "customer",
    }


def apply_routing_answers(
    state: AgentState,
    confirmed: dict[str, str],
    unconfirmed: list[str],
    asked_heads: list[str],
    excluded: list[str],
) -> dict | None:
    """Turn the routing targets among the customer's `confirmed` answers into l1/l2 labels, in
    place: a chosen pair or component settles both; DIFFERENT_PRODUCT excludes the named product
    and reopens the component question; a chosen product settles l1 and reopens the component
    question; NONE_OF_THESE leaves the product unconfirmed. Returns the updated routing record
    when the customer settled the pair, else None."""
    routing_update = None
    chosen_pair = confirmed.pop(ROUTING_TARGET, None)
    if chosen_pair:
        confirmed.update(split_routing_pair(chosen_pair))
        routing_update = _decided_by_customer(state, chosen_pair)
    component = confirmed.pop(COMPONENT_TARGET, None)
    if component == DIFFERENT_PRODUCT:
        named = (state.get("routing") or {}).get("question_product")
        if named and named not in excluded:
            excluded.append(named)
        asked_heads[:] = [h for h in asked_heads if h != COMPONENT_TARGET]
    elif component:
        confirmed.update(split_routing_pair(component))
        routing_update = _decided_by_customer(state, component)
    product = confirmed.pop(PRODUCT_TARGET, None)
    if product == NONE_OF_THESE:
        if PRODUCT_TARGET not in unconfirmed:
            unconfirmed.append(PRODUCT_TARGET)
    elif product:
        confirmed["l1"] = product
        asked_heads[:] = [h for h in asked_heads if h != COMPONENT_TARGET]
    return routing_update


# ── The check ─────────────────────────────────────────────────────────────────


async def _routing_rows(session_id: str, l1_values: list[str]) -> dict[tuple[str, str], dict]:
    """(l1, l2) -> routing row for every valid pair under `l1_values`, fetching only the values
    this conversation has not fetched yet, in one call."""
    known = _ROUTING_CACHE.setdefault(session_id, {})
    _ROUTING_CACHE.move_to_end(session_id)
    while len(_ROUTING_CACHE) > settings.ROUTING_CACHE_SESSIONS:
        _ROUTING_CACHE.popitem(last=False)
    missing = [value for value in l1_values if value not in known]
    if missing:
        fetched = await settings.squid_client.routing_pairs(missing)
        for value in missing:
            known[value] = {}
        for (l1, l2), row in fetched.items():
            known.setdefault(l1, {})[l2] = row
    return {(l1, l2): row for l1 in l1_values for l2, row in known.get(l1, {}).items()}


def _scored_labels(pred: HeadPrediction, settled: str | None) -> list[tuple[str, float]]:
    if settled:
        return [(settled, 1.0)]
    if pred.candidates:
        return [(c.label, c.prob) for c in pred.candidates]
    return [(pred.label, pred.confidence or 0.0)]


async def check_routing(
    state: AgentState, response: PredictResponse, confirmed: dict[str, str]
) -> dict | None:
    """The routing record (AgentState.routing) for this prediction, or None when there is
    nothing to check (no l1/l2, no routing table configured, or a pair the customer chose that
    the table lists)."""
    predictions = response.predictions
    if not cfg.squid.routing_config_name or any(h not in predictions for h in settings.PAIR_HEADS):
        return None
    session_id = state.get("session_id") or settings.UNKNOWN_SESSION
    ask_component = False
    if "l1" in confirmed and "l2" in confirmed:
        # Both chosen by the customer: kept when the table lists the pair; otherwise the
        # component is asked again under the chosen product.
        try:
            rows = await _routing_rows(session_id, [confirmed["l1"]])
        except _ROUTING_ERRORS:
            return None
        if (confirmed["l1"], confirmed["l2"]) in rows:
            return None
        confirmed = {head: label for head, label in confirmed.items() if head != "l2"}
        ask_component = True
    excluded = set(state.get("routing_excluded") or [])
    l1_scores = [
        (label, p)
        for label, p in _scored_labels(predictions["l1"], confirmed.get("l1"))
        if label not in excluded or label == confirmed.get("l1")
    ]
    l2_scores = dict(_scored_labels(predictions["l2"], confirmed.get("l2")))
    argmax = {head: confirmed.get(head, predictions[head].label) for head in settings.PAIR_HEADS}
    record: dict[str, Any] = {
        "status": "open",
        "labels": {},
        "argmax": argmax,
        "changed": False,
        "decided_by": None,
        "valid_pairs": [],
        "error": None,
    }
    try:
        rows = await _routing_rows(session_id, [label for label, _ in l1_scores])
    except _ROUTING_ERRORS as exc:
        _logger.warning("Squid routing check failed (%s) — keeping the model's l1/l2", exc)
        return {**record, "status": "unavailable", "error": str(exc)}

    l1_prob = dict(l1_scores)
    # Pairs whose l2 is not among the l2 candidates score 0: they stay as options for the case
    # where no candidate pair is valid at all.
    pairs: list[dict[str, Any]] = [
        {
            "l1": l1,
            "l2": l2,
            "assignment_group": row.get("assignment_group"),
            "sys_id": row.get("sys_id"),
            "name": row.get("name"),
            "score": l1_prob[l1] * l2_scores.get(l2, 0.0),
        }
        for (l1, l2), row in rows.items()
    ]
    pairs.sort(key=lambda pair: -pair["score"])
    record["valid_pairs"] = pairs[: settings.ROUTING_KEPT_PAIRS]
    scored = [pair for pair in pairs if pair["score"] > 0]
    if not scored:
        return record
    # The best valid pair is the routing prediction whether or not it is also asked about: it
    # is what the ticket carries if the customer cannot say. A pair that replaces an invalid
    # argmax pair contains at least one label that is not its head's top label (p <= 0.5), so
    # with the l2 threshold above 0.5 such a pair is always asked about, never settled by score.
    best = scored[0]
    labels = {"l1": best["l1"], "l2": best["l2"]}
    # A pair the customer chose that the table does not list is never replaced by score alone.
    settled = best["score"] >= confidence_threshold("l2") and not ask_component
    return {
        **record,
        "status": "valid" if settled else "open",
        "labels": labels,
        "changed": labels != argmax,
        "decided_by": "score",
    }


def routing_options(routing: dict) -> list[str]:
    """The best valid pairs as option labels, as many as a closed question offers."""
    return [
        routing_pair_label(pair["l1"], pair["l2"])
        for pair in (routing.get("valid_pairs") or [])[: cfg.agent.question_options]
    ]


async def routing_tie_break(state: AgentState, description: str, routing: dict) -> dict:
    """System One's ROUTING_PAIR battery over the pairs the closed question would offer, asked
    twice with the pairs in opposite orders. In mode "decide" a pair both orders return settles
    the routing without asking the customer; in mode "observe" the answers are only recorded."""
    offered = routing_options(routing)
    if len(offered) < 2 or not is_observing():
        return routing
    votes: list[str | None] = []
    for order in (offered, list(reversed(offered))):
        response = await system_one_evaluate(
            ROUTING_PAIR,
            node="classification",
            graph_state=state,
            rule_outcome={"order": order, "argmax": routing["argmax"], "by_score": routing["labels"]},
            problem_description=description,
            offered=order,
        )
        if response is None:
            return routing
        votes.append(label_from_choice(response.answers.get("choice")))
    chosen = votes[0]
    if not (is_deciding() and chosen is not None and chosen == votes[1] and chosen in offered):
        return routing
    labels = split_routing_pair(chosen)
    return {
        **routing,
        "status": "valid",
        "labels": labels,
        "changed": labels != routing["argmax"],
        "decided_by": "system_one",
    }


def _settled_product(
    response: PredictResponse, confirmed: dict[str, str], excluded: list[str]
) -> tuple[str | None, bool]:
    """(product, chosen by the customer) when l1 is settled, else (None, False): the customer's
    choice, or the classifier's l1 when it clears its threshold and has not been excluded by the customer."""
    if confirmed.get("l1") and confirmed["l1"] not in excluded:
        return confirmed["l1"], True
    pred = response.predictions.get("l1")
    if pred is None or pred.label in excluded or pred.confidence is None:
        return None, False
    if pred.confidence < confidence_threshold("l1"):
        return None, False
    return pred.label, False


def routing_question(
    state: AgentState, routing: dict, response: PredictResponse, confirmed: dict[str, str]
) -> dict:
    """The open routing record with the target to ask: COMPONENT_TARGET under a settled product
    that has valid pairs (the record's labels become the best scored pair under it),
    PRODUCT_TARGET otherwise."""
    excluded = list(state.get("routing_excluded") or [])
    product, by_customer = _settled_product(response, confirmed, excluded)
    under = [pair for pair in routing.get("valid_pairs") or [] if product and pair["l1"] == product]
    if not under:
        return {**routing, "target": PRODUCT_TARGET, "question_product": None,
                "product_by_customer": False, "excluded": excluded}
    record = {**routing, "target": COMPONENT_TARGET, "question_product": product,
              "product_by_customer": by_customer, "excluded": excluded}
    scored = [pair for pair in under if pair["score"] > 0]
    if scored:
        record["labels"] = {"l1": scored[0]["l1"], "l2": scored[0]["l2"]}
        record["changed"] = record["labels"] != routing.get("argmax")
    return record


# ── The ticket's labels ───────────────────────────────────────────────────────


def final_labels(state: AgentState) -> dict[str, str]:
    """target -> the label the ticket carries: the option the customer chose where there is
    one, then the valid routing pair for l1/l2, the classifier's prediction otherwise."""
    predictions = state.get("predictions") or {}
    labels = {head: pred.label for head, pred in predictions.items()}
    labels.update((state.get("routing") or {}).get("labels") or {})
    labels.update(state.get("confirmed_labels") or {})
    return labels


def _routing_row(state: AgentState) -> dict | None:
    """Squid's routing row for the ticket's final (l1, l2), or None when the pair was not
    checked or is not in the table."""
    labels = final_labels(state)
    for pair in (state.get("routing") or {}).get("valid_pairs") or []:
        if (pair["l1"], pair["l2"]) == (labels.get("l1"), labels.get("l2")):
            return pair
    return None


def assignment_group(state: AgentState) -> str | None:
    """The assignment group Squid routes the ticket's final (l1, l2) to."""
    return ((_routing_row(state) or {}).get("assignment_group")) or None


def causing_ci(state: AgentState) -> str | None:
    """The causing configuration item (contract field `causing_ci`, "the name or sys-id of the
    underlying causing configuration item"): the sys_id of Squid's routing row for the ticket's
    final (l1, l2), or the row's name when it has no sys_id. None unless Squid listed the pair,
    so an unchecked or unreachable routing never sets it."""
    row = _routing_row(state)
    if row is None:
        return None
    return row.get("sys_id") or row.get("name") or None
