"""
src/model/system_one_classifier.py
────────────────────────────────────
A classifier that needs no training: each prediction head of a corpus is posed
to a System One model as one choice question whose options are the head's
labels (src/schema/system_one.py, lib/system_one_client.py). It returns the
same head-keyed HeadPrediction dict the fine-tuned classifiers return through
the serving contract, so it can stand in for them: behind POST /predict
(src/model/system_one_service.py) or on a whole split
(src/evaluation/agent_system_one.py).

What the model is shown
───────────────────────
The ticket text, the label names of each head, and one fixed English
instruction per head. No labelled example, and no description beyond the
label name. The hierarchy of a hierarchical corpus (which components belong
to which product) is read from the label vocabulary, not from any ticket.

With `descriptions` (src/model/system_one_descriptions.py) that changes, and
the run is a different arm: every option becomes an object instead of a bare
name. It carries the label as `name`; on a head with a cascade parent, the
parent classes the label exists under (linux_bugs: `product` on every
component: the limit the hierarchy puts on the answer, stated, where the
second request below enforces it); and the fields of the descriptions file,
which are example tickets of the class from the training split. A request
built without `descriptions` is byte for byte what it was before they
existed.

Heads
─────
Every head the corpus declares (CorpusSpec.head_names) except DERIVED_HEADS:
the "flattened" head of linux_bugs is the product-and-component pair, which
the l1 and l2 answers already determine.

One request or two
──────────────────
A head whose label count fits `max_options` is asked in the first request,
together with every other such head. A head that does not fit is asked in a
second request, restricted to the children of its cascade parent's predicted
class (linux_bugs: 73 components do not fit a model that takes 24 options,
but no product has more than 22). Its probabilities are then conditional on
the predicted parent, zero outside the parent's children, and the prediction
carries `conditioned_on`. A parent with a single child needs no question.

Two settings change that second request. Both are off by default and follow
what the model's vendor recommends for a label hierarchy (docs.typesafe.ai,
"Choice" and the hierarchical-classification cookbook); which of them helps
on a given model is to be settled on the validation slice, not assumed:

  beam_width  The head is asked within each of the `beam_width` most probable
              parent classes instead of the predicted one only: still one
              request, one question per parent. A child's probability is the
              sum, over those parents, of P(parent) x P(child | asked within
              that parent), divided by the parents' total: conditional on
              the parent being one of those asked, as it is conditional on
              the predicted parent at a width of 1. `conditioned_on` names
              the parent that contributes most to the predicted child. A
              wrong parent is then no longer final for the child. The parent
              head's own prediction is not revised, so the predicted child
              can belong to another parent than the predicted one: the
              benchmark's hierarchical_consistency says how often it does.
  catch_all   Each question of the second request also offers "None of the
              above". The children of one parent do not cover a ticket that
              belongs under another, and without that option the model has
              to pick one of them all the same. The option's share is given
              to no class, so the head's probabilities sum to less than one
              by that share and its confidence is lower accordingly.

`Classification.unassigned` reports, per head asked this way, the share of
all probability that reached none of its classes: the parents left out of the
beam, and the catch-all.

Options are keyed by class id ("c0", "c1", ...) with the label name as the
option's description, so a label containing punctuation never becomes a JSON
key and an answer maps back to a class id without a string match.

The instruction wording is part of the measurement: TEMPLATE_VERSION must be
bumped on any change to HEAD_INSTRUCTIONS or to how options are built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

from lib.system_one_client import SystemOneResponseError
from src.config.etl import CORPUS_SPECS, HIERARCHICAL_CONCATENATION
from src.config.model import CORPUS_HEAD_MAP
from src.model.system_one_descriptions import LabelDescriptions
from src.schema.app import HeadPrediction
from src.schema.system_one import (
    LLM_ADAPTER_PROVIDER,
    MAX_CHOICE_OPTIONS,
    MIN_CHOICE_OPTIONS,
    PORTABLE_CHOICE_OPTIONS,
    ChoiceAnswer,
    ChoiceQuestion,
    OptionDescription,
    Question,
    SystemOneResponse,
)
from utils.logging_setup import load_all_vocabs
from utils.paths import CLEANED_DATA

TEMPLATE_VERSION = "2026-10-08.1"

# What PredictResponse.arch carries for this classifier, next to the fine-tuned
# architectures' "tfidf" | "shared" | "independent".
ARCH = "system_one"

# Heads that are a function of other heads' answers, not a question of their own.
DERIVED_HEADS = ("flattened",)

# One instruction per head, in English whatever the ticket's language. `ticket`
# is the path of the text inside the request's state.
HEAD_INSTRUCTIONS: dict[str, str] = {
    "type": "Which type of support ticket is `ticket`?",
    "priority": "Which priority should `ticket` be given?",
    "queue": "Which queue should handle `ticket`?",
    "l1": "Which product does the report in `ticket` concern?",
    "l2": "Which component does the report in `ticket` concern?",
}

_STATE_KEY = "ticket"
_OPTION_PREFIX = "c"
_FLATTENED_HEAD = "flattened"
# The option a narrowed question carries when catch_all is set. Its key cannot
# be mistaken for a class: _class_id accepts "c" followed by digits only.
_CATCH_ALL_KEY = "none"
_CATCH_ALL_LABEL = "None of the above"

# How an option built from `descriptions` goes on the wire: as the object, or
# as the same content in one string for a route whose input schema takes
# strings only.
DESCRIPTION_FORMATS = ("object", "text")
# The field of such an option that carries the label.
_NAME_FIELD = "name"
# The field naming the parent classes an option exists under, by parent head.
# A parent head not listed here is named by its own head name.
_PARENT_FIELDS: dict[str, str] = {"l1": "product"}


class Evaluator(Protocol):
    """What SystemOneClassifier needs of a client: satisfied by
    lib/system_one_client.py's SystemOneClient and FakeSystemOneClient, and by
    the benchmark's caching wrapper."""

    async def evaluate(
        self, *, state: Any, questions: Mapping[str, Question]
    ) -> SystemOneResponse:
        """Answer `questions` (question key -> typed question) about `state` (the request's
        state object, here {"ticket": <text>}) in one request."""


@dataclass(frozen=True)
class Classification:
    """One ticket's result: the predictions, and what producing them took."""

    predictions: dict[str, HeadPrediction]
    model: str  # the version the provider reported, e.g. "jev-1.13.0"
    requests: int
    input_tokens: int
    output_tokens: int
    # head -> share of probability that reached none of its classes; only for
    # a head asked within its parent's classes (see the module docstring).
    unassigned: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Branch:
    """One parent class a narrowed head is asked within."""

    parent_class: int
    probability: float  # of the parent class, from the parent head's own answer
    children: tuple[int, ...]
    key: Optional[str]  # of its question; None when its only child needs none


def default_max_options(provider: str) -> int:
    """The widest choice to ask a provider's models in one question. Ollama
    serves the open-weight models, the smallest of which was trained on at
    most PORTABLE_CHOICE_OPTIONS options; the hosted model takes the API
    maximum. A generative LLM through the adapter is asked exactly what the
    open-weight models are asked, so that the two arms see the same questions."""
    if provider in ("ollama", LLM_ADAPTER_PROVIDER):
        return PORTABLE_CHOICE_OPTIONS
    return MAX_CHOICE_OPTIONS


def _option_key(class_id: int) -> str:
    return f"{_OPTION_PREFIX}{class_id}"


def _class_id(option_key: str) -> int:
    if not option_key.startswith(_OPTION_PREFIX) or not option_key[len(_OPTION_PREFIX) :].isdigit():
        raise SystemOneResponseError(f"answer names an option that was not offered: {option_key!r}")
    return int(option_key[len(_OPTION_PREFIX) :])


def _children_by_parent(
    flattened: Mapping[int, str], parent_labels: Mapping[int, str], child_labels: Mapping[int, str]
) -> dict[int, tuple[int, ...]]:
    """parent class id -> its child class ids, read off the flattened
    vocabulary, whose labels are "<parent>[CONCAT]<child>"."""
    separator = HIERARCHICAL_CONCATENATION.decode()
    parent_ids = {label: class_id for class_id, label in parent_labels.items()}
    child_ids = {label: class_id for class_id, label in child_labels.items()}
    children: dict[int, set[int]] = {}
    for label in flattened.values():
        parent_name, found, child_name = label.partition(separator)
        if not found or parent_name not in parent_ids or child_name not in child_ids:
            raise ValueError(
                f"flattened label {label!r} does not name a known parent and child label"
            )
        children.setdefault(parent_ids[parent_name], set()).add(child_ids[child_name])
    return {parent: tuple(sorted(ids)) for parent, ids in children.items()}


def _description_text(description: Mapping[str, Any]) -> str:
    """An option object as one string: the name, then one line per further
    field, a list's items separated by " | "."""
    lines = [str(description[_NAME_FIELD])]
    for field_name, value in description.items():
        if field_name == _NAME_FIELD:
            continue
        items = value if isinstance(value, (list, tuple)) else [value]
        title = field_name.replace("_", " ").capitalize()
        lines.append(f"{title}: {' | '.join(str(item) for item in items)}")
    return "\n".join(lines)


class SystemOneClassifier:
    """Zero-shot classifier for one corpus over a System One client (see the module
    docstring for the request design). Build it with `for_corpus`; `heads` are the heads
    asked, `first_step` / `second_step` which request asks each, `cascade` child -> parent
    head, `children` child head -> {parent class id: child class ids}."""

    def __init__(
        self,
        corpus: str,
        client: Evaluator,
        vocab: Mapping[str, Mapping[int, str]],
        *,
        max_options: int = MAX_CHOICE_OPTIONS,
        option_shift: int = 0,
        beam_width: int = 1,
        catch_all: bool = False,
        descriptions: Optional[LabelDescriptions] = None,
        description_format: str = "object",
    ) -> None:
        """`vocab` is utils.logging_setup.load_all_vocabs' shape: encoded column
        name -> {class id -> label}. `option_shift` rotates the order in which
        each question lists its options, for checking sensitivity to order.
        `beam_width` and `catch_all` shape the second request (module
        docstring) and have no effect when every head fits the first.
        `descriptions` turns every option into an object (module docstring);
        `description_format` says how that object is sent.

        Raises ValueError if a head has no instruction, if its class ids are
        not 0..n-1, if a head too wide for `max_options` cannot be narrowed
        through a cascade parent, or if `descriptions` is for another corpus,
        names a head or class this corpus does not have, or sets a field the
        classifier fills in itself."""
        if beam_width < 1:
            raise ValueError(f"beam_width must be at least 1, got {beam_width}")
        if description_format not in DESCRIPTION_FORMATS:
            raise ValueError(
                f"description_format must be one of {DESCRIPTION_FORMATS}, "
                f"got {description_format!r}"
            )
        spec = CORPUS_SPECS[corpus]
        self.corpus = corpus
        self.max_options = max_options
        self.option_shift = option_shift
        self.beam_width = beam_width
        self.catch_all = catch_all
        self.descriptions = descriptions
        self.description_format = description_format
        self._client = client

        self.heads: tuple[str, ...] = tuple(h for h in spec.head_names if h not in DERIVED_HEADS)
        self._labels: dict[str, dict[int, str]] = {}
        for head in self.heads:
            if head not in HEAD_INSTRUCTIONS:
                raise ValueError(f"no instruction is defined for head {head!r}")
            labels = dict(vocab.get(CORPUS_HEAD_MAP[head], {}))
            if sorted(labels) != list(range(len(labels))) or len(labels) < MIN_CHOICE_OPTIONS:
                raise ValueError(
                    f"head {head!r} needs at least {MIN_CHOICE_OPTIONS} labels with class ids "
                    f"0..n-1, got ids {sorted(labels)!r}"
                )
            self._labels[head] = labels

        # child head -> parent head, for the heads served here.
        self.cascade: dict[str, str] = {
            child: parent
            for child, parent in spec.cascade.items()
            if child in self.heads and parent in self.heads
        }
        # child head -> {parent class id -> child class ids}.
        self.children: dict[str, dict[int, tuple[int, ...]]] = {
            child: _children_by_parent(
                vocab.get(CORPUS_HEAD_MAP[_FLATTENED_HEAD], {}),
                self._labels[parent],
                self._labels[child],
            )
            for child, parent in self.cascade.items()
        }
        # child head -> {child class id -> the parent class ids it exists under}.
        self._parents: dict[str, dict[int, tuple[int, ...]]] = {}
        for child, by_parent in self.children.items():
            parents: dict[int, list[int]] = {}
            for parent_class, child_classes in sorted(by_parent.items()):
                for child_class in child_classes:
                    parents.setdefault(child_class, []).append(parent_class)
            self._parents[child] = {c: tuple(ids) for c, ids in parents.items()}

        if descriptions is not None:
            self._check_descriptions(descriptions)

        self.first_step: tuple[str, ...] = tuple(
            h for h in self.heads if len(self._labels[h]) <= max_options
        )
        self.second_step: tuple[str, ...] = tuple(h for h in self.heads if h not in self.first_step)
        for head in self.second_step:
            parent = self.cascade.get(head)
            if parent is None or parent not in self.first_step:
                raise ValueError(
                    f"head {head!r} has {len(self._labels[head])} labels, more than max_options="
                    f"{max_options}, and no cascade parent that fits to narrow it"
                )
            # The catch-all is one more option of every narrowed question.
            widest = max(len(ids) for ids in self.children[head].values()) + int(catch_all)
            if widest > max_options:
                raise ValueError(
                    f"head {head!r} cannot be narrowed to max_options={max_options}: one "
                    f"{parent!r} class needs {widest} options"
                )

    @classmethod
    def for_corpus(
        cls,
        corpus: str,
        client: Evaluator,
        *,
        vocab_dir: Optional[Path] = None,
        max_options: int = MAX_CHOICE_OPTIONS,
        option_shift: int = 0,
        beam_width: int = 1,
        catch_all: bool = False,
        descriptions: Optional[LabelDescriptions] = None,
        description_format: str = "object",
    ) -> "SystemOneClassifier":
        """Built from the corpus's own vocabulary files (data/cleaned/<corpus>/
        unless `vocab_dir` says otherwise)."""
        vocab = load_all_vocabs(vocab_dir if vocab_dir is not None else CLEANED_DATA / corpus)
        return cls(
            corpus,
            client,
            vocab,
            max_options=max_options,
            option_shift=option_shift,
            beam_width=beam_width,
            catch_all=catch_all,
            descriptions=descriptions,
            description_format=description_format,
        )

    def n_classes(self, head: str) -> int:
        """Number of classes of an asked head (KeyError for a head not asked)."""
        return len(self._labels[head])

    def labels(self, head: str) -> dict[int, str]:
        """A copy of {class id: label name} for an asked head."""
        return dict(self._labels[head])

    def _parent_field(self, head: str) -> Optional[str]:
        """The option field that names a class's parent classes; None for a
        head with no cascade parent."""
        parent_head = self.cascade.get(head)
        return None if parent_head is None else _PARENT_FIELDS.get(parent_head, parent_head)

    def _check_descriptions(self, descriptions: LabelDescriptions) -> None:
        """Raise ValueError unless `descriptions` fit this classifier: same corpus, only
        asked heads and existing class ids, and no field the classifier sets itself (the
        option name and, on a cascade child, its parent field)."""
        if descriptions.corpus != self.corpus:
            raise ValueError(
                f"descriptions {descriptions.name!r} were built for corpus "
                f"{descriptions.corpus!r}, not {self.corpus!r}"
            )
        for head, by_class in descriptions.heads.items():
            if head not in self._labels:
                raise ValueError(f"descriptions name head {head!r}, which is not asked here")
            parent_field = self._parent_field(head)
            reserved = {_NAME_FIELD} if parent_field is None else {_NAME_FIELD, parent_field}
            for class_id, fields in by_class.items():
                if class_id not in self._labels[head]:
                    raise ValueError(f"descriptions name class {class_id} of head {head!r}")
                taken = reserved & set(fields)
                if taken:
                    raise ValueError(
                        f"descriptions set {sorted(taken)!r} for class {class_id} of head "
                        f"{head!r}; the classifier fills those fields in itself"
                    )

    def _option(self, head: str, class_id: int) -> OptionDescription:
        """What one option of `head` says: the label's name, or with
        `descriptions` the object described in the module docstring."""
        label = self._labels[head][class_id]
        if self.descriptions is None:
            return label
        description: dict[str, Any] = {_NAME_FIELD: label}
        parent_field = self._parent_field(head)
        if parent_field is not None:
            parent_labels = self._labels[self.cascade[head]]
            description[parent_field] = [
                parent_labels[parent] for parent in self._parents[head].get(class_id, ())
            ]
        description.update(self.descriptions.heads.get(head, {}).get(class_id, {}))
        if self.description_format == "text":
            return _description_text(description)
        return description

    def question(
        self, head: str, class_ids: Optional[Sequence[int]] = None, *, catch_all: bool = False
    ) -> ChoiceQuestion:
        """The choice question for `head` over `class_ids` (every class of the
        head when omitted), options in class-id order rotated by option_shift.
        With `catch_all`, "None of the above" follows them: always last,
        whatever the rotation, since that is what its wording refers to."""
        ordered = sorted(self._labels[head]) if class_ids is None else list(class_ids)
        shift = self.option_shift % len(ordered)
        ordered = ordered[shift:] + ordered[:shift]
        criteria: dict[str, OptionDescription] = {
            _option_key(class_id): self._option(head, class_id) for class_id in ordered
        }
        if catch_all:
            # An object among objects, so every option has the same shape.
            as_object = self.descriptions is not None and self.description_format == "object"
            criteria[_CATCH_ALL_KEY] = (
                {_NAME_FIELD: _CATCH_ALL_LABEL} if as_object else _CATCH_ALL_LABEL
            )
        return ChoiceQuestion(instructions=HEAD_INSTRUCTIONS[head], criteria=criteria)

    def _prediction(self, head: str, response: SystemOneResponse) -> HeadPrediction:
        """The prediction for a head asked over all its labels."""
        answer = response.answers.get(head)
        if not isinstance(answer, ChoiceAnswer):
            raise SystemOneResponseError(f"no choice answer returned for head {head!r}")
        class_id = _class_id(answer.choice)
        labels = self._labels[head]
        if class_id not in labels:
            raise SystemOneResponseError(f"answer for head {head!r} names unknown class {class_id}")

        probs: Optional[list[float]] = None
        if answer.probabilities:
            probs = [0.0] * len(labels)
            for option_key, probability in answer.probabilities.items():
                option_class = _class_id(option_key)
                if option_class not in labels:
                    raise SystemOneResponseError(
                        f"answer for head {head!r} gives a probability for unknown class "
                        f"{option_class}"
                    )
                probs[option_class] = float(probability)
        return HeadPrediction(
            label=labels[class_id],
            class_id=class_id,
            # The probability of the chosen class - what "confidence" means for
            # every other classifier behind the contract, and what the agent's
            # thresholds are set against. Not the API's own `confidence` field,
            # which is a different statistic on each route: TypeSafe rescales
            # the top probability against an even split, Ollama reports one
            # minus the normalised entropy of the distribution.
            confidence=probs[class_id] if probs is not None else None,
            probs=probs,
        )

    def _beam(self, head: str, parent: HeadPrediction) -> list[_Branch]:
        """The parent classes `head` is asked within: the predicted one first,
        then the next most probable up to beam_width (the predicted one alone
        when the provider gave no probabilities). A parent class given no
        probability at all is not asked within."""
        parent_head = self.cascade[head]
        ranked: list[tuple[int, float]] = [(parent.class_id, 1.0)]
        if parent.probs is not None:
            probs = parent.probs
            others = sorted(
                (c for c in range(len(probs)) if c != parent.class_id and probs[c] > 0),
                key=lambda c: (-probs[c], c),
            )
            ranked = [(c, probs[c]) for c in [parent.class_id, *others][: self.beam_width]]

        beam: list[_Branch] = []
        for parent_class, probability in ranked:
            children = self.children[head].get(parent_class, ())
            if not children:
                if parent_class == parent.class_id:
                    raise SystemOneResponseError(
                        f"{parent_head!r} class {parent_class} has no {head!r} class to choose from"
                    )
                continue
            # A single child leaves nothing to ask, unless "None of the above"
            # is to be offered next to it.
            asked = len(children) > 1 or self.catch_all
            key = f"{head}@{_option_key(parent_class)}" if asked else None
            beam.append(_Branch(parent_class, probability, children, key))
        return beam

    def _child_shares(
        self, branch: _Branch, answers: Mapping[str, Any]
    ) -> Optional[dict[int, float]]:
        """child class -> its probability within one branch's question; None
        when the provider returned no probabilities for it. The catch-all's
        share is left out."""
        if branch.key is None:
            return {branch.children[0]: 1.0}
        answer = answers.get(branch.key)
        if not isinstance(answer, ChoiceAnswer):
            raise SystemOneResponseError(f"no choice answer returned for question {branch.key!r}")
        if not answer.probabilities:
            return None
        shares: dict[int, float] = {}
        for option_key, probability in answer.probabilities.items():
            if self.catch_all and option_key == _CATCH_ALL_KEY:
                continue
            child = _class_id(option_key)
            if child not in branch.children:
                raise SystemOneResponseError(
                    f"answer to {branch.key!r} names class {child}, which was not offered"
                )
            shares[child] = float(probability)
        return shares

    def _narrowed_prediction(
        self, head: str, beam: Sequence[_Branch], answers: Mapping[str, Any]
    ) -> tuple[HeadPrediction, Optional[float]]:
        """The prediction for a head asked within its parent's classes, and the
        share of probability that reached none of its classes."""
        labels = self._labels[head]
        parent_head = self.cascade[head]
        shares = [self._child_shares(branch, answers) for branch in beam]

        if any(share is None for share in shares):
            # No probabilities to combine: the answer within the predicted
            # parent stands as it is, with no confidence attached.
            first = beam[0]
            if first.key is None:
                class_id = first.children[0]
            else:
                choice = answers[first.key].choice
                if self.catch_all and choice == _CATCH_ALL_KEY:
                    raise SystemOneResponseError(
                        f"answer to {first.key!r} chose none of the classes offered"
                    )
                class_id = _class_id(choice)
                if class_id not in first.children:
                    raise SystemOneResponseError(
                        f"answer to {first.key!r} names class {class_id}, which was not offered"
                    )
            return (
                HeadPrediction(
                    label=labels[class_id],
                    class_id=class_id,
                    conditioned_on={parent_head: first.parent_class},
                ),
                None,
            )

        # Each branch weighted by its parent's probability among the parents
        # asked - a single branch has weight 1, so its answer passes through
        # unchanged - and summed per child.
        coverage = sum(branch.probability for branch in beam)
        probs = [0.0] * len(labels)
        if coverage > 0:
            for branch, share in zip(beam, shares):
                for child, probability in (share or {}).items():
                    probs[child] += branch.probability / coverage * probability
        assigned = sum(probs)
        if assigned <= 0:
            raise SystemOneResponseError(f"no probability reached any class of head {head!r}")
        class_id = max(range(len(probs)), key=lambda c: (probs[c], -c))
        # The branch contributing most to the predicted class; the predicted
        # parent comes first in the beam and so wins a tie.
        contributions = [
            branch.probability * (share or {}).get(class_id, 0.0)
            for branch, share in zip(beam, shares)
        ]
        best = beam[max(range(len(beam)), key=lambda i: (contributions[i], -i))]
        return (
            HeadPrediction(
                label=labels[class_id],
                class_id=class_id,
                confidence=probs[class_id],
                probs=probs,
                conditioned_on={parent_head: best.parent_class},
            ),
            max(0.0, 1.0 - coverage * assigned),
        )

    async def predict(self, text: str) -> Classification:
        """Classify one ticket: one request, or two when a head has to be
        narrowed through its parent. Raises whatever the client raises, and
        SystemOneResponseError for an answer that does not fit the question."""
        state = {_STATE_KEY: text}
        responses = [
            await self._client.evaluate(
                state=state, questions={head: self.question(head) for head in self.first_step}
            )
        ]
        predictions = {head: self._prediction(head, responses[0]) for head in self.first_step}

        beams = {
            head: self._beam(head, predictions[self.cascade[head]]) for head in self.second_step
        }
        narrowed: dict[str, Question] = {
            branch.key: self.question(head, branch.children, catch_all=self.catch_all)
            for head, beam in beams.items()
            for branch in beam
            if branch.key is not None
        }
        answers: Mapping[str, Any] = {}
        if narrowed:
            responses.append(await self._client.evaluate(state=state, questions=narrowed))
            answers = responses[-1].answers

        unassigned: dict[str, float] = {}
        for head, beam in beams.items():
            predictions[head], share = self._narrowed_prediction(head, beam, answers)
            if share is not None:
                unassigned[head] = share

        return Classification(
            predictions={head: predictions[head] for head in self.heads},
            model=responses[0].model,
            requests=len(responses),
            input_tokens=sum(r.usage.input_tokens for r in responses if r.usage),
            output_tokens=sum(r.usage.output_tokens for r in responses if r.usage),
            unassigned=unassigned,
        )
