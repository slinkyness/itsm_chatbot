"""
tests/src/model/test_system_one_classifier.py
───────────────────────────────────────────────
src/model/system_one_classifier.py::SystemOneClassifier: how each head
becomes a choice question, when a head is asked in a second request within
its parent's class, and how an answer becomes a HeadPrediction.

Every test uses a small in-memory vocabulary and a scripted evaluator; no
vocabulary file under data/ is read (except through the tmp_path-backed
`vocab_dir` fixture) and no request is made.
"""

import json

import pytest

from lib.system_one_client import SystemOneResponseError
from src.config.etl import HIERARCHICAL_CONCATENATION
from src.config.model import CORPUS_HEAD_MAP
from src.model.system_one_classifier import (
    DERIVED_HEADS,
    HEAD_INSTRUCTIONS,
    SystemOneClassifier,
    default_max_options,
)
from src.model.system_one_descriptions import LabelDescriptions
from src.schema.system_one import (
    LLM_ADAPTER_PROVIDER,
    MAX_CHOICE_OPTIONS,
    PORTABLE_CHOICE_OPTIONS,
    SystemOneResponse,
    questions_to_wire,
)
from tests.conftest import checked

_SEP = HIERARCHICAL_CONCATENATION.decode()

_FLAT_VOCAB = {
    "type_encoded": {0: "Change", 1: "Incident", 2: "Problem", 3: "Request"},
    "priority_encoded": {0: "high", 1: "low", 2: "medium"},
    "label_encoded": {0: "Billing and Payments", 1: "IT Support", 2: "Returns and Exchanges"},
}

# Three products; "Other" exists under two of them; "Tools" has a single component.
_PRODUCTS = {0: "Drivers", 1: "File System", 2: "Tools"}
_COMPONENTS = {0: "Network", 1: "USB", 2: "ext4", 3: "Other", 4: "btrfs"}
_PAIRS = [(0, 0), (0, 1), (0, 3), (1, 2), (1, 4), (2, 3)]
_HIERARCHICAL_VOCAB = {
    "priority_encoded": {0: "high", 1: "low"},
    "label_l1_encoded": _PRODUCTS,
    "label_l2_encoded": _COMPONENTS,
    "label_encoded": {
        index: f"{_PRODUCTS[p]}{_SEP}{_COMPONENTS[c]}" for index, (p, c) in enumerate(_PAIRS)
    },
}
_CHILDREN = {0: (0, 1, 3), 1: (2, 4), 2: (3,)}
_CHOSEN_SHARE = 0.7


class _ScriptedEvaluator:
    """Answers each choice question with the scripted class of its head (the
    first offered option when the scripted class is not on offer), giving the
    chosen option _CHOSEN_SHARE and spreading the rest evenly. A question
    narrowed within a parent class is keyed "<head>@<parent option>" and
    follows its head's script. Records every request."""

    def __init__(self, choices: dict[str, int], model: str = "scripted-1.0") -> None:
        self._choices = choices
        self._model = model
        self.calls: list[dict] = []

    async def evaluate(self, *, state, questions) -> SystemOneResponse:
        self.calls.append({"state": state, "questions": dict(questions)})
        answers = {}
        for key, question in questions.items():
            head = key.partition("@")[0]
            offered = list(question.criteria)
            chosen = f"c{self._choices[head]}"
            if chosen not in offered:
                chosen = offered[0]
            rest = (1 - _CHOSEN_SHARE) / (len(offered) - 1)
            answers[key] = {
                "type": "choice",
                "choice": chosen,
                "probabilities": {
                    key: (_CHOSEN_SHARE if key == chosen else rest) for key in offered
                },
                "confidence": 0.5,
            }
        return SystemOneResponse.model_validate(
            {
                "model": self._model,
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": len(answers)},
            }
        )


class _FixedEvaluator:
    """Returns one fixed answers payload, whatever is asked."""

    def __init__(self, answers: dict) -> None:
        self._answers = answers

    async def evaluate(self, *, state, questions) -> SystemOneResponse:
        return SystemOneResponse.model_validate({"model": "fixed", "answers": self._answers})


class _TableEvaluator:
    """Answers each question with the probabilities its key has in `table`
    ({question key: {option key: probability}}), choosing the most probable
    option. With `probabilities=False` it returns the choice alone. Records
    every request."""

    def __init__(self, table: dict[str, dict[str, float]], probabilities: bool = True) -> None:
        self._table = table
        self._probabilities = probabilities
        self.calls: list[dict] = []

    async def evaluate(self, *, state, questions) -> SystemOneResponse:
        self.calls.append({"state": state, "questions": dict(questions)})
        answers = {}
        for key in questions:
            row = self._table[key]
            answers[key] = {"type": "choice", "choice": max(row, key=row.get)}
            if self._probabilities:
                answers[key]["probabilities"] = row
        return SystemOneResponse.model_validate({"model": "table", "answers": answers})


def _expected_child_probabilities(table: dict, parents: list[int], catch_all: bool = False) -> list:
    """What a narrowed l2 head's probabilities must be for `table`: each asked
    parent's answer weighted by that parent's share among the parents asked,
    summed per component: computed here from the table, not copied from the
    classifier."""
    coverage = sum(table["l1"][f"c{parent}"] for parent in parents)
    expected = [0.0] * len(_COMPONENTS)
    for parent in parents:
        weight = table["l1"][f"c{parent}"] / coverage
        children = _CHILDREN[parent]
        if len(children) == 1 and not catch_all:
            expected[children[0]] += weight
            continue
        for option, probability in table[f"l2@c{parent}"].items():
            if option != "none":
                expected[int(option[1:])] += weight * probability
    return expected


def _flat(evaluator=None, **kwargs) -> SystemOneClassifier:
    evaluator = evaluator or _ScriptedEvaluator({"type": 1, "priority": 0, "queue": 2})
    return SystemOneClassifier("multi_lang", evaluator, _FLAT_VOCAB, **kwargs)


def _hierarchical(evaluator, **kwargs) -> SystemOneClassifier:
    return SystemOneClassifier("linux_bugs", evaluator, _HIERARCHICAL_VOCAB, **kwargs)


def test_heads_follow_the_corpus_and_leave_out_derived_heads():
    violations: list[str] = []

    with checked(violations, "flat"):
        heads = _flat().heads
        if set(heads) != {"type", "priority", "queue"}:
            violations.append(f"flat: multi_lang's three heads must be served, got {heads!r}")

    with checked(violations, "hierarchical"):
        classifier = _hierarchical(_ScriptedEvaluator({}))
        if set(classifier.heads) != {"priority", "l1", "l2"}:
            violations.append(
                f"hierarchical: linux_bugs must be served through priority, l1 and l2, "
                f"got {classifier.heads!r}"
            )
        if set(classifier.heads) & set(DERIVED_HEADS):
            violations.append(
                "hierarchical: a derived head is determined by other answers and must not be "
                f"asked, got {classifier.heads!r}"
            )
        if classifier.cascade != {"l2": "l1"}:
            violations.append(
                f"hierarchical: the cascade must cover the served heads only, got {classifier.cascade!r}"
            )
        if classifier.children["l2"] != _CHILDREN:
            violations.append(
                "hierarchical: each product's components must be read off the flattened "
                f"vocabulary, got {classifier.children['l2']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.__init__ failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_question_offers_every_label_keyed_by_class_id():
    violations: list[str] = []
    classifier = _flat()

    for head in classifier.heads:
        with checked(violations, head):
            question = classifier.question(head)
            labels = _FLAT_VOCAB[CORPUS_HEAD_MAP[head]]
            if question.instructions != HEAD_INSTRUCTIONS[head]:
                violations.append(
                    f"{head}: the head's own fixed instruction must be used, "
                    f"got {question.instructions!r}"
                )
            expected = {f"c{class_id}": label for class_id, label in labels.items()}
            if question.criteria != expected:
                violations.append(
                    f"{head}: every label must be offered once, keyed by its class id, "
                    f"got {question.criteria!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.question failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_option_shift_rotates_the_order_and_keeps_the_options():
    violations: list[str] = []
    base = _flat().question("type")
    shifted = _flat(option_shift=1).question("type")

    with checked(violations, "same_options"):
        if dict(shifted.criteria) != dict(base.criteria):
            violations.append(
                f"same_options: rotating must not add, drop or relabel an option, "
                f"got {shifted.criteria!r}"
            )

    with checked(violations, "rotated_order"):
        base_order, shifted_order = list(base.criteria), list(shifted.criteria)
        if shifted_order != base_order[1:] + base_order[:1]:
            violations.append(
                f"rotated_order: a shift of 1 must move the first option to the end, "
                f"got {shifted_order!r} from {base_order!r}"
            )

    with checked(violations, "full_turn"):
        full_turn = _flat(option_shift=len(base.criteria)).question("type")
        if list(full_turn.criteria) != list(base.criteria):
            violations.append("full_turn: a shift by the number of options must restore the order")

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.question failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_predict_maps_answers_onto_head_predictions():
    violations: list[str] = []
    text = "ZXQ-TICKET the invoice was charged twice"
    evaluator = _ScriptedEvaluator({"type": 1, "priority": 0, "queue": 2})
    classifier = _flat(evaluator)

    result = await classifier.predict(text)

    with checked(violations, "one_request"):
        if len(evaluator.calls) != 1 or result.requests != 1:
            violations.append(
                f"one_request: heads that all fit must share one request, got {len(evaluator.calls)}"
            )

    with checked(violations, "text_in_state_only"):
        call = evaluator.calls[0]
        if text not in json.dumps(call["state"]):
            violations.append("text_in_state_only: the ticket text must be passed in the state")
        if text in json.dumps(questions_to_wire(call["questions"])):
            violations.append(
                "text_in_state_only: the ticket text must never be written into a question"
            )

    with checked(violations, "queue_prediction"):
        queue = result.predictions["queue"]
        n_queue = len(_FLAT_VOCAB["label_encoded"])
        if (queue.class_id, queue.label) != (2, _FLAT_VOCAB["label_encoded"][2]):
            violations.append(
                f"queue_prediction: the chosen option must map back to its class and label, "
                f"got {(queue.class_id, queue.label)!r}"
            )
        if queue.confidence != pytest.approx(_CHOSEN_SHARE):
            violations.append(
                "queue_prediction: confidence must be the probability of the chosen class, "
                f"not the API's own confidence field, got {queue.confidence!r}"
            )
        if queue.probs is None or len(queue.probs) != n_queue:
            violations.append(
                f"queue_prediction: one probability per class expected, got {queue.probs!r}"
            )
        elif queue.probs[2] != pytest.approx(_CHOSEN_SHARE) or sum(queue.probs) != pytest.approx(1):
            violations.append(
                f"queue_prediction: probabilities must sit at their class index, got {queue.probs!r}"
            )
        if queue.conditioned_on is not None:
            violations.append("queue_prediction: a flat head is conditioned on nothing")

    with checked(violations, "bookkeeping"):
        if result.model != "scripted-1.0":
            violations.append(
                f"bookkeeping: the reported model version must be kept, got {result.model!r}"
            )
        if (result.input_tokens, result.output_tokens) != (100, len(classifier.heads)):
            violations.append(
                f"bookkeeping: token usage must be carried over, "
                f"got {(result.input_tokens, result.output_tokens)!r}"
            )
        if list(result.predictions) != list(classifier.heads):
            violations.append(
                f"bookkeeping: predictions must cover every served head, got {list(result.predictions)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_every_head_in_one_request_when_all_fit():
    violations: list[str] = []
    evaluator = _ScriptedEvaluator({"priority": 1, "l1": 1, "l2": 4})
    classifier = _hierarchical(evaluator, max_options=MAX_CHOICE_OPTIONS)

    result = await classifier.predict("btrfs scrub hangs")

    with checked(violations, "with_room_for_every_label_no_head_needs"):
        if not (classifier.second_step == ()):
            violations.append("with_room_for_every_label_no_head_needs: with room for every label, no head needs narrowing")
    with checked(violations, "all_heads_then_asked_one_request"):
        if not (len(evaluator.calls) == 1):
            violations.append("all_heads_then_asked_one_request: all heads must then be asked in one request")
    with checked(violations, "component_chosen_among_all_components"):
        if not (result.predictions["l2"].class_id == 4):
            violations.append("component_chosen_among_all_components: the component is chosen among all components")
    with checked(violations, "head_asked_over_all_labels_not"):
        if not (result.predictions["l2"].conditioned_on is None):
            violations.append("head_asked_over_all_labels_not: a head asked over all its labels is not conditioned on its parent")

    if violations:
        raise AssertionError(
            f"Validation def every_head_in_one_request_when_all_fit failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_wide_head_is_asked_within_its_parents_class():
    violations: list[str] = []
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    evaluator = _ScriptedEvaluator({"priority": 0, "l1": 0, "l2": 3})
    classifier = _hierarchical(evaluator, max_options=widest_family)

    with checked(violations, "plan"):
        if classifier.second_step != ("l2",) or "l2" in classifier.first_step:
            violations.append(
                f"plan: a head with more labels than max_options must move to the second "
                f"request, got first={classifier.first_step!r} second={classifier.second_step!r}"
            )

    result = await classifier.predict("wifi card drops packets")

    with checked(violations, "two_requests"):
        if len(evaluator.calls) != 2 or result.requests != 2:
            violations.append(f"two_requests: expected two requests, got {len(evaluator.calls)}")

    with checked(violations, "narrowed_options"):
        asked = evaluator.calls[1]["questions"]
        if list(asked) != ["l2@c0"]:
            violations.append(
                f"narrowed_options: by default the head is asked within the predicted product "
                f"only, got questions {list(asked)!r}"
            )
        offered = set(asked["l2@c0"].criteria)
        expected = {f"c{child}" for child in _CHILDREN[0]}
        if offered != expected:
            violations.append(
                f"narrowed_options: only the predicted product's components may be offered, "
                f"got {sorted(offered)!r}"
            )

    with checked(violations, "prediction"):
        component = result.predictions["l2"]
        if component.class_id != 3 or component.label != _COMPONENTS[3]:
            violations.append(
                f"prediction: the chosen component must be returned, got {component!r}"
            )
        if component.conditioned_on != {"l1": 0}:
            violations.append(
                f"prediction: the parent class it was asked within must be recorded, "
                f"got {component.conditioned_on!r}"
            )
        outside = [p for class_id, p in enumerate(component.probs) if class_id not in _CHILDREN[0]]
        if len(component.probs) != len(_COMPONENTS) or any(outside):
            violations.append(
                "prediction: the probability vector must span every component and be zero "
                f"outside the parent's children, got {component.probs!r}"
            )
        if component.confidence != _CHOSEN_SHARE or sum(component.probs) != pytest.approx(1):
            violations.append(
                "prediction: asked within one parent, the model's own probabilities must pass "
                f"through unchanged, got confidence {component.confidence!r} and sum "
                f"{sum(component.probs)!r}"
            )

    with checked(violations, "unassigned"):
        # The product was chosen with _CHOSEN_SHARE; the rest of the probability
        # lies with products the component was never asked within.
        if result.unassigned != {"l2": pytest.approx(1 - _CHOSEN_SHARE)}:
            violations.append(
                "unassigned: the share of probability outside the parent asked must be "
                f"reported for the narrowed head only, got {result.unassigned!r}"
            )

    with checked(violations, "tokens_summed"):
        if result.input_tokens != 200:
            violations.append(
                f"tokens_summed: usage must be summed over both requests, got {result.input_tokens}"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_parent_with_one_child_needs_no_second_request():
    violations: list[str] = []
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    evaluator = _ScriptedEvaluator({"priority": 0, "l1": 2, "l2": 0})
    classifier = _hierarchical(evaluator, max_options=widest_family)

    result = await classifier.predict("perf tool crashes")

    component = result.predictions["l2"]
    only_child = _CHILDREN[2][0]
    with checked(violations, "product_with_single_component_leaves"):
        if not (len(evaluator.calls) == 1):
            violations.append("product_with_single_component_leaves: a product with a single component leaves nothing to ask")
    with checked(violations, "product_only_component_returned"):
        if not (component.class_id == only_child):
            violations.append(f"product_only_component_returned: the product's only component must be returned, got {component.class_id}")
    with checked(violations, "determined_answer_carries_probability_1"):
        if not (component.confidence == 1.0 and component.probs[only_child] == 1.0):
            violations.append("determined_answer_carries_probability_1: a determined answer carries probability 1 at its class")
    with checked(violations, "determining_parent_class_recorded"):
        if not (component.conditioned_on == {"l1": 2}):
            violations.append("determining_parent_class_recorded: the determining parent class must be recorded")

    if violations:
        raise AssertionError(
            f"Validation def parent_with_one_child_needs_no_second_request failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


_PRIORITY_ROW = {"c0": 0.9, "c1": 0.1}


async def test_beam_asks_within_the_most_probable_parents():
    violations: list[str] = []
    # The second product is less probable than the first, but far surer of its component.
    table = {
        "priority": _PRIORITY_ROW,
        "l1": {"c0": 0.5, "c1": 0.4, "c2": 0.1},
        "l2@c0": {"c0": 0.4, "c1": 0.3, "c3": 0.3},
        "l2@c1": {"c2": 0.9, "c4": 0.1},
    }
    evaluator = _TableEvaluator(table)
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    classifier = _hierarchical(evaluator, max_options=widest_family, beam_width=2)

    result = await classifier.predict("btrfs scrub hangs")
    component = result.predictions["l2"]
    expected = _expected_child_probabilities(table, parents=[0, 1])

    with checked(violations, "one_second_request"):
        if len(evaluator.calls) != 2 or result.requests != 2:
            violations.append(
                f"one_second_request: every parent asked must share the second request, "
                f"got {len(evaluator.calls)} requests"
            )
        elif list(evaluator.calls[1]["questions"]) != ["l2@c0", "l2@c1"]:
            violations.append(
                "one_second_request: the head must be asked within the two most probable "
                f"products, the predicted one first, got {list(evaluator.calls[1]['questions'])!r}"
            )

    with checked(violations, "probabilities"):
        if component.probs != pytest.approx(expected):
            violations.append(
                "probabilities: each parent's answer must be weighted by that parent's share "
                f"among the parents asked, got {component.probs!r} instead of {expected!r}"
            )

    with checked(violations, "prediction"):
        best = expected.index(max(expected))
        if component.class_id != best or component.confidence != pytest.approx(expected[best]):
            violations.append(
                f"prediction: the most probable component overall must be returned, "
                f"got class {component.class_id} at {component.confidence!r}"
            )
        if component.conditioned_on != {"l1": 1}:
            violations.append(
                "prediction: the parent the predicted component came from must be recorded, "
                f"got {component.conditioned_on!r}"
            )

    with checked(violations, "parent_head_untouched"):
        if result.predictions["l1"].class_id != 0:
            violations.append(
                "parent_head_untouched: the product head keeps its own answer, "
                f"got class {result.predictions['l1'].class_id}"
            )

    with checked(violations, "unassigned"):
        outside = table["l1"]["c2"]
        if result.unassigned.get("l2") != pytest.approx(outside):
            violations.append(
                f"unassigned: the probability of the product left out of the beam ({outside}) "
                f"must be reported, got {result.unassigned!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_beam_adds_up_a_component_that_two_products_share():
    # "Other" (class 3) exists under Drivers and is the only component of Tools.
    violations: list[str] = []
    table = {
        "priority": _PRIORITY_ROW,
        "l1": {"c0": 0.4, "c1": 0.2, "c2": 0.4},
        "l2@c0": {"c0": 0.5, "c1": 0.2, "c3": 0.3},
        "l2@c1": {"c2": 0.5, "c4": 0.5},
    }
    evaluator = _TableEvaluator(table)
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    classifier = _hierarchical(evaluator, max_options=widest_family, beam_width=len(_PRODUCTS))

    result = await classifier.predict("unclear report")
    component = result.predictions["l2"]
    expected = _expected_child_probabilities(table, parents=[0, 1, 2])

    with checked(violations, "product_with_single_component_still"):
        if not ("l2@c2" not in evaluator.calls[1]["questions"]):
            violations.append("product_with_single_component_still: a product with a single component still needs no question of its own, "
                f"got {list(evaluator.calls[1]['questions'])!r}")
    with checked(violations, "component_under_two_products_collect"):
        if not (component.probs == pytest.approx(
                expected
            )):
            violations.append(f"component_under_two_products_collect: a component under two products must collect from both, got {component.probs!r}")
    with checked(violations, "shared_component_most_probable_once_both"):
        if not (component.class_id == 3):
            violations.append("shared_component_most_probable_once_both: the shared component is the most probable once both products count towards it, "
                f"got class {component.class_id}")
    with checked(violations, "product_contributing_most_recorded"):
        if not (component.conditioned_on == {
                "l1": 2
            }):
            violations.append(f"product_contributing_most_recorded: the product contributing most to it must be recorded, got {component.conditioned_on!r}")
    with checked(violations, "with_every_product_asked_no_probability"):
        if not (result.unassigned["l2"] == pytest.approx(
                0.0, abs=1e-9
            )):
            violations.append(f"with_every_product_asked_no_probability: with every product asked, no probability is left out, got {result.unassigned!r}")

    if violations:
        raise AssertionError(
            f"Validation def beam_adds_up_a_component_that_two_products_share failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_catch_all_is_offered_last_and_its_share_reaches_no_class():
    violations: list[str] = []
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    # The predicted product has one component; "None of the above" takes most of the answer.
    table = {
        "priority": _PRIORITY_ROW,
        "l1": {"c0": 0.1, "c1": 0.1, "c2": 0.8},
        "l2@c2": {"c3": 0.25, "none": 0.75},
    }
    evaluator = _TableEvaluator(table)
    classifier = _hierarchical(evaluator, max_options=widest_family + 1, catch_all=True)

    with checked(violations, "question"):
        rotated = _hierarchical(
            evaluator, max_options=widest_family + 1, catch_all=True, option_shift=1
        ).question("l2", _CHILDREN[0], catch_all=True)
        options = list(rotated.criteria)
        if options[-1] != "none" or set(options[:-1]) != {f"c{c}" for c in _CHILDREN[0]}:
            violations.append(
                "question: 'None of the above' must follow the parent's own components, "
                f"whatever the rotation, got {options!r}"
            )
        if "none" in classifier.question("l2", _CHILDREN[0]).criteria:
            violations.append("question: the option must be offered only when asked for")

    result = await classifier.predict("something else entirely")
    component = result.predictions["l2"]
    expected = _expected_child_probabilities(table, parents=[2], catch_all=True)

    with checked(violations, "single_child_is_asked"):
        asked = evaluator.calls[1]["questions"] if len(evaluator.calls) > 1 else {}
        question = asked.get("l2@c2")
        if question is None or list(question.criteria) != ["c3", "none"]:
            violations.append(
                "single_child_is_asked: with the option on, a product's only component is "
                f"offered next to it instead of being assumed, got questions {list(asked)!r}"
            )

    with checked(violations, "share_reaches_no_class"):
        if component.probs != pytest.approx(expected) or component.class_id != 3:
            violations.append(
                f"share_reaches_no_class: the option's share must be given to no component, "
                f"got {component.probs!r} instead of {expected!r}"
            )
        if component.confidence != pytest.approx(table["l2@c2"]["c3"]):
            violations.append(
                "share_reaches_no_class: confidence must be lower by the option's share, "
                f"got {component.confidence!r}"
            )

    with checked(violations, "unassigned"):
        reached = table["l1"]["c2"] * table["l2@c2"]["c3"]
        if result.unassigned.get("l2") != pytest.approx(1 - reached):
            violations.append(
                f"unassigned: everything but the {reached} that reached a component must be "
                f"reported, got {result.unassigned!r}"
            )

    with checked(violations, "first_request_unchanged"):
        if any("none" in q.criteria for q in evaluator.calls[0]["questions"].values()):
            violations.append(
                "first_request_unchanged: a head asked over all its labels needs no such option"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_narrowed_head_without_probabilities_keeps_the_answer_and_no_confidence():
    violations: list[str] = []
    table = {
        "priority": _PRIORITY_ROW,
        "l1": {"c0": 0.6, "c1": 0.3, "c2": 0.1},
        "l2@c0": {"c0": 0.2, "c1": 0.7, "c3": 0.1},
    }
    evaluator = _TableEvaluator(table, probabilities=False)
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    classifier = _hierarchical(evaluator, max_options=widest_family, beam_width=2)

    result = await classifier.predict("usb stick not recognised")
    component = result.predictions["l2"]

    with checked(violations, "without_probabilities_there_no_second"):
        if not (list(evaluator.calls[1]["questions"]) == ["l2@c0"]):
            violations.append("without_probabilities_there_no_second: without probabilities there is no second most probable product to ask within, "
                f"got {list(evaluator.calls[1]['questions'])!r}")
    with checked(violations, "model_own_choice_returned"):
        if not (component.class_id == 1):
            violations.append(f"model_own_choice_returned: the model's own choice must be returned, got class {component.class_id}")
    with checked(violations, "no_probability_made_up_where_provider"):
        if not (component.confidence is None and component.probs is None):
            violations.append(f"no_probability_made_up_where_provider: no probability must be made up where the provider gave none, got {component!r}")
    with checked(violations, "parent_was_asked_within_recorded"):
        if not (component.conditioned_on == {"l1": 0}):
            violations.append("parent_was_asked_within_recorded: the parent it was asked within must be recorded")
    with checked(violations, "no_share_can_reported_without"):
        if not (result.unassigned == {}):
            violations.append(f"no_share_can_reported_without: no share can be reported without probabilities, got {result.unassigned!r}")

    if violations:
        raise AssertionError(
            f"Validation def narrowed_head_without_probabilities_keeps_the_answer_and_no_confidence failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_construction_rejects_what_cannot_be_asked():
    violations: list[str] = []
    evaluator = _ScriptedEvaluator({})

    def _expect(label: str, error: type[Exception], build) -> None:
        with checked(violations, label):
            try:
                build()
            except error:
                return
            violations.append(f"{label}: must raise {error.__name__}, got no error")

    _expect(
        "wide_head_without_a_parent",
        ValueError,
        lambda: SystemOneClassifier("multi_lang", evaluator, _FLAT_VOCAB, max_options=2),
    )
    _expect(
        "wide_top_level_head",
        ValueError,
        lambda: SystemOneClassifier("linux_bugs", evaluator, _HIERARCHICAL_VOCAB, max_options=2),
    )
    # Two products fit two options, but one of them has three components.
    two_products = {0: "Drivers", 1: "Tools"}
    four_components = {0: "Network", 1: "USB", 2: "Sound", 3: "perf"}
    _expect(
        "family_wider_than_max_options",
        ValueError,
        lambda: SystemOneClassifier(
            "linux_bugs",
            evaluator,
            {
                "priority_encoded": {0: "high", 1: "low"},
                "label_l1_encoded": two_products,
                "label_l2_encoded": four_components,
                "label_encoded": {
                    index: f"{two_products[p]}{_SEP}{four_components[c]}"
                    for index, (p, c) in enumerate([(0, 0), (0, 1), (0, 2), (1, 3)])
                },
            },
            max_options=2,
        ),
    )
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    _expect(
        "family_too_wide_once_the_catch_all_is_added",
        ValueError,
        lambda: _hierarchical(evaluator, max_options=widest_family, catch_all=True),
    )
    _expect(
        "beam_of_no_parent",
        ValueError,
        lambda: _hierarchical(evaluator, max_options=widest_family, beam_width=0),
    )
    _expect(
        "class_ids_with_a_gap",
        ValueError,
        lambda: SystemOneClassifier(
            "multi_lang", evaluator, {**_FLAT_VOCAB, "type_encoded": {0: "Change", 2: "Problem"}}
        ),
    )
    _expect(
        "head_without_labels",
        ValueError,
        lambda: SystemOneClassifier(
            "multi_lang", evaluator, {k: v for k, v in _FLAT_VOCAB.items() if k != "type_encoded"}
        ),
    )
    _expect(
        "flattened_label_naming_an_unknown_component",
        ValueError,
        lambda: SystemOneClassifier(
            "linux_bugs",
            evaluator,
            {**_HIERARCHICAL_VOCAB, "label_encoded": {0: f"Drivers{_SEP}Bluetooth"}},
        ),
    )
    _expect(
        "unknown_corpus",
        KeyError,
        lambda: SystemOneClassifier("no_such_corpus", evaluator, _FLAT_VOCAB),
    )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.__init__ failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_answers_that_do_not_fit_the_question_are_rejected():
    violations: list[str] = []

    def _choice(key: str, probabilities: dict | None = None) -> dict:
        return {"type": "choice", "choice": key, "probabilities": probabilities or {key: 1.0}}

    good = {"type": _choice("c0"), "priority": _choice("c0"), "queue": _choice("c0")}
    cases = {
        "option_not_offered": {**good, "queue": _choice("billing")},
        "unknown_class": {**good, "queue": _choice("c99")},
        "probability_for_unknown_class": {**good, "queue": _choice("c0", {"c0": 0.5, "c99": 0.5})},
        "missing_head": {k: v for k, v in good.items() if k != "queue"},
        "wrong_answer_type": {**good, "queue": {"type": "noul", "noul": 0.9}},
    }
    for label, answers in cases.items():
        with checked(violations, label):
            try:
                await _flat(_FixedEvaluator(answers)).predict("some ticket")
            except SystemOneResponseError:
                continue
            violations.append(
                f"{label}: an answer that does not fit its question must be rejected, got no error"
            )

    with checked(violations, "well_formed_control"):
        result = await _flat(_FixedEvaluator(good)).predict("some ticket")
        if result.predictions["queue"].class_id != 0:
            violations.append("well_formed_control: a well-formed answer must be accepted")

    # A head asked within its parent's class: product 0 has components 0, 1 and 3.
    widest_family = max(len(ids) for ids in _CHILDREN.values())
    first_request = {"priority": _choice("c0"), "l1": _choice("c0")}
    narrowed_cases = {
        "narrowed_class_of_another_parent": {**first_request, "l2@c0": _choice("c2")},
        "narrowed_answer_missing": first_request,
        "narrowed_catch_all_not_offered": {
            **first_request,
            "l2@c0": _choice("c0", {"c0": 0.5, "none": 0.5}),
        },
    }
    for label, answers in narrowed_cases.items():
        with checked(violations, label):
            classifier = _hierarchical(_FixedEvaluator(answers), max_options=widest_family)
            try:
                await classifier.predict("some report")
            except SystemOneResponseError:
                continue
            violations.append(
                f"{label}: an answer that does not fit its narrowed question must be rejected, "
                "got no error"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.predict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_default_max_options_follows_the_provider():
    violations: list[str] = []
    with checked(violations, "locally_served_open_weight_models_take"):
        if not (default_max_options("ollama") == PORTABLE_CHOICE_OPTIONS):
            violations.append("locally_served_open_weight_models_take: the locally served open-weight models take the portable option width")
    with checked(violations, "llm_adapter_asked_as_open_weight_models"):
        if default_max_options(LLM_ADAPTER_PROVIDER) != default_max_options("ollama"):
            violations.append(
                "llm_adapter_asked_as_open_weight_models: the generative arm must be asked the "
                f"same option width as the open-weight models, got {default_max_options(LLM_ADAPTER_PROVIDER)}"
            )
    with checked(violations, "hosted_model_takes_api_maximum_option"):
        if not (default_max_options("cloudflare") == MAX_CHOICE_OPTIONS):
            violations.append("hosted_model_takes_api_maximum_option: the hosted model takes the API's maximum option width")

    if violations:
        raise AssertionError(
            f"Validation def default_max_options_follows_the_provider failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_for_corpus_reads_the_vocabulary_files(vocab_dir):
    violations: list[str] = []
    classifier = SystemOneClassifier.for_corpus(
        "multi_lang", _ScriptedEvaluator({}), vocab_dir=vocab_dir
    )

    with checked(violations, "corpus_heads_served_from_vocabulary"):
        if not (set(classifier.heads) == {
                "type",
                "priority",
                "queue",
            }):
            violations.append(f"corpus_heads_served_from_vocabulary: the corpus's heads must be served from its vocabulary files, got {classifier.heads!r}")
    with checked(violations, "labels_come_from_vocabulary_file_head"):
        if not (classifier.labels("type") == {
                0: "Incident",
                1: "Request",
            }):
            violations.append(f"labels_come_from_vocabulary_file_head: labels must come from the vocabulary file of the head's column, got {classifier.labels('type')!r}")

    if violations:
        raise AssertionError(
            f"Validation def for_corpus_reads_the_vocabulary_files failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _descriptions(corpus: str, heads: dict) -> LabelDescriptions:
    return LabelDescriptions(corpus=corpus, name="t", sha256="0" * 64, heads=heads, source={})


def test_descriptions_turn_every_option_into_an_object():
    violations: list[str] = []
    examples = ["I was charged twice.", "My invoice is wrong."]

    with checked(violations, "flat"):
        described = _flat(
            descriptions=_descriptions("multi_lang", {"queue": {0: {"examples": examples}}})
        )
        criteria = described.question("queue").criteria
        expected = {
            "c0": {"name": "Billing and Payments", "examples": examples},
            "c1": {"name": "IT Support"},
            "c2": {"name": "Returns and Exchanges"},
        }
        if criteria != expected:
            violations.append(
                "flat: each option must carry its label as `name` and the file's fields, and a "
                f"head without a cascade parent no parent field, got {criteria!r}"
            )

    with checked(violations, "names_only_is_unchanged"):
        plain = questions_to_wire({"queue": _flat().question("queue")})
        expected_wire = {
            "queue": {
                "type": "choice",
                "instructions": HEAD_INSTRUCTIONS["queue"],
                "criteria": {
                    "c0": "Billing and Payments",
                    "c1": "IT Support",
                    "c2": "Returns and Exchanges",
                },
            }
        }
        if plain != expected_wire:
            violations.append(
                "names_only_is_unchanged: without descriptions the request must be what it was "
                f"before they existed, got {plain!r}"
            )

    with checked(violations, "parents_are_stated"):
        hierarchical = _hierarchical(
            _ScriptedEvaluator({}), descriptions=_descriptions("linux_bugs", {})
        )
        products = {
            key: option["product"] for key, option in hierarchical.question("l2").criteria.items()
        }
        expected_products = {
            "c0": ["Drivers"],
            "c1": ["Drivers"],
            "c2": ["File System"],
            "c3": ["Drivers", "Tools"],
            "c4": ["File System"],
        }
        if products != expected_products:
            violations.append(
                "parents_are_stated: every component must name the product(s) it exists under, "
                f"read from the label vocabulary, got {products!r}"
            )
        if any("product" in option for option in hierarchical.question("l1").criteria.values()):
            violations.append("parents_are_stated: a head with no parent states none")

    with checked(violations, "catch_all_has_the_same_shape"):
        narrowed = hierarchical.question("l2", _CHILDREN[0], catch_all=True).criteria
        if narrowed["none"] != {"name": "None of the above"} or list(narrowed)[-1] != "none":
            violations.append(
                "catch_all_has_the_same_shape: among objects the catch-all is an object too, "
                f"and still last, got {narrowed!r}"
            )

    with checked(violations, "text_format"):
        as_text = _hierarchical(
            _ScriptedEvaluator({}),
            descriptions=_descriptions("linux_bugs", {"l2": {3: {"examples": examples}}}),
            description_format="text",
        )
        option = as_text.question("l2", catch_all=True).criteria
        expected_text = (
            "Other\nProduct: Drivers | Tools\n"
            "Examples: I was charged twice. | My invoice is wrong."
        )
        if option["c3"] != expected_text or option["none"] != "None of the above":
            violations.append(
                "text_format: the same content must go out as one string per option, "
                f"got {option['c3']!r} and {option['none']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.question failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_predict_reads_answers_to_described_options():
    violations: list[str] = []
    evaluator = _ScriptedEvaluator({"type": 1, "priority": 0, "queue": 2})
    classifier = _flat(
        evaluator,
        descriptions=_descriptions("multi_lang", {"queue": {2: {"examples": ["wrong size"]}}}),
    )

    result = await classifier.predict("the shoes I ordered are the wrong size")

    sent = evaluator.calls[0]["questions"]["queue"].criteria["c2"]
    with checked(violations, "described_option_what_sent"):
        if not (sent == {
                "name": "Returns and Exchanges",
                "examples": ["wrong size"],
            }):
            violations.append(f"described_option_what_sent: the described option must be what is sent, got {sent!r}")
    with checked(violations, "answer_still_maps_back_by_option_key"):
        if not (result.predictions["queue"].label == "Returns and Exchanges"):
            violations.append(f"answer_still_maps_back_by_option_key: an answer still maps back by its option key, got {result.predictions['queue']!r}")

    if violations:
        raise AssertionError(
            f"Validation def predict_reads_answers_to_described_options failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_construction_rejects_descriptions_that_do_not_fit():
    violations: list[str] = []
    cases = {
        "another_corpus": _descriptions("linux_bugs", {}),
        "unknown_head": _descriptions("multi_lang", {"l2": {0: {"examples": ["x"]}}}),
        "unknown_class": _descriptions("multi_lang", {"queue": {9: {"examples": ["x"]}}}),
        "name_is_the_classifiers": _descriptions("multi_lang", {"queue": {0: {"name": "x"}}}),
    }
    for label, descriptions in cases.items():
        with checked(violations, label):
            try:
                _flat(descriptions=descriptions)
            except ValueError:
                continue
            violations.append(f"{label}: must be refused with a ValueError, got no error")

    with checked(violations, "parent_field_is_the_classifiers"):
        try:
            _hierarchical(
                _ScriptedEvaluator({}),
                descriptions=_descriptions("linux_bugs", {"l2": {0: {"product": ["Tools"]}}}),
            )
        except ValueError:
            pass
        else:
            violations.append(
                "parent_field_is_the_classifiers: a file must not restate the hierarchy; the "
                "classifier reads it from the vocabulary"
            )

    with checked(violations, "unknown_format"):
        try:
            _flat(description_format="markdown")
        except ValueError:
            pass
        else:
            violations.append("unknown_format: an unknown description_format must be refused")

    if violations:
        raise AssertionError(
            f"Validation def SystemOneClassifier.__init__ failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
