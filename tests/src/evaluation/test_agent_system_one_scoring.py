"""
tests/src/evaluation/test_agent_system_one_scoring.py
───────────────────────────────────────────────────────
src/evaluation/agent_system_one_scoring.py: calibration error, the per-head
and per-language scoring, hierarchical consistency, and the pairing it does
for McNemar's test. Also the hand-built rows, vocabulary and keyword-driven
evaluator the other System One benchmark tests import.

Everything runs on hand-built rows and a keyword-driven evaluator: no corpus
file is read, no provider is called, and nothing is written outside tmp_path.
"""

import httpx
import numpy as np
import pytest

from lib.system_one_client import FakeSystemOneClient
from src.config.etl import ABSENT_LABEL, GLOBAL_LANG_TO_ID
from src.evaluation.agent_system_one_requests import classify_rows, run
from src.evaluation.agent_system_one_scoring import (
    ECE_BINS,
    Rows,
    classification_metrics,
    compare_with,
    expected_calibration_error,
    global_comparison,
    score,
)
from src.evaluation.model_predictions import MisalignedPredictionsError
from src.model.system_one_classifier import SystemOneClassifier
from src.schema.system_one import SystemOneResponse
from tests.conftest import checked

_VOCAB = {
    "type_encoded": {0: "Incident", 1: "Request"},
    "priority_encoded": {0: "low", 1: "high"},
    "label_encoded": {0: "Billing", 1: "Network", 2: "Returns"},
}
_TOP_SHARE = 0.8


class _KeywordEvaluator:
    """Chooses, for each question, the option whose label occurs in the
    ticket text (the first option when none does), with probability
    _TOP_SHARE. Counts requests, and fails the first `fail_first` of them
    with `error` (a refused connection unless another is given)."""

    def __init__(
        self,
        fail_first: int = 0,
        model: str = "keyword-1.0",
        error: Exception | None = None,
    ) -> None:
        self.requests = 0
        self._fail_first = fail_first
        self._model = model
        self._error = error or httpx.ConnectError("connection refused (test)")

    async def evaluate(self, *, state, questions) -> SystemOneResponse:
        self.requests += 1
        if self.requests <= self._fail_first:
            raise self._error
        text = state["ticket"].lower()
        answers = {}
        for head, question in questions.items():
            offered = list(question.criteria)
            chosen = next(
                (key for key in offered if question.criteria[key].lower() in text), offered[0]
            )
            rest = (1 - _TOP_SHARE) / (len(offered) - 1)
            answers[head] = {
                "type": "choice",
                "choice": chosen,
                "probabilities": {key: (_TOP_SHARE if key == chosen else rest) for key in offered},
            }
        return SystemOneResponse.model_validate(
            {
                "model": self._model,
                "answers": answers,
                "usage": {"input_tokens": 50, "output_tokens": len(answers)},
            }
        )


def _rows() -> Rows:
    """Five tickets: the keyword evaluator gets the queue of the first four
    right and of the fifth wrong; the fourth has no type label."""
    texts = [
        "Incident: billing shows a double charge, high priority",
        "Request: network access for a new colleague, low priority",
        "Incident: returns label will not print, high priority",
        "network is down in building B, high priority",
        "Request: a question with no queue word in it, low priority",
    ]
    en, de = GLOBAL_LANG_TO_ID["en"], GLOBAL_LANG_TO_ID["de"]
    return Rows(
        texts=texts,
        labels={
            "type": np.array([0, 1, 0, ABSENT_LABEL, 1]),
            "priority": np.array([1, 0, 1, 1, 0]),
            "queue": np.array([0, 1, 2, 1, 2]),
        },
        lang_ids=np.array([en, en, de, de, en]),
        row_ids=np.array([10, 11, 12, 13, 14]),
    )


def _classifier(evaluator) -> SystemOneClassifier:
    return SystemOneClassifier("multi_lang", evaluator, _VOCAB)


def test_expected_calibration_error():
    violations: list[str] = []

    with checked(violations, "calibrated"):
        # Ten predictions at 0.8 confidence, eight correct: no gap.
        error = expected_calibration_error(np.full(10, 0.8), np.array([1] * 8 + [0] * 2))
        if error != pytest.approx(0.0):
            violations.append(f"calibrated: accuracy equal to confidence must give 0, got {error}")

    with checked(violations, "confidently_wrong"):
        error = expected_calibration_error(np.full(4, 1.0), np.zeros(4))
        if error != pytest.approx(1.0):
            violations.append(
                f"confidently_wrong: certain and always wrong must give 1, got {error}"
            )

    with checked(violations, "two_bins"):
        # Half at 0.9 and all correct (gap 0.1), half at 0.6 and half correct (gap 0.1).
        confidence = np.array([0.9, 0.9, 0.6, 0.6])
        correct = np.array([1, 1, 1, 0])
        error = expected_calibration_error(confidence, correct)
        if error != pytest.approx(0.1):
            violations.append(f"two_bins: share-weighted mean gap must be 0.1, got {error}")

    with checked(violations, "boundaries"):
        # 0.0 and 1.0 must each land in a bin, whatever the bin count.
        error = expected_calibration_error(np.array([0.0, 1.0]), np.array([0, 1]), n_bins=ECE_BINS)
        if error != pytest.approx(0.0):
            violations.append(f"boundaries: the end points must be binned, got {error}")

    with checked(violations, "empty"):
        try:
            expected_calibration_error(np.array([]), np.array([]))
        except ValueError:
            pass
        else:
            violations.append("empty: no predictions must be an error, not a silent 0")

    if violations:
        raise AssertionError(
            f"Validation def expected_calibration_error failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_score_reports_per_head_and_per_language_figures():
    violations: list[str] = []
    rows = _rows()
    classifier = _classifier(_KeywordEvaluator())
    results, _, _ = await classify_rows(classifier, rows.texts, retry_wait=0)

    summary, predictions = score(rows, results, classifier)

    with checked(violations, "counts"):
        counts = (summary["n_rows"], summary["n_answered"], summary["n_failed"])
        if counts != (5, 5, 0):
            violations.append(f"counts: five rows, all answered, expected, got {counts!r}")

    with checked(violations, "queue"):
        queue = summary["heads"]["queue"]
        if queue["n"] != 5 or queue["accuracy"] != pytest.approx(0.8):
            violations.append(
                f"queue: four of five queue predictions are right, got n={queue['n']} "
                f"accuracy={queue['accuracy']}"
            )
        expected = classification_metrics(
            predictions["queue"]["y_true"], predictions["queue"]["y_pred"]
        )
        if queue["macro_f1"] != pytest.approx(expected["macro_f1"]):
            violations.append("queue: macro-F1 must be computed on the head's own predictions")
        if queue["mean_confidence"] != pytest.approx(_TOP_SHARE):
            violations.append(
                f"queue: mean confidence must be the mean chosen-class probability, "
                f"got {queue['mean_confidence']}"
            )
        if queue["ece"] != pytest.approx(0.0):
            violations.append(
                f"queue: 0.8 confidence at 0.8 accuracy is calibrated, got ece={queue['ece']}"
            )
        if "majority_accuracy" not in queue or "random_macro_f1" not in queue:
            violations.append("queue: the uninformed baseline must be reported next to the scores")

    with checked(violations, "absent_label_excluded"):
        type_record = predictions["type"]
        if summary["heads"]["type"]["n"] != 4 or list(type_record["row_id"]) != [10, 11, 12, 14]:
            violations.append(
                "absent_label_excluded: a row without a label for a head must be left out of "
                f"that head only, got row_ids {list(type_record['row_id'])!r}"
            )

    with checked(violations, "record_shape"):
        record = predictions["queue"]
        if set(record) != {"y_true", "y_pred", "row_id", "proba"}:
            violations.append(f"record_shape: unexpected keys {sorted(record)!r}")
        elif record["proba"].shape != (5, len(_VOCAB["label_encoded"])):
            violations.append(
                f"record_shape: one probability per row and class expected, got {record['proba'].shape}"
            )
        elif list(record["row_id"]) != list(rows.row_ids):
            violations.append("record_shape: row_id must carry each row's index in its split")

    with checked(violations, "by_language"):
        by_language = summary["heads"]["queue"].get("by_language", {})
        if set(by_language) != {"en", "de"}:
            violations.append(
                f"by_language: both languages must be reported, got {sorted(by_language)!r}"
            )
        elif (by_language["en"]["n"], by_language["de"]["n"]) != (3, 2):
            violations.append(
                f"by_language: rows must be split by their language, got "
                f"{(by_language['en']['n'], by_language['de']['n'])!r}"
            )
        elif by_language["de"]["accuracy"] != pytest.approx(1.0):
            violations.append("by_language: both German queue predictions are right")

    if violations:
        raise AssertionError(
            f"Validation def score failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _tree_vocab() -> dict:
    """Two products with two components each: four components do not fit a
    model that takes three options, and each product's two (plus a catch-all)
    do."""
    from src.config.etl import HIERARCHICAL_CONCATENATION

    sep = HIERARCHICAL_CONCATENATION.decode()
    pairs = [("Drivers", "Network"), ("Drivers", "USB"), ("Tools", "perf"), ("Tools", "trace")]
    return {
        "priority_encoded": {0: "high", 1: "low"},
        "label_l1_encoded": {0: "Drivers", 1: "Tools"},
        "label_l2_encoded": {index: child for index, (_, child) in enumerate(pairs)},
        "label_encoded": {index: f"{p}{sep}{c}" for index, (p, c) in enumerate(pairs)},
    }


_TREE_MAX_OPTIONS = 3


async def test_run_reports_how_a_narrowed_head_was_asked():
    violations: list[str] = []
    classifier = SystemOneClassifier(
        "linux_bugs",
        _KeywordEvaluator(),
        _tree_vocab(),
        max_options=_TREE_MAX_OPTIONS,
        beam_width=2,
        catch_all=True,
    )
    rows = Rows(
        texts=["drivers: usb stick is not recognised, high", "tools: perf crashes on start, low"],
        labels={
            "priority": np.array([0, 1]),
            "l1": np.array([0, 1]),
            "l2": np.array([1, 2]),
            "flattened": np.array([1, 2]),
        },
        lang_ids=np.zeros(2, dtype=np.int64),
        row_ids=np.arange(2),
    )

    summary, predictions = await run(classifier, rows, retry_wait=0)

    with checked(violations, "settings"):
        settings = (summary["second_request"], summary["beam_width"], summary["catch_all"])
        if settings != (["l2"], 2, True):
            violations.append(
                f"settings: how the narrowed head was asked must be recorded, got {settings!r}"
            )

    with checked(violations, "answers"):
        if summary["n_answered"] != 2 or summary["requests"] != 4:
            violations.append(
                "answers: each row takes two requests whatever the number of parents asked, "
                f"got {summary['n_answered']} rows in {summary['requests']} requests"
            )
        if summary["heads"]["l2"]["accuracy"] != pytest.approx(1.0):
            violations.append(
                f"answers: both components are named in their ticket, got "
                f"accuracy {summary['heads']['l2']['accuracy']}"
            )

    with checked(violations, "mean_unassigned"):
        # Both products are asked, so only the catch-all's share is left over:
        # one of the two options the evaluator did not choose.
        expected = (1 - _TOP_SHARE) / 2
        if summary.get("mean_unassigned") != {"l2": pytest.approx(expected)}:
            violations.append(
                f"mean_unassigned: the share that reached no component must be {expected}, "
                f"got {summary.get('mean_unassigned')!r}"
            )

    with checked(violations, "probabilities_below_one"):
        totals = predictions["l2"]["proba"].sum(axis=1)
        if not np.allclose(totals, 1 - expected, atol=1e-6):
            violations.append(
                "probabilities_below_one: the catch-all's share must be missing from the "
                f"head's probabilities, got row sums {totals!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_hierarchical_consistency_counts_valid_pairs():
    from src.config.etl import HIERARCHICAL_CONCATENATION
    from src.model.system_one_classifier import Classification
    from src.schema.app import HeadPrediction

    sep = HIERARCHICAL_CONCATENATION.decode()
    vocab = {
        "priority_encoded": {0: "high", 1: "low"},
        "label_l1_encoded": {0: "Drivers", 1: "Tools"},
        "label_l2_encoded": {0: "Network", 1: "USB", 2: "perf"},
        "label_encoded": {0: f"Drivers{sep}Network", 1: f"Drivers{sep}USB", 2: f"Tools{sep}perf"},
    }
    classifier = SystemOneClassifier("linux_bugs", FakeSystemOneClient(), vocab)

    def _result(l1: int, l2: int) -> Classification:
        def _head(class_id: int) -> HeadPrediction:
            return HeadPrediction(label=str(class_id), class_id=class_id, confidence=0.9)

        return Classification(
            predictions={"priority": _head(0), "l1": _head(l1), "l2": _head(l2)},
            model="m",
            requests=1,
            input_tokens=0,
            output_tokens=0,
        )

    rows = Rows(
        texts=["a", "b", "c", "d"],
        labels={
            head: np.zeros(4, dtype=np.int64) for head in ("priority", "l1", "l2", "flattened")
        },
        lang_ids=np.zeros(4, dtype=np.int64),
        row_ids=np.arange(4),
    )
    # Three valid product-component pairs and one that does not exist (Tools, USB).
    results = [_result(0, 0), _result(0, 1), _result(1, 2), _result(1, 1)]

    summary, _ = score(rows, results, classifier)

    assert summary["hierarchical_consistency"] == {"l1->l2": pytest.approx(0.75)}, (
        "three of four predicted product-component pairs exist in the hierarchy, "
        f"got {summary.get('hierarchical_consistency')!r}"
    )


def test_compare_with_pairs_rows_on_row_id():
    violations: list[str] = []
    ours = {
        "queue": {
            "y_true": np.array([0, 1, 2, 1]),
            "y_pred": np.array([0, 1, 2, 0]),
            "row_id": np.array([10, 11, 12, 13]),
        }
    }

    with checked(violations, "subset_in_another_order"):
        theirs = {
            "queue": {
                "y_true": np.array([1, 0, 1]),
                "y_pred": np.array([1, 0, 1]),
                "row_id": np.array([13, 10, 11]),
            },
            "type": {"y_true": np.array([0]), "y_pred": np.array([0]), "row_id": np.array([10])},
        }
        rows = compare_with(ours, theirs)
        if [row["head"] for row in rows] != ["queue"]:
            violations.append(
                f"subset_in_another_order: only heads both records hold are compared, "
                f"got {[row['head'] for row in rows]!r}"
            )
        elif rows[0]["n_rows"] != 3:
            violations.append(
                f"subset_in_another_order: the three shared rows must be paired, got {rows[0]['n_rows']}"
            )
        elif (rows[0]["system_one"]["accuracy"], rows[0]["other"]["accuracy"]) != (
            pytest.approx(2 / 3),
            pytest.approx(1.0),
        ):
            violations.append(
                "subset_in_another_order: each side must be scored on the paired rows, got "
                f"{(rows[0]['system_one']['accuracy'], rows[0]['other']['accuracy'])!r}"
            )
        elif rows[0]["n_discordant"] != 1:
            violations.append(
                f"subset_in_another_order: one row is right on one side only, "
                f"got {rows[0]['n_discordant']}"
            )

    with checked(violations, "different_labels_for_the_same_row"):
        theirs = {
            "queue": {
                "y_true": np.array([2, 2, 2, 2]),
                "y_pred": np.array([0, 1, 2, 0]),
                "row_id": np.array([10, 11, 12, 13]),
            }
        }
        try:
            compare_with(ours, theirs)
        except MisalignedPredictionsError:
            pass
        else:
            violations.append(
                "different_labels_for_the_same_row: records from different splits must be "
                "refused, got no error"
            )

    with checked(violations, "no_shared_row"):
        theirs = {
            "queue": {"y_true": np.array([0]), "y_pred": np.array([0]), "row_id": np.array([99])}
        }
        try:
            compare_with(ours, theirs)
        except MisalignedPredictionsError:
            pass
        else:
            violations.append("no_shared_row: nothing to pair must be an error, got none")

    with checked(violations, "no_row_id_and_another_length"):
        theirs = {"queue": {"y_true": np.array([0, 1]), "y_pred": np.array([0, 1])}}
        try:
            compare_with(ours, theirs)
        except MisalignedPredictionsError:
            pass
        else:
            violations.append(
                "no_row_id_and_another_length: rows that cannot be identified must not be paired"
            )

    if violations:
        raise AssertionError(
            f"Validation def compare_with failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_global_comparison_averages_the_heads_that_were_paired():
    violations: list[str] = []
    rows = [
        {
            "head": "queue",
            "system_one": {"accuracy": 0.5, "macro_f1": 0.4, "macro_recall": 0.6},
            "other": {"accuracy": 0.9, "macro_f1": 0.8, "macro_recall": 0.7},
        },
        {
            "head": "type",
            "system_one": {"accuracy": 0.7, "macro_f1": 0.6, "macro_recall": 0.8},
            "other": {"accuracy": 0.7, "macro_f1": 0.6, "macro_recall": 0.9},
        },
    ]

    paired = global_comparison(rows)

    with checked(violations, "heads_averaged_named"):
        if not (paired["heads"] == ["queue", "type"]):
            violations.append(f"heads_averaged_named: the heads averaged must be named, got {paired!r}")
    with checked(violations, "each_side_mean_over_paired_heads"):
        if not ((paired["system_one"]["macro_f1"], paired["other"]["macro_f1"]) == (
                pytest.approx(0.5),
                pytest.approx(0.7),
            )):
            violations.append(f"each_side_mean_over_paired_heads: each side's mean over the paired heads, got {paired!r}")
    with checked(violations, "nothing_compared_gives_nothing_average"):
        if not (global_comparison([]) is None):
            violations.append("nothing_compared_gives_nothing_average: nothing compared gives nothing to average")

    if violations:
        raise AssertionError(
            f"Validation def global_comparison_averages_the_heads_that_were_paired failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
