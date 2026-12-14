"""model_cells.py on synthetic runs and predictions: which runs are a design's seed copies,
the two-level bootstrap intervals (equal to model_bootstrap.bootstrap_macro_f1's for the same
seed), and the score and raw-text cells of one corpus."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.evaluation import model_cells as pc
from tests.conftest import checked
from tests.src.evaluation.conftest import (
    noisy_labels,
    phase4_labels,
    phase4_run,
    phase4_synthetic,
)


def test_copy_groups_pick_the_copies_as_collect_copies_does():
    violations: list[str] = []
    runs = [
        # sh4 xlmr: a promoted run and two replicates, replicate 1 re-run later
        phase4_run("prom", "sh4", "xlmr", start_time=5),
        phase4_run("rep0", "sh4", "xlmr", copy=0, start_time=1),
        phase4_run("rep1-old", "sh4", "xlmr", copy=1, start_time=2),
        phase4_run("rep1-new", "sh4", "xlmr", copy=1, start_time=3),
        # tf4: an old unit and a newer parent with one child
        phase4_run("old", "tf4", "tfidf", start_time=1),
        phase4_run("parent", "tf4", "tfidf", start_time=4),
        phase4_run("child", "tf4", "tfidf", unit="parent", start_time=6),
    ]
    groups = pc.copy_groups(runs)

    with checked(violations, "replicates_replace_the_promoted_run"):
        got = [[r.run_id for r in u] for u in groups[("multi_lang", "sh4", "xlmr")]]
        if got != [["rep0"], ["rep1-new"]]:
            violations.append(
                "replicates_replace_the_promoted_run: the newest unit per replicate index, in "
                f"index order, expected [['rep0'], ['rep1-new']], got {got}"
            )

    with checked(violations, "without_replicates_the_newest_unit_whole"):
        got = [sorted(r.run_id for r in u) for u in groups[("multi_lang", "tf4", "tfidf")]]
        if got != [["child", "parent"]]:
            violations.append(
                "without_replicates_the_newest_unit_whole: a parent and its children are one "
                f"copy, expected [['child', 'parent']], got {got}"
            )

    with checked(violations, "newest_run_in_a_unit_wins_a_key"):
        unit = [
            phase4_run("a", "tf4", "tfidf", start_time=1, metrics={"k": 0.1}),
            phase4_run("b", "tf4", "tfidf", start_time=2, metrics={"k": 0.2}),
        ]
        if pc.unit_value(unit, "k") != 0.2 or pc.unit_value(unit, "absent") is not None:
            violations.append(
                f"newest_run_in_a_unit_wins_a_key: got {pc.unit_value(unit, 'k')}, expected 0.2"
            )

    if violations:
        raise AssertionError(
            f"Validation def copy_groups failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_bootstrap_intervals_agree_with_significance():
    violations: list[str] = []
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_bootstrap import bootstrap_macro_f1

    y = phase4_labels(1)
    a = [noisy_labels(y, s, 0.3) for s in (2, 3)]
    b = [noisy_labels(y, s, 0.4) for s in (4, 5, 6)]

    with checked(violations, "difference_interval_is_bootstrap_macro_f1s"):
        mine = pc.bootstrap_intervals(y, a, b, n_boot=600, seed=7)["f1"]
        theirs = bootstrap_macro_f1(y, a, b, n_boot=600, seed=7)
        if mine != pytest.approx((theirs["ci_low"], theirs["ci_high"])):
            violations.append(
                "difference_interval_is_bootstrap_macro_f1s: got "
                f"{mine}, expected ({theirs['ci_low']}, {theirs['ci_high']})"
            )

    with checked(violations, "single_design_interval_holds_its_full_sample_scores"):
        got = pc.bootstrap_intervals(y, [a[0]], n_boot=600)
        acc = float(np.mean(a[0] == y))
        f1 = float(f1_score(y, a[0], average="macro"))
        if not (
            got["accuracy"][0] < acc < got["accuracy"][1] and got["f1"][0] < f1 < got["f1"][1]
        ):
            violations.append(
                "single_design_interval_holds_its_full_sample_scores: accuracy "
                f"{acc:.3f} in {got['accuracy']}, macro F1 {f1:.3f} in {got['f1']}"
            )

    with checked(violations, "identical_designs_differ_by_exactly_zero"):
        got = pc.bootstrap_intervals(y, [a[0]], [a[0]], n_boot=200)
        if got != {"f1": (0.0, 0.0), "accuracy": (0.0, 0.0)}:
            violations.append(f"identical_designs_differ_by_exactly_zero: got {got}")

    with checked(violations, "paired_copies_cancel_their_seed_spread"):
        paired = pc.bootstrap_intervals(y, a, a, paired=True, n_boot=300)
        unpaired = pc.bootstrap_intervals(y, a, a, n_boot=300)
        if paired != {"f1": (0.0, 0.0), "accuracy": (0.0, 0.0)}:
            violations.append(
                f"paired_copies_cancel_their_seed_spread: copy k against itself, got {paired}"
            )
        if unpaired["f1"][1] - unpaired["f1"][0] <= 0:
            violations.append(
                "paired_copies_cancel_their_seed_spread: unpaired draws must keep the spread "
                f"between two different copies, got {unpaired}"
            )

    with checked(violations, "paired_needs_one_b_copy_per_a_copy"):
        try:
            pc.bootstrap_intervals(y, a, b, paired=True, n_boot=10)
            violations.append("paired_needs_one_b_copy_per_a_copy: 2 against 3 copies passed")
        except ValueError:
            pass

    with checked(violations, "same_seed_same_interval"):
        if pc.bootstrap_intervals(y, a, n_boot=300) != pc.bootstrap_intervals(y, a, n_boot=300):
            violations.append("same_seed_same_interval: two calls with one seed differ")

    if violations:
        raise AssertionError(
            f"Validation def bootstrap_intervals failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _eval_run(run_id: str, arch: str, family: str, stage: str, tags: dict, t: int = 0):
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_runs import EvalRun

    return EvalRun(run_id=run_id, corpus="multi_lang", stage=stage, arch=arch, family=family,
                   start_time=t, metrics={}, tags={"corpus": "multi_lang", **tags})


def test_with_unit_copies_merges_a_tf4_unit_and_keeps_replicated_designs(monkeypatch):
    """tf4 spreads its targets over child runs: the design's copy is the reported unit merged.
    A design with readable replicates keeps collect_copies' copies untouched."""
    violations: list[str] = []
    y = np.array([0, 1])
    logged = {"predictions_logged": "true"}
    parent = _eval_run("parent", "tfidf", "tfidf", "tf4", logged, t=1)
    child = _eval_run("child", "tfidf", "tfidf", "tf4", {**logged, "mlflow.parentRunId": "parent"}, t=2)
    promoted = _eval_run("prom", "shared", "xlmr", "sh4", logged, t=3)
    rep = _eval_run("rep", "shared", "xlmr", "sh4", {**logged, "replicate_of": "p", "replicate_idx": "0"})
    arrays = {
        "parent": {"type": {"y_true": y, "y_pred": y}},
        "child": {"queue": {"y_true": y, "y_pred": 1 - y}},
    }
    monkeypatch.setattr(
        "src.evaluation.model_predictions._fetch_predictions", lambda client, run_id: arrays[run_id]
    )
    copies = {("tfidf", "tfidf"): [arrays["parent"]], ("shared", "xlmr"): ["replicate copy"]}
    out = pc.with_unit_copies(None, copies, [parent, child, promoted], [rep], "multi_lang")

    with checked(violations, "tf4_unit_merged"):
        got = sorted(out[("tfidf", "tfidf")][0]) if len(out[("tfidf", "tfidf")]) == 1 else None
        if got != ["queue", "type"]:
            violations.append(f"tf4_unit_merged: one copy with both targets expected, got {got}")
    with checked(violations, "replicated_design_untouched"):
        if out[("shared", "xlmr")] != ["replicate copy"]:
            violations.append(f"replicated_design_untouched: got {out[('shared', 'xlmr')]}")

    if violations:
        raise AssertionError(
            f"Validation def with_unit_copies failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_score_and_raw_cells():
    violations: list[str] = []
    y, evals, raws, fetch = phase4_synthetic()
    cells = pc.score_cells(evals, "multi_lang", fetch, n_boot=300)
    raw = pc.raw_cells(raws, "multi_lang", fetch, n_boot=300)

    with checked(violations, "only_this_corpus_and_phase_four"):
        stages = {(c.stage, c.family) for c in cells.values()}
        if stages != {("tf4", "tfidf"), ("sh4", "xlmr"), ("sh4", "mbert")}:
            violations.append(f"only_this_corpus_and_phase_four: got cells for {sorted(stages)}")

    with checked(violations, "one_logged_value_per_copy"):
        got = cells["type", "xlmr", "sh4", "f1"].copies
        if got != pytest.approx((0.70, 0.71, 0.72)):
            violations.append(f"one_logged_value_per_copy: expected (0.70, 0.71, 0.72), got {got}")

    with checked(violations, "interval_only_when_every_copy_has_predictions"):
        if cells["type", "xlmr", "sh4", "f1"].ci is None:
            violations.append(
                "interval_only_when_every_copy_has_predictions: xlmr lost its interval"
            )
        if cells["type", "mbert", "sh4", "f1"].ci is not None:
            violations.append(
                "interval_only_when_every_copy_has_predictions: mbert has a copy without "
                "predictions and must draw no interval"
            )

    with checked(violations, "a_target_without_a_logged_score_has_no_cell"):
        if ("priority", "tfidf", "tf4", "f1") in cells or ("type", "xlmr", "uh4", "f1") in cells:
            violations.append("a_target_without_a_logged_score_has_no_cell: got a cell")

    with checked(violations, "raw_cell_is_raw_minus_cleaned_per_copy"):
        got = raw["type", "xlmr", "sh4", "f1"].copies
        if got != pytest.approx((-0.02, -0.01, 0.0)):
            violations.append(
                f"raw_cell_is_raw_minus_cleaned_per_copy: expected (-0.02, -0.01, 0.0), got {got}"
            )

    with checked(violations, "raw_interval_pairs_each_copy_with_itself"):
        raw_preds = [fetch(f"rx{i}", "test_raw")["type"]["y_pred"] for i in range(3)]
        clean_preds = [fetch(f"rx{i}", "test")["type"]["y_pred"] for i in range(3)]
        expected = pc.bootstrap_intervals(y, raw_preds, clean_preds, paired=True, n_boot=300)
        got = raw["type", "xlmr", "sh4", "f1"].ci
        if got != pytest.approx(expected["f1"]):
            violations.append(
                f"raw_interval_pairs_each_copy_with_itself: got {got}, expected {expected['f1']}"
            )
        if raw["type", "tfidf", "tf4", "f1"].ci != (0.0, 0.0):
            violations.append(
                "raw_interval_pairs_each_copy_with_itself: TF-IDF's raw and cleaned predictions "
                f"are equal, so its interval must be (0, 0), got "
                f"{raw['type', 'tfidf', 'tf4', 'f1'].ci}"
            )

    with checked(violations, "no_fetch_no_interval"):
        if any(c.ci is not None for c in pc.score_cells(evals, "multi_lang").values()):
            violations.append("no_fetch_no_interval: an interval was drawn without predictions")

    if violations:
        raise AssertionError(
            f"Validation def score_cells/raw_cells failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
