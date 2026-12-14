"""
Tests for src/evaluation/model_significance.py: McNemar's test comparator.

contingency_table/mcnemar_test are pure numpy math; compare_runs/compare_all mock only the
MLflow client (the I/O boundary), never this module's own math. Artifact helpers:
test_model_predictions.py.
"""

from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest

from src.evaluation.model_predictions import RunInfo
from src.evaluation.model_significance import (
    compare_all,
    compare_replicates,
    compare_runs,
    contingency_table,
    mcnemar_per_index,
    mcnemar_test,
)
from src.evaluation.stats_utils import holm_correct
from tests.conftest import checked
from tests.src.evaluation.test_model_bootstrap import _queue_copy
from tests.src.evaluation.test_model_predictions import _client_with_artifact, _run_mock


def test_contingency_table_counts_agreement_and_disagreement_cells():
    violations: list[str] = []
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred_a = np.array([0, 0, 1, 1, 1, 0])  # correct: T T F T T F
    y_pred_b = np.array([0, 1, 1, 1, 0, 1])  # correct: T F F T F T
    table = contingency_table(y_true, y_pred_a, y_pred_b)
    with checked(violations, "contingency_table_account_for_every_row"):
        if not (table.sum() == 6):
            violations.append("contingency_table_account_for_every_row: the contingency table must account for every row exactly once")
    with checked(violations, "contingency_table_always_return_2x2"):
        if not (table.shape == (2, 2)):
            violations.append("contingency_table_always_return_2x2: contingency_table must always return a 2x2 correct/incorrect table")
    # idx0: both correct; idx1: A right/B wrong; idx2: both wrong;
    # idx3: both correct; idx4: A right/B wrong; idx5: A wrong/B right
    with checked(violations, "both_correct_cell_count_rows_where_both"):
        if not (table[0, 0] == 2):
            violations.append("both_correct_cell_count_rows_where_both: both-correct cell must count rows where A and B are both right (idx0, idx3)")
    with checked(violations, "right_wrong_cell_count_rows_where_only"):
        if not (table[0, 1] == 2):
            violations.append("right_wrong_cell_count_rows_where_only: A-right/B-wrong cell must count rows where only A is correct (idx1, idx4)")
    with checked(violations, "wrong_right_cell_count_rows_where_only"):
        if not (table[1, 0] == 1):
            violations.append("wrong_right_cell_count_rows_where_only: A-wrong/B-right cell must count rows where only B is correct (idx5)")
    with checked(violations, "both_wrong_cell_count_rows_where_both"):
        if not (table[1, 1] == 1):
            violations.append("both_wrong_cell_count_rows_where_both: both-wrong cell must count rows where A and B are both incorrect (idx2)")

    if violations:
        raise AssertionError(
            f"Validation def contingency_table_counts_agreement_and_disagreement_cells failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_mcnemar_test():
    """Pins mcnemar_test across three independent scenarios: identical predictions
    give zero discordance, maximally asymmetric discordance is significant via the
    chi-square approximation, and a small sample falls back to the exact binomial
    test."""
    violations: list[str] = []

    with checked(violations, "identical_predictions_gives_no_discordance"):
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 1])
        result = mcnemar_test(y_true, y_pred, y_pred)
        if result["n_discordant"] != 0:
            violations.append(
                f"identical_predictions_gives_no_discordance: identical predictions must "
                f"produce zero discordant pairs, got {result['n_discordant']!r}"
            )
        if result["p_value"] != 1.0:
            violations.append(
                f"identical_predictions_gives_no_discordance: zero discordant pairs must "
                f"yield p_value=1.0, got {result['p_value']!r}"
            )

    with checked(violations, "all_discordant_favoring_one_model_is_significant"):
        # A always correct, B always wrong -> maximally asymmetric discordance
        y_true = np.zeros(30, dtype=int)
        y_pred_a = np.zeros(30, dtype=int)
        y_pred_b = np.ones(30, dtype=int)
        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        if result["n_discordant"] != 30:
            violations.append(
                f"all_discordant_favoring_one_model_is_significant: every disagreeing row "
                f"must count as discordant, got {result['n_discordant']!r}"
            )
        if not result["p_value"] < 0.001:
            violations.append(
                f"all_discordant_favoring_one_model_is_significant: maximally asymmetric "
                f"discordance must yield a highly significant p-value, got {result['p_value']!r}"
            )
        if result["exact"] is not False:
            violations.append(
                f"all_discordant_favoring_one_model_is_significant: n_discordant >= 25 must "
                f"use the chi-square approximation, not the exact test, got exact={result['exact']!r}"
            )

    with checked(violations, "small_sample_uses_exact_binomial_test"):
        y_true = np.array([0, 0, 0, 0, 0, 0])
        y_pred_a = np.array([0, 0, 0, 0, 0, 1])  # 1 wrong
        y_pred_b = np.array([1, 1, 0, 0, 0, 0])  # 2 wrong, disjoint from A's error
        result = mcnemar_test(y_true, y_pred_a, y_pred_b)
        if result["exact"] is not True:
            violations.append(
                f"small_sample_uses_exact_binomial_test: n_discordant below the chi-square "
                f"threshold must use the exact binomial test, got exact={result['exact']!r}"
            )
        if result["n_discordant"] != 3:
            violations.append(
                f"small_sample_uses_exact_binomial_test: the disjoint error rows (1 from A, "
                f"2 from B) must total 3 discordant pairs, got {result['n_discordant']!r}"
            )
        if not 0.0 <= result["p_value"] <= 1.0:
            violations.append(
                f"small_sample_uses_exact_binomial_test: a p-value must always lie within "
                f"[0, 1], got {result['p_value']!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def mcnemar_test failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_runs(tmp_path):
    """Pins compare_runs across two independent scenarios: a significant difference
    is detected and the higher-accuracy run named winner, and misaligned test sets
    raise rather than silently compare mismatched rows."""
    violations: list[str] = []

    with checked(violations, "detects_significant_difference_and_names_winner"):
        y_true = np.zeros(30, dtype=int)
        preds_a = {"priority": {"y_true": y_true, "y_pred": np.zeros(30, dtype=int)}}  # always correct
        preds_b = {"priority": {"y_true": y_true, "y_pred": np.ones(30, dtype=int)}}  # always wrong
        _client_with_artifact(tmp_path, preds_a, "run-a")
        _client_with_artifact(tmp_path, preds_b, "run-b")
        client = MagicMock()
        client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

        run_a = RunInfo(run_id="run-a", stage="tf4", arch="tfidf", family="tfidf", corpus="multi_lang")
        run_b = RunInfo(run_id="run-b", stage="sh4", arch="shared", family="xlmr", corpus="multi_lang")
        result = compare_runs(client, run_a, run_b, head="priority")

        if result["significant"] is not True:
            violations.append(
                f"detects_significant_difference_and_names_winner: always-correct vs. "
                f"always-wrong predictions must be flagged significant, got {result['significant']!r}"
            )
        if result["winner"] != "tfidf/tfidf@tf4":
            violations.append(
                f"detects_significant_difference_and_names_winner: the model with higher "
                f"accuracy (run_a/tfidf) must be named winner by its display label, got "
                f"{result['winner']!r}"
            )
        if result["acc_a"] != 1.0:
            violations.append(
                f"detects_significant_difference_and_names_winner: run_a's reported accuracy "
                f"must match its always-correct predictions (1.0), got {result['acc_a']!r}"
            )
        if result["acc_b"] != 0.0:
            violations.append(
                f"detects_significant_difference_and_names_winner: run_b's reported accuracy "
                f"must match its always-wrong predictions (0.0), got {result['acc_b']!r}"
            )

    with checked(violations, "raises_on_misaligned_test_sets"):
        preds_a = {"priority": {"y_true": np.zeros(10, dtype=int), "y_pred": np.zeros(10, dtype=int)}}
        preds_b = {"priority": {"y_true": np.zeros(8, dtype=int), "y_pred": np.zeros(8, dtype=int)}}
        _client_with_artifact(tmp_path, preds_a, "run-a2")
        _client_with_artifact(tmp_path, preds_b, "run-b2")
        client = MagicMock()
        client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

        run_a = RunInfo(run_id="run-a2", stage="tf4", arch="tfidf", family="tfidf", corpus="multi_lang")
        run_b = RunInfo(run_id="run-b2", stage="sh4", arch="shared", family="xlmr", corpus="multi_lang")
        try:
            compare_runs(client, run_a, run_b, head="priority")
        except ValueError as exc:
            if "row count mismatch" not in str(exc):
                violations.append(
                    f"raises_on_misaligned_test_sets: expected 'row count mismatch' in the "
                    f"raised ValueError, got {exc!r}"
                )
        else:
            violations.append(
                "raises_on_misaligned_test_sets: misaligned test sets must raise ValueError, "
                "but no exception was raised"
            )

    if violations:
        raise AssertionError(
            f"Validation def compare_runs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_all(tmp_path):
    """Pins compare_all across three independent scenarios: runs missing the
    predictions_logged tag are filtered out, no eval runs found returns an empty
    (but fully-schemad) frame, and results from multiple calls (e.g. one per corpus)
    can always be concatenated even when winner is null."""
    violations: list[str] = []

    with checked(violations, "filters_runs_missing_predictions_artifact"):
        # Runs without the predictions_logged tag never reach the comparator --
        # compare_all only searches tags.predictions_logged = 'true', so a
        # pre-migration eval run (no predictions artifact at all) must not surface
        # as a downloadable-but-empty artifact / crash the sweep.
        y_true = np.array([0, 1, 0, 1])
        preds_a = {"priority": {"y_true": y_true, "y_pred": y_true.copy()}}
        preds_b = {"priority": {"y_true": y_true, "y_pred": 1 - y_true}}
        _client_with_artifact(tmp_path, preds_a, "run-a")
        _client_with_artifact(tmp_path, preds_b, "run-b")

        client = MagicMock()
        client.search_runs.return_value = [
            _run_mock("run-a", "tfidf", "tf4"),
            _run_mock("run-b", "xlmr", "sh4"),
        ]
        client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

        df = compare_all(client, experiment_ids="exp", corpus="multi_lang")

        if df.height != 1:
            violations.append(
                f"filters_runs_missing_predictions_artifact: exactly one comparison row must "
                f"be produced for the one valid run pair, got height={df.height!r}"
            )
        else:
            row = df.row(0, named=True)
            models = {row["model_a"], row["model_b"]}
            if models != {"tfidf", "xlmr"}:
                violations.append(
                    f"filters_runs_missing_predictions_artifact: the compared pair must be "
                    f"the two tagged model families, got {models!r}"
                )
            if row["n_discordant"] != 4:
                violations.append(
                    f"filters_runs_missing_predictions_artifact: all 4 rows disagree between "
                    f"the two runs' predictions, so all must count as discordant, got "
                    f"{row['n_discordant']!r}"
                )

    with checked(violations, "returns_empty_frame_when_no_eval_runs_found"):
        client = MagicMock()
        client.search_runs.return_value = []
        df = compare_all(client, experiment_ids="exp", corpus="multi_lang")
        if df.height != 0:
            violations.append(
                f"returns_empty_frame_when_no_eval_runs_found: no eval runs found must "
                f"produce zero comparison rows, not raise, got height={df.height!r}"
            )
        if "p_raw" not in df.columns or "p_holm" not in df.columns:
            violations.append(
                f"returns_empty_frame_when_no_eval_runs_found: an empty result must still "
                f"carry the full expected schema, including p_raw/p_holm, got "
                f"columns={df.columns!r}"
            )

    with checked(violations, "results_concat_across_corpora_when_all_pairs_nonsignificant"):
        # Regression guard: when every pair in a result is non-significant, `winner`
        # is None for every row and a naive pl.DataFrame(rows) infers dtype Null for
        # that column -- which then fails to pl.concat() against another corpus's
        # populated frame (Utf8 winner) or the empty-frame schema. compare_all must
        # apply a fixed schema so results from multiple compare_all() calls (e.g. one
        # per corpus, as the eda dashboard does) can always be concatenated.
        y_true = np.array([0, 1, 0, 1])
        preds_a = {"priority": {"y_true": y_true, "y_pred": y_true.copy()}}
        preds_b = {"priority": {"y_true": y_true, "y_pred": 1 - y_true}}  # small n -> not significant
        _client_with_artifact(tmp_path, preds_a, "run-a3")
        _client_with_artifact(tmp_path, preds_b, "run-b3")

        client = MagicMock()
        client.search_runs.return_value = [
            _run_mock("run-a3", "tfidf", "tf4"), _run_mock("run-b3", "xlmr", "sh4"),
        ]
        client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

        df_populated = compare_all(client, experiment_ids="exp", corpus="multi_lang")
        if df_populated.height != 1:
            violations.append(
                f"results_concat_across_corpora_when_all_pairs_nonsignificant: compare_all "
                f"must still produce one row even for a non-significant pair, got "
                f"height={df_populated.height!r}"
            )
        if df_populated["winner"].null_count() != 1:
            violations.append(
                f"results_concat_across_corpora_when_all_pairs_nonsignificant: a "
                f"non-significant result must have a null winner, not an empty string or "
                f"arbitrary pick, got null_count={df_populated['winner'].null_count()!r}"
            )

        empty_client = MagicMock()
        empty_client.search_runs.return_value = []
        df_empty = compare_all(empty_client, experiment_ids="exp", corpus="linux_bugs")

        try:
            merged = pl.concat([df_populated, df_empty])
        except Exception as exc:  # pylint: disable=broad-exception-caught
            violations.append(
                f"results_concat_across_corpora_when_all_pairs_nonsignificant: a populated "
                f"frame (null winner) and an empty frame must share a fixed schema so "
                f"pl.concat doesn't raise, got {type(exc).__name__}: {exc}"
            )
        else:
            if merged.height != 1:
                violations.append(
                    f"results_concat_across_corpora_when_all_pairs_nonsignificant: the "
                    f"concatenated frame must keep the one populated row, got "
                    f"height={merged.height!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def compare_all failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_runs_reports_macro_f1_and_arch_stage_for_labeling(tmp_path):
    """B4: compare_runs must report macro-F1 (the default winner metric) alongside
    accuracy, and must surface arch_a/arch_b/stage_a/stage_b so a caller can build an
    (arch, family, stage) display label: sh4 and uh4 both tag model_name=family, so
    model_a/model_b alone can't disambiguate a same-family sh4-vs-uh4 pair."""
    violations: list[str] = []

    y_true = np.zeros(30, dtype=int)
    preds_a = {"priority": {"y_true": y_true, "y_pred": np.zeros(30, dtype=int)}}  # always correct
    preds_b = {"priority": {"y_true": y_true, "y_pred": np.ones(30, dtype=int)}}  # always wrong
    _client_with_artifact(tmp_path, preds_a, "run-sh4")
    _client_with_artifact(tmp_path, preds_b, "run-uh4")
    client = MagicMock()
    client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

    run_a = RunInfo(run_id="run-sh4", stage="sh4", arch="shared", family="mbert", corpus="multi_lang")
    run_b = RunInfo(
        run_id="run-uh4", stage="uh4", arch="independent", family="mbert", corpus="multi_lang"
    )
    result = compare_runs(client, run_a, run_b, head="priority")

    # McNemar tests per-ticket correctness (accuracy); macro-F1 has its own paired bootstrap.
    with checked(violations, "winner_metric_default"):
        if result["winner_metric"] != "accuracy":
            violations.append(
                f"winner_metric_default: winner_metric must default to 'accuracy', "
                f"got {result['winner_metric']!r}"
            )
    with checked(violations, "macro_f1_reported"):
        if result["macro_f1_a"] != 1.0 or result["macro_f1_b"] != 0.0:
            violations.append(
                f"macro_f1_reported: macro_f1_a/macro_f1_b must reflect always-correct/always-wrong "
                f"predictions (1.0/0.0), got {result['macro_f1_a']!r}/{result['macro_f1_b']!r}"
            )
    with checked(violations, "accuracy_reported"):
        if result["acc_a"] != 1.0 or result["acc_b"] != 0.0:
            violations.append(
                f"accuracy_reported: accuracy must still be reported alongside macro-F1, got "
                f"{result['acc_a']!r}/{result['acc_b']!r}"
            )
    with checked(violations, "run_a_label_fields"):
        if (result["arch_a"], result["stage_a"]) != ("shared", "sh4"):
            violations.append(
                f"run_a_label_fields: arch_a/stage_a must carry run_a's architecture/stage so a "
                f"caller can disambiguate a same-family pair, got "
                f"{(result['arch_a'], result['stage_a'])!r}"
            )
    with checked(violations, "run_b_label_fields"):
        if (result["arch_b"], result["stage_b"]) != ("independent", "uh4"):
            violations.append(
                f"run_b_label_fields: arch_b/stage_b must carry run_b's architecture/stage, got "
                f"{(result['arch_b'], result['stage_b'])!r}"
            )
    with checked(violations, "aligned_not_flagged"):
        if result["misaligned"] is not False:
            violations.append(
                f"aligned_not_flagged: a normal aligned comparison must have misaligned=False, "
                f"got {result['misaligned']!r}"
            )

    if violations:
        raise AssertionError(
            "Validation def compare_runs (macro-F1/label fields) failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_compare_all_isolates_misaligned_pair_and_continues(tmp_path):
    """B4: one misaligned pair inside compare_all's pairwise sweep must not abort the
    whole comparison: it should be recorded as one misaligned=True row while every
    other (aligned) pair still gets a real comparison."""
    violations: list[str] = []

    y_true = np.array([0, 1, 0, 1])
    preds_a = {"priority": {"y_true": y_true, "y_pred": y_true.copy()}}
    preds_b = {"priority": {"y_true": y_true, "y_pred": 1 - y_true}}
    # run-c's test split has a different row count for "priority" -- misaligned vs. both.
    preds_c = {"priority": {"y_true": np.zeros(7, dtype=int), "y_pred": np.zeros(7, dtype=int)}}
    _client_with_artifact(tmp_path, preds_a, "run-a")
    _client_with_artifact(tmp_path, preds_b, "run-b")
    _client_with_artifact(tmp_path, preds_c, "run-c")

    client = MagicMock()
    client.search_runs.return_value = [
        _run_mock("run-a", "tfidf", "tf4"),
        _run_mock("run-b", "xlmr", "sh4"),
        _run_mock("run-c", "mbert", "sh4"),
    ]
    client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

    df = compare_all(client, experiment_ids="exp", corpus="multi_lang")

    with checked(violations, "one_row_per_pair"):
        if df.height != 3:
            violations.append(
                f"one_row_per_pair: 3 runs must yield 3 pairwise rows (a-b, a-c, b-c), "
                f"got height={df.height!r}"
            )
    with checked(violations, "misaligned_pairs_recorded"):
        misaligned_rows = df.filter(df["misaligned"])
        if misaligned_rows.height != 2:
            violations.append(
                f"misaligned_pairs_recorded: the two pairs involving run-c (a-c, b-c) must both be "
                f"recorded as misaligned instead of raising, got {misaligned_rows.height!r} "
                f"misaligned row(s)"
            )
    with checked(violations, "aligned_pair_compared"):
        aligned_rows = df.filter(~df["misaligned"])
        if aligned_rows.height != 1:
            violations.append(
                f"aligned_pair_compared: the one aligned pair (a-b) must still produce a real "
                f"comparison row, got {aligned_rows.height!r} aligned row(s)"
            )
        elif aligned_rows["n_discordant"][0] != 4:
            violations.append(
                f"aligned_pair_compared: the surviving aligned pair's comparison must be unaffected "
                f"by the other pair's misalignment, got "
                f"n_discordant={aligned_rows['n_discordant'][0]!r}"
            )

    if violations:
        raise AssertionError(
            "Validation def compare_all (misaligned-pair isolation) failed with "
            f"{len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_compare_runs_names_same_family_winner_by_label(tmp_path):
    """A same-family sh4-vs-uh4 pair where run_b wins must name run_b's label,
    matching the winner against the bare family ("mbert" == "mbert") would always
    credit run_a."""
    violations: list[str] = []
    y_true = np.zeros(30, dtype=int)
    _client_with_artifact(
        tmp_path, {"priority": {"y_true": y_true, "y_pred": np.ones(30, dtype=int)}}, "run-sh4"
    )
    _client_with_artifact(
        tmp_path, {"priority": {"y_true": y_true, "y_pred": np.zeros(30, dtype=int)}}, "run-uh4"
    )
    client = MagicMock()
    client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)
    run_a = RunInfo(run_id="run-sh4", stage="sh4", arch="shared", family="mbert", corpus="multi_lang")
    run_b = RunInfo(
        run_id="run-uh4", stage="uh4", arch="independent", family="mbert", corpus="multi_lang"
    )

    result = compare_runs(client, run_a, run_b, head="priority")

    with checked(violations, "runs_one_family_labelled_arch_family"):
        if not ((result["label_a"], result["label_b"]) == ("shared/mbert@sh4", "independent/mbert@uh4")):
            violations.append(f"runs_one_family_labelled_arch_family: runs of one family must be labelled arch/family@stage, got {(result['label_a'], result['label_b'])!r}")
    with checked(violations, "winner_named_by_label"):
        if not (result["winner"] == "independent/mbert@uh4"):
            violations.append(f"winner_named_by_label: the winner must be named by its label, got {result['winner']!r}")

    if violations:
        raise AssertionError(
            f"Validation def compare_runs_names_same_family_winner_by_label failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_all_nulls_winner_when_holm_removes_significance(tmp_path):
    """Three pairs in one (corpus, head) family: a pair significant at raw p but not
    after Holm must come back significant=False with winner=None, not a stale
    raw-p winner."""
    violations: list[str] = []

    y_true = np.zeros(12, dtype=int)
    # a vs b: 6 discordant rows all favouring a -> exact p = 2 * 0.5**6 = 0.03125.
    # c predicts like a, so a-c has p=1 and b-c mirrors a-b. Holm over
    # [0.03125, 0.03125, 1.0] -> 0.094 for both a-b and b-c: no longer significant.
    y_pred_a = np.zeros(12, dtype=int)
    y_pred_b = np.array([1] * 6 + [0] * 6)
    _client_with_artifact(tmp_path, {"priority": {"y_true": y_true, "y_pred": y_pred_a}}, "run-a")
    _client_with_artifact(tmp_path, {"priority": {"y_true": y_true, "y_pred": y_pred_b}}, "run-b")
    _client_with_artifact(tmp_path, {"priority": {"y_true": y_true, "y_pred": y_pred_a}}, "run-c")
    client = MagicMock()
    client.search_runs.return_value = [
        _run_mock("run-a", "tfidf", "tf4"),
        _run_mock("run-b", "xlmr", "sh4"),
        _run_mock("run-c", "mbert", "sh4"),
    ]
    client.download_artifacts.side_effect = lambda rid, path: str(tmp_path / rid)

    df = compare_all(client, experiment_ids="exp", corpus="multi_lang")

    ab = df.filter((pl.col("run_id_a") == "run-a") & (pl.col("run_id_b") == "run-b")).row(0, named=True)
    with checked(violations, "fixture_significant_before_correction"):
        if not (ab["p_raw"] < 0.05):
            violations.append("fixture_significant_before_correction: fixture must be significant before correction")
    with checked(violations, "fixture_lose_significance_after_holm"):
        if not (ab["p_holm"] >= 0.05):
            violations.append("fixture_lose_significance_after_holm: fixture must lose significance after Holm")
    with checked(violations, "holm_correction_remove_this_pair"):
        if not (ab["significant"] is False):
            violations.append(f"holm_correction_remove_this_pair: Holm correction must remove this pair's significance, got {ab!r}")
    with checked(violations, "non_significant_pair_have_no_winner"):
        if not (ab["winner"] is None):
            violations.append(f"non_significant_pair_have_no_winner: a non-significant pair must have no winner, got {ab['winner']!r}")
    # each run's artifact is downloaded once, not once per pair/head
    with checked(violations, "each_run_predictions_downloaded_once"):
        if not (client.download_artifacts.call_count == 3):
            violations.append(f"each_run_predictions_downloaded_once: each run's predictions must be downloaded once, got {client.download_artifacts.call_count}")

    if violations:
        raise AssertionError(
            f"Validation def compare_all_nulls_winner_when_holm_removes_significance failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_compare_all_rejects_unknown_metric_instead_of_marking_rows_misaligned(tmp_path):
    client = MagicMock()
    client.search_runs.return_value = []
    with pytest.raises(ValueError, match="unknown metric"):
        compare_all(client, experiment_ids="exp", corpus="multi_lang", metric="f1")


def test_mcnemar_per_index_enters_one_copy_designs_at_every_index():
    """Replicate k meets replicate k only; a one-copy design (TF-IDF) enters every index with its
    copy; Holm runs within each (index, head) over that index's pairs; compare_replicates given
    the same copies returns exactly these rows for its head, so the notebook and the tables agree."""

    violations: list[str] = []
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=200)
    indexed = {
        ("tfidf", "tfidf"): {None: _queue_copy(rng, y, 0.9)},
        ("shared", "xlmr"): {0: _queue_copy(rng, y, 0.8), 1: _queue_copy(rng, y, 0.8)},
        ("shared", "mbert"): {0: _queue_copy(rng, y, 0.6), 1: _queue_copy(rng, y, 0.8)},
    }
    df = mcnemar_per_index(indexed, corpus="multi_lang")
    with checked(violations, "one_row_per_index_and_pair"):
        if sorted(df["replicate"].to_list()) != [1, 1, 1, 2, 2, 2]:
            violations.append(f"one_row_per_index_and_pair: got {df['replicate'].to_list()}")
    with checked(violations, "one_copy_design_at_every_index"):
        tf = df.filter((df["design_a"] == "tfidf/tfidf") | (df["design_b"] == "tfidf/tfidf"))
        single = [r["single_a"] if r["design_a"] == "tfidf/tfidf" else r["single_b"]
                  for r in tf.iter_rows(named=True)]
        if tf.height != 4 or not all(single):
            violations.append(f"one_copy_design_at_every_index: 4 single rows expected, got {tf.height}")
    with checked(violations, "same_index_pairing"):
        row = df.filter((df["replicate"] == 1) & (df["design_a"] == "shared/mbert")
                        & (df["design_b"] == "shared/xlmr")).row(0, named=True)
        want = mcnemar_test(y, indexed[("shared", "mbert")][0]["queue"]["y_pred"],
                            indexed[("shared", "xlmr")][0]["queue"]["y_pred"])
        if row["p_raw"] != want["p_value"]:
            violations.append(f"same_index_pairing: p {row['p_raw']} != {want['p_value']}")
    with checked(violations, "holm_within_index_and_head"):
        for k in (1, 2):
            g = df.filter(df["replicate"] == k)
            if g["p_holm"].to_list() != holm_correct(g["p_raw"].to_list()):
                violations.append(f"holm_within_index_and_head: index {k} not Holm over its 3 pairs")
    with checked(violations, "labels_parse_as_stage_labels"):
        if set(df["label_a"].to_list()) - {"shared/mbert@sh4", "shared/xlmr@sh4", "tfidf/tfidf@tf4"}:
            violations.append(f"labels_parse_as_stage_labels: got {set(df['label_a'].to_list())}")
    with checked(violations, "compare_replicates_matches"):
        got = compare_replicates(MagicMock(), "exp", "multi_lang", "queue", indexed=indexed)
        if got.sort("replicate", "design_a", "design_b")["p_holm"].to_list() != (
            df.sort("replicate", "design_a", "design_b")["p_holm"].to_list()
        ):
            violations.append("compare_replicates_matches: its rows differ from mcnemar_per_index")
    if violations:
        raise AssertionError(
            f"Validation def mcnemar_per_index failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
