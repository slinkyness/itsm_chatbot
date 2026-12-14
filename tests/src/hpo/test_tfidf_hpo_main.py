"""
Tests for src.hpo/tfidf_hpo.py's _parse() CLI argument parsing, plus _resolve_heads()
(the corpus-declared-heads validation main() applies to a --head request).

These previously lived scattered inside test_hpo_stage_tfidf_tf1.py (now
consolidated, along with tf2.py/tf3.py, into test_hpo_stage_tfidf_search.py)
alongside TF1Stage.run() tests; kept in their own file so it tests only CLI
parsing, not any stage's run() behavior.

Known gap: main()'s own dispatch (stage requirement, tf1/tf2 vs tf3/tf4 branching,
KeyboardInterrupt handling, _run_stage's Postgres-backed tf2/tf3 prior loading) has
no dedicated tests yet -- those reach a live DB/HPOStage.run() and are out of scope
for a unit test; _resolve_heads is pure and tested directly below.

Also covers: prior_phase_candidates (the tf2/tf3 candidate ranking over trial frames).
"""

import re
from unittest.mock import patch

import polars as pl
import pytest

from src.config.model import ALL_CORPORA, CORPUS_HEAD_MAP, heads_for_corpus
from src.hpo.tfidf_hpo import _parse, _resolve_heads, prior_phase_candidates
from src.model.tfidf_model import STABILITY_K
from src.schema.hpo_report import TrialFrames
from src.schema.mlflow_naming import AGG_STD, metric_key
from tests.conftest import checked


def test_parse_s1_defaults():
    violations: list[str] = []
    args = _parse(["--stage", "tf1"])
    with checked(violations, "corpus_default_none_all_corpora_when"):
        if not (args.corpus is None):
            violations.append("corpus_default_none_all_corpora_when: corpus must default to None (all corpora) when --corpus is omitted")
    with checked(violations, "trials_default_none_main_can_apply_own"):
        if not (args.n_trials is None):
            violations.append("trials_default_none_main_can_apply_own: n_trials must default to None so main() can apply its own stage-specific default (30)")
    with checked(violations, "sample_frac_default_none_main_can_apply"):
        if not (args.sample_frac is None):
            violations.append("sample_frac_default_none_main_can_apply: sample_frac must default to None so main() can apply its own default (0.20)")
    with checked(violations, "cv_splits_default_none_main_can_apply"):
        if not (args.cv_splits is None):
            violations.append("cv_splits_default_none_main_can_apply: cv_splits must default to None so main() can apply its own default (5)")
    with checked(violations, "jobs_default_1_no_parallelism_when_jobs"):
        if not (args.n_jobs == 1):
            violations.append("jobs_default_1_no_parallelism_when_jobs: n_jobs must default to 1 (no parallelism) when --n-jobs is omitted")
    with checked(violations, "seed_default_none_when_seed_omitted"):
        if not (args.seed is None):
            violations.append("seed_default_none_when_seed_omitted: seed must default to None when --seed is omitted")

    if violations:
        raise AssertionError(
            f"Validation def parse_s1_defaults failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize("corpus", ALL_CORPORA)
def test_parse_s1_corpus_choices(corpus):
    assert _parse(["--stage", "tf1", "--corpus", corpus]).corpus == corpus, (
        f"--corpus {corpus} must be accepted and echoed back as args.corpus"
    )


def test_parse_s1_invalid_corpus_raises():
    with pytest.raises(SystemExit):
        _parse(["--stage", "tf1", "--corpus", "nonexistent"])


def test_parse_s1_head_choices():
    head = list(CORPUS_HEAD_MAP.keys())[0]
    assert _parse(["--stage", "tf1", "--head", head]).head == [head], (
        "a single --head value must be parsed into a one-element list"
    )


def test_parse_s1_seed_parsed():
    assert _parse(["--stage", "tf1", "--seed", "42"]).seed == 42, "--seed must be parsed to its integer value"


def test_parse_s2_defaults():
    violations: list[str] = []
    args = _parse(["--stage", "tf2"])
    with checked(violations, "tf2_trials_default_none_main_can_apply"):
        if not (args.n_trials is None):
            violations.append("tf2_trials_default_none_main_can_apply: tf2's n_trials must default to None so main() can apply its own default (20)")
    with checked(violations, "tf2_cv_splits_default_none_main_can"):
        if not (args.cv_splits is None):
            violations.append("tf2_cv_splits_default_none_main_can: tf2's cv_splits must default to None so main() can apply its own default (5)")
    with checked(violations, "fixed_params_default_empty_list_not_none"):
        if not (args.fixed_params == []):
            violations.append("fixed_params_default_empty_list_not_none: fixed_params must default to an empty list, not None")
    with checked(violations, "drop_params_default_empty_list_not_none"):
        if not (args.drop_params == []):
            violations.append("drop_params_default_empty_list_not_none: drop_params must default to an empty list, not None")
    with checked(violations, "clip_ranges_default_empty_list_not_none"):
        if not (args.clip_ranges == []):
            violations.append("clip_ranges_default_empty_list_not_none: clip_ranges must default to an empty list, not None")

    if violations:
        raise AssertionError(
            f"Validation def parse_s2_defaults failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "kebab, snake, dest, value",
    [
        ("--n-trials", "--n_trials", "n_trials", "5"),
        ("--cv-splits", "--cv_splits", "cv_splits", "3"),
        ("--n-splits", "--n_splits", "cv_splits", "3"),
        ("--n-jobs", "--n_jobs", "n_jobs", "4"),
        ("--sample-frac", "--sample_frac", "sample_frac", "0.5"),
        ("--top-k", "--top_k", "top_k", "7"),
    ],
)
def test_parse_snake_flag_aliases_resolve_to_the_same_dest(kebab, snake, dest, value):
    """Every multi-word flag has a kebab primary (what --help shows) and a
    retained snake alias, so Colab notebooks and overnight shell loops already
    typed against the snake spelling keep working. Both must land on one dest.

    --val_frac is not in this table: it was removed entirely (2026-08-22,
    tfidf_hpo.py:128-133), not renamed, so it has no dest to alias onto and
    exercising it raises SystemExit from argparse rather than merely asserting
    something stale."""
    k = getattr(_parse(["--stage", "tf1", kebab, value]), dest)
    s = getattr(_parse(["--stage", "tf1", snake, value]), dest)
    assert k == s, (
        f"{snake} is a retained back-compat alias of {kebab} and must parse "
        f"onto the same args.{dest} value, got {kebab}={k!r} vs {snake}={s!r}"
    )


def test_parse_val_frac_flag_no_longer_exists():
    """--val_frac was removed outright (2026-08-22): it never affected fold
    size (StratifiedKFold's folds are 1/n_splits) and was already deprecated;
    db_migrate._drop_tfidf_val_prc removes it from history. Passing it must
    fail argparse's own unrecognized-argument check, not just leave a stale
    Namespace attribute unset."""
    violations: list[str] = []
    with checked(violations, "raises_systemexit"):
        try:
            _parse(["--stage", "tf1", "--val_frac", "0.2"])
        except SystemExit as raised:
            pass
        else:
            violations.append("raises_systemexit: must raise SystemExit, returned normally")
    with checked(violations, "raises_systemexit_2"):
        try:
            _parse(["--stage", "tf1", "--val-frac", "0.2"])
        except SystemExit as raised:
            pass
        else:
            violations.append("raises_systemexit_2: must raise SystemExit, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def parse_val_frac_flag_no_longer_exists failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_parse_no_lang_flag_exists():
    """--lang was removed (confirmed unused in practice): every pass now runs
    on the full corpus, with no per-language scoping flag at all."""
    with pytest.raises(SystemExit):
        _parse(["--stage", "tf1", "--lang", "en"])


# ── _resolve_heads ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("corpus", ALL_CORPORA)
def test_resolve_heads_none_requested_returns_every_declared_head(corpus):
    assert _resolve_heads(None, corpus) == heads_for_corpus(corpus), (
        f"no requested heads must mean every declared head of {corpus}"
    )


def test_resolve_heads_accepts_a_valid_declared_subset():
    corpus = ALL_CORPORA[0]
    declared = heads_for_corpus(corpus)
    assert _resolve_heads([declared[0]], corpus) == [declared[0]], (
        "a valid declared subset must be accepted"
    )


def test_resolve_heads_rejects_a_head_the_corpus_does_not_declare():
    violations: list[str] = []
    corpus = ALL_CORPORA[0]
    declared = heads_for_corpus(corpus)
    other_corpus_only_head = next(
        (h for h in CORPUS_HEAD_MAP if h not in declared), None
    )
    with checked(violations, "corpus_specific_head_exists"):
        if other_corpus_only_head is None:
            violations.append(
                f"corpus_specific_head_exists: the test needs a head name {corpus!r} does not "
                f"declare, got declared={declared!r} for CORPUS_HEAD_MAP={sorted(CORPUS_HEAD_MAP)!r}"
            )
    if other_corpus_only_head is not None:
        with checked(violations, "raises_systemexit"):
            try:
                _resolve_heads([other_corpus_only_head], corpus)
            except SystemExit as raised:
                if not re.search(other_corpus_only_head, str(raised)):
                    violations.append(f"raises_systemexit: raised SystemExit, but the message must match {other_corpus_only_head!r}, got {raised!r}")
            else:
                violations.append("raises_systemexit: must raise SystemExit, returned normally")

    if violations:
        raise AssertionError(
            f"Validation def resolve_heads_rejects_a_head_the_corpus_does_not_declare failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_resolve_heads_preserves_requested_order_not_declared_order():
    corpus = ALL_CORPORA[0]
    declared = heads_for_corpus(corpus)
    if len(declared) < 2:
        pytest.skip("test needs a corpus with at least 2 declared heads")
    reversed_request = list(reversed(declared))
    assert _resolve_heads(reversed_request, corpus) == reversed_request, (
        "the requested order must be kept, not the declared order"
    )


# ── prior_phase_candidates ────────────────────────────────────────────────────


def _prior_frames() -> TrialFrames:
    """Five priority/svm runs over two parents and two queue/lr runs; r4 logs no pipeline
    param, r3 no std, r1 also carries another head's F1, r7's own F1 is NaN."""
    runs = pl.DataFrame(
        [
            ("r1", "priority", "svm", "p1"),
            ("r2", "priority", "svm", "p1"),
            ("r3", "priority", "svm", "p2"),
            ("r4", "priority", "svm", "p2"),
            ("r5", "priority", "svm", "p2"),
            ("r6", "queue", "lr", "p3"),
            ("r7", "queue", "lr", "p3"),
        ],
        schema=["run_id", "head", "model_name", "parent_run_id"],
        orient="row",
    )
    f1, f1_std = metric_key("f1", "priority"), metric_key("f1", "priority", agg=AGG_STD)
    metrics = pl.DataFrame(
        [
            ("r1", f1, 0.85), ("r1", f1_std, 0.20), ("r1", metric_key("f1", "queue"), 0.99),
            ("r2", f1, 0.83), ("r2", f1_std, 0.02),
            ("r3", f1, 0.90),
            ("r4", f1, 0.95), ("r4", f1_std, 0.01),
            ("r5", f1, 0.70), ("r5", f1_std, 0.04),
            ("r6", metric_key("f1", "queue"), 0.60),
            ("r7", metric_key("f1", "queue"), float("nan")),
        ],
        schema=["run_id", "metric", "value"],
        orient="row",
    )
    params = pl.DataFrame(
        [
            ("r1", "clf__C", "1.0"), ("r1", "clf__C__source", "backfill"), ("r1", "trial__seed", "1"),
            ("r2", "clf__C", "2.0"), ("r2", "trial__seed", "2"),
            ("r3", "clf__C", "3.0"), ("r3", "trial__seed", "3"),
            ("r4", "trial__seed", "4"),
            ("r5", "clf__C", "5.0"), ("r5", "trial__seed", "5"),
            ("r6", "clf__C", "6.0"), ("r6", "trial__seed", "6"),
            ("r7", "clf__C", "7.0"), ("r7", "trial__seed", "6"),
        ],
        schema=["run_id", "param", "value"],
        orient="row",
    )
    return TrialFrames(runs=runs, metrics=metrics, params=params)


def test_prior_phase_candidates_ranks_the_frames_cohort():
    violations: list[str] = []
    frames = _prior_frames()
    with patch("src.hpo.tfidf_hpo.log") as mock_log:
        result = prior_phase_candidates(frames, "multi_lang")
    svm = result.get(("priority", "svm"), [])
    by_c = {c["params"].get("clf__C"): c for c in svm}

    with checked(violations, "groups_keyed_by_head_and_model"):
        if set(result) != {("priority", "svm"), ("queue", "lr")}:
            violations.append(f"groups_keyed_by_head_and_model: one group per (head, model_name), got {sorted(result)!r}")

    with checked(violations, "pipeline_params_only_and_coerced"):
        if by_c[1.0]["params"] != {"clf__C": 1.0}:
            violations.append(f"pipeline_params_only_and_coerced: provenance markers and seeds are not params, got {by_c[1.0]['params']!r}")

    with checked(violations, "own_head_score_and_std"):
        got = (by_c[1.0]["score"], by_c[1.0]["std"], by_c[1.0]["seed"])
        if got != (0.85, 0.20, "1"):
            violations.append(f"own_head_score_and_std: the run's own-head f1 mean and std and its seed, not another head's, got {got!r}")

    with checked(violations, "run_without_pipeline_params_skipped"):
        if len(svm) != 4:
            violations.append(f"run_without_pipeline_params_skipped: r4 logs no pipeline param and is no candidate, got {len(svm)} candidates")

    with checked(violations, "median_std_imputed_and_flagged"):
        want = sorted([0.20, 0.02, 0.04])[1]
        got = (by_c[3.0]["std"], by_c[3.0]["std_imputed"], by_c[1.0]["std_imputed"])
        if got != (pytest.approx(want), True, False):
            violations.append(f"median_std_imputed_and_flagged: a run without std borrows the group median {want}, got {got!r}")

    with checked(violations, "stability_adjusted_order"):
        want = sorted(svm, key=lambda c: c["score"] - STABILITY_K * c["std"], reverse=True)
        if [c["params"]["clf__C"] for c in svm] != [c["params"]["clf__C"] for c in want]:
            violations.append(f"stability_adjusted_order: best score - k*std first, got {[c['params']['clf__C'] for c in svm]!r}")

    with checked(violations, "nan_score_reads_as_zero_and_no_std_group_ranks_raw"):
        lr = result[("queue", "lr")]
        got = [(c["params"]["clf__C"], c["score"], c["std"], c["std_imputed"]) for c in lr]
        if got != [(6.0, 0.60, None, True), (7.0, 0.0, None, True)]:
            violations.append(f"nan_score_reads_as_zero_and_no_std_group_ranks_raw: got {got!r}")

    with checked(violations, "thin_seed_warning"):
        warned = [c.args[1:3] for c in mock_log.warning.call_args_list if "distinct seed" in str(c.args[0])]
        if warned != [("queue", "lr")]:
            violations.append(f"thin_seed_warning: only the one-seed queue/lr pool is warned about, got {warned!r}")

    with checked(violations, "prior_run_id_keeps_one_parent"):
        got = prior_phase_candidates(frames, "multi_lang", prior_run_id="p1")
        ids = {k: sorted(c["params"]["clf__C"] for c in v) for k, v in got.items()}
        if ids != {("priority", "svm"): [1.0, 2.0]}:
            violations.append(f"prior_run_id_keeps_one_parent: only p1's children, got {ids!r}")

    with checked(violations, "empty_frames_empty_result"):
        got = prior_phase_candidates(TrialFrames(pl.DataFrame(), pl.DataFrame(), pl.DataFrame()), "multi_lang")
        if got != {}:
            violations.append(f"empty_frames_empty_result: got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def prior_phase_candidates failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
