"""
Tests for MLflow logging schema across model/ and src/tracking/mlflow_db.py.

Covers:
  - log_candidate_trials: metric key format f1__{head}__{lang}__m / __s,
                             params schema, nested run naming
  - per_language_cv_metrics: key format, skip-small-lang, skip-single-class,
                             vocab label substitution
  - build_distributions(iqr=True): log_summary keys, fixed_params, drop_params,
                                  IQR float logic, degenerate IQR fallback
  - _coerce_mlflow_param: type coercion from MLflow string representations
  - parse_fixed_params: key=val parsing with bool/int/float/str coercion
  - parse_clip_ranges: key=lo,hi parsing
  - expand_drop_models: short alias expansion, unknown passthrough

Per-field type-coercion checks (bool/int/float/tuple/string) are consolidated
into single fail-complete table tests rather than one function per type; each
case still exercises exactly the check a dropped per-field test used to cover.
Standalone tests remain only for behavior beyond routine type/range checking
(error paths, cross-field combination, skip logic, IQR fallback) that don't
share a production callable with another test.
"""

import re
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation.scoring import per_language_cv_metrics
from src.model.tfidf_model import TFIDF_SCORERS, build_distributions
from src.model.tfidf_worker import (
    expand_drop_models,
    parse_clip_ranges,
    parse_fixed_params,
)
from src.schema.mlflow_naming import _coerce_mlflow_param
from src.schema.training import TrainRuntime
from src.schema.trial_request import TrialOutcome
from src.tracking.mlflow_logging import create_corpus_run, log_candidate_trials
from tests.conftest import checked
from tests.src.model.conftest import configure_mlflow_run_ctx, patch_lazy_mlflow

# ── helpers ───────────────────────────────────────────────────────────────────

_METRIC_KEY_RE = re.compile(r"^f1__\w+__\w+__[ms]$")


def _cv_results(scores, params_list, include_std=False):
    """Minimal cv_results_ dict matching sklearn RandomizedSearchCV output --
    the mean_test_{scorer}/std_test_{scorer} column names log_candidate_trials
    actually reads (scorer names come from src.model.tfidf_model.TFIDF_SCORERS;
    'f1_macro' is the one that maps to the canonical 'f1' base, which is also
    log_candidate_trials' default rank_base)."""
    out = {
        "mean_test_f1_macro": np.array(scores, dtype=float),
        "params": params_list,
    }
    if include_std:
        out["std_test_f1_macro"] = np.array([0.01] * len(scores), dtype=float)
    return out


def _mock_mlflow_logging(mock_mlflow, seen_metrics=None, seen_params=None, run_names=None):
    """Wire a patched src.tracking.mlflow_db.mlflow module with a working start_run
    context manager and optional capture lists for log_metrics/log_params/run
    naming, mirroring configure_mlflow_run_ctx's approach for mlflow_logging."""
    configure_mlflow_run_ctx(mock_mlflow)
    if run_names is not None:

        def fake_start_run(**kwargs):
            if "run_name" in kwargs:
                run_names.append(kwargs["run_name"])
            return mock_mlflow.start_run.return_value

        mock_mlflow.start_run.side_effect = fake_start_run
    if seen_metrics is not None:
        mock_mlflow.log_metrics.side_effect = lambda m: seen_metrics.extend(m.keys())
    else:
        mock_mlflow.log_metrics = MagicMock()
    if seen_params is not None:
        mock_mlflow.log_params.side_effect = lambda p: seen_params.append(p)
    else:
        mock_mlflow.log_params = MagicMock()


# ── log_candidate_trials - metric key format ─────────────────────────────────
#
# log_candidate_traces (src/tracking/mlflow_db.py) was renamed/moved to
# log_candidate_trials (src/tracking/mlflow_logging.py) -- "this module owns what a
# trial run looks like in MLflow... it used to sit in src/tracking/mlflow_db.py, a
# credentials/connection module" (see that function's own docstring). Two
# other things changed at the same time: `n_splits` -> `cv_splits`,
# `extra_tags` -> `tags` (now required, not optional), and a new required
# `scorer_bases` argument (src.model.tfidf_model.TFIDF_SCORERS) mapping each
# sklearn `scoring` key (e.g. "f1_macro") to its canonical metric base ("f1").


def test_log_candidate_trials():
    """Pins log_candidate_trials across five independent scenarios: canonical
    metric key format, the __s std key gated by cv_splits, trial__seed logged
    for every candidate, candidates sorted/named best-first, and param values
    cast to strings before logging."""
    violations: list[str] = []

    with checked(violations, "metric_key_format"):
        seen_keys: list[str] = []
        with patch_lazy_mlflow() as mock_mlflow:
            _mock_mlflow_logging(mock_mlflow, seen_metrics=seen_keys)
            cv_results = _cv_results([0.8, 0.6], [{"clf__C": 1.0}, {"clf__C": 0.1}])
            log_candidate_trials(
                cv_results, seed=0, cv_splits=1, scorer_bases=TFIDF_SCORERS,
                tags={"head": "queue", "lang": "en"},
            )
        bad = [k for k in seen_keys if not _METRIC_KEY_RE.match(k)]
        if bad:
            violations.append(f"metric_key_format: bad metric key(s), must match f1__{{head}}__{{lang}}__[ms], got {bad!r}")
        if not any("queue" in k and "en" in k for k in seen_keys):
            violations.append(f"metric_key_format: at least one key must embed both head and lang from tags, got {seen_keys!r}")

    with checked(violations, "std_key_logged_when_cv_splits_gt1"):
        seen_keys: list[str] = []
        with patch_lazy_mlflow() as mock_mlflow:
            _mock_mlflow_logging(mock_mlflow, seen_metrics=seen_keys)
            cv_results = _cv_results([0.5, 0.4], [{"clf__C": 1.0}, {"clf__C": 0.1}], include_std=True)
            log_candidate_trials(
                cv_results, seed=0, cv_splits=3, scorer_bases=TFIDF_SCORERS,
                tags={"head": "priority", "lang": "all"},
            )
        if not any(k.endswith("__s") for k in seen_keys):
            violations.append(f"std_key_logged_when_cv_splits_gt1: __s must be logged when cv_splits=3>1 and std is present, got {seen_keys!r}")

    with checked(violations, "std_key_omitted_when_cv_splits_1"):
        seen_keys: list[str] = []
        with patch_lazy_mlflow() as mock_mlflow:
            _mock_mlflow_logging(mock_mlflow, seen_metrics=seen_keys)
            cv_results = _cv_results([0.5, 0.4], [{"clf__C": 1.0}, {"clf__C": 0.1}], include_std=True)
            log_candidate_trials(
                cv_results, seed=0, cv_splits=1, scorer_bases=TFIDF_SCORERS,
                tags={"head": "priority", "lang": "all"},
            )
        if any(k.endswith("__s") for k in seen_keys):
            violations.append(f"std_key_omitted_when_cv_splits_1: __s must be omitted when cv_splits=1, got {seen_keys!r}")

    with checked(violations, "trial_seed_param_logged"):
        logged_params: list[dict] = []
        with patch_lazy_mlflow() as mock_mlflow:
            _mock_mlflow_logging(mock_mlflow, seen_params=logged_params)
            cv_results = _cv_results([0.9, 0.8], [{"clf__C": 1.0}, {"clf__C": 0.5}])
            log_candidate_trials(cv_results, seed=7, cv_splits=1, scorer_bases=TFIDF_SCORERS, tags={})
        seed_calls = [p for p in logged_params if "trial__seed" in p]
        if len(seed_calls) != 2:
            violations.append(f"trial_seed_param_logged: trial__seed must be logged for every candidate (2), got {len(seed_calls)!r}")

    with checked(violations, "candidates_sorted_best_first"):
        run_names: list[str] = []
        with patch_lazy_mlflow() as mock_mlflow:
            _mock_mlflow_logging(mock_mlflow, run_names=run_names)
            cv_results = _cv_results([0.3, 0.9, 0.6], [{"clf__C": 0.1}, {"clf__C": 10.0}, {"clf__C": 1.0}])
            log_candidate_trials(cv_results, seed=0, cv_splits=1, scorer_bases=TFIDF_SCORERS, tags={})
        if "trial__000" not in run_names:
            violations.append(f"candidates_sorted_best_first: the best-scoring candidate must be logged as nested run trial__000, got {run_names!r}")

    with checked(violations, "param_values_logged_as_strings"):
        logged_params: list[dict] = []
        with patch_lazy_mlflow() as mock_mlflow:
            _mock_mlflow_logging(mock_mlflow, seen_params=logged_params)
            cv_results = _cv_results([0.8], [{"clf__C": 3.14, "tfidf__ngram_range": (1, 2)}])
            log_candidate_trials(cv_results, seed=0, cv_splits=1, scorer_bases=TFIDF_SCORERS, tags={})
        param_log = next((p for p in logged_params if "clf__C" in p), None)
        if param_log is None:
            violations.append(f"param_values_logged_as_strings: clf__C must be present among logged params, got {logged_params!r}")
        elif not isinstance(param_log["clf__C"], str):
            violations.append(f"param_values_logged_as_strings: MLflow params must be logged as strings, got {type(param_log['clf__C']).__name__}")

    if violations:
        raise AssertionError(
            f"Validation def log_candidate_trials failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── per_language_cv_metrics - key format and skip logic ──────────────────────
#
# log_per_language_f1 was renamed/reimplemented as per_language_cv_metrics
# (fecbd11, 2026-08-22): scores are now measured over the SAME cv folds the
# search itself used (a real, reusable splitter object), not a single 75/25
# holdout refit -- see the function's own docstring in src/evaluation/scoring.py. Every
# test below passes bases=("f1",) to stay scoped to what it originally
# checked; the function also always emits an unconditional
# support__{head}__{lang}__ho key per language regardless of `bases`.


def _small_pipeline():
    """Tiny sklearn pipeline for language-F1 tests."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=50)),
            ("clf", LogisticRegression(max_iter=50, solver="lbfgs")),
        ]
    )


def _make_lang_data(n_per_lang=30, n_langs=2, n_classes=3):
    rng = np.random.default_rng(0)
    words = [
        "kernel",
        "crash",
        "network",
        "disk",
        "memory",
        "boot",
        "error",
        "driver",
        "timeout",
        "packet",
    ]
    texts = [" ".join(rng.choice(words, size=6).tolist()) for _ in range(n_per_lang * n_langs)]
    labels = np.tile(np.arange(n_classes), n_per_lang * n_langs // n_classes + 1)[
        : n_per_lang * n_langs
    ]
    lang_ids = np.repeat(np.arange(n_langs), n_per_lang)
    return texts, labels, lang_ids


def _cv():
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=0)


def test_per_language_cv_metrics():
    """Pins per_language_cv_metrics across four independent scenarios: canonical
    key format and head embedding, lang_vocab label substitution, a
    below-min_samples language being skipped while the main language still comes
    through, and a single-class language slice being silently skipped.

    min_samples lowered from the 12 default: a 3-fold split of the 60-row,
    2-language fixture leaves ~10 rows per language per fold, below the default
    floor, which silently dropped every language from the output (a pre-existing
    test-fixture sizing issue, unrelated to the code under test). lang_vocab is
    required throughout -- MetricKey validates `lang` strictly against real ISO
    codes (src/schema/mlflow_naming.py's ALL_LANG), so raw integer lang_ids would
    otherwise raise."""
    violations: list[str] = []

    with checked(violations, "key_format_and_head"):
        texts, labels, lang_ids = _make_lang_data()
        metrics = per_language_cv_metrics(
            texts, labels, lang_ids, _small_pipeline(), cv=_cv(), head="queue",
            lang_vocab={0: "en", 1: "de"}, min_samples=5, bases=("f1",),
        )
        if not metrics:
            violations.append("key_format_and_head: this fixture must produce at least one per-language metric")
        for key, val in metrics.items():
            if key.startswith("support__"):
                continue
            if not _METRIC_KEY_RE.match(key):
                violations.append(f"key_format_and_head: bad metric key {key!r}")
            if "queue" not in key:
                violations.append(f"key_format_and_head: key {key!r} must embed the 'queue' head")
            if not 0.0 <= val <= 1.0:
                violations.append(f"key_format_and_head: {key}={val} out of range")

    with checked(violations, "vocab_label_in_key"):
        # MetricKey validates `lang` strictly against real ISO codes -- a
        # fabricated label like 'english' would raise at construction, so
        # lang_vocab must map to genuine codes.
        texts, labels, lang_ids = _make_lang_data(n_per_lang=30, n_langs=2)
        vocab = {0: "en", 1: "fr"}
        metrics = per_language_cv_metrics(
            texts, labels, lang_ids, _small_pipeline(), cv=_cv(), head="priority",
            lang_vocab=vocab, min_samples=5, bases=("f1",),
        )
        if not any("__en__" in k for k in metrics):
            violations.append(f"vocab_label_in_key: lang_vocab must substitute the 'en' label into a key, got {list(metrics)!r}")
        if not any("__fr__" in k for k in metrics):
            violations.append(f"vocab_label_in_key: lang_vocab must substitute the 'fr' label into a key, got {list(metrics)!r}")

    with checked(violations, "skips_small_lang"):
        # A bare "de is absent" check would pass vacuously if min_samples also
        # excluded everything else, so the main language's presence is checked too.
        texts, labels, lang_ids = _make_lang_data(n_per_lang=30, n_langs=1)
        tiny_texts = ["tiny text one", "tiny text two", "tiny text three"]
        tiny_labels = np.array([0, 1, 2])
        tiny_langs = np.full(3, 99, dtype=np.int64)
        all_texts = texts + tiny_texts
        all_labels = np.concatenate([labels, tiny_labels])
        all_langs = np.concatenate([lang_ids, tiny_langs])
        metrics = per_language_cv_metrics(
            all_texts, all_labels, all_langs, _small_pipeline(), cv=_cv(), head="priority",
            lang_vocab={0: "en", 99: "de"}, min_samples=5, bases=("f1",),
        )
        if not any("__en__" in k for k in metrics):
            violations.append(f"skips_small_lang: the main language must still be reported, got {list(metrics)!r}")
        leaked = [k for k in metrics if "__de__" in k]
        if leaked:
            violations.append(f"skips_small_lang: a language below min_samples must be omitted, got {leaked!r}")

    with checked(violations, "skips_single_class_lang"):
        # A bare "lang 1 is absent" check would pass vacuously if min_samples also
        # excluded lang 0, so the multi-class language's presence is checked too.
        n = 30
        texts = [f"word_{i}" for i in range(n)]
        labels = np.zeros(n, dtype=np.int64)  # single class for lang 1
        normal_labels = np.tile([0, 1, 2], n // 3)[:n]
        all_texts = texts * 2
        all_labels = np.concatenate([labels, normal_labels])
        all_langs = np.concatenate([np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64)])
        metrics = per_language_cv_metrics(
            all_texts, all_labels, all_langs, _small_pipeline(), cv=_cv(), head="priority",
            lang_vocab={0: "en", 1: "de"}, min_samples=5, bases=("f1",),
        )
        if not any(k.split("__")[2] == "en" for k in metrics if "priority" in k):
            violations.append(f"skips_single_class_lang: the multi-class language (lang 0 / 'en') must still be reported, got {list(metrics)!r}")
        leaked = [k for k in metrics if "priority" in k and k.split("__")[2] == "de"]
        if leaked:
            violations.append(f"skips_single_class_lang: a single-class language slice must be silently skipped, got {leaked!r}")

    if violations:
        raise AssertionError(
            f"Validation def per_language_cv_metrics failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── build_distributions(iqr=True) - log_summary schema ──────────────────────


def _candidates(params_list: list[dict]) -> list[dict]:
    return [{"params": p, "score": float(i) / len(params_list)} for i, p in enumerate(params_list)]


def test_build_distributions():
    """Pins build_distributions(iqr=True) across six independent scenarios:
    per-type log_summary labeling, fixed_params labeling, dropped_params
    labeling, IQR p25/p75 reported in the description, a degenerate
    (zero-width) IQR falling back to a wide loguniform range, and non-pipeline
    keys (no '__' separator) excluded from distributions."""
    violations: list[str] = []

    with checked(violations, "log_summary_label_by_type"):
        type_cases = [
            ("clf__C", [1.0, 10.0, 5.0], "loguniform"),
            ("tfidf__min_df", [2, 3, 5], "randint"),
            ("tfidf__sublinear_tf", [True, False], "categorical"),
        ]
        for key, values, expected_label in type_cases:
            candidates = _candidates([{key: v} for v in values])
            _, summary = build_distributions(candidates, iqr=True)
            if key not in summary:
                violations.append(f"log_summary_label_by_type/{key}: must appear in log_summary, got keys {list(summary)!r}")
            elif expected_label not in summary[key]:
                violations.append(f"log_summary_label_by_type/{key}: summary must be labeled {expected_label!r}, got {summary[key]!r}")

    with checked(violations, "fixed_params_label"):
        candidates = _candidates([{"clf__C": 1.0}, {"clf__C": 2.0}])
        _, summary = build_distributions(candidates, iqr=True, fixed_params={"clf__C": 0.5})
        if not summary["clf__C"].startswith("fixed="):
            violations.append(f"fixed_params_label: a fixed param must be labeled with a 'fixed=' prefix, got {summary['clf__C']!r}")

    with checked(violations, "dropped_params_label"):
        candidates = _candidates([{"clf__C": 1.0, "tfidf__min_df": 2}])
        _, summary = build_distributions(candidates, iqr=True, drop_params={"tfidf__min_df"})
        if "tfidf__min_df" not in summary:
            violations.append("dropped_params_label: a dropped param must still get a log_summary entry")
        elif "dropped" not in summary["tfidf__min_df"]:
            violations.append(f"dropped_params_label: a dropped param's summary must say 'dropped', got {summary['tfidf__min_df']!r}")

    with checked(violations, "iqr_values_in_description"):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        candidates = _candidates([{"clf__C": v} for v in vals])
        _, summary = build_distributions(candidates, iqr=True)
        if "p25" not in summary["clf__C"] or "p75" not in summary["clf__C"]:
            violations.append(f"iqr_values_in_description: a float param's IQR summary must report both p25 and p75, got {summary['clf__C']!r}")

    with checked(violations, "degenerate_iqr_falls_back_to_wide_range"):
        candidates = _candidates([{"clf__C": 1.0}] * 5)
        dists, summary = build_distributions(candidates, iqr=True)
        if "clf__C" not in dists:
            violations.append("degenerate_iqr_falls_back_to_wide_range: a degenerate (zero-width) IQR must still produce a distribution, not be dropped")
        elif not hasattr(dists["clf__C"], "rvs"):
            violations.append("degenerate_iqr_falls_back_to_wide_range: the fallback distribution must be a frozen scipy rv (loguniform)")
        if "loguniform" not in summary["clf__C"]:
            violations.append(f"degenerate_iqr_falls_back_to_wide_range: must be labeled loguniform, got {summary['clf__C']!r}")

    with checked(violations, "nonpipeline_keys_excluded"):
        candidates = _candidates([{"clf__C": 1.0, "seed": 42, "rank": 0}])
        dists, _ = build_distributions(candidates, iqr=True)
        leaked = [k for k in ("seed", "rank") if k in dists]
        if leaked:
            violations.append(f"nonpipeline_keys_excluded: non-pipeline keys (no '__' separator) must be excluded, got {leaked!r}")

    if violations:
        raise AssertionError(
            f"Validation def build_distributions failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── _coerce_mlflow_param - type restoration ───────────────────────────────────


def test_coerce_mlflow_param():
    violations: list[str] = []
    cases = [
        ("true", True, bool),
        ("False", False, bool),
        ("42", 42, int),
        ("3.14", pytest.approx(3.14), float),
        ("(1, 2)", (1, 2), tuple),
        ("saga", "saga", str),
        # Malformed tuple-like string falls back to plain string (special
        # coercion edge case: the "(" / ")" parse attempt fails cleanly).
        ("(a, b)", "(a, b)", str),
    ]
    for raw, expected, expected_type in cases:
        with checked(violations, raw):
            result = _coerce_mlflow_param(raw)
            if result != expected:
                violations.append(f"{raw!r}: must coerce to {expected!r}, got {result!r}")
            if not isinstance(result, expected_type):
                violations.append(f"{raw!r}: must coerce to type {expected_type.__name__}, got {type(result).__name__}")

    if violations:
        raise AssertionError(
            f"Validation def _coerce_mlflow_param failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── parse_fixed_params ────────────────────────────────────────────────────────


def test_parse_fixed_params():
    violations: list[str] = []
    cases = [
        ("tfidf__sublinear_tf=true", "tfidf__sublinear_tf", True, bool),
        ("tfidf__sublinear_tf=False", "tfidf__sublinear_tf", False, bool),
        ("tfidf__min_df=3", "tfidf__min_df", 3, int),
        ("clf__C=0.5", "clf__C", pytest.approx(0.5), float),
        ("clf__solver=saga", "clf__solver", "saga", str),
        # Regression: parse_fixed_params now delegates value coercion to
        # hpo_search_space._coerce_param, which maps "none"/"null" to real
        # None -- previously tfidf_worker's own hand-rolled cascade had no such
        # branch and left this as the literal string "None".
        ("clf__child_weight=None", "clf__child_weight", None, type(None)),
    ]
    for entry, key, expected, expected_type in cases:
        with checked(violations, entry):
            result = parse_fixed_params([entry])
            if result[key] != expected:
                violations.append(f"{entry!r}: must parse {key} as {expected!r}, got {result[key]!r}")
            if not isinstance(result[key], expected_type):
                violations.append(f"{entry!r}: must coerce {key} to {expected_type.__name__}, got {type(result[key]).__name__}")

    with checked(violations, "multiple_entries"):
        result = parse_fixed_params(["clf__C=1.0", "tfidf__min_df=2", "tfidf__sublinear_tf=true"])
        if len(result) != 3:
            violations.append(f"multiple_entries: each key=value entry must produce its own dict entry, got {result!r}")
        if result.get("tfidf__sublinear_tf") is not True:
            violations.append(f"multiple_entries: each entry must be coerced independently of the others, got {result!r}")

    with checked(violations, "missing_equals_raises"):
        try:
            parse_fixed_params(["no_equals_sign"])
        except ValueError as exc:
            if "key=value" not in str(exc):
                violations.append(f"missing_equals_raises: error message must mention 'key=value', got {exc!r}")
        else:
            violations.append("missing_equals_raises: a malformed entry must raise ValueError, but no exception was raised")

    if violations:
        raise AssertionError(
            f"Validation def parse_fixed_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── parse_clip_ranges ─────────────────────────────────────────────────────────


def test_parse_clip_ranges():
    violations: list[str] = []

    with checked(violations, "basic"):
        result = parse_clip_ranges(["clf__C=0.01,100.0", "tfidf__min_df=1.0,5.0"])
        if len(result) != 2:
            violations.append(f"basic: each key=lo,hi entry must produce its own dict entry, got {result!r}")
        else:
            lo, hi = result["clf__C"]
            if abs(lo - 0.01) >= 1e-9:
                violations.append(f"basic: parsed lower bound must match the entry's lo value, got {lo!r}")
            if abs(hi - 100.0) >= 1e-9:
                violations.append(f"basic: parsed upper bound must match the entry's hi value, got {hi!r}")

    for entry in ("clf__C=0.01", "clf__C,0.01,10.0"):
        with checked(violations, f"malformed_entry_raises/{entry}"):
            try:
                parse_clip_ranges([entry])
            except ValueError:
                pass
            else:
                violations.append(f"malformed_entry_raises/{entry}: a malformed entry must raise ValueError, but no exception was raised")

    if violations:
        raise AssertionError(
            f"Validation def parse_clip_ranges failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── expand_drop_models ────────────────────────────────────────────────────────


def test_expand_drop_models():
    violations: list[str] = []

    for short in ("svm", "cnb", "logreg_saga", "logreg_lbfgs"):
        with checked(violations, f"known_short_name/{short}"):
            # Matches TFIDFModel.name.
            result = expand_drop_models([short])
            if result != [short]:
                violations.append(f"known_short_name/{short}: known short name must pass through unchanged, got {result!r}")

    with checked(violations, "unknown_passthrough"):
        result = expand_drop_models(["DoesNotExist"])
        if "DoesNotExist" not in result:
            violations.append(f"unknown_passthrough: an unrecognized name must pass through rather than raise, got {result!r}")

    with checked(violations, "empty_returns_empty"):
        result = expand_drop_models([])
        if result != []:
            violations.append(f"empty_returns_empty: an empty input list must expand to an empty output list, got {result!r}")

    if violations:
        raise AssertionError(
            f"Validation def expand_drop_models failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── lineage / ensemble_members tags + loss__ step metrics ────────────────────


def _call_log_trial(stage, ensemble_members=None, loss_curve=None):
    """Run log_trial against a fully mocked mlflow; return (tags, step_metric_calls)."""
    from src.tracking.mlflow_logging import log_transformer_trial

    seen_tags: list[dict] = []
    step_calls: list[tuple[dict, int | None]] = []

    def fake_log_metrics(m, step=None):
        step_calls.append((m, step))

    with patch_lazy_mlflow() as mock_mlflow:
        configure_mlflow_run_ctx(mock_mlflow)
        mock_mlflow.set_tags.side_effect = lambda t: seen_tags.append(t)
        mock_mlflow.log_metrics.side_effect = fake_log_metrics
        log_transformer_trial(
            hp={"learning_rate": 1e-4},
            outcome=TrialOutcome(
                metrics={"f1__global__all__m": 0.5, "elapsed_seconds": 1.0},
                loss_curve=loss_curve if loss_curve is not None else [],
            ),
            runtime=TrainRuntime(),
            parent_run_id="p",
            idx=0,
            trial_seed=1,
            corpus="linux_bugs",
            model_family="mbert",
            stage=stage,
            ensemble_members=ensemble_members,
        )
    assert len(seen_tags) == 1, "log_trial must call set_tags exactly once"
    return seen_tags[0], step_calls


def test_stages_vocabulary_matches_lineage_map():
    violations: list[str] = []
    from src.schema.mlflow_naming import (
        LINEAGE_BY_STAGE,
        STAGES,
        STAGES_INDEPENDENT,
        STAGES_SHARED,
        STAGES_TFIDF,
    )

    with checked(violations, "stages_exactly_concatenation_three_per"):
        if not (STAGES == STAGES_TFIDF + STAGES_SHARED + STAGES_INDEPENDENT):
            violations.append("stages_exactly_concatenation_three_per: STAGES must be exactly the concatenation of the three per-lineage stage lists")
    # lineage covers only the two transformer architectures; tfidf has no lineage.
    with checked(violations, "lineage_by_stage_cover_exactly_shared"):
        if not (set(LINEAGE_BY_STAGE) == set(STAGES_SHARED) | set(STAGES_INDEPENDENT)):
            violations.append("lineage_by_stage_cover_exactly_shared: LINEAGE_BY_STAGE must cover exactly the shared+independent stages, and no tfidf stage")
    with checked(violations, "lineage_by_stage_map_every_stage_one"):
        if not (set(LINEAGE_BY_STAGE.values()) == {"shared", "independent"}):
            violations.append("lineage_by_stage_map_every_stage_one: LINEAGE_BY_STAGE must map every stage to one of 'shared'/'independent'")

    if violations:
        raise AssertionError(
            f"Validation def stages_vocabulary_matches_lineage_map failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_create_corpus_run():
    """Pins create_corpus_run across two independent scenarios: a shared-arch
    stage tags arch=shared with no ensemble_members tag, and an
    independent-arch ensemble stage tags arch=independent plus ensemble_members."""
    violations: list[str] = []

    with checked(violations, "sets_lineage_shared"):
        client = MagicMock()
        create_corpus_run(
            client, "exp", "linux_bugs", stage="sh2", model_family="mbert", model_name="mbert"
        )
        tags = client.create_run.call_args.kwargs["tags"]
        if tags.get("arch") != "shared":
            violations.append(f"sets_lineage_shared: an sh2-stage corpus run must be tagged arch=shared, got {tags.get('arch')!r}")
        if "ensemble_members" in tags:
            violations.append(f"sets_lineage_shared: a non-ensemble run must not carry an ensemble_members tag, got {tags!r}")

    with checked(violations, "sets_lineage_independent_and_members"):
        client = MagicMock()
        create_corpus_run(
            client, "exp", "linux_bugs", stage="uh2", model_family="mbert-ensemble",
            model_name="mbert", ensemble_members="mbert",
        )
        tags = client.create_run.call_args.kwargs["tags"]
        if tags.get("arch") != "independent":
            violations.append(f"sets_lineage_independent_and_members: a uh2-stage corpus run must be tagged arch=independent, got {tags.get('arch')!r}")
        if tags.get("ensemble_members") != "mbert":
            violations.append(f"sets_lineage_independent_and_members: an ensemble run must carry its ensemble_members tag, got {tags.get('ensemble_members')!r}")

    if violations:
        raise AssertionError(
            f"Validation def create_corpus_run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_transformer_trial():
    """Pins log_transformer_trial across five independent scenarios: arch tag
    set correctly for every stage, ensemble_members tagged only when passed,
    a loss curve logged as loss__-prefixed step metrics, non-numeric/NaN curve
    fields excluded, and a curve's own 'epoch' field becoming the MLflow step
    rather than a logged metric."""
    violations: list[str] = []

    with checked(violations, "sets_arch_for_each_stage"):
        from src.schema.mlflow_naming import STAGES, arch_of_stage

        for stage in STAGES:
            tags, _ = _call_log_trial(stage)
            if tags["arch"] != arch_of_stage(stage):
                violations.append(
                    f"sets_arch_for_each_stage/{stage}: must be tagged with arch_of_stage()'s "
                    f"value ({arch_of_stage(stage)!r}), got {tags['arch']!r}"
                )

    with checked(violations, "ensemble_members_only_when_passed"):
        tags, _ = _call_log_trial("uh3", ensemble_members="mbert")
        if tags.get("ensemble_members") != "mbert":
            violations.append(f"ensemble_members_only_when_passed: passing ensemble_members must set the tag, got {tags.get('ensemble_members')!r}")
        tags, _ = _call_log_trial("sh2")
        if "ensemble_members" in tags:
            violations.append(f"ensemble_members_only_when_passed: omitting ensemble_members must leave the tag absent, got {tags!r}")

    with checked(violations, "logs_loss_curve_as_step_metrics"):
        curve = [{"train": 1.2, "val": 1.5}, {"train": 0.8, "val": 1.1}]
        _, step_calls = _call_log_trial("sh2", loss_curve=curve)
        stepped = [(m, s) for m, s in step_calls if s is not None]
        expected = [({"loss__train": 1.2, "loss__val": 1.5}, 0), ({"loss__train": 0.8, "loss__val": 1.1}, 1)]
        if stepped != expected:
            violations.append(f"logs_loss_curve_as_step_metrics: each loss-curve entry must produce one loss__-prefixed step call, expected {expected!r}, got {stepped!r}")

    with checked(violations, "step_metrics_skip_non_numeric_and_nan"):
        curve = [{"train": 1.0, "note": "warmup", "val": float("nan")}]
        _, step_calls = _call_log_trial("sh3", loss_curve=curve)
        stepped = [(m, s) for m, s in step_calls if s is not None]
        if stepped != [({"loss__train": 1.0}, 0)]:
            violations.append(f"step_metrics_skip_non_numeric_and_nan: non-numeric fields and NaN values must be excluded, got {stepped!r}")

    with checked(violations, "step_metrics_use_entry_epoch_and_exclude_it"):
        curve = [
            {"epoch": 1, "train_loss": 4.4, "val_loss": 4.1},
            {"epoch": 2, "train_loss": 3.9, "val_loss": None},
        ]
        _, step_calls = _call_log_trial("sh2", loss_curve=curve)
        stepped = [(m, s) for m, s in step_calls if s is not None]
        expected = [
            ({"loss__train_loss": 4.4, "loss__val_loss": 4.1}, 1),
            ({"loss__train_loss": 3.9}, 2),
        ]
        if stepped != expected:
            violations.append(
                f"step_metrics_use_entry_epoch_and_exclude_it: the curve's own 'epoch' field "
                f"must become the MLflow step and never be logged as a metric itself, "
                f"expected {expected!r}, got {stepped!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def log_transformer_trial failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_trial_failure_sets_lineage_tag():
    violations: list[str] = []
    from src.tracking.mlflow_logging import log_trial_failure

    seen_tags: list[dict] = []
    with patch_lazy_mlflow() as mock_mlflow:
        configure_mlflow_run_ctx(mock_mlflow)
        mock_mlflow.set_tags.side_effect = lambda t: seen_tags.append(t)
        log_trial_failure(
            hp={},
            exc=RuntimeError("boom"),
            elapsed=1.0,
            parent_run_id="p",
            idx=0,
            trial_seed=1,
            corpus="linux_bugs",
            model_family="mbert-ensemble",
            stage="uh2",
            ensemble_members="mbert",
        )
    with checked(violations, "log_trial_failure_still_tag_lineage_arch"):
        if not (seen_tags[0]["arch"] == "independent"):
            violations.append("log_trial_failure_still_tag_lineage_arch: log_trial_failure must still tag the lineage arch")
    with checked(violations, "log_trial_failure_still_tag_ensemble"):
        if not (seen_tags[0]["ensemble_members"] == "mbert"):
            violations.append("log_trial_failure_still_tag_ensemble: log_trial_failure must still tag ensemble_members")

    if violations:
        raise AssertionError(
            f"Validation def log_trial_failure_sets_lineage_tag failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
