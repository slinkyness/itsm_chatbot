"""Tests for src/hpo/tfidf_stage_base.py, the machinery the TF-IDF arms share: the fold
vectorizer's exactness against sklearn's TfidfVectorizer (word and char_wb analyzers) and its
counts-cache budget, the host-RAM floor, and the cv_results_ shape handed to
log_candidate_trials."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from src.hpo import tfidf_stage_base as base
from src.model import tfidf_model
from src.schema import mlflow_naming as ms
from src.tracking import mlflow_logging
from tests.conftest import checked

_WORDS = "printer network vpn login password laptop email outlook crash slow disk ticket".split()
_CHAR_WORDS = "printer netwrk vpn login passwrd laptop e-mail outlook crash slow disk ERR-0x1F".split()


def _texts(n: int = 60, seed: int = 0, words: list[str] = _WORDS) -> list[str]:
    rng = np.random.default_rng(seed)
    return [
        " ".join(rng.choice(words, size=int(rng.integers(3, 12))).tolist())
        + ("" if i % 7 else " CafÃ© naÃ¯ve")
        for i in range(n)
    ]

def test_fold_vectorizer_matches_tfidf_vectorizer():
    """The cached-count fold matrices equal TfidfVectorizer fitted on the fold's training
    texts, for every pruning path (max_df, min_df, the max_features cut with ties, sublinear)."""
    violations: list[str] = []
    texts = _texts()
    rng = np.random.default_rng(1)
    train = np.sort(rng.choice(len(texts), size=45, replace=False))
    test = np.setdiff1d(np.arange(len(texts)), train)
    vec = base.FoldVectorizer(texts)
    cases = {
        "unigram_no_cut": {"tfidf__ngram_range": (1, 1), "tfidf__max_features": 100_000,
                           "tfidf__min_df": 1, "tfidf__max_df": 1.0, "tfidf__sublinear_tf": False},
        "bigram_max_features_ties": {"tfidf__ngram_range": (1, 2), "tfidf__max_features": 17,
                                     "tfidf__min_df": 1, "tfidf__max_df": 0.9, "tfidf__sublinear_tf": True},
        "min_df_and_max_df": {"tfidf__ngram_range": (1, 3), "tfidf__max_features": 40,
                              "tfidf__min_df": 3, "tfidf__max_df": 0.35, "tfidf__sublinear_tf": True},
        "bigrams_only": {"tfidf__ngram_range": (2, 2), "tfidf__max_features": 25,
                         "tfidf__min_df": 2, "tfidf__max_df": 0.8, "tfidf__sublinear_tf": False},
    }
    for label, params in cases.items():
        with checked(violations, label):
            ref = TfidfVectorizer(
                analyzer="word",
                strip_accents="unicode",
                **{k.removeprefix("tfidf__"): v for k, v in params.items()},
            ).fit([texts[i] for i in train])
            want_train = ref.transform([texts[i] for i in train])
            want_test = ref.transform([texts[i] for i in test])
            got_train, (got_test,) = vec.fold(params, train, [test])
            for name, got, want in (("train", got_train, want_train), ("test", got_test, want_test)):
                if got.shape != want.shape:
                    violations.append(f"{label}: {name} shape {got.shape} != {want.shape}")
                elif abs(sp.csr_matrix(got) - sp.csr_matrix(want)).max() > 1e-12:
                    violations.append(f"{label}: {name} matrix differs from TfidfVectorizer's")

    with checked(violations, "fold_cache_returns_same_matrices"):
        cached = base.FoldVectorizer(texts, cache_folds=True)
        params = cases["bigram_max_features_ties"]
        first = cached.fold(params, train, [test])
        second = cached.fold(params, train, [test])
        if first[0] is not second[0]:
            violations.append("fold_cache_returns_same_matrices: a repeated fold must come from the cache")

    if violations:
        raise AssertionError(
            f"Validation def FoldVectorizer.fold failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_counts_cache_respects_its_byte_budget():
    """Past the budget the oldest ngram_range's counts are evicted, the newest always kept, and
    a re-built matrix equals the evicted one (eviction never changes a fold)."""
    violations: list[str] = []
    texts = _texts()
    unbounded = base.FoldVectorizer(texts)
    ranges = [(1, 1), (1, 2), (1, 3)]
    sizes = {r: base._csr_bytes(unbounded.counts(r)) for r in ranges}
    budget = sizes[(1, 3)] + sizes[(1, 2)] - 1  # (1, 3) fits with (1, 1) but not with (1, 2)
    vec = base.FoldVectorizer(texts, max_counts_bytes=budget)
    for r in ranges:
        vec.counts(r)
    with checked(violations, "budget_held"):
        held = sum(base._csr_bytes(m) for m in vec._counts.values())
        if held > budget:
            violations.append(f"budget_held: {held} bytes cached > budget {budget}")
    with checked(violations, "newest_kept_oldest_gone"):
        if (1, 3) not in vec._counts or (1, 1) in vec._counts:
            violations.append(f"newest_kept_oldest_gone: cached {sorted(vec._counts)}")
    with checked(violations, "tiny_budget_keeps_one"):
        tiny = base.FoldVectorizer(texts, max_counts_bytes=1)
        tiny.counts((1, 1))
        tiny.counts((1, 2))
        if list(tiny._counts) != [(1, 2)]:
            violations.append(f"tiny_budget_keeps_one: cached {list(tiny._counts)}, want [(1, 2)]")
    with checked(violations, "rebuilt_counts_equal"):
        rebuilt = vec.counts((1, 1))
        if abs(rebuilt - unbounded.counts((1, 1))).max() != 0:
            violations.append("rebuilt_counts_equal: a re-built count matrix differs from the first build")
    if violations:
        raise AssertionError(
            f"Validation def FoldVectorizer counts cache failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_memory_floor_stops_below_the_floor(tmp_path):
    """mem_available_bytes parses /proc/meminfo; the floor raises LowMemory only below it, and
    neither a zero floor nor a host without /proc/meminfo ever stops a pass."""
    violations: list[str] = []
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:  10000000 kB\nMemFree:  100 kB\nMemAvailable:    2097152 kB\n")
    with checked(violations, "parse"):
        got = base.mem_available_bytes(meminfo)
        if got != 2 * 1024**3:
            violations.append(f"parse: MemAvailable read as {got}, want {2 * 1024**3}")
    with checked(violations, "missing_file_is_none"):
        if base.mem_available_bytes(tmp_path / "absent") is not None:
            violations.append("missing_file_is_none: a host without /proc/meminfo must read as None")
    cases = {
        "below_floor_raises": (3 * 1024**3, lambda: 2 * 1024**3, True),
        "above_floor_passes": (1 * 1024**3, lambda: 2 * 1024**3, False),
        "zero_floor_off": (0, lambda: 0, False),
        "no_meminfo_off": (3 * 1024**3, lambda: None, False),
    }
    for label, (floor, read, want_raise) in cases.items():
        with checked(violations, label):
            raised = False
            try:
                base.memory_floor(floor, read)()
            except base.LowMemory:
                raised = True
            if raised != want_raise:
                violations.append(f"{label}: raised={raised}, want {want_raise}")
    if violations:
        raise AssertionError(
            f"Validation def memory_floor failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )



def test_cv_results_shape_and_selection():
    """Each scorer's fold value is the mean over the targets; mean/std over folds; selection
    is tf3's stability-adjusted argmax."""
    violations: list[str] = []
    cands = [{"clf__C": 1.0}, {"clf__C": 2.0}]
    scores = [
        {"a": {s: np.array([0.6, 0.6]) for s in (*base.SCORERS, "fit_time")},
         "b": {s: np.array([0.8, 0.8]) for s in (*base.SCORERS, "fit_time")}},
        {"a": {s: np.array([0.9, 0.5]) for s in (*base.SCORERS, "fit_time")},
         "b": {s: np.array([0.9, 0.5]) for s in (*base.SCORERS, "fit_time")}},
    ]
    res = base.cv_results(cands, scores)
    with checked(violations, "mean_over_targets_then_folds"):
        if not np.allclose(res["mean_test_f1_macro"], [0.7, 0.7]) or not np.allclose(
            res["std_test_f1_macro"], [0.0, 0.2]
        ):
            violations.append(f"mean_over_targets_then_folds: got {res['mean_test_f1_macro']}, {res['std_test_f1_macro']}")
    with checked(violations, "fit_time_summed_over_targets"):
        if not np.allclose(res["mean_fit_time"], [1.4, 1.4]):
            violations.append(f"fit_time_summed_over_targets: got {res['mean_fit_time']}")
    with checked(violations, "stability_adjusted_selection"):
        if tfidf_model.select_best_index(res) != 0:
            violations.append("stability_adjusted_selection: the steady candidate must win a tie on the mean")
    with checked(violations, "head_cv_results_per_target"):
        per_head = base.head_cv_results(scores)
        if set(per_head) != {"a", "b"} or not np.allclose(
            per_head["a"]["mean_test_f1_macro"], [0.6, 0.7]
        ) or not np.allclose(per_head["a"]["std_test_f1_macro"], [0.0, 0.2]) or not np.allclose(
            per_head["b"]["mean_fit_time"], [0.8, 0.7]
        ):
            violations.append(f"head_cv_results_per_target: got {per_head}")
    with checked(violations, "per_target_metric_keys"):
        cols = mlflow_logging.candidate_metric_columns(
            per_head["a"], tfidf_model.TFIDF_SCORERS, "a", ms.LANG_ALL, 2
        )
        expected = {str(ms.MetricKey(base, "a", ms.LANG_ALL, agg))
                    for base in tfidf_model.TFIDF_SCORERS.values() for agg in (ms.AGG_MEAN, ms.AGG_STD)}
        if not expected <= set(cols):
            violations.append(f"per_target_metric_keys: missing {sorted(expected - set(cols))}")
    if violations:
        raise AssertionError(
            f"Validation def cv_results failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_char_fold_vectorizer_matches_tfidf_vectorizer():
    """With analyzer char_wb the cached-count fold matrices equal TfidfVectorizer(analyzer=
    char_wb) fitted on the fold's training texts, for both pre-registered n-gram ranges and every
    pruning path; the default analyzer stays word, so existing callers are unchanged."""
    violations: list[str] = []
    texts = _texts(words=_CHAR_WORDS)
    rng = np.random.default_rng(1)
    train = np.sort(rng.choice(len(texts), size=45, replace=False))
    test = np.setdiff1d(np.arange(len(texts)), train)
    vec = base.FoldVectorizer(texts, analyzer="char_wb")
    cases = {
        "r25_no_cut": {
            "tfidf__ngram_range": (2, 5),
            "tfidf__max_features": 1_000_000,
            "tfidf__min_df": 1,
            "tfidf__max_df": 1.0,
            "tfidf__sublinear_tf": False,
        },
        "r35_max_features_ties": {
            "tfidf__ngram_range": (3, 5),
            "tfidf__max_features": 57,
            "tfidf__min_df": 1,
            "tfidf__max_df": 0.9,
            "tfidf__sublinear_tf": True,
        },
        "r25_min_df_max_df": {
            "tfidf__ngram_range": (2, 5),
            "tfidf__max_features": 300,
            "tfidf__min_df": 3,
            "tfidf__max_df": 0.35,
            "tfidf__sublinear_tf": True,
        },
    }
    for label, params in cases.items():
        with checked(violations, label):
            ref = TfidfVectorizer(
                analyzer="char_wb",
                strip_accents="unicode",
                **{k.removeprefix("tfidf__"): v for k, v in params.items()},
            ).fit([texts[i] for i in train])
            got_train, (got_test,) = vec.fold(params, train, [test])
            for name, got, want in (
                ("train", got_train, ref.transform([texts[i] for i in train])),
                ("test", got_test, ref.transform([texts[i] for i in test])),
            ):
                if got.shape != want.shape:
                    violations.append(f"{label}: {name} shape {got.shape} != {want.shape}")
                elif abs(sp.csr_matrix(got) - sp.csr_matrix(want)).max() > 1e-12:
                    violations.append(f"{label}: {name} matrix differs from TfidfVectorizer's")
    with checked(violations, "word_default_unchanged"):
        default = base.FoldVectorizer(texts)
        if (
            default.analyzer != "word"
            or base._count_vectorizer((1, 1)).analyzer != "word"
        ):
            violations.append("word_default_unchanged: the default analyzer must stay word")
        word = default.counts((1, 2))
        char = vec.counts((2, 5))
        if word.shape == char.shape:
            violations.append(
                "word_default_unchanged: word and char counts should differ in vocabulary"
            )
    if violations:
        raise AssertionError(
            f"Validation def FoldVectorizer(analyzer=char_wb) failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
