"""
src/evaluation/model_significance.py: McNemar's test for the phase-four comparison of
architectures on accuracy: mcnemar_test, compare_runs, compare_all with Holm correction across
pairs, and mcnemar_per_index / compare_replicates per seed replicate. The macro-F1 bootstrap is
model_bootstrap.py; the predictions both read are model_predictions.py.

McNemar compares two classifiers' per-instance correctness on the SAME test rows (the
`predictions` artifact model_predictions.log_predictions_artifact logs at eval time). Only the
discordant cases (exactly one model right) matter to the test, so it answers
"is this architecture's edge over that one real, or noise" independently of
the instances both get right or both get wrong.

Uses scipy (already a project dependency) rather than statsmodels: the exact
McNemar test is a two-sided sign test over the discordant counts
(scipy.stats.binomtest), and the large-sample variant is the standard
chi-square-with-continuity-correction formula (scipy.stats.chi2): no need
for a new dependency.
"""

import math
from typing import Callable, Mapping, Optional, Sequence

import mlflow
import numpy as np
import polars as pl
from scipy.stats import binomtest, chi2
from sklearn.metrics import f1_score

from src.evaluation.model_predictions import (
    Design,
    IndexedCopies,
    MisalignedPredictionsError,
    RunInfo,
    _assert_aligned,
    _fetch_available,
    _fetch_predictions,
    _fetch_required,
    _list_eval_runs,
    _report_unread,
)
from src.evaluation.stats_utils import holm_correct
from src.schema.display_names import ALPHA
from src.schema.mlflow_naming import ARCH_PREFIX

# McNemar takes the exact binomial (sign) test below this many discordant tickets, the usual
# rule of thumb for the chi-square approximation to hold, and the chi-square test from it on.
EXACT_BELOW = 25

# The metrics compare_runs/compare_all can name a winner by. macro_f1 is the default,
# the thesis's primary metric - accuracy is reported alongside either way.
_WINNER_METRICS = ("macro_f1", "accuracy")

# Fixed dtype schema for compare_all's result - applied via schema_overrides so an
# all-None "winner" column (every pair non-significant) still comes out Utf8, not
# Null, letting callers pl.concat() results from multiple corpora/calls safely.
# _ROW_SCHEMA is one compare_runs/_misaligned_row row; compare_all adds p_holm.
_ROW_SCHEMA = {
    "corpus": pl.Utf8,
    "head": pl.Utf8,
    "model_a": pl.Utf8,
    "model_b": pl.Utf8,
    "label_a": pl.Utf8,
    "label_b": pl.Utf8,
    "arch_a": pl.Utf8,
    "arch_b": pl.Utf8,
    "stage_a": pl.Utf8,
    "stage_b": pl.Utf8,
    "acc_a": pl.Float64,
    "acc_b": pl.Float64,
    "macro_f1_a": pl.Float64,
    "macro_f1_b": pl.Float64,
    "winner_metric": pl.Utf8,
    "run_id_a": pl.Utf8,
    "run_id_b": pl.Utf8,
    "significant": pl.Boolean,
    "winner": pl.Utf8,
    "statistic": pl.Float64,
    "p_raw": pl.Float64,
    "n_discordant": pl.Int64,
    "exact": pl.Boolean,
    "misaligned": pl.Boolean,
}
_COMPARISON_SCHEMA = {**_ROW_SCHEMA, "p_holm": pl.Float64}


# ---------------------------------------------------------------------------
# Contingency table + McNemar's test
# ---------------------------------------------------------------------------


def contingency_table(y_true: np.ndarray, y_pred_a: np.ndarray, y_pred_b: np.ndarray) -> np.ndarray:
    """2x2 int table [[both correct, A right/B wrong], [A wrong/B right, both wrong]] from
    row-aligned (n,) arrays of gold and predicted class ids."""
    y_true = np.asarray(y_true)
    correct_a = np.asarray(y_pred_a) == y_true
    correct_b = np.asarray(y_pred_b) == y_true
    return np.array(
        [
            [int(np.sum(correct_a & correct_b)), int(np.sum(correct_a & ~correct_b))],
            [int(np.sum(~correct_a & correct_b)), int(np.sum(~correct_a & ~correct_b))],
        ]
    )


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    exact: bool = True,
) -> dict:
    """Two-sided McNemar's test on the discordant pairs.

    Uses the exact binomial (sign) test when the discordant count is small
    (< EXACT_BELOW), else the chi-square test with continuity correction. Returns
    {statistic, p_value, n_discordant, exact}.

    Inputs are row-aligned (n,) arrays of gold and predicted class ids of one head.
    `statistic` is min(n12, n21) for the exact test and the chi-square value otherwise;
    `exact` reports which test was used (False forces the chi-square test).
    """
    table = contingency_table(y_true, y_pred_a, y_pred_b)
    n12, n21 = int(table[0, 1]), int(table[1, 0])
    n_discordant = n12 + n21

    if n_discordant == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_discordant": 0, "exact": exact}

    use_exact = exact and n_discordant < EXACT_BELOW
    if use_exact:
        statistic = float(min(n12, n21))
        p_value = float(binomtest(min(n12, n21), n_discordant, 0.5, alternative="two-sided").pvalue)
    else:
        # Edwards' continuity correction, floored at 0 so that n12 == n21 gives p = 1
        statistic = max(0, abs(n12 - n21) - 1) ** 2 / n_discordant
        p_value = float(chi2.sf(statistic, df=1))

    return {
        "statistic": float(statistic),
        "p_value": p_value,
        "n_discordant": n_discordant,
        "exact": use_exact,
    }


# ---------------------------------------------------------------------------
# Cross-run / cross-architecture comparison
# ---------------------------------------------------------------------------


def _pair_identity(run_a: RunInfo, run_b: RunInfo, head: str) -> dict:
    """Identity columns shared by a scored row and a misaligned placeholder.
    label_a/label_b are `{arch}/{family}@{stage}` display labels: model_a/model_b
    are the bare family, which sh4 and uh4 share for the same architecture."""
    return {
        "corpus": run_a.corpus,
        "head": head,
        "model_a": run_a.family,
        "model_b": run_b.family,
        "label_a": f"{run_a.arch}/{run_a.family}@{run_a.stage}",
        "label_b": f"{run_b.arch}/{run_b.family}@{run_b.stage}",
        "arch_a": run_a.arch,
        "arch_b": run_b.arch,
        "stage_a": run_a.stage,
        "stage_b": run_b.stage,
        "run_id_a": run_a.run_id,
        "run_id_b": run_b.run_id,
    }


def _check_metric(metric: str) -> None:
    if metric not in _WINNER_METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {_WINNER_METRICS}")


def holm_by_group(df: pl.DataFrame, keys: list[str], p_col: str = "p_raw") -> pl.DataFrame:
    """`df` with a Float64 `p_holm` column: `p_col` Holm-corrected within each `keys` group
    (groups in first-seen order). A null p (an untested pair) stays null and is left out of
    its group's correction (stats_utils.holm_correct)."""
    parts = []
    for _, group in df.group_by(keys, maintain_order=True):
        raw = [float("nan") if v is None else v for v in group[p_col].to_list()]
        holm = [None if math.isnan(v) else v for v in holm_correct(raw)]
        parts.append(group.with_columns(pl.Series("p_holm", holm, dtype=pl.Float64)))
    return pl.concat(parts)


def compare_runs(
    client: mlflow.MlflowClient,
    run_a: RunInfo,
    run_b: RunInfo,
    head: str,
    exact: bool = True,
    metric: str = "accuracy",
    preds_a: Optional[dict[str, dict[str, np.ndarray]]] = None,
    preds_b: Optional[dict[str, dict[str, np.ndarray]]] = None,
) -> dict:
    """Assert both runs' persisted predictions are row-aligned for `head` and run
    McNemar's test. preds_a/preds_b are the runs' already-loaded artifacts
    (compare_all passes them so each run is downloaded once); fetched here when
    omitted. Returns one _ROW_SCHEMA row: both run identities and display labels,
    accuracy and macro-F1 for each side, the raw p-value as `p_raw`, and a
    `winner` display label (named by `metric`, accuracy by default: McNemar tests the tickets one
    model gets right and the other wrong, so a significant result is evidence about ACCURACY, and
    naming the macro-F1 leader as its winner would claim more than the test shows; macro-F1 is
    tested by compare_macro_f1's paired bootstrap. None if not significant at raw p < ALPHA). Raises
    MisalignedPredictionsError when the two runs' test rows differ."""
    _check_metric(metric)
    if preds_a is None:
        preds_a = _fetch_predictions(client, run_a.run_id)
    if preds_b is None:
        preds_b = _fetch_predictions(client, run_b.run_id)
    head_a, head_b = preds_a[head], preds_b[head]
    _assert_aligned(
        head_a["y_true"],
        head_b["y_true"],
        context=f"{run_a.run_id} vs {run_b.run_id} [{head}]",
        row_id_a=head_a.get("row_id"),
        row_id_b=head_b.get("row_id"),
    )

    result = mcnemar_test(head_a["y_true"], head_a["y_pred"], head_b["y_pred"], exact=exact)
    acc_a = float(np.mean(head_a["y_pred"] == head_a["y_true"]))
    acc_b = float(np.mean(head_b["y_pred"] == head_b["y_true"]))
    macro_f1_a = float(
        f1_score(head_a["y_true"], head_a["y_pred"], average="macro", zero_division=0)
    )
    macro_f1_b = float(
        f1_score(head_b["y_true"], head_b["y_pred"], average="macro", zero_division=0)
    )
    score_a, score_b = (macro_f1_a, macro_f1_b) if metric == "macro_f1" else (acc_a, acc_b)
    identity = _pair_identity(run_a, run_b, head)
    significant = result["p_value"] < ALPHA
    winner = None
    if significant:
        winner = identity["label_a"] if score_a > score_b else identity["label_b"]

    return {
        **identity,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "macro_f1_a": macro_f1_a,
        "macro_f1_b": macro_f1_b,
        "winner_metric": metric,
        "significant": significant,
        "winner": winner,
        "statistic": result["statistic"],
        "p_raw": result["p_value"],
        "n_discordant": result["n_discordant"],
        "exact": result["exact"],
        "misaligned": False,
    }


def compare_replicates(
    client: mlflow.MlflowClient,
    experiment_ids: str | list[str],
    corpus: str,
    head: str,
    exact: bool = True,
    metric: str = "accuracy",
    allow_reduced: bool = False,
    indexed: Optional[Mapping[Design, IndexedCopies]] = None,
) -> pl.DataFrame:
    """McNemar per seed on `head` (mcnemar_per_index): replicate k of every design against
    replicate k of every other, a design fitted once entering every index with its one copy,
    Holm-corrected within each replicate index. `indexed` gives the copies by index as the
    thesis tables build them (model_cells.indexed_copies, which completes a one-copy design
    from its whole reported unit); without it they are read here: the newest readable replicate
    per index, else the design's promoted runs merged newest first. Reading: a difference that
    is significant for every seed is not the luck of one training run; one that flips sign
    across seeds is. A replicate whose artifact cannot be read raises MissingCopiesError unless
    `allow_reduced`. `exact` and `metric` are kept for the call signature: the test is
    McNemar's on accuracy, exact below EXACT_BELOW discordant tickets."""
    _check_metric(metric)
    if indexed is None:
        indexed = _indexed_from_store(client, experiment_ids, corpus, allow_reduced)
    df = mcnemar_per_index(indexed, exact=exact, corpus=corpus)
    return df.filter(pl.col("head") == head) if not df.is_empty() else df


def _indexed_from_store(
    client: mlflow.MlflowClient,
    experiment_ids: str | list[str],
    corpus: str,
    allow_reduced: bool,
) -> dict[Design, IndexedCopies]:
    """compare_replicates' copies by index when the caller passes none (see there)."""
    ids = [experiment_ids] if isinstance(experiment_ids, str) else list(experiment_ids)
    infos = [i for e in ids for i in _list_eval_runs(client, e, corpus, replicates=True)]
    preds = _fetch_required(
        client, [i.run_id for i in infos], f"{corpus} seed replicates", allow_reduced
    )
    out: dict[Design, dict[Optional[int], dict[str, dict[str, np.ndarray]]]] = {}
    for info in infos:  # newest first (search order): the first run per index is kept
        if info.run_id in preds and info.replicate_idx is not None:
            out.setdefault((info.arch, info.family), {}).setdefault(
                info.replicate_idx, preds[info.run_id]
            )
    with_replicates = set(out)
    tried: dict[Design, list[str]] = {}
    for info in (i for e in ids for i in _list_eval_runs(client, e, corpus)):
        key = (info.arch, info.family)
        if info.arch == "voting" or key in with_replicates:
            continue
        tried.setdefault(key, []).append(info.run_id)
        found = _fetch_available(client, [info.run_id])
        if info.run_id in found:
            merged = out.setdefault(key, {}).setdefault(None, {})
            for name, pred in found[info.run_id].items():
                merged.setdefault(name, pred)
    _report_unread({k: r for k, r in tried.items() if k not in out}, corpus, allow_reduced)
    return {design: by_index for design, by_index in out.items()}


def _stage_label(design: Design) -> str:
    """compare_all's display label `{arch}/{family}@{stage}` for a design."""
    arch, family = design
    return f"{arch}/{family}@{ARCH_PREFIX.get(arch, arch)}4"


def mcnemar_per_index(
    indexed: Mapping[Design, IndexedCopies],
    *,
    exact: bool = True,
    corpus: Optional[str] = None,
    order: Optional[Sequence[Design]] = None,
    label: Optional[Callable[[Design], str]] = None,
) -> pl.DataFrame:
    """McNemar per replicate index (thesis Section 5.6): for each index k and head, replicate k
    of every design against replicate k of every other; a design fitted once (one copy, key
    None) enters every index with that copy. Holm within each (index, head) over its design
    pairs. `indexed`: design -> {replicate index (0-based) or None: {head: predictions}}.
    `replicate` is 1-based (None when no design has replicates), `replicate_idx` 0-based;
    single_a / single_b mark the one-copy sides. Pairs follow `order` (designs not in it after,
    sorted), labels `label` (default `{arch}/{family}@{stage}`)."""
    label = label or _stage_label
    order = list(order or [])
    replicates = sorted({i for c in indexed.values() for i in c if i is not None})
    indices: list[Optional[int]] = list(replicates) or [None]
    keys = [k for k in order if k in indexed] + sorted(set(indexed) - set(order))
    rows: list[dict] = []
    for idx in indices:
        chosen = {}
        for key in keys:
            if idx in indexed[key]:
                chosen[key] = (indexed[key][idx], idx is None)
            elif None in indexed[key]:
                chosen[key] = (indexed[key][None], True)
        names = list(chosen)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                (pa, single_a), (pb, single_b) = chosen[a], chosen[b]
                for head in [h for h in pa if h in pb]:
                    rows.append(
                        _index_row(pa[head], pb[head], exact)
                        | {
                            "corpus": corpus,
                            "head": head,
                            "replicate": None if idx is None else idx + 1,
                            "replicate_idx": idx,
                            "design_a": "/".join(a),
                            "design_b": "/".join(b),
                            "label_a": label(a),
                            "label_b": label(b),
                            "single_a": single_a,
                            "single_b": single_b,
                        }
                    )
    if not rows:
        return pl.DataFrame()
    df = pl.DataFrame(rows, infer_schema_length=None)
    return holm_by_group(df, ["replicate", "head"]).with_columns(
        (pl.col("p_holm") < ALPHA).fill_null(False).alias("significant")
    )


def _index_row(pa: Mapping[str, np.ndarray], pb: Mapping[str, np.ndarray], exact: bool) -> dict:
    """mcnemar_per_index's scores for one head of one pair; unscored when misaligned."""
    ya, yb = pa["y_true"], pb["y_true"]
    ra, rb = pa.get("row_id"), pb.get("row_id")
    misaligned = not np.array_equal(ya, yb) or (
        ra is not None and rb is not None and not np.array_equal(ra, rb)
    )
    row: dict[str, object] = dict.fromkeys(
        ("acc_a", "acc_b", "n_discordant", "exact", "statistic", "p_raw")
    )
    row["misaligned"] = misaligned
    if not misaligned:
        test = mcnemar_test(ya, pa["y_pred"], pb["y_pred"], exact=exact)
        row.update(
            acc_a=float(np.mean(pa["y_pred"] == ya)),
            acc_b=float(np.mean(pb["y_pred"] == yb)),
            n_discordant=int(test["n_discordant"]),
            exact=bool(test["exact"] and test["n_discordant"] < EXACT_BELOW),
            statistic=float(test["statistic"]),
            p_raw=float(test["p_value"]),
        )
    return row


def _misaligned_row(run_a: RunInfo, run_b: RunInfo, head: str) -> dict:
    """Placeholder row for a pair whose predictions failed _assert_aligned,
    keeps the pair's identity (so a caller can see which comparison was
    skipped) without a score, so one misaligned pair doesn't abort every
    other comparison in the sweep (see compare_all)."""
    unscored = ("acc_a", "acc_b", "macro_f1_a", "macro_f1_b", "winner_metric", "winner")
    return {
        **_pair_identity(run_a, run_b, head),
        **dict.fromkeys(unscored + ("statistic", "p_raw", "n_discordant", "exact")),
        "significant": False,
        "misaligned": True,
    }


def compare_all(
    client: mlflow.MlflowClient,
    experiment_ids: str | list[str],
    corpus: str,
    head: Optional[str] = None,
    exact: bool = True,
    metric: str = "accuracy",
    run_ids: Optional[set[str]] = None,
    allow_reduced: bool = False,
) -> pl.DataFrame:
    """Pairwise McNemar comparison across every tf4/sh4/uh4 eval run tagged
    predictions_logged=true for `corpus` (mirrors the client.search_runs
    filter pattern already used in TF4Stage.run()/SH4Stage.run()). Returns a
    long-format table: one row per (model_a, model_b, head).

    experiment_ids accepts either one experiment id or a list: tf-idf,
    mbert, xlmr, and byt5 each log to their own MLflow experiment
    (src/tracking/mlflow_logging.py's EXPERIMENT_TFIDF/MBERT/XLMR/BYT5), so a
    cross-architecture comparison has to search all of them, not just one.
    Each run's predictions artifact is downloaded once, not once per pair/head.

    A pair whose predictions aren't row-aligned to the same test split (see
    _assert_aligned) is recorded as one `misaligned=True` row instead of
    raising: a single bad pair must not abort every other comparison in the
    sweep. compare_runs itself still raises for a direct caller.

    `p_holm` is the Holm-Bonferroni-corrected `p_raw`, corrected WITHIN one
    family (one (corpus, head) group) since that's the set of hypotheses
    tested together in one sweep. `significant` and `winner` are recomputed
    from `p_holm` here; compare_runs's own output (one pair, no family to
    correct within) keeps its raw-p `significant`.

    `run_ids` restricts the sweep (and so the Holm family) to those runs, e.g. the one run each
    design reports, so an older re-score of the same design is not compared with it. A run
    whose artifact cannot be read raises MissingCopiesError (`_fetch_required`), unless
    `allow_reduced`, which leaves it out with a warning."""
    _check_metric(metric)
    ids = [experiment_ids] if isinstance(experiment_ids, str) else list(experiment_ids)
    run_infos = [info for exp_id in ids for info in _list_eval_runs(client, exp_id, corpus)]
    if run_ids is not None:
        run_infos = [info for info in run_infos if info.run_id in run_ids]
    preds = _fetch_required(
        client, [info.run_id for info in run_infos], f"{corpus} McNemar sweep", allow_reduced
    )
    run_infos = [info for info in run_infos if info.run_id in preds]
    rows: list[dict] = []
    for i, run_a in enumerate(run_infos):
        for run_b in run_infos[i + 1 :]:
            preds_a, preds_b = preds[run_a.run_id], preds[run_b.run_id]
            heads = [head] if head else sorted(set(preds_a) & set(preds_b))
            for h in heads:
                if h not in preds_a or h not in preds_b:
                    continue
                try:
                    rows.append(
                        compare_runs(
                            client,
                            run_a,
                            run_b,
                            h,
                            exact=exact,
                            metric=metric,
                            preds_a=preds_a,
                            preds_b=preds_b,
                        )
                    )
                except MisalignedPredictionsError:
                    rows.append(_misaligned_row(run_a, run_b, h))
    if not rows:
        return pl.DataFrame(schema=_COMPARISON_SCHEMA)
    df = pl.DataFrame(rows, schema_overrides=_ROW_SCHEMA)
    significant = (pl.col("p_holm") < ALPHA).fill_null(False)
    return (
        holm_by_group(df, ["corpus", "head"])
        .with_columns(
            significant.alias("significant"),
            pl.when(significant)
            .then(pl.col("winner"))
            .otherwise(pl.lit(None, dtype=pl.Utf8))
            .alias("winner"),
        )
        .select(list(_COMPARISON_SCHEMA))
    )
