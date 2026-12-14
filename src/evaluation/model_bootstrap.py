"""
src/evaluation/model_bootstrap.py: the two-level paired bootstrap of macro-F1 for the
phase-four comparison of architectures (thesis Section 5.6, MQ3): bootstrap_macro_f1 and its
draws (bootstrap_rounds), the seed copies it reads (collect_copies), the declared Holm families
(family_all_pairs, family_table8), every pair of a family (compare_macro_f1) and ByT5's
non-inferiority against the better subword encoder (noninferiority_byt5).

McNemar's test (model_significance.py) compares per-ticket correctness, i.e. accuracy. Macro-F1
does not decompose into one right/wrong outcome per ticket, so differences in macro-F1 are
tested by resampling the test tickets (paired bootstrap; Efron & Tibshirani 1993,
Berg-Kirkpatrick et al. 2012, Dror et al. 2018). Each design is represented by its phase-four
seed copies (sh4/uh4 --seed-replicates: same data, fresh weight seeds). Every bootstrap round
draws one copy per design AND resamples the tickets, so the interval holds the variance between
training runs as well as the test-sampling variance: one interval per comparison instead of one
McNemar test per pair of copies.
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import mlflow
import numpy as np
import polars as pl
from sklearn.metrics import f1_score

from src.config.model import SUBWORD_FAMILIES
from src.evaluation.model_cells import BOOT_SEED, N_BOOT
from src.evaluation.model_predictions import (
    Copies,
    Design,
    MisalignedPredictionsError,
    MissingCopiesError,
    RunInfo,
    _assert_aligned,
    _fetch_available,
    _fetch_required,
    _list_eval_runs,
    _report_unread,
)
from src.evaluation.model_significance import holm_by_group
from src.evaluation.stats_utils import boot_weights
from src.schema.display_names import ALPHA, MARGIN

log = logging.getLogger(__name__)

_BOOT_CHUNK = 500  # rounds per weight matrix: 500 x 4,413 float64 is ~18 MB


def _macro_f1_weighted(
    weights: np.ndarray, true_onehot: np.ndarray, pred_idx: np.ndarray, n_classes: int
) -> np.ndarray:
    """Macro-F1 of one prediction vector under each row of bootstrap row-weights.
    weights (B, n); true_onehot (n, K); pred_idx (n,). Matches sklearn's
    f1_score(average="macro", zero_division=0): classes absent from both the (resampled)
    truth and the predictions are left out of the mean."""
    pred_onehot = np.zeros((len(pred_idx), n_classes))
    pred_onehot[np.arange(len(pred_idx)), pred_idx] = 1.0
    tp = weights @ (true_onehot * pred_onehot)
    denom = weights @ true_onehot + weights @ pred_onehot
    present = denom > 0
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=present)
    return (f1 * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1)


def bootstrap_macro_f1(
    y_true: np.ndarray,
    preds_a: list[np.ndarray],
    preds_b: list[np.ndarray],
    *,
    margin: float = MARGIN,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = ALPHA,
    paired: bool = False,
    accuracy: bool = False,
) -> dict:
    """Two-level paired bootstrap of macro-F1(A) - macro-F1(B) on one test split.

    y_true is the (n,) array of gold class ids; every prediction vector is (n,) and
    row-aligned with it. preds_a / preds_b hold one prediction vector per seed copy of each
    design (one entry for
    a design without replicates, e.g. TF-IDF; the interval then covers that design's
    test-sampling variance only). Each round draws one copy of A and one of B uniformly and
    one resample of the tickets, and scores both copies on that same resample.

    `paired=True` is for A and B as the same copies scored two ways (copy i of A is the model
    of copy i of B, e.g. on raw and on cleaned text): each round draws one index i for both,
    so the interval holds the variation between copies of the difference, not the spread
    between copies' scores. Needs as many copies of A as of B.

    Returns:
      diff            mean over copy pairs of the full-split difference (= mean F1_A - mean F1_B)
      mean_a, mean_b  mean full-split macro-F1 over each design's copies
      ci_low, ci_high two-sided (1 - alpha) percentile interval of the difference
      lower_one_sided the alpha-quantile: A is non-inferior to B at `margin` if it is > -margin
      upper_one_sided the (1 - alpha)-quantile: A is shown to miss the margin if it is < -margin
                      (with lower_one_sided <= -margin < upper_one_sided, neither is shown)
      p_noninf        bootstrap p for H0 "A is worse than B by margin or more":
                      (#{d <= -margin} + 1) / (n_boot + 1)
      p_two_sided     bootstrap p for H0 "no difference": 2 * min(#{d <= 0} + 1, #{d >= 0} + 1)
                      / (n_boot + 1), capped at 1 (never exactly 0; the smallest is 2 / (n_boot + 1))
      noninferior     lower_one_sided > -margin
      n_copies_a/_b, n_boot, margin
    With `accuracy=True` also, from the same rounds (same resamples, same copies drawn):
      acc_diff        mean accuracy of A's copies minus mean accuracy of B's on the full split
      acc_mean_a/_b   mean full-split accuracy over each design's copies
      acc_ci_low/_high the (1 - alpha) percentile interval of the accuracy difference
    The macro-F1 keys are the same with and without it.
    """
    y_true = np.asarray(y_true)
    if not preds_a or not preds_b:
        raise ValueError("bootstrap_macro_f1 needs at least one copy per design")
    if paired and len(preds_a) != len(preds_b):
        raise ValueError("paired bootstrap_macro_f1 needs as many copies of A as of B")
    for p in (*preds_a, *preds_b):
        if len(p) != len(y_true):
            raise MisalignedPredictionsError("prediction length differs from y_true")
    rounds = bootstrap_rounds(
        y_true, [preds_a, preds_b], paired=paired, n_boot=n_boot, seed=seed, accuracy=accuracy
    )
    full_a, full_b = rounds.full_f1
    diffs = rounds.f1

    lower = float(np.quantile(diffs, alpha))
    extra: dict[str, float] = {}
    if rounds.accuracy is not None:
        acc_a = float(np.mean([np.mean(np.asarray(p) == y_true) for p in preds_a]))
        acc_b = float(np.mean([np.mean(np.asarray(p) == y_true) for p in preds_b]))
        extra = {
            "acc_diff": acc_a - acc_b,
            "acc_mean_a": acc_a,
            "acc_mean_b": acc_b,
            "acc_ci_low": float(np.quantile(rounds.accuracy, alpha / 2)),
            "acc_ci_high": float(np.quantile(rounds.accuracy, 1 - alpha / 2)),
        }
    return {
        "diff": float(full_a.mean() - full_b.mean()),
        "mean_a": float(full_a.mean()),
        "mean_b": float(full_b.mean()),
        "ci_low": float(np.quantile(diffs, alpha / 2)),
        "ci_high": float(np.quantile(diffs, 1 - alpha / 2)),
        "lower_one_sided": lower,
        "upper_one_sided": float(np.quantile(diffs, 1 - alpha)),
        "p_noninf": float((np.sum(diffs <= -margin) + 1) / (n_boot + 1)),
        "p_two_sided": float(
            min(1.0, 2 * (min(np.sum(diffs <= 0), np.sum(diffs >= 0)) + 1) / (n_boot + 1))
        ),
        "noninferior": bool(lower > -margin),
        "n_copies_a": len(preds_a),
        "n_copies_b": len(preds_b),
        "n_boot": int(n_boot),
        "margin": float(margin),
        **extra,
    }


@dataclass(frozen=True)
class BootstrapRounds:
    """bootstrap_rounds' result: full-split macro-F1 per copy (one array per design), and per
    round the macro-F1 (and with accuracy=True the accuracy) of design A, or of A minus B."""

    full_f1: list[np.ndarray]
    f1: np.ndarray
    accuracy: Optional[np.ndarray] = None


def _encode_copies(
    y_true: np.ndarray, groups: Sequence[Sequence[Any]]
) -> tuple[np.ndarray, np.ndarray, list[list[np.ndarray]]]:
    """(one-hot truth, truth as label index, each design's copies as label indices), on the
    labels present in the truth or any prediction."""
    labels, inverse = np.unique(
        np.concatenate([y_true, *(np.asarray(p) for g in groups for p in g)]), return_inverse=True
    )
    n = len(y_true)
    true_idx = inverse[:n]
    blocks, start = [], n
    for g in groups:
        blocks.append([inverse[start + i * n : start + (i + 1) * n] for i in range(len(g))])
        start += len(g) * n
    true_onehot = np.zeros((n, len(labels)))
    true_onehot[np.arange(n), true_idx] = 1.0
    return true_onehot, true_idx, blocks


def bootstrap_rounds(
    y_true: np.ndarray,
    groups: Sequence[Sequence[Any]],
    *,
    paired: bool = False,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    accuracy: bool = False,
) -> BootstrapRounds:
    """The draws of the two-level bootstrap, for one design (`groups` = [copies of A]) or two
    ([copies of A, copies of B]). Each round resamples the tickets (boot_weights) and then
    draws one copy of A and, unless `paired` (one index for both), one of B. Callers validate
    lengths; bootstrap_macro_f1 and the phase-four figure code read the same draws."""
    true_onehot, true_idx, blocks = _encode_copies(y_true, groups)
    n, k = true_onehot.shape
    full = np.ones((1, n))
    full_f1 = [
        np.array([_macro_f1_weighted(full, true_onehot, p, k)[0] for p in bl]) for bl in blocks
    ]
    correct = (
        [[(p == true_idx).astype(np.float64) for p in bl] for bl in blocks] if accuracy else []
    )

    rng = np.random.default_rng(seed)
    f1_rounds = np.empty(n_boot)
    acc_rounds = np.empty(n_boot) if accuracy else None
    done = 0
    while done < n_boot:
        b = min(_BOOT_CHUNK, n_boot - done)
        weights = boot_weights(rng, b, n)
        cols = np.arange(b)
        picks = [rng.integers(0, len(blocks[0]), size=b)]
        if len(blocks) == 2:
            picks.append(picks[0] if paired else rng.integers(0, len(blocks[1]), size=b))
        # (copies, b) per design; the round's value is A's drawn copy, minus B's when given
        f1 = [
            np.stack([_macro_f1_weighted(weights, true_onehot, p, k) for p in bl]) for bl in blocks
        ]
        f1_rounds[done : done + b] = f1[0][picks[0], cols] - (
            f1[1][picks[1], cols] if len(blocks) == 2 else 0.0
        )
        if acc_rounds is not None:
            acc = [np.stack([weights @ c / n for c in cs]) for cs in correct]
            acc_rounds[done : done + b] = acc[0][picks[0], cols] - (
                acc[1][picks[1], cols] if len(blocks) == 2 else 0.0
            )
        done += b
    return BootstrapRounds(full_f1, f1_rounds, acc_rounds)


def collect_copies(
    client: mlflow.MlflowClient,
    experiment_ids: str | list[str],
    corpus: str,
    *,
    include_voting: bool = False,
    allow_reduced: bool = False,
) -> Copies:
    """Every design's test predictions, one entry per seed copy: the phase-four seed
    replicates where they exist, otherwise the promoted eval run alone (newest first, as
    search_runs returns them). Voting runs are not phase-four designs and are skipped unless
    `include_voting`, then keyed ("voting", "<members>|<uniform|tuned>") like the Table 20 rows
    (newest run per weighting), so an ensemble can be bootstrapped against its members.

    A replicate whose artifact cannot be read, or a design without replicates none of whose
    promoted runs can be read, raises MissingCopiesError naming the design and runs. With
    `allow_reduced` the readable replicates are kept instead (a design whose replicates are all
    unreadable falls back to its promoted run); the copies a design enters with are then visible
    as `n_copies_a` / `n_copies_b` in compare_macro_f1 and noninferiority_byt5."""
    ids = [experiment_ids] if isinstance(experiment_ids, str) else list(experiment_ids)
    replicates = [i for e in ids for i in _list_eval_runs(client, e, corpus, replicates=True)]
    promoted = [i for e in ids for i in _list_eval_runs(client, e, corpus)]
    copies: Copies = {}
    by_design: dict[Design, list[RunInfo]] = {}
    for info in replicates:
        by_design.setdefault((info.arch, info.family), []).append(info)
    for key, infos in by_design.items():
        preds = _fetch_required(
            client,
            [i.run_id for i in infos],
            f"{corpus} design {'/'.join(key)}, seed replicates",
            allow_reduced,
        )
        found = [preds[i.run_id] for i in infos if i.run_id in preds]
        if found:
            copies[key] = found
    tried: dict[Design, list[str]] = {}
    for info in promoted:
        key = (info.arch, info.family)
        if info.arch == "voting":
            if not include_voting:
                continue
            weighting = client.get_run(info.run_id).data.tags.get("voting_weighting", "uniform")
            key = ("voting", f"{info.family}|{weighting}")
        if key in copies:
            continue
        tried.setdefault(key, []).append(info.run_id)
        if fetched := _fetch_available(client, [info.run_id]):
            copies[key] = [fetched[info.run_id]]
    _report_unread({k: r for k, r in tried.items() if k not in copies}, corpus, allow_reduced)
    return copies


def _head_arrays(
    copies: Copies, design: Design, head: str
) -> tuple[np.ndarray, list[np.ndarray], Optional[np.ndarray]]:
    runs = [c[head] for c in copies[design] if head in c]
    if not runs:
        raise KeyError(head)
    first = runs[0]
    for other in runs[1:]:
        _assert_aligned(
            first["y_true"],
            other["y_true"],
            f"{design} copies [{head}]",
            row_id_a=first.get("row_id"),
            row_id_b=other.get("row_id"),
        )
    return first["y_true"], [r["y_pred"] for r in runs], first.get("row_id")


def _bootstrap_pair(copies: Copies, a: Design, b: Design, head: str, **kwargs) -> dict:
    y_a, preds_a, rid_a = _head_arrays(copies, a, head)
    y_b, preds_b, rid_b = _head_arrays(copies, b, head)
    _assert_aligned(y_a, y_b, f"{a} vs {b} [{head}]", row_id_a=rid_a, row_id_b=rid_b)
    return bootstrap_macro_f1(y_a, preds_a, preds_b, **kwargs)


def _with_holm(rows: list[dict], p_col: str) -> pl.DataFrame:
    """Holm-correct `p_col` within each (corpus, head) family, as compare_all does."""
    if not rows:
        return pl.DataFrame()
    return holm_by_group(pl.DataFrame(rows), ["corpus", "head"], p_col)


def family_all_pairs(designs: Sequence[Design]) -> list[tuple[Design, Design]]:
    """Holm family (i): every pair of a declared design set, in sorted order. Declaring the set
    keeps the family fixed when another design's runs land in the store later."""
    ordered = sorted(set(designs))
    return [(a, b) for i, a in enumerate(ordered) for b in ordered[i + 1 :]]


def _mean_macro_f1(copies: Copies, design: Design, heads: Sequence[str]) -> float:
    """Mean full-split macro-F1 over `heads` and the design's copies."""
    scores = []
    for head in heads:
        y, preds, _ = _head_arrays(copies, design, head)
        scores += [f1_score(y, p, average="macro", zero_division=0) for p in preds]
    return float(np.mean(scores))


def family_table8(
    copies: Copies,
    heads: Sequence[str],
    *,
    specialist_family: str = "xlmr",
    baseline: Design = ("tfidf", "tfidf"),
) -> list[tuple[Design, Design]]:
    """Holm family (ii): the two-sided pairs a paired-comparison table prints per target,
    oriented as printed: shared minus specialists of `specialist_family`, and the best shared
    encoder (highest mean macro-F1 over `heads` and copies) minus `baseline`. A pair whose
    design is absent from `copies` is left out of the declaration (it is not printed either).
    The one-sided ByT5 rows are noninferiority_byt5's own family."""
    pairs: list[tuple[Design, Design]] = []
    shared, specialists = ("shared", specialist_family), ("independent", specialist_family)
    if shared in copies and specialists in copies:
        pairs.append((shared, specialists))
    candidates = [d for d in copies if d[0] == "shared"]
    if candidates and baseline in copies:
        best = max(candidates, key=lambda d: (_mean_macro_f1(copies, d, heads), d))
        pairs.append((best, baseline))
    return pairs


def compare_macro_f1(
    copies: Copies,
    corpus: str,
    heads: Optional[list[str]] = None,
    *,
    margin: float = MARGIN,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    family: Optional[Sequence[tuple[Design, Design]]] = None,
    accuracy: bool = False,
) -> pl.DataFrame:
    """Two-level bootstrap per design pair on every shared head: the difference in macro-F1
    (A - B) with its 95% interval and a two-sided bootstrap p, Holm-corrected within each
    (corpus, head). `family` declares the pairs, and so the Holm family, explicitly
    (family_all_pairs, family_table8), oriented A - B as given; a declared design without copies
    raises MissingCopiesError. Without it every two designs in `copies` are compared, so the
    family grows as designs join the store. Misaligned pairs are skipped with a warning.
    `accuracy=True` adds bootstrap_macro_f1's accuracy-difference columns from the same rounds
    (no test on them; McNemar tests accuracy)."""
    if family is None:
        pairs = family_all_pairs(list(copies))
    else:
        absent = sorted({"/".join(d) for pair in family for d in pair if d not in copies})
        if absent:
            raise MissingCopiesError(
                f"{corpus}: declared design(s) {', '.join(absent)} have no copies"
            )
        pairs = list(family)
    rows: list[dict] = []
    for a, b in pairs:
        shared = set.intersection(*(set(c) for c in copies[a] + copies[b]))
        for head in sorted(shared if heads is None else shared & set(heads)):
            try:
                res = _bootstrap_pair(
                    copies, a, b, head, margin=margin, n_boot=n_boot, seed=seed, accuracy=accuracy
                )
            except MisalignedPredictionsError as exc:
                log.warning("skipping %s vs %s [%s]: %s", a, b, head, exc)
                continue
            rows.append(
                {
                    "corpus": corpus,
                    "head": head,
                    "design_a": "/".join(a),
                    "design_b": "/".join(b),
                    **res,
                }
            )
    return _with_holm(rows, "p_two_sided")


def noninferiority_byt5(
    copies: Copies,
    corpus: str,
    heads: list[str],
    *,
    margin: float = MARGIN,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> pl.DataFrame:
    """MQ3: per design (shared, independent) and head, ByT5 against the better subword encoder
    (higher mean full-split macro-F1 over its copies). ByT5 is non-inferior when the one-sided
    95% lower bound of macro-F1(ByT5) - macro-F1(subword) lies above -margin; p_noninf is
    Holm-corrected within each (corpus, head) across designs."""
    rows: list[dict] = []
    for arch in sorted({a for a, _ in copies}):
        if (arch, "byt5") not in copies:
            continue
        for head in heads:
            candidates = []
            for fam in SUBWORD_FAMILIES:
                if (arch, fam) not in copies:
                    continue
                try:
                    y, preds, _ = _head_arrays(copies, (arch, fam), head)
                except KeyError:
                    continue
                mean = float(
                    np.mean([f1_score(y, p, average="macro", zero_division=0) for p in preds])
                )
                candidates.append((mean, fam))
            if not candidates:
                continue
            best = max(candidates)[1]
            try:
                res = _bootstrap_pair(
                    copies,
                    (arch, "byt5"),
                    (arch, best),
                    head,
                    margin=margin,
                    n_boot=n_boot,
                    seed=seed,
                )
            except (KeyError, MisalignedPredictionsError) as exc:
                log.warning("skipping byt5 vs %s (%s) [%s]: %s", best, arch, head, exc)
                continue
            rows.append({"corpus": corpus, "head": head, "arch": arch, "subword": best, **res})
    df = _with_holm(rows, "p_noninf")
    if df.is_empty():
        return df
    return df.with_columns((pl.col("p_holm") < ALPHA).alias("noninferior_holm"))
