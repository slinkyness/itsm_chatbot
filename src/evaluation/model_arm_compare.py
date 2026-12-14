"""
src/evaluation/model_arm_compare.py: paired test-set comparisons of a TF-IDF variant arm, per
corpus and target, with the arm as a parameter (ARMS). Read-only.

Arm "shared": the shared TF-IDF arm (src/hpo/tfidf_arms.py) against tf4. Designs,
each the unit model_runs.select_units reports (newest finished unit whole):
  tf4                tfidf/tfidf                  (per-target vectorizer, solver and tuning)
  shared, one C      tfidf_shared/tfidf_shared_c  (one vectorizer, one C, logistic regression)
  shared, C/target   tfidf_shared/tfidf_per_target_c
Per (corpus, target), every pair of designs gets McNemar (model_significance.mcnemar_test: exact
binomial below EXACT_BELOW discordant pairs, else chi-square with continuity correction) and the
macro-F1 bootstrap (model_bootstrap.bootstrap_macro_f1, N_BOOT rounds, BOOT_SEED), each
Holm-corrected within its (corpus, target) family, as model_significance.compare_all and
model_bootstrap.compare_macro_f1 do. Also the four scores per design and target
(model_runs.macro_scores).

Arm "char": the pre-registered comparisons of the character n-gram TF-IDF arm
(src/hpo/tfidf_arms.py). The arm joins the declared Holm family of the paired
comparisons (every pair of the declared phase-four designs: TF-IDF, the three shared encoders,
the XLM-R and ByT5 specialists) by the rule fixed in the arm's plan before its data: the family
becomes every pair of the declared designs plus this one. Per (corpus, target):
  * macro-F1: model_bootstrap.compare_macro_f1 over family_all_pairs(declared + arm), the
    two-level paired bootstrap, Holm within the target;
  * accuracy: model_significance.mcnemar_per_index over the same designs, Holm within each
    replicate index and target (a design fitted once enters every index with its one copy).
The rows involving the arm are the result; the read-out also gives every earlier pair's Holm p
in the enlarged family beside its p in the declared family, so a change of any earlier claim is
visible. The copies are model_cells.with_unit_copies / indexed_copies.

Usage:
    python -m src.evaluation.model_arm_compare [--arm shared|char] [--md <file>.md]
        [--n-boot 10000] [--corpus multi_lang|linux_bugs]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import polars as pl

from src.config.model import heads_for_corpus
from src.evaluation.model_bootstrap import (
    bootstrap_macro_f1,
    collect_copies,
    compare_macro_f1,
    family_all_pairs,
)
from src.evaluation.model_cells import N_BOOT, indexed_copies, with_unit_copies
from src.evaluation.model_predictions import _assert_aligned, _fetch_predictions
from src.evaluation.model_raw_test import TFIDF_CHAR_FAMILY, TFIDF_PER_TARGET_C, TFIDF_SHARED_C
from src.evaluation.model_runs import (
    EvalRun,
    experiment_ids,
    fetch_eval_runs,
    macro_scores,
    md_table,
    p_text,
    select_units,
    signed,
)
from src.evaluation.model_significance import mcnemar_per_index, mcnemar_test
from src.evaluation.stats_utils import holm_correct
from src.schema.display_names import ALPHA, STAGE_LABELS
from src.schema.mlflow_naming import (
    ARCH_TFIDF_CHAR,
    ARCH_TFIDF_SHARED,
    PREDICTIONS_LOGGED_TAG,
    TFIDF_CHAR_EXPERIMENT,
    TFIDF_SHARED_EXPERIMENT,
)
from src.tracking import mlflow_db
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY, EXPERIMENT_TFIDF

ARMS = ("shared", "char")
CORPORA = ("multi_lang", "linux_bugs")
# Decimals of a signed difference in each arm's read-out.
_DIFF_PLACES = {"shared": 3, "char": 2}

Design = Tuple[str, str]
TF4: Design = ("tfidf", "tfidf")
SHARED_C: Design = (ARCH_TFIDF_SHARED, TFIDF_SHARED_C)
PER_TARGET_C: Design = (ARCH_TFIDF_SHARED, TFIDF_PER_TARGET_C)
DESIGNS: Tuple[Design, ...] = (TF4, SHARED_C, PER_TARGET_C)
LABELS: Dict[Design, str] = {
    TF4: "tf4 (per target)",
    SHARED_C: STAGE_LABELS["tf4_shared_c"],
    PER_TARGET_C: STAGE_LABELS["tf4_per_target_c"],
}
PAIRS: Tuple[Tuple[Design, Design], ...] = ((SHARED_C, TF4), (PER_TARGET_C, TF4), (SHARED_C, PER_TARGET_C))

CHAR: Design = (ARCH_TFIDF_CHAR, TFIDF_CHAR_FAMILY)
# the declared phase-four design set of the paired comparisons (fixed before the arm's data)
DECLARED: Tuple[Design, ...] = (
    TF4,
    ("shared", "xlmr"),
    ("shared", "mbert"),
    ("shared", "byt5"),
    ("independent", "xlmr"),
    ("independent", "byt5"),
)


def label(design: Design) -> str:
    """A design's display label: LABELS for the shared arm's designs, else 'arch/family' as
    model_bootstrap.compare_macro_f1 names it."""
    return LABELS.get(design, "/".join(design))


# ---------------------------------------------------------------------------
# Arm "shared": three designs against tf4
# ---------------------------------------------------------------------------


def unit_predictions(client, runs: Sequence[EvalRun], corpus: str) -> Dict[Design, dict]:
    """{design: {head: predictions}} merged over each design's reported unit (tf4 and the arm
    log one artifact per head on their promote__<head> children; newest run wins a head)."""
    out: Dict[Design, dict] = {}
    for key, unit in select_units(runs, corpus).items():
        if key not in DESIGNS:
            continue
        merged: dict = {}
        for run in sorted(unit, key=lambda r: r.start_time, reverse=True):
            if run.tags.get(PREDICTIONS_LOGGED_TAG) == "true":
                for head, pred in _fetch_predictions(client, run.run_id).items():
                    merged.setdefault(head, pred)
        if merged:
            out[key] = merged
    return out


def compare_corpus(corpus: str, preds: Dict[Design, dict], n_boot: int = N_BOOT) -> pl.DataFrame:
    """One row per (target, pair): the two designs' macro F1 and accuracy, the macro-F1
    difference (A - B) with its 95% bootstrap interval and p, and the McNemar p, both raw and
    Holm-corrected within the target's family of pairs."""
    rows: List[dict] = []
    for head in heads_for_corpus(corpus):
        family: List[dict] = []
        for a, b in PAIRS:
            if a not in preds or b not in preds or head not in preds[a] or head not in preds[b]:
                continue
            pa, pb = preds[a][head], preds[b][head]
            _assert_aligned(
                pa["y_true"], pb["y_true"], f"{corpus} {a} vs {b} [{head}]",
                row_id_a=pa.get("row_id"), row_id_b=pb.get("row_id"),
            )
            boot = bootstrap_macro_f1(pa["y_true"], [pa["y_pred"]], [pb["y_pred"]], n_boot=n_boot)
            mc = mcnemar_test(pa["y_true"], pa["y_pred"], pb["y_pred"])
            sa, sb = macro_scores(pa["y_true"], pa["y_pred"]), macro_scores(pb["y_true"], pb["y_pred"])
            family.append(
                {
                    "corpus": corpus,
                    "head": head,
                    "design_a": LABELS[a],
                    "design_b": LABELS[b],
                    "f1_a": sa["f1"],
                    "f1_b": sb["f1"],
                    "acc_a": sa["accuracy"],
                    "acc_b": sb["accuracy"],
                    "f1_diff": boot["diff"],
                    "ci_low": boot["ci_low"],
                    "ci_high": boot["ci_high"],
                    "p_boot": boot["p_two_sided"],
                    "acc_diff": sa["accuracy"] - sb["accuracy"],
                    "n_discordant": mc["n_discordant"],
                    "mcnemar_exact": mc["exact"],
                    "p_mcnemar": mc["p_value"],
                }
            )
        if family:
            for col in ("p_boot", "p_mcnemar"):
                for row, p in zip(family, holm_correct([r[col] for r in family])):
                    row[f"{col}_holm"] = p
            rows.extend(family)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# Arm "char": the declared Holm family plus the arm
# ---------------------------------------------------------------------------


def bootstrap_rows(copies: dict, corpus: str, n_boot: int = N_BOOT) -> pl.DataFrame:
    """The enlarged family's macro-F1 pairs with, for every pair without the arm, its Holm p in
    the declared family (`p_holm_declared`); declared designs without copies are left out of
    both families (and named in the log by compare_macro_f1's caller)."""
    present = [d for d in DECLARED if d in copies]
    heads = heads_for_corpus(corpus)
    enlarged = compare_macro_f1(
        copies, corpus, heads, n_boot=n_boot, family=family_all_pairs([*present, CHAR])
    )
    declared = compare_macro_f1(
        copies, corpus, heads, n_boot=n_boot, family=family_all_pairs(present)
    )
    keys = ["head", "design_a", "design_b"]
    return enlarged.join(
        declared.select(*keys, pl.col("p_holm").alias("p_holm_declared")), on=keys, how="left"
    ).with_columns(
        ((pl.col("design_a") == label(CHAR)) | (pl.col("design_b") == label(CHAR))).alias(
            "with_char"
        )
    )


def mcnemar_rows(indexed: dict, corpus: str) -> pl.DataFrame:
    """McNemar per replicate index over the declared designs plus the arm (Holm within each
    index and target), the arm's rows only."""
    chosen = {k: v for k, v in indexed.items() if k in (*DECLARED, CHAR)}
    df = mcnemar_per_index(chosen, corpus=corpus, order=[CHAR, *DECLARED])
    if df.is_empty():
        return df
    return df.filter((pl.col("design_a") == label(CHAR)) | (pl.col("design_b") == label(CHAR)))


# ---------------------------------------------------------------------------
# Scores and Markdown
# ---------------------------------------------------------------------------


def score_rows(
    corpus: str, preds: Dict[Design, dict], designs: Sequence[Design] = DESIGNS
) -> pl.DataFrame:
    """Accuracy and macro P/R/F1 per (design, target) of `designs`; `preds` is {design: {head:
    predictions}} (the char arm passes its one copy)."""
    rows = []
    for design in designs:
        for head in heads_for_corpus(corpus):
            p = preds.get(design, {}).get(head)
            if p is not None:
                rows.append({"corpus": corpus, "design": label(design), "head": head,
                             **macro_scores(p["y_true"], p["y_pred"])})
    return pl.DataFrame(rows)


def _scores_table(scores: pl.DataFrame, with_design: bool) -> str:
    """score_rows' frame as a Markdown table, with or without the design column."""
    return md_table(
        ["Corpus", *(["Design"] if with_design else []), "Target", "Accuracy", "Macro P",
         "Macro R", "Macro F1"],
        [
            [r["corpus"], *([r["design"]] if with_design else []), r["head"],
             *(f"{r[m]:.3f}" for m in ("accuracy", "precision", "recall", "f1"))]
            for r in scores.iter_rows(named=True)
        ],
    )


def _shared_sections(pairs: pl.DataFrame) -> List[str]:
    """The shared arm's paired comparisons (`pairs` from compare_corpus)."""
    places = _DIFF_PLACES["shared"]
    return [
        "\n\n## Paired comparisons (A minus B), Holm within each target\n",
        md_table(
            ["Corpus", "Target", "A", "B", "Macro F1 A", "Macro F1 B", "Diff [95% CI]", "p boot (Holm)",
             "Acc diff", "Discordant", "p McNemar (Holm)"],
            [
                [r["corpus"], r["head"], r["design_a"], r["design_b"], f"{r['f1_a']:.3f}", f"{r['f1_b']:.3f}",
                 f"{signed(r['f1_diff'], places)} [{signed(r['ci_low'], places)}, "
                 f"{signed(r['ci_high'], places)}]",
                 p_text(r["p_boot_holm"]), signed(r["acc_diff"], places), str(r["n_discordant"]),
                 p_text(r["p_mcnemar_holm"])]
                for r in pairs.iter_rows(named=True)
            ],
        ),
    ]


def _char_sections(boot: pl.DataFrame, mc: pl.DataFrame) -> List[str]:
    """The char arm's macro-F1 pairs (oriented arm minus other), its McNemar rows and the
    earlier pairs whose Holm p changes in the enlarged family."""
    places = _DIFF_PLACES["char"]
    rows: List[List[str]] = []
    for r in boot.filter(pl.col("with_char")).iter_rows(named=True):
        sign = 1 if r["design_a"] == label(CHAR) else -1
        other = r["design_b"] if sign == 1 else r["design_a"]
        lo, hi = sorted((sign * r["ci_low"], sign * r["ci_high"]))
        rows.append(
            [r["corpus"], r["head"], other, signed(sign * r["diff"], places),
             f"[{signed(lo, places)}, {signed(hi, places)}]", p_text(r["p_holm"])]
        )
    parts = [
        "\n\n## Macro-F1, character TF-IDF minus each design"
        " (paired bootstrap, Holm in the enlarged family)\n",
        md_table(["Corpus", "Target", "Other design", "Difference", "95% interval", "p (Holm)"], rows),
    ]
    if not mc.is_empty():
        parts.append("\n\n## Accuracy (McNemar per replicate index, Holm within index and target)\n")
        parts.append(
            md_table(
                ["Corpus", "Target", "Replicate", "A", "B", "Discordant", "p (Holm)"],
                [
                    [r["corpus"], r["head"], str(r["replicate"] or "-"), r["design_a"],
                     r["design_b"], str(r.get("n_discordant", "-")), p_text(r["p_holm"])]
                    for r in mc.iter_rows(named=True)
                ],
            )
        )
    changed = boot.filter(
        ~pl.col("with_char") & ((pl.col("p_holm") < ALPHA) != (pl.col("p_holm_declared") < ALPHA))
    )
    parts.append("\n\n## Earlier pairs whose significance changes in the enlarged family\n")
    parts.append(
        md_table(
            ["Corpus", "Target", "A", "B", "p (Holm, declared)", "p (Holm, enlarged)"],
            [
                [r["corpus"], r["head"], r["design_a"], r["design_b"],
                 p_text(r["p_holm_declared"]), p_text(r["p_holm"])]
                for r in changed.iter_rows(named=True)
            ],
        )
        if changed.height
        else "None."
    )
    return parts


def markdown(
    arm: str, scores: pl.DataFrame, pairs: pl.DataFrame, mc: Optional[pl.DataFrame] = None
) -> str:
    """The arm's read-out as Markdown tables: its test scores (`scores`, score_rows' columns),
    then for "shared" the paired comparisons (`pairs` from compare_corpus) and for "char" the
    bootstrap pairs (`pairs` from bootstrap_rows) and McNemar rows (`mc` from mcnemar_rows)."""
    if arm == "shared":
        parts = ["## Test scores per design and target\n", _scores_table(scores, True)]
        parts += _shared_sections(pairs)
    else:
        parts = ["## Character n-gram TF-IDF: test scores\n", _scores_table(scores, False)]
        parts += _char_sections(pairs, mc if mc is not None else pl.DataFrame())
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Runs and CLI
# ---------------------------------------------------------------------------


def _run_shared(
    client, corpora: Sequence[str], n_boot: int
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    runs = fetch_eval_runs(client, experiment_ids(client, (EXPERIMENT_TFIDF, TFIDF_SHARED_EXPERIMENT)))
    scores, pairs = [], []
    for corpus in corpora:
        preds = unit_predictions(client, runs, corpus)
        scores.append(score_rows(corpus, preds))
        pairs.append(compare_corpus(corpus, preds, n_boot=n_boot))
    return (
        pl.concat([s for s in scores if s.height]),
        pl.concat([p for p in pairs if p.height]),
        pl.DataFrame(),
    )


def _run_char(
    client, corpora: Sequence[str], n_boot: int
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    ids = experiment_ids(client, sorted({*EXPERIMENT_BY_FAMILY.values(), TFIDF_CHAR_EXPERIMENT}))
    runs = [r for r in fetch_eval_runs(client, ids) if not r.is_voting]
    reps = fetch_eval_runs(client, ids, replicates=True)
    scores, boots, mcs = [], [], []
    for corpus in corpora:
        copies = with_unit_copies(client, collect_copies(client, ids, corpus), runs, reps, corpus)
        if CHAR not in copies:
            raise LookupError(
                f"{corpus}: no tfidf_char test predictions; run the arm's score step first"
            )
        scores.append(score_rows(corpus, {CHAR: copies[CHAR][0]}, designs=(CHAR,)))
        boots.append(bootstrap_rows(copies, corpus, n_boot=n_boot))
        mcs.append(mcnemar_rows(indexed_copies(client, runs, reps, corpus), corpus))
    return (
        pl.concat(scores),
        pl.concat(boots, how="diagonal_relaxed"),
        (
            pl.concat([m for m in mcs if m.height], how="diagonal_relaxed")
            if any(m.height for m in mcs)
            else pl.DataFrame()
        ),
    )


def run(
    client, arm: str = "shared", corpora: Sequence[str] = CORPORA, n_boot: int = N_BOOT
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """(scores, pairs, McNemar rows) of `arm` over `corpora`, read through `client` (an
    MlflowClient, read-only). "shared" reads tf4 and the shared arm's experiment (its McNemar
    is in the pairs, so the third frame is empty); "char" reads the phase-four experiments and
    the arm's experiment (pairs = bootstrap_rows)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return (_run_shared if arm == "shared" else _run_char)(client, corpora, n_boot)


def build_parser() -> argparse.ArgumentParser:
    """CLI: --arm (default shared), --md (markdown output), --n-boot, --corpus (default both)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--arm", choices=list(ARMS), default="shared")
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument(
        "--corpus", choices=list(CORPORA), default=None, help="one corpus (default both)"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry: print the frames and, with --md, write markdown() to that file."""
    args = build_parser().parse_args(argv)
    corpora = (args.corpus,) if args.corpus else CORPORA
    scores, pairs, mc = run(mlflow_db.get_mlflow_client(), args.arm, corpora, args.n_boot)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=4, tbl_width_chars=250):
        print(scores)
        print(pairs)
        if args.arm == "char":
            print(mc)
    if args.md is not None:
        args.md.write_text(markdown(args.arm, scores, pairs, mc), encoding="utf-8")
        print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
