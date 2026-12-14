"""Tests for src/evaluation/model_arm_compare.py. Arm "shared": the per-target pairs against tf4,
Holm within each target, and the Markdown rendering (true minus signs, no unrelated hyphens).
Arm "char": the character n-gram arm joins the declared Holm family as every pair of the
declared designs plus itself, its rows are flagged, every earlier pair carries its
declared-family p beside the enlarged one, and the markdown orients the arm's differences as arm
minus other."""

from __future__ import annotations

import numpy as np
import polars as pl

from src.config.model import heads_for_corpus
from src.evaluation import model_arm_compare as cmp
from tests.conftest import checked

CORPUS = "multi_lang"


def _preds(seed: int, noise: float) -> dict:
    rng = np.random.default_rng(seed)
    y = np.arange(300) % 3
    out = {}
    for head in heads_for_corpus(CORPUS):
        pred = y.copy()
        flip = rng.random(300) < noise
        pred[flip] = (pred[flip] + 1) % 3
        out[head] = {"y_true": y, "y_pred": pred, "row_id": np.arange(300)}
    return out


def test_compare_corpus_pairs_and_holm():
    violations: list[str] = []
    preds = {cmp.TF4: _preds(0, 0.10), cmp.SHARED_C: _preds(1, 0.30), cmp.PER_TARGET_C: _preds(2, 0.11)}
    df = cmp.compare_corpus(CORPUS, preds, n_boot=500)
    n_heads = len(heads_for_corpus(CORPUS))
    with checked(violations, "three_pairs_per_target"):
        if df.height != 3 * n_heads:
            violations.append(f"three_pairs_per_target: expected {3 * n_heads} rows, got {df.height}")
    with checked(violations, "holm_not_below_raw"):
        if (df["p_mcnemar_holm"] < df["p_mcnemar"]).any() or (df["p_boot_holm"] < df["p_boot"]).any():
            violations.append("holm_not_below_raw: a Holm p can never be below its raw p")
    with checked(violations, "direction"):
        row = df.filter((df["design_a"] == cmp.LABELS[cmp.SHARED_C]) & (df["design_b"] == cmp.LABELS[cmp.TF4])).row(0, named=True)
        if not (row["f1_diff"] < 0 and row["ci_high"] < 0 and row["p_mcnemar_holm"] < 0.05):
            violations.append(f"direction: a clearly worse A must give a negative, significant difference, got {row}")
    with checked(violations, "missing_design_skipped"):
        partial = cmp.compare_corpus(CORPUS, {cmp.TF4: preds[cmp.TF4], cmp.SHARED_C: preds[cmp.SHARED_C]}, n_boot=200)
        if partial.height != n_heads:
            violations.append(f"missing_design_skipped: only the available pair per target, got {partial.height}")
    with checked(violations, "markdown_minus_signs"):
        md = cmp.markdown("shared", cmp.score_rows(CORPUS, preds), df)
        if "−" not in md or "|---|" not in md:
            violations.append("markdown_minus_signs: negative numbers need a true minus sign and the table rule must stay")
    if violations:
        raise AssertionError(
            f"Validation def compare_corpus failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def _copies(n: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)

    def pred(acc: float) -> dict:
        p = np.where(rng.random(n) < acc, y, rng.integers(0, 3, n))
        return {"type": {"y_true": y, "y_pred": p, "row_id": np.arange(n)}}

    accs = dict(zip(cmp.DECLARED, (0.85, 0.80, 0.78, 0.70, 0.79, 0.69)))
    copies = {
        d: [pred(a)] if d[0] == "tfidf" else [pred(a), pred(a), pred(a)] for d, a in accs.items()
    }
    copies[cmp.CHAR] = [pred(0.97)]
    return copies


def test_char_joins_the_declared_family():
    """Seven designs give 21 pairs per target; the arm's six are flagged; an earlier pair's Holm p
    in the enlarged family is never below its declared-family p."""
    violations: list[str] = []
    rows = cmp.bootstrap_rows(_copies(), "multi_lang", n_boot=200)
    with checked(violations, "family_size"):
        if rows.height != 21 or rows["with_char"].sum() != 6:
            violations.append(
                f"family_size: {rows.height} pairs, {rows['with_char'].sum()} with the arm"
            )
    with checked(violations, "declared_p_beside"):
        earlier = rows.filter(~pl.col("with_char"))
        if (
            earlier["p_holm_declared"].null_count()
            or (earlier["p_holm"] < earlier["p_holm_declared"] - 1e-12).any()
        ):
            violations.append(
                "declared_p_beside: the enlarged family may only raise an earlier pair's Holm p"
            )
    with checked(violations, "markdown_orientation"):
        md = cmp.markdown("char", pl.DataFrame(), rows, pl.DataFrame())
        line = next(line for line in md.splitlines() if "| tfidf/tfidf |" in line)
        if "−" in line.split("|")[4]:
            violations.append(
                f"markdown_orientation: arm better than tf4 by construction, got {line}"
            )
    with checked(violations, "char_scores_without_design_column"):
        scores = cmp.score_rows("multi_lang", {cmp.CHAR: _copies()[cmp.CHAR][0]}, designs=(cmp.CHAR,))
        header = cmp.markdown("char", scores, rows, pl.DataFrame()).splitlines()[2]
        if "Design" in header or scores.height != 1:
            violations.append(f"char_scores_without_design_column: got {header!r}, {scores.height} rows")
    if violations:
        raise AssertionError(
            f"Validation def bootstrap_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_run_rejects_an_unknown_arm():
    violations: list[str] = []
    with checked(violations, "unknown_arm_raises"):
        try:
            cmp.run(None, arm="word")
        except ValueError:
            pass
        else:
            violations.append("unknown_arm_raises: an arm outside ARMS must raise ValueError")
    if violations:
        raise AssertionError(
            f"Validation def run failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
