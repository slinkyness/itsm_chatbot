"""findings_phase4.py on synthetic copies: the non-inferiority margin curve is the thesis test's
own p at the thesis margin (same draws), a cell becomes one summary row and one row per seed
copy, every design maps to its phase-four stage, and the shared TF-IDF arm's cells."""

import numpy as np
import pytest

from src.evaluation import findings_phase4 as fd
from src.evaluation.model_cells import Cell
from src.schema.mlflow_naming import ARCH_PREFIX
from tests.conftest import checked
from tests.src.evaluation.conftest import noisy_labels, phase4_labels


def _copies(y: np.ndarray) -> dict:
    """Shared-encoder designs on one target: ByT5 (two copies, weaker), mBERT and XLM-R (two
    copies each)."""

    def design(seeds, flip):
        return [{"type": {"y_true": y, "y_pred": noisy_labels(y, s, flip)}} for s in seeds]

    return {
        ("shared", "byt5"): design((1, 2), 0.35),
        ("shared", "mbert"): design((3, 4), 0.30),
        ("shared", "xlmr"): design((5, 6), 0.25),
    }


def test_margin_curve_is_the_thesis_p_at_the_thesis_margin(monkeypatch):
    violations: list[str] = []
    monkeypatch.setitem(fd.CORPUS_HEADS, "multi_lang", ("type",))
    rows = fd.noninferiority_rows(_copies(phase4_labels(9)), "multi_lang", n_boot=400)

    with checked(violations, "one_row_per_design_and_target"):
        if [(r["arch"], r["head"]) for r in rows] != [("shared", "type")]:
            violations.append(f"one_row_per_design_and_target: got {[(r['arch'], r['head']) for r in rows]}")

    row = rows[0] if rows else {}
    with checked(violations, "curve_at_thesis_margin_is_p_noninf"):
        at = row["p_at_margin"][row["margin_grid"].index(fd.MARGIN)]
        if at != pytest.approx(row["p_noninf"]):
            violations.append(
                f"curve_at_thesis_margin_is_p_noninf: the curve gives {at} at {fd.MARGIN}, the "
                f"thesis test {row['p_noninf']}"
            )

    with checked(violations, "holm_curve_at_thesis_margin_is_the_thesis_holm_p"):
        at = row["p_holm_at_margin"][row["margin_grid"].index(fd.MARGIN)]
        if at != pytest.approx(row["p_holm"]):
            violations.append(
                f"holm_curve_at_thesis_margin_is_the_thesis_holm_p: the curve gives {at}, the "
                f"thesis test {row['p_holm']}"
            )

    with checked(violations, "a_wider_margin_never_raises_p"):
        curve = row["p_at_margin"]
        if any(b > a for a, b in zip(curve, curve[1:])):
            violations.append(f"a_wider_margin_never_raises_p: the curve rises somewhere, {curve}")

    with checked(violations, "compared_with_the_better_subword_encoder"):
        if row["subword"] != "xlmr":
            violations.append(
                f"compared_with_the_better_subword_encoder: XLM-R has the fewer flips, got {row['subword']}"
            )

    if violations:
        raise AssertionError(
            f"Validation def noninferiority_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_cell_rows_and_stage_names():
    violations: list[str] = []
    cell = Cell("multi_lang", "type", "xlmr", "sh4", "f1", (0.70, 0.71, 0.72), (0.68, 0.74))
    summary, copies = fd.cell_rows({cell.key: cell})

    with checked(violations, "summary_holds_mean_and_interval"):
        got = summary[0]
        if got["mean"] != pytest.approx(0.71) or (got["ci_low"], got["ci_high"]) != (0.68, 0.74):
            violations.append(f"summary_holds_mean_and_interval: got {got}")

    with checked(violations, "one_row_per_seed_copy"):
        if [c["value"] for c in copies] != list(cell.copies):
            violations.append(f"one_row_per_seed_copy: got {[c['value'] for c in copies]}")

    with checked(violations, "every_design_has_a_phase_four_stage"):
        got = {arch: fd.stage_of_arch(arch) for arch in ARCH_PREFIX}
        expected = {arch: f"{prefix}4" for arch, prefix in ARCH_PREFIX.items()}
        if got != expected:
            violations.append(f"every_design_has_a_phase_four_stage: got {got}, expected {expected}")

    if violations:
        raise AssertionError(
            f"Validation def cell_rows failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_pick_context_run_takes_the_validation_best_not_the_newest():
    violations: list[str] = []
    # three scorings of one cell: the validation-best trial was scored first, two others later
    candidates = [
        {"run_id": "first", "start_time": 1, "source_run_id": "t0", "val_f1": 0.5128},
        {"run_id": "second", "start_time": 2, "source_run_id": "t1", "val_f1": 0.4825},
        {"run_id": "newest", "start_time": 3, "source_run_id": "t2", "val_f1": 0.4923},
    ]

    with checked(violations, "validation_best_wins_over_recency"):
        got = fd.pick_context_run(candidates)
        if got is None or got["run_id"] != "first":
            violations.append(f"validation_best_wins_over_recency: got {got}, expected the run of trial t0")

    with checked(violations, "a_run_without_source_or_score_is_not_eligible"):
        unscored = [{"run_id": "x", "start_time": 9, "source_run_id": None, "val_f1": 0.9},
                    {"run_id": "y", "start_time": 8, "source_run_id": "t9", "val_f1": None}]
        got = fd.pick_context_run(unscored + candidates[1:])
        if got is None or got["run_id"] != "newest":
            violations.append(
                f"a_run_without_source_or_score_is_not_eligible: got {got}, expected the best scored run 'newest'"
            )

    with checked(violations, "a_tie_keeps_the_earlier_scoring"):
        tied = [{**candidates[2], "val_f1": 0.5}, {**candidates[0], "val_f1": 0.5}]
        got = fd.pick_context_run(tied)
        if got is None or got["run_id"] != "first":
            violations.append(f"a_tie_keeps_the_earlier_scoring: got {got}")

    with checked(violations, "nothing_eligible_gives_none"):
        if fd.pick_context_run([]) is not None:
            violations.append("nothing_eligible_gives_none: an empty list gave a run")

    if violations:
        raise AssertionError(
            f"Validation def pick_context_run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_shared_tfidf_cells_score_each_variant_as_a_tf4_row(monkeypatch):
    from src.evaluation.model_runs import macro_scores  # pylint: disable=import-outside-toplevel

    violations: list[str] = []
    monkeypatch.setitem(fd.CORPUS_HEADS, "multi_lang", ("type",))
    y = phase4_labels(5)
    preds = {
        (variant_arch, name): {"type": {"y_true": y, "y_pred": noisy_labels(y, seed, 0.2)}}
        for variant_arch, name, seed in (
            ("tfidf", "tfidf", 1), ("tfidf_shared", "tfidf_shared_c", 2), ("tfidf_shared", "tfidf_per_target_c", 3),
        )
    }
    cells = fd.shared_tfidf_cells(preds, "multi_lang", n_boot=300)

    with checked(violations, "only_the_shared_variants_with_their_stages"):
        got = sorted({(c.family, c.stage) for c in cells.values()})
        expected = sorted(("tfidf", s) for s in fd.SHARED_TFIDF_STAGES.values())
        if got != expected:
            violations.append(f"only_the_shared_variants_with_their_stages: got {got}, expected {expected}")

    with checked(violations, "value_is_the_logged_measure"):
        for (_arch, name), stage in ((k, fd.SHARED_TFIDF_STAGES.get(k[1])) for k in preds):
            if stage is None:
                continue
            want = macro_scores(y, preds[(_arch, name)]["type"]["y_pred"])
            for measure in ("f1", "accuracy"):
                cell = cells[("type", "tfidf", stage, measure)]
                if cell.value != pytest.approx(want[measure]):
                    violations.append(f"value_is_the_logged_measure: {stage} {measure} {cell.value} != {want[measure]}")

    with checked(violations, "interval_holds_the_value"):
        outside = [c.key for c in cells.values() if not (c.ci[0] <= c.value <= c.ci[1])]
        if outside:
            violations.append(f"interval_holds_the_value: the interval misses the score for {outside}")

    if violations:
        raise AssertionError(
            f"Validation def shared_tfidf_cells failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
