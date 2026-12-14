"""
findings_breakdowns.py: the robustness and error tables of the findings notebook
(eda/findings.py), staged beside findings_phase4.py's phase-four tables from the same seed
copies and with the same two-level bootstrap (model_cells, model_significance,
model_class_scores). Nothing is re-derived.

    stage_breakdowns(out_dir)   raw against cleaned text, languages (by label and by detection,
                                with an optional language mix), per-class scores and confusion
                                counts, also within each language; see that function

Read-only: run search and artifact download (the predictions under docs/artifacts).
Run through scripts/precompute_hpo_cache.py: `--only findings`.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl

from src.evaluation.findings_phase4 import (
    _family_experiment_ids,
    _phase4_client,
    _write,
    _write_source,
    cell_rows,
    stage_of_arch,
)
from src.evaluation.model_cells import (
    BOOT_SEED,
    CORPUS_HEADS,
    N_BOOT,
    available_predictions,
    load_phase4_inputs,
    with_unit_copies,
)
from src.evaluation.model_runs import fetch_eval_runs

# ---------------------------------------------------------------------------
# Robustness and errors: raw against cleaned text, languages, per class
# ---------------------------------------------------------------------------

# A confusion matrix is staged for targets with at most this many classes; the bug-report
# second level (73 classes) and pair (83) get their per-class scores only, as Appendix F.2.
MAX_CONFUSION_CLASSES = 20


def _class_names(corpus: str) -> dict[str, dict[int, str]]:
    # pylint: disable=import-outside-toplevel
    from src.config.model import CORPUS_HEAD_MAP
    from utils.logging_setup import load_all_vocabs
    from utils.paths import CLEANED_DATA

    vocabs = load_all_vocabs(CLEANED_DATA / corpus)
    return {head: vocabs.get(CORPUS_HEAD_MAP[head], {}) for head in CORPUS_HEADS[corpus]}


def error_rows(copies: dict, corpus: str, names: dict[str, dict[int, str]]) -> tuple[list[dict], list[dict]]:
    """(per-class scores, confusion counts) of every design and target from its seed copies'
    test predictions: precision, recall and F1 per class as the mean over the copies
    (model_class_scores.per_class_scores), and the confusion counts pooled over the copies for targets
    with at most MAX_CONFUSION_CLASSES classes."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_class_scores import confusion_counts, per_class_scores

    per_class, confusion = [], []
    for (arch, family), runs in copies.items():
        stage = stage_of_arch(arch)
        for head in CORPUS_HEADS[corpus]:
            preds = [(np.asarray(c[head]["y_true"]), np.asarray(c[head]["y_pred"])) for c in runs if head in c]
            if not preds:
                continue
            head_names = names.get(head, {})
            labels = sorted(head_names) or sorted({int(v) for y, p in preds for v in (*y, *p)})
            scores = [per_class_scores(y, p, labels) for y, p in preds]
            base = {"corpus": corpus, "head": head, "family": family, "stage": stage, "n_copies": len(preds)}
            per_class += [
                {
                    **base,
                    "class": head_names.get(c, str(c)),
                    "precision": float(np.mean([s[0][i] for s in scores])),
                    "recall": float(np.mean([s[1][i] for s in scores])),
                    "f1": float(np.mean([s[2][i] for s in scores])),
                    "support": int(scores[0][3][i]),
                    # Predictions of the class, mean over the copies: 0 means never predicted,
                    # which precision 0 alone cannot tell from always wrong.
                    "predicted": float(np.mean([np.sum(p == c) for _, p in preds])),
                }
                for i, c in enumerate(labels)
            ]
            if len(labels) <= MAX_CONFUSION_CLASSES:
                counts = np.sum([confusion_counts(y, p, labels) for y, p in preds], axis=0)
                confusion += [
                    {**base, "true": head_names.get(t, str(t)), "pred": head_names.get(q, str(q)), "count": int(counts[i, j])}
                    for i, t in enumerate(labels)
                    for j, q in enumerate(labels)
                ]
    return per_class, confusion


def class_language_rows(
    copies: dict, corpus: str, names: dict[str, dict[int, str]], detected: pl.DataFrame, basis: str = "detected",
) -> tuple[list[dict], list[dict]]:
    """(per-class scores, confusion counts) of every design and target within each language, as
    error_rows computes them on the whole split: per class the mean over the seed copies, the
    support and the language's ticket count from the first copy; the confusion counts pooled over
    the copies for targets with at most MAX_CONFUSION_CLASSES classes. `basis` "detected" groups
    the tickets by the language detected from the text, "label" by the corpus's language label
    (model_class_scores.language_groups, the corpus languages only). Descriptive: no interval.
    `detected` as language_rows."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_class_scores import LANGUAGES, confusion_counts, language_groups, per_class_scores

    if basis == "label":
        detected = detected.with_columns(pl.col("label_language").alias("detected_language"))
    codes = {code for code, _ in LANGUAGES}
    out, confusion = [], []
    for (arch, family), runs in copies.items():
        for head in CORPUS_HEADS[corpus]:
            preds = [c[head] for c in runs if head in c and "row_id" in c[head]]
            if not preds:
                continue
            head_names = names.get(head, {})
            labels = sorted(head_names) or sorted({int(v) for p in preds for v in (*p["y_true"], *p["y_pred"])})
            groups = [language_groups(np.asarray(p["row_id"]), detected) for p in preds]
            base = {"corpus": corpus, "head": head, "family": family, "stage": stage_of_arch(arch),
                    "n_copies": len(preds), "basis": basis}
            for i, (language, first_mask) in enumerate(groups[0]):
                if language not in codes or not first_mask.any():
                    continue
                subsets = [(np.asarray(p["y_true"])[g[i][1]], np.asarray(p["y_pred"])[g[i][1]]) for p, g in zip(preds, groups)]
                scores = [per_class_scores(y, yp, labels) for y, yp in subsets]
                here = {**base, "language": language, "n": int(first_mask.sum())}
                out += [
                    {
                        **here,
                        "class": head_names.get(c, str(c)),
                        "precision": float(np.mean([s[0][j] for s in scores])),
                        "recall": float(np.mean([s[1][j] for s in scores])),
                        "f1": float(np.mean([s[2][j] for s in scores])),
                        "support": int(scores[0][3][j]),
                    }
                    for j, c in enumerate(labels)
                ]
                if len(labels) <= MAX_CONFUSION_CLASSES:
                    counts = np.sum([confusion_counts(y, yp, labels) for y, yp in subsets], axis=0)
                    confusion += [
                        {**here, "true": head_names.get(t, str(t)), "pred": head_names.get(q, str(q)), "count": int(counts[a, b])}
                        for a, t in enumerate(labels)
                        for b, q in enumerate(labels)
                    ]
    return out, confusion


# A language mix supplied at staging time ("de=0.5,fr=0.3,..."), normalised to sum to one.
# The mix reading re-weights the per-language accuracy of the test tickets to these shares,
# over the languages the test split contains, renormalised; the share of the languages it
# lacks is not covered. Unset or empty: no mix rows are staged.
LANGUAGE_MIX_ENV = "ITSM_LANGUAGE_MIX"
PARTNER_MIX_GROUP = "partner mix"  # the staged group name of the mix row


def language_mix() -> dict[str, float]:
    """The language mix from LANGUAGE_MIX_ENV as {code: share}, shares normalised to sum to
    one; empty when unset or empty. Raises ValueError on a malformed value (an entry without
    "=", a share that is not a positive number, a repeated code)."""
    raw = os.environ.get(LANGUAGE_MIX_ENV, "").strip()
    mix: dict[str, float] = {}
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        code, sep, share = (part.strip() for part in entry.partition("="))
        try:
            value = float(share)
        except ValueError:
            value = float("nan")
        if not sep or not code or not value > 0 or code in mix:
            raise ValueError(
                f"{LANGUAGE_MIX_ENV}: malformed entry {entry!r}; expected comma-separated code=share "
                "pairs with positive shares and no repeated code, e.g. 'de=0.5,fr=0.5'"
            )
        mix[code] = value
    total = sum(mix.values())
    return {code: share / total for code, share in mix.items()}


def _group_draws(preds: list[dict], masks: list[np.ndarray], n_boot: int, seed: int) -> dict[str, np.ndarray]:
    """Per seed copy, the full-group accuracy and macro-F1 of one language group and their
    bootstrap draws over the group's tickets (model_bootstrap.bootstrap_rounds, one copy at a
    time): {"acc", "f1"} of shape (copies,), {"acc_draws", "f1_draws"} of shape (copies, n_boot)."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_bootstrap import bootstrap_rounds

    out: dict[str, list] = {"acc": [], "f1": [], "acc_draws": [], "f1_draws": []}
    for p, mask in zip(preds, masks):
        y, yp = np.asarray(p["y_true"])[mask], np.asarray(p["y_pred"])[mask]
        rounds = bootstrap_rounds(y, [[yp]], n_boot=n_boot, seed=seed, accuracy=True)
        out["acc"].append(float(np.mean(y == yp)))
        out["f1"].append(float(rounds.full_f1[0][0]))
        out["acc_draws"].append(rounds.accuracy)
        out["f1_draws"].append(rounds.f1)
    return {k: np.asarray(v) for k, v in out.items()}


def _interval(draws: np.ndarray, picks: np.ndarray) -> tuple[float, float]:
    """95 % percentile interval of the two-level draws: per round the copy `picks` chose."""
    values = draws[picks, np.arange(draws.shape[1])]
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _detected_rows(preds: list[dict], detected: pl.DataFrame, base: dict, n_boot: int,
                   mix: dict[str, float]) -> list[dict]:
    """The detected-language rows of one design and target with accuracy, both 95 % intervals
    (over the group's tickets and the seed copies), and, when `mix` is not empty, the mix row:
    accuracy re-weighted to `mix` over the covered languages, each round resampling within each
    language and drawing one copy for all of them. A row's partner_share is its share in `mix`
    (null without one); the mix row's is the covered share."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_class_scores import language_groups

    per_copy = [language_groups(np.asarray(p["row_id"]), detected) for p in preds]
    picks = np.random.default_rng(BOOT_SEED).integers(0, len(preds), size=n_boot)
    out, accuracy_draws = [], {}
    for i, (group, mask) in enumerate(per_copy[0]):
        row = {**base, "basis": "detected", "group": group, "n": int(mask.sum()), "f1": None,
               "accuracy": None, "acc_low": None, "acc_high": None, "f1_low": None, "f1_high": None,
               "partner_share": mix.get(group)}
        if mask.any():
            d = _group_draws(preds, [groups[i][1] for groups in per_copy], n_boot, BOOT_SEED + i)
            accuracy_draws[group] = d
            row |= {"f1": float(d["f1"].mean()), "accuracy": float(d["acc"].mean())}
            row["acc_low"], row["acc_high"] = _interval(d["acc_draws"], picks)
            row["f1_low"], row["f1_high"] = _interval(d["f1_draws"], picks)
        out.append(row)
    covered = {g: s for g, s in mix.items() if g in accuracy_draws}
    if covered:
        total = sum(covered.values())
        point = sum(s / total * accuracy_draws[g]["acc"] for g, s in covered.items())
        mixed = sum(s / total * accuracy_draws[g]["acc_draws"] for g, s in covered.items())
        low, high = _interval(mixed, picks)
        out.append({**base, "basis": "partner_mix", "group": PARTNER_MIX_GROUP,
                    "n": sum(r["n"] for r in out if r["group"] in covered), "f1": None,
                    "accuracy": float(point.mean()), "acc_low": low, "acc_high": high,
                    "f1_low": None, "f1_high": None, "partner_share": total})
    return out


def language_rows(
    copies: dict, corpus: str, detected: pl.DataFrame, n_boot: int = N_BOOT, mix: Optional[dict[str, float]] = None
) -> list[dict]:
    """Macro-F1 per language of every design and target, mean over its seed copies, by the
    language label of the corpus (model_class_scores.detected_language_scores with the label in
    place of the detection) and by the detected language, the latter with accuracy, 95 %
    intervals over tickets and copies, and, when a `mix` is given, its mix row (_detected_rows).
    `detected` has row_id, label_language and detected_language for every test row."""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_class_scores import LANGUAGES, detected_language_scores

    mix = mix or {}
    by_label = detected.with_columns(pl.col("label_language").alias("detected_language"))
    languages = {code for code, _ in LANGUAGES}
    out = []
    for (arch, family), runs in copies.items():
        for head in CORPUS_HEADS[corpus]:
            preds = [c[head] for c in runs if head in c and "row_id" in c[head]]
            if not preds:
                continue
            base = {"corpus": corpus, "head": head, "family": family, "stage": stage_of_arch(arch), "n_copies": len(preds)}
            per_copy = [
                detected_language_scores(np.asarray(p["y_true"]), np.asarray(p["y_pred"]), np.asarray(p["row_id"]), by_label)
                for p in preds
            ]
            for i, (group, n, _) in enumerate(per_copy[0]):
                if group not in languages:
                    continue  # the mislabelled-German groups exist only for the detection
                f1s = [s[i][2] for s in per_copy if s[i][2] is not None]
                out.append({**base, "basis": "label", "group": group, "n": n, "f1": float(np.mean(f1s)) if f1s else None,
                            **dict.fromkeys(("accuracy", "acc_low", "acc_high", "f1_low", "f1_high", "partner_share"))})
            out += _detected_rows(preds, detected, base, n_boot, mix)
    return out


def _detected_languages(corpus: str) -> Optional[pl.DataFrame]:
    # pylint: disable-next=import-outside-toplevel
    from utils.paths import CLEANED_DATA

    path = CLEANED_DATA / corpus / "test_detected_language.parquet"
    return pl.read_parquet(path) if path.exists() else None


def stage_breakdowns(
    out_dir: Path, corpora: tuple[str, ...] = tuple(CORPUS_HEADS), n_boot: int = N_BOOT, allow_reduced: bool = False,
    with_language_mix: bool = False,
) -> dict[str, int]:
    """Write the robustness and error tables of every corpus to `out_dir` (`allow_reduced` as in
    stage_phase4); the language mix supplied in LANGUAGE_MIX_ENV is read only with
    `with_language_mix`, since the staged files ship with an export. Returns rows per table:
        raw, raw_copies   raw minus cleaned test score of each design's copies and the paired 95 %
                          interval of that difference (model_cells.raw_cells)
        languages         macro-F1 per language, by label and by detected language (helpdesk); by
                          detection also accuracy with 95 % intervals and, with_language_mix only,
                          the mix row of the supplied language mix
        per_class         precision, recall, F1 and support per class
        confusion         confusion counts pooled over the seed copies (small targets only)
        per_class_language   per_class within each language, by detection and by the corpus label
                             (helpdesk; class_language_rows)
        confusion_language   confusion within each language, both bases (small targets only)"""
    # pylint: disable-next=import-outside-toplevel
    from src.evaluation.model_bootstrap import collect_copies
    from src.evaluation.model_cells import raw_cells  # pylint: disable=import-outside-toplevel

    mix = language_mix() if with_language_mix else {}  # a malformed mix fails before the runs are fetched
    out_dir.mkdir(parents=True, exist_ok=True)
    _evals, raws, fetch = load_phase4_inputs()
    client = _phase4_client()
    ids = _family_experiment_ids(client)
    eval_runs = fetch_eval_runs(client, ids)
    replicates = fetch_eval_runs(client, ids, replicates=True)
    available = available_predictions(client, [*eval_runs, *replicates])

    raw, raw_copies, languages, per_class, confusion, class_languages, confusion_languages = [], [], [], [], [], [], []
    for corpus in corpora:
        summary, copy_rows = cell_rows(raw_cells(raws, corpus, fetch, n_boot=n_boot))
        raw += summary
        raw_copies += copy_rows
        copies = with_unit_copies(
            client, collect_copies(client, ids, corpus, allow_reduced=allow_reduced), eval_runs, replicates, corpus,
            available,
        )
        names = _class_names(corpus)
        classes, counts = error_rows(copies, corpus, names)
        per_class += classes
        confusion += counts
        if (detected := _detected_languages(corpus)) is not None:
            languages += language_rows(copies, corpus, detected, n_boot=n_boot, mix=mix)
            for basis in ("detected", "label"):
                lang_classes, lang_counts = class_language_rows(copies, corpus, names, detected, basis)
                class_languages += lang_classes
                confusion_languages += lang_counts

    counts_out = {
        "raw": _write(raw, out_dir / "raw.parquet"),
        "raw_copies": _write(raw_copies, out_dir / "raw_copies.parquet"),
        "languages": _write(languages, out_dir / "languages.parquet"),
        "per_class": _write(per_class, out_dir / "per_class.parquet"),
        "confusion": _write(confusion, out_dir / "confusion.parquet"),
        "per_class_language": _write(class_languages, out_dir / "per_class_language.parquet"),
        "confusion_language": _write(confusion_languages, out_dir / "confusion_language.parquet"),
    }
    _write_source({"staged_on": date.today().isoformat(), "n_boot": n_boot, "seed": BOOT_SEED, "rows": counts_out},
                  out_dir / "breakdowns_source.json")
    return counts_out

