"""findings_breakdowns.py on synthetic copies: per-class scores and the pooled confusion, the
language rows (by label, by detection, with a language mix) and the per-class rows within each
language."""

import numpy as np
import pytest

from src.evaluation import findings_breakdowns as fd
from tests.conftest import checked


def _two_copies() -> dict:
    """One helpdesk design with two seed copies on six tickets; class 2 is never predicted."""
    y = np.array([0, 0, 1, 1, 2, 2])
    first = {"y_true": y, "y_pred": np.array([0, 1, 1, 1, 0, 1]), "row_id": np.arange(6)}
    second = {"y_true": y, "y_pred": np.array([0, 0, 1, 0, 1, 1]), "row_id": np.arange(6)}
    return {("shared", "xlmr"): [{"type": first}, {"type": second}]}


def test_error_rows_average_the_copies_and_pool_the_confusion():
    violations: list[str] = []
    names = {"type": {0: "Change", 1: "Incident", 2: "Problem"}}
    per_class, confusion = fd.error_rows(_two_copies(), "multi_lang", names)
    by_class = {r["class"]: r for r in per_class if r["head"] == "type"}

    with checked(violations, "recall_is_the_mean_over_copies"):
        got = by_class["Change"]["recall"]
        if got != pytest.approx(0.75):
            violations.append(f"recall_is_the_mean_over_copies: Change recall is 1/2 and 2/2, mean 0.75, got {got}")

    with checked(violations, "never_predicted_class_has_zero_predictions"):
        got = (by_class["Problem"]["predicted"], by_class["Problem"]["f1"], by_class["Problem"]["support"])
        if got != (0.0, 0.0, 2):
            violations.append(f"never_predicted_class_has_zero_predictions: (predicted, f1, support) got {got}")

    with checked(violations, "confusion_pooled_over_copies"):
        cell = next(r for r in confusion if r["true"] == "Problem" and r["pred"] == "Incident")
        total = sum(r["count"] for r in confusion)
        if (cell["count"], total) != (3, 12):
            violations.append(f"confusion_pooled_over_copies: (Problem -> Incident, all) got {(cell['count'], total)}, expected (3, 12)")

    if violations:
        raise AssertionError(
            f"Validation def error_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_language_rows_by_label_and_by_detection(monkeypatch):
    import polars as pl  # pylint: disable=import-outside-toplevel

    violations: list[str] = []
    detected = pl.DataFrame({
        "row_id": list(range(6)),
        "label_language": ["en", "en", "de", "de", "de", "en"],
        "detected_language": ["en", "en", "en", "de", "de", "en"],
    })
    # Invented shares: two covered languages and one the test rows lack (pt), summing to 2.
    monkeypatch.setenv(fd.LANGUAGE_MIX_ENV, "de=0.6, en=1.0, pt=0.4")
    mix = fd.language_mix()
    rows = fd.language_rows(_two_copies(), "multi_lang", detected, n_boot=200, mix=mix)
    groups = {(r["basis"], r["group"]): r for r in rows if r["head"] == "type"}

    with checked(violations, "language_mix_is_normalised"):
        if mix != pytest.approx({"de": 0.3, "en": 0.5, "pt": 0.2}):
            violations.append(f"language_mix_is_normalised: got {mix}, expected de .3, en .5, pt .2")

    with checked(violations, "partner_mix_reweights_the_covered_languages"):
        det = detected.sort("row_id")["detected_language"].to_numpy()
        covered = {g: s for g, s in mix.items() if (det == g).any()}
        per_copy = [
            sum(s / sum(covered.values()) * np.mean((c["type"]["y_pred"] == c["type"]["y_true"])[det == g])
                for g, s in covered.items())
            for c in _two_copies()[("shared", "xlmr")]
        ]
        mix = groups[("partner_mix", fd.PARTNER_MIX_GROUP)]
        if mix["accuracy"] != pytest.approx(np.mean(per_copy)) or mix["partner_share"] != pytest.approx(sum(covered.values())):
            violations.append(
                f"partner_mix_reweights_the_covered_languages: (accuracy, covered share) got "
                f"{(mix['accuracy'], mix['partner_share'])}, expected {(np.mean(per_copy), sum(covered.values()))}"
            )

    with checked(violations, "detected_intervals_hold_the_estimate"):
        bad = [g for (b, g), r in groups.items() if b != "label" and r["accuracy"] is not None
               and not r["acc_low"] <= r["accuracy"] <= r["acc_high"]]
        if bad:
            violations.append(f"detected_intervals_hold_the_estimate: accuracy outside its interval for {bad}")

    with checked(violations, "label_basis_has_only_languages"):
        extra = [g for b, g in groups if b == "label" and g.startswith("labelled")]
        if extra:
            violations.append(f"label_basis_has_only_languages: the label view must not carry {extra}")

    with checked(violations, "counts_follow_the_basis"):
        got = (groups[("label", "de")]["n"], groups[("detected", "de")]["n"], groups[("detected", "labelled de, detected en")]["n"])
        if got != (3, 2, 1):
            violations.append(f"counts_follow_the_basis: (label de, detected de, mislabelled) got {got}, expected (3, 2, 1)")

    with checked(violations, "no_mix_rows_without_a_mix"):
        # the variable is still set: without a mix argument it must not be read
        unset = fd.language_rows(_two_copies(), "multi_lang", detected, n_boot=50)
        mixed = [r for r in unset if r["basis"] == "partner_mix"]
        shared = [r["group"] for r in unset if r["partner_share"] is not None]
        if mixed or shared:
            violations.append(f"no_mix_rows_without_a_mix: {len(mixed)} mix rows, shares on {shared}")

    with checked(violations, "malformed_mix_fails"):
        for bad in ("de=0.5,fr", "de=abc", "de=0.5,de=0.5", "de=-1"):
            monkeypatch.setenv(fd.LANGUAGE_MIX_ENV, bad)
            try:
                fd.language_mix()
            except ValueError as err:
                if fd.LANGUAGE_MIX_ENV not in str(err):
                    violations.append(f"malformed_mix_fails: {bad!r} message does not name the variable: {err}")
            else:
                violations.append(f"malformed_mix_fails: {bad!r} was accepted")

    if violations:
        raise AssertionError(
            f"Validation def language_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_class_language_rows_score_each_language_alone():
    import polars as pl  # pylint: disable=import-outside-toplevel
    from src.evaluation.model_class_scores import per_class_scores  # pylint: disable=import-outside-toplevel

    violations: list[str] = []
    detected = pl.DataFrame({
        "row_id": list(range(6)),
        "label_language": ["en", "en", "de", "de", "de", "en"],
        "detected_language": ["en", "en", "en", "de", "de", "en"],
    })
    copies = _two_copies()
    rows, confusion = fd.class_language_rows(copies, "multi_lang", {}, detected)
    label_rows, _ = fd.class_language_rows(copies, "multi_lang", {}, detected, basis="label")
    here = [r for r in rows if r["head"] == "type" and r["family"] == "xlmr"]

    with checked(violations, "label_basis_groups_by_the_label"):
        got = {r["language"]: r["n"] for r in label_rows}
        if got != {"en": 3, "de": 3} or any(r["basis"] != "label" for r in label_rows):
            violations.append(f"label_basis_groups_by_the_label: (language: n) got {got}, expected en 3, de 3")

    with checked(violations, "confusion_is_pooled_within_the_language"):
        det_rows = detected.sort("row_id")["detected_language"].to_numpy()
        german = det_rows == "de"
        want = sum(int(np.sum((np.asarray(c["type"]["y_true"])[german] == 2) & (np.asarray(c["type"]["y_pred"])[german] == 1)))
                   for c in copies[("shared", "xlmr")])
        cell = next(r for r in confusion if r["language"] == "de" and r["true"] == "2" and r["pred"] == "1")
        total = sum(r["count"] for r in confusion if r["language"] == "de")
        if (cell["count"], total) != (want, 2 * int(german.sum())):
            violations.append(f"confusion_is_pooled_within_the_language: (2 -> 1, all) got {(cell['count'], total)}, "
                              f"expected {(want, 2 * int(german.sum()))}")

    with checked(violations, "only_corpus_languages"):
        got = sorted({r["language"] for r in rows})
        if not set(got) <= {"en", "de", "es", "fr", "pt"} or "de" not in got:
            violations.append(f"only_corpus_languages: got {got}")

    with checked(violations, "german_rows_equal_scores_on_the_german_tickets"):
        det = detected.sort("row_id")["detected_language"].to_numpy()
        runs = copies[("shared", "xlmr")]
        labels = sorted({int(v) for c in runs for v in (*c["type"]["y_true"], *c["type"]["y_pred"])})
        scores = [per_class_scores(np.asarray(c["type"]["y_true"])[det[np.asarray(c["type"]["row_id"])] == "de"],
                                   np.asarray(c["type"]["y_pred"])[det[np.asarray(c["type"]["row_id"])] == "de"], labels)
                  for c in runs]
        german = sorted((r for r in here if r["language"] == "de"), key=lambda r: int(r["class"]))
        want = [float(np.mean([s[2][j] for s in scores])) for j in range(len(labels))]
        got = [r["f1"] for r in german]
        if got != pytest.approx(want) or any(r["n"] != int((det == "de").sum()) for r in german):
            violations.append(f"german_rows_equal_scores_on_the_german_tickets: got {got}, expected {want}")

    if violations:
        raise AssertionError(
            f"Validation def class_language_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
