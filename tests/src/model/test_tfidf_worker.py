"""
Tests for src/model/tfidf_worker.py.

Closes a coverage gap found while cross-checking tests/README_TESTS.md against
the actual test files: the README's `tfidf_worker.py` row pointed at
`_load_prior_phase_results` (never defined in this module: the prior-phase candidates
are `src.hpo.tfidf_hpo.prior_phase_candidates`, tested in
tests/src/hpo/test_tfidf_hpo_main.py) and a test file that never existed. None of this module's actual current functions
(`expand_drop_models`, `parse_fixed_params`, `parse_clip_ranges`,
`load_proposed_bounds`) had a dedicated test file anywhere in the repo.

Covers:
  - expand_drop_models(): known vs. unknown short names, pass-through, warning
  - parse_fixed_params(): key=value parsing, bool/int/float/none coercion
  - parse_clip_ranges(): key=lo,hi parsing, malformed-entry errors
  - load_proposed_bounds(): (stage, corpus) scoping, range_action filtering,
    degenerate-bound skipping
"""

import json

import pytest

from src.model.tfidf_worker import (
    _VALID_SHORT,
    expand_drop_models,
    load_proposed_bounds,
    parse_clip_ranges,
    parse_fixed_params,
)
from tests.conftest import checked

# ── expand_drop_models ───────────────────────────────────────────────────────


def test_expand_drop_models_known_names_pass_through_unchanged():
    assert expand_drop_models(["svm", "cnb"]) == ["svm", "cnb"], (
        "known short names must be returned unchanged, in the order given"
    )


def test_expand_drop_models_every_valid_short_name_accepted(caplog):
    violations: list[str] = []
    for name in _VALID_SHORT:
        with checked(violations, name):
            with caplog.at_level("WARNING"):
                expand_drop_models([name])
            if any(name in r.message for r in caplog.records):
                violations.append(f"{name}: a known short name must not trigger an unknown-name warning")

    if violations:
        raise AssertionError(
            f"Validation def expand_drop_models failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_expand_drop_models_unknown_name_warns_but_still_passes_through(caplog):
    violations: list[str] = []
    with caplog.at_level("WARNING"):
        result = expand_drop_models(["not_a_real_model"])
    with checked(violations, "unrecognized_name_still_returned_not"):
        if not (result == ["not_a_real_model"]):
            violations.append("unrecognized_name_still_returned_not: an unrecognized name must still be returned, not silently dropped — "
                "typos are surfaced via a warning, not a hard failure")
    with checked(violations, "unrecognized_short_name_log_warning"):
        if not (any("not_a_real_model" in r.message for r in caplog.records)):
            violations.append("unrecognized_short_name_log_warning: an unrecognized short name must log a warning naming it")

    if violations:
        raise AssertionError(
            f"Validation def expand_drop_models_unknown_name_warns_but_still_passes_through failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_expand_drop_models_empty_input_returns_empty():
    assert expand_drop_models([]) == [], "no --drop_models entries must return an empty list"


# ── parse_fixed_params ───────────────────────────────────────────────────────


def test_parse_fixed_params_coercion_cases():
    """One function, several independent coercion cases: collected, not
    stopped at the first failure, per the fail-complete convention for a test
    covering more than one case of one callable."""
    violations: list[str] = []

    with checked(violations, "string_value"):
        result = parse_fixed_params(["tfidf__solver=saga"])
        if result != {"tfidf__solver": "saga"}:
            violations.append(f"string_value: expected 'saga' unchanged, got {result!r}")

    with checked(violations, "bool_true"):
        result = parse_fixed_params(["tfidf__sublinear_tf=True"])
        if result["tfidf__sublinear_tf"] is not True:
            violations.append(
                f"bool_true: 'True' must coerce to the bool True, got {result['tfidf__sublinear_tf']!r}"
            )

    with checked(violations, "bool_false"):
        result = parse_fixed_params(["tfidf__sublinear_tf=false"])
        if result["tfidf__sublinear_tf"] is not False:
            violations.append(
                f"bool_false: 'false' must coerce to the bool False (case-insensitive), "
                f"got {result['tfidf__sublinear_tf']!r}"
            )

    with checked(violations, "int_value"):
        result = parse_fixed_params(["tfidf__max_features=5000"])
        if result["tfidf__max_features"] != 5000 or not isinstance(
            result["tfidf__max_features"], int
        ):
            violations.append(
                f"int_value: '5000' must coerce to the int 5000, got {result['tfidf__max_features']!r}"
            )

    with checked(violations, "float_value"):
        result = parse_fixed_params(["tfidf__max_df=0.95"])
        if result["tfidf__max_df"] != pytest.approx(0.95):
            violations.append(
                f"float_value: '0.95' must coerce to the float 0.95, got {result['tfidf__max_df']!r}"
            )

    with checked(violations, "none_value"):
        result = parse_fixed_params(["clf__class_weight=none"])
        if result["clf__class_weight"] is not None:
            violations.append(
                f"none_value: 'none' must coerce to the real None (not the string 'none'), "
                f"got {result['clf__class_weight']!r}"
            )

    with checked(violations, "null_value_case_insensitive"):
        result = parse_fixed_params(["clf__class_weight=NULL"])
        if result["clf__class_weight"] is not None:
            violations.append(
                f"null_value_case_insensitive: 'NULL' must coerce to None, got {result['clf__class_weight']!r}"
            )

    with checked(violations, "multiple_entries_in_one_call"):
        result = parse_fixed_params(["a=1", "b=True", "c=text"])
        expected = {"a": 1, "b": True, "c": "text"}
        if result != expected:
            violations.append(f"multiple_entries_in_one_call: expected {expected!r}, got {result!r}")

    with checked(violations, "empty_input"):
        result = parse_fixed_params([])
        if result != {}:
            violations.append(f"empty_input: expected an empty dict, got {result!r}")

    if violations:
        raise AssertionError(
            f"Validation def parse_fixed_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_parse_fixed_params_missing_equals_raises():
    with pytest.raises(ValueError, match="key=value"):
        parse_fixed_params(["not_a_kv_pair"])


# ── parse_clip_ranges ─────────────────────────────────────────────────────────


def test_parse_clip_ranges_parses_key_lo_hi():
    result = parse_clip_ranges(["tfidf__max_features=10000,200000"])
    assert result == {"tfidf__max_features": (10000.0, 200000.0)}, (
        "key=lo,hi must parse into {key: (lo, hi)} as floats"
    )


def test_parse_clip_ranges_multiple_entries():
    result = parse_clip_ranges(["a=1,2", "b=0.1,0.9"])
    assert result == {"a": (1.0, 2.0), "b": (0.1, 0.9)}, (
        "each key=lo,hi entry must be parsed independently into the result dict"
    )


def test_parse_clip_ranges_missing_equals_raises():
    with pytest.raises(ValueError, match="key=lo,hi"):
        parse_clip_ranges(["no_equals_here"])


def test_parse_clip_ranges_missing_comma_raises():
    with pytest.raises(ValueError, match="key=lo,hi"):
        parse_clip_ranges(["key=onlyonevalue"])


def test_parse_clip_ranges_empty_input_returns_empty():
    assert parse_clip_ranges([]) == {}, "no --clip_ranges entries must return an empty dict"


# ── load_proposed_bounds ──────────────────────────────────────────────────────


def _bounds_row(**overrides) -> dict:
    row = dict(
        stage="tf2",
        corpus="multi_lang",
        head="priority",
        model_name="svm",
        param="clf__C",
        range_action="CLIP",
        proposed_lo=0.1,
        proposed_hi=10.0,
    )
    row.update(overrides)
    return row


def test_load_proposed_bounds_scopes_to_stage_and_corpus(tmp_path):
    path = tmp_path / "bounds.json"
    path.write_text(
        json.dumps(
            [
                _bounds_row(stage="tf2", corpus="multi_lang"),
                _bounds_row(stage="tf3", corpus="multi_lang", param="clf__other"),
                _bounds_row(stage="tf2", corpus="linux_bugs", param="clf__another"),
            ]
        ),
        encoding="utf-8",
    )

    result = load_proposed_bounds(str(path), "tf2", "multi_lang")

    assert result == {("priority", "svm"): {"clf__C": (0.1, 10.0)}}, (
        "load_proposed_bounds must return only rows matching the requested (stage, corpus), "
        f"got {result!r}"
    )


def test_load_proposed_bounds_range_action_filtering(tmp_path):
    """Only CLIP/WIDEN rows are actionable: HOLD/FREEZE mean no evidence-backed
    change, so a row with either must be excluded. One shared path, rewritten
    per case, rather than a separate test function per range_action value."""
    violations: list[str] = []
    path = tmp_path / "bounds.json"

    for action, expect_included in [
        ("CLIP", True),
        ("WIDEN", True),
        ("HOLD", False),
        ("FREEZE", False),
    ]:
        with checked(violations, f"range_action_{action}"):
            path.write_text(json.dumps([_bounds_row(range_action=action)]), encoding="utf-8")
            result = load_proposed_bounds(str(path), "tf2", "multi_lang")
            included = bool(result)
            if included != expect_included:
                violations.append(
                    f"range_action_{action}: expected included={expect_included}, "
                    f"got included={included} (result={result!r})"
                )

    if violations:
        raise AssertionError(
            f"Validation def load_proposed_bounds failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_load_proposed_bounds_skips_non_increasing_range(tmp_path):
    path = tmp_path / "bounds.json"
    path.write_text(
        json.dumps([_bounds_row(proposed_lo=10.0, proposed_hi=5.0)]), encoding="utf-8"
    )

    result = load_proposed_bounds(str(path), "tf2", "multi_lang")

    assert result == {}, (
        "a non-increasing (lo >= hi) bound must be skipped — it would make the "
        "downstream loguniform scale zero or negative"
    )


def test_load_proposed_bounds_skips_non_positive_lo(tmp_path):
    path = tmp_path / "bounds.json"
    path.write_text(json.dumps([_bounds_row(proposed_lo=0.0, proposed_hi=5.0)]), encoding="utf-8")

    result = load_proposed_bounds(str(path), "tf2", "multi_lang")

    assert result == {}, "a non-positive lo bound must be skipped (loguniform requires lo > 0)"


def test_load_proposed_bounds_groups_multiple_params_per_head_model(tmp_path):
    path = tmp_path / "bounds.json"
    path.write_text(
        json.dumps(
            [
                _bounds_row(param="clf__C"),
                _bounds_row(param="tfidf__max_features", proposed_lo=1000.0, proposed_hi=50000.0),
            ]
        ),
        encoding="utf-8",
    )

    result = load_proposed_bounds(str(path), "tf2", "multi_lang")

    assert result == {
        ("priority", "svm"): {
            "clf__C": (0.1, 10.0),
            "tfidf__max_features": (1000.0, 50000.0),
        }
    }, "multiple params for the same (head, model) must be merged into one nested dict"


def test_load_proposed_bounds_empty_file_returns_empty_dict(tmp_path):
    path = tmp_path / "bounds.json"
    path.write_text("[]", encoding="utf-8")

    assert load_proposed_bounds(str(path), "tf2", "multi_lang") == {}, (
        "an empty bounds file must return an empty dict, not raise"
    )
