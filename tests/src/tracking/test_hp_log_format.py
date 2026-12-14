"""Tests for src/tracking/hp_log_format.py's format_hp: the per-trial console
log line renderer.

Reads real (stage, kind) rows off src.schema.hp_registry.HP_REGISTRY rather than
a hand-built stand-in registry, so a registry change (a key's log_order/log_alias
moving) surfaces here instead of silently testing a stale ranking.
"""

from __future__ import annotations

from src.schema.hp_registry import HP_REGISTRY
from src.tracking.hp_log_format import _alias, _format_hp_value, format_hp
from tests.conftest import checked


def test_format_hp_orders_by_log_order_not_input_order():
    hp = {"dropout": 0.3, "learning_rate": 2e-5, "model_name": "mbert"}
    line = format_hp(hp, ["dropout", "learning_rate", "model_name"])
    assert line.index("model=") < line.index("lr=") < line.index("dr="), (
        "keys with a declared log_order must print in rank order (model_name=0, "
        "learning_rate=5, dropout=6), regardless of the order they were passed in"
    )


def test_format_hp_unranked_keys_follow_ranked_keys_alphabetically():
    violations: list[str] = []
    with checked(violations, "test_assumes_combiner_arch_unranked"):
        if not (HP_REGISTRY["combiner_arch"].log_order is None):
            violations.append("test_assumes_combiner_arch_unranked: test assumes combiner_arch is unranked")
    with checked(violations, "test_assumes_combiner_hidden_dim"):
        if not (HP_REGISTRY["combiner_hidden_dim"].log_order is None):
            violations.append("test_assumes_combiner_hidden_dim: test assumes combiner_hidden_dim is unranked")
    hp = {"combiner_hidden_dim": 256, "batch_size": 32, "combiner_arch": "linear"}
    line = format_hp(hp, ["combiner_hidden_dim", "batch_size", "combiner_arch"])
    with checked(violations, "ranked_key_batch_size_print_before_any"):
        if not (line.index("bs=") < line.index("combiner_arch=") < line.index("combiner_hidden_dim=")):
            violations.append("ranked_key_batch_size_print_before_any: a ranked key (batch_size) must print before any unranked key, and unranked "
                "keys must fall back to alphabetical order by their own name")

    if violations:
        raise AssertionError(
            f"Validation def format_hp_unranked_keys_follow_ranked_keys_alphabetically failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_format_hp_key_not_in_registry_sorts_as_unranked_under_its_own_name():
    hp = {"batch_size": 16, "totally_unknown_key": "x"}
    line = format_hp(hp, ["totally_unknown_key", "batch_size"])
    assert line.index("bs=") < line.index("totally_unknown_key="), (
        "a key absent from HP_REGISTRY entirely must sort as unranked (after every "
        "ranked key) and print under its own literal name, not raise"
    )


def test_format_hp_missing_value_renders_n_a():
    line = format_hp({}, ["learning_rate"])
    assert line == "lr=n/a", "a key not present in hp must render its value as 'n/a', not crash on None"


def test_format_hp_explicit_none_renders_n_a():
    """child_weight is None on flat corpora and on every sh2 trial; the old hand-written
    trial lines needed a special case for it to avoid a TypeError."""
    line = format_hp({"child_weight": None}, ["child_weight"])
    assert line == "child_w=n/a", "an explicit None value must render as 'n/a' same as a missing key"


def test_format_hp_joins_multiple_pairs_with_two_spaces():
    line = format_hp({"model_name": "mbert", "learning_rate": 2e-5}, ["learning_rate", "model_name"])
    assert line == "model=mbert  lr=2.00e-05", (
        "format_hp must join name=value pairs with a two-space separator, in log_order"
    )


def test_alias():
    violations: list[str] = []
    with checked(violations, "test_assumes_combiner_arch_has_no_log"):
        if not (HP_REGISTRY["combiner_arch"].log_alias is None):
            violations.append("test_assumes_combiner_arch_has_no_log: test assumes combiner_arch has no log_alias")
    cases = [
        ("declared_log_alias/learning_rate", "learning_rate", HP_REGISTRY["learning_rate"].log_alias),
        ("declared_log_alias/dropout", "dropout", HP_REGISTRY["dropout"].log_alias),
        ("no_log_alias_uses_key", "combiner_arch", "combiner_arch"),
        ("unknown_key_uses_key", "some_key_never_registered", "some_key_never_registered"),
    ]
    for label, key, want in cases:
        with checked(violations, label):
            got = _alias(key)
            if got != want:
                violations.append(
                    f"{label}: a key prints under its registry log_alias, else its own name, "
                    f"expected {want!r}, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def _alias failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_format_hp_value():
    violations: list[str] = []
    cases = [
        ("none_is_n_a", None, "n/a", "None must render as 'n/a'"),
        ("bool_true", True, "True", "bool must be checked before the float branch (bool is an int subclass)"),
        ("bool_false", False, "False", "bool must be checked before the float branch (bool is an int subclass)"),
        ("small_float", 2e-5, "2.00e-05", "floats below 1e-2 (e.g. learning rates) must use %.2e"),
        ("small_negative_float", -3e-3, "-3.00e-03", "the abs() check must catch small negative floats too"),
        ("regular_float", 0.25, "0.25", "floats >= 1e-2 (e.g. a dropout rate) must use %g, not scientific notation"),
        ("str_passthrough", "cls", "cls", "a non-float string must pass through unchanged"),
        ("int_passthrough", 32, "32", "an int must render as itself"),
    ]
    for label, value, want, invariant in cases:
        with checked(violations, label):
            got = _format_hp_value(value)
            if got != want:
                violations.append(f"{label}: {invariant}, expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def _format_hp_value failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_format_hp_uses_the_established_short_names():
    """The log's own vocabulary predates this renderer -- lr/dr/bs/seq/strategy
    have to survive so old and new lines stay greppable together."""
    violations: list[str] = []
    hp = {"learning_rate": 3.2e-5, "dropout": 0.25, "batch_size": 16,
          "max_seq_length": 128, "layer_aggregation": "avg_h"}
    rendered = format_hp(hp, hp)
    with checked(violations, "layer_aggregation_render_under_short"):
        if not ("strategy=avg_h" in rendered):
            violations.append(f"layer_aggregation_render_under_short: layer_aggregation must render under its short name, got {rendered!r}")
    with checked(violations, "learning_rates_stay_scientific_notation"):
        if not ("lr=3.20e-05" in rendered):
            violations.append("learning_rates_stay_scientific_notation: learning rates stay in scientific notation")
    with checked(violations, "dropout_not_rendered_as_2_50e_01"):
        if not ("dr=0.25" in rendered):
            violations.append("dropout_not_rendered_as_2_50e_01: a dropout must not be rendered as 2.50e-01")
    with checked(violations, "batch_size_sequence_length_render_as_bs"):
        if not ("bs=16  seq=128" in rendered):
            violations.append(f"batch_size_sequence_length_render_as_bs: batch size and sequence length must render as bs/seq, got {rendered!r}")

    if violations:
        raise AssertionError(
            f"Validation def format_hp_uses_the_established_short_names failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_format_hp_orders_structural_before_optimisation():
    """Fixed display order, not dict or alphabetical order, so a line reads the
    same way at every stage."""
    hp = {"max_seq_length": 128, "pooling": "cls", "learning_rate": 1e-4, "input": "full"}
    assert format_hp(hp, hp) == "pooling=cls  input=full  lr=1.00e-04  seq=128", (
        "structural keys must print before optimisation keys"
    )


def test_format_hp_only_renders_the_requested_keys():
    """The trial line shows the sweep, not the whole config -- hp carries every
    inherited and hardcoded key too."""
    hp = {"dropout": 0.3, "pooling": "cls", "unfrozen_layers": 0}
    assert format_hp(hp, ["dropout"]) == "dr=0.3", "only the requested keys may be rendered"
