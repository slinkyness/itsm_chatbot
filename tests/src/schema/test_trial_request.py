"""Tests for src/schema/trial_request.py's TrialHyperparams.from_dict/as_dict,
the one conversion boundary between a raw sampled/checkpointed hp dict and the
typed value object training actually consumes.

Real sample_stage_hp output already uses canonical key names, so the suite's
other fixtures (tests/src/model/conftest.py's byt5_hp/subword_hp) never
exercise from_dict's short-key aliases (pool/strategy/lr/dr/bs/seq/...) --
those exist for reloading OLDER checkpoint blobs that stored the aliased
names, and are only tested directly here.
"""

from __future__ import annotations

from src.schema.trial_request import TrialHyperparams
from tests.conftest import checked

_ALIASED = {
    "model_name": "mbert",
    "pool": "cls",
    "strategy": "mean",
    "layers": 3,
    "lr": 1e-4,
    "dr": 0.3,
    "bs": 64,
    "seq": 128,
    "unfrozen": 6,
    "fusion": "post",
    "child_w": 0.5,
    "comb_arch": "mlp",
    "comb_dim": 512,
}
# canonical field <- the short alias it must be read from
_ALIAS_OF = {
    "pooling": "pool",
    "layer_aggregation": "strategy",
    "n_layers": "layers",
    "learning_rate": "lr",
    "dropout": "dr",
    "batch_size": "bs",
    "max_seq_length": "seq",
    "unfrozen_layers": "unfrozen",
    "fusion_point": "fusion",
    "child_weight": "child_w",
    "combiner_arch": "comb_arch",
    "combiner_hidden_dim": "comb_dim",
}


def test_from_dict_key_resolution():
    violations: list[str] = []

    with checked(violations, "canonical_key_beats_alias"):
        hp = TrialHyperparams.from_dict({"learning_rate": 3e-5, "lr": 9e-9})
        if hp.learning_rate != 3e-5:
            violations.append(
                f"canonical_key_beats_alias: the canonical key must win when both it and its alias "
                f"are present, got {hp.learning_rate!r}"
            )

    with checked(violations, "falls_back_to_short_aliases"):
        hp = TrialHyperparams.from_dict(_ALIASED)
        for field, alias in _ALIAS_OF.items():
            got = getattr(hp, field)
            if got != _ALIASED[alias]:
                violations.append(
                    f"falls_back_to_short_aliases: {field} must be read from the older alias "
                    f"{alias!r}={_ALIASED[alias]!r}, got {got!r}"
                )

    with checked(violations, "seq_length_beats_seq"):
        hp = TrialHyperparams.from_dict({"model_name": "mbert", "seq_length": 512, "seq": 64})
        if hp.max_seq_length != 512:
            violations.append(
                f"seq_length_beats_seq: seq_length must be tried before the shorter 'seq' alias, "
                f"got {hp.max_seq_length!r}"
            )

    with checked(violations, "freeze_layers_beats_unfrozen"):
        hp = TrialHyperparams.from_dict({"model_name": "mbert", "freeze_layers": 12, "unfrozen": 3})
        if hp.unfrozen_layers != 12:
            violations.append(
                f"freeze_layers_beats_unfrozen: freeze_layers (the older name) must be tried before "
                f"'unfrozen', got {hp.unfrozen_layers!r}"
            )

    with checked(violations, "ignores_unknown_keys"):
        hp = TrialHyperparams.from_dict({"model_name": "mbert", "seed": 42, "some_bookkeeping_key": "x"})
        if hp.model_name != "mbert":
            violations.append(
                f"ignores_unknown_keys: declared keys must still be read next to unknown ones, "
                f"got model_name={hp.model_name!r}"
            )
        if hasattr(hp, "seed"):
            violations.append(
                "ignores_unknown_keys: from_dict must silently ignore dict keys the dataclass doesn't declare"
            )

    if violations:
        raise AssertionError(
            f"Validation def TrialHyperparams.from_dict (key resolution) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_from_dict_fallback_defaults():
    violations: list[str] = []

    with checked(violations, "model_name_defaults_to_missing"):
        hp = TrialHyperparams.from_dict({})
        if hp.model_name != "missing":
            violations.append(
                f"model_name_defaults_to_missing: an hp dict with no model_name must not raise -- it "
                f"falls back to 'missing', got {hp.model_name!r}"
            )

    with checked(violations, "gradient_checkpointing_defaults_to_true"):
        hp = TrialHyperparams.from_dict({"model_name": "mbert"})
        if hp.gradient_checkpointing is not True:
            violations.append(
                f"gradient_checkpointing_defaults_to_true: from_dict's own default is True when neither "
                f"'gradient_checkpointing' nor 'ckpt' is present -- distinct from the dataclass field's "
                f"False default, which only applies to direct construction, got {hp.gradient_checkpointing!r}"
            )

    with checked(violations, "gradient_checkpointing_explicit_false_respected"):
        hp = TrialHyperparams.from_dict({"model_name": "mbert", "gradient_checkpointing": False})
        if hp.gradient_checkpointing is not False:
            violations.append(
                f"gradient_checkpointing_explicit_false_respected: an explicit False must not be "
                f"replaced by the True fallback, got {hp.gradient_checkpointing!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def TrialHyperparams.from_dict (defaults) failed with {len(violations)} "
            f"error(s):\n" + "\n".join(violations)
        )


def test_fusion_mode_survives_as_dict_and_log_format():
    from src.tracking.hp_log_format import format_hp

    violations: list[str] = []

    with checked(violations, "as_dict_keeps_fusion_mode"):
        hp = TrialHyperparams.from_dict({"model_name": "xlmr", "fusion_mode": "post"})
        got = hp.as_dict()["fusion_mode"]
        if got != "post":
            violations.append(f"as_dict_keeps_fusion_mode: fusion_mode must survive as_dict, got {got!r}")

    with checked(violations, "log_format_prints_fusion_mode"):
        hp = TrialHyperparams.from_dict({"model_name": "xlmr", "fusion_mode": "post"})
        got = format_hp(hp.as_dict(), ["fusion_mode"])
        if got != "fusion_mode=post":
            violations.append(
                f"log_format_prints_fusion_mode: the per-trial header formats as_dict(); a missing "
                f"fusion_mode field printed 'n/a', got {got!r}"
            )

    with checked(violations, "absent_fusion_mode_is_none"):
        got = TrialHyperparams.from_dict({"model_name": "xlmr"}).fusion_mode
        if got is not None:
            violations.append(f"absent_fusion_mode_is_none: an unset fusion_mode must stay None, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def TrialHyperparams fusion_mode failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_as_dict_round_trips_every_field():
    violations: list[str] = []
    hp = TrialHyperparams.from_dict({"model_name": "xlmr", "learning_rate": 5e-5})

    with checked(violations, "values_carried"):
        d = hp.as_dict()
        for key, want in (("model_name", "xlmr"), ("learning_rate", 5e-5)):
            if d[key] != want:
                violations.append(f"values_carried: as_dict()[{key!r}] must be {want!r}, got {d[key]!r}")

    with checked(violations, "exactly_the_declared_fields"):
        d = hp.as_dict()
        if set(d) != set(hp.__dataclass_fields__):
            violations.append(
                f"exactly_the_declared_fields: as_dict must expose every declared field, nothing more or "
                f"less, diff {sorted(set(d) ^ set(hp.__dataclass_fields__))!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def TrialHyperparams.as_dict failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
