"""
Render a sampled hp dict as a per-trial/best-summary console log line.

Lives in src/tracking (not src/hpo or src/schema) because this is display
formatting for what gets logged, not a sampling concern (src/hpo) or a
domain-type definition (src/schema): the natural neighbor of
src/tracking/mlflow_logging.py, which writes the same values' REAL stored
form. `format_hp`'s own real callers (src/model/transformer_worker.py,
src/hpo/transformer_stage_base.py) already need torch/mlflow regardless, so
moving this out of src/hpo/hpo_search_space.py doesn't help or hurt that
module's own torch-avoidance discipline.

Reads HPKeySchema.log_alias/.log_order off src.schema.hp_registry.HP_REGISTRY
instead of the separate `_HP_LOG_ALIAS`/`_HP_LOG_ORDER` tables this used to be
- same per-key "how should this be presented" fact family as stored_name,
just consumed here rather than by required_child_params.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from src.schema.hp_registry import HP_REGISTRY


def format_hp(hp: Mapping[str, Any], keys: Iterable[str]) -> str:
    """Render `keys` of `hp` as "name=value" pairs for a log line.

    Callers pass the run's swept keys (probe_swept_keys), so what a line shows
    follows what the run actually varies instead of a per-stage field list
    maintained by hand, which is how sh3 came to print four inherited
    constants while never printing fusion_point at all.

    Ordering: every key with a declared `HP_REGISTRY[key].log_order` prints
    first, in that rank's order; every other key follows, alphabetically. A
    key HP_REGISTRY has no row for at all (e.g. a hand-built test hp dict)
    sorts as if unranked, printed under its own name.

    None renders as "n/a": a hand-built hp dict (e.g. in tests, or a caller
    that hasn't gone through sample_stage_hp) can still carry an explicit
    None, and "%.2f" % None is a TypeError. sample_stage_hp itself no longer
    produces a None child_weight/fusion_point: a flat corpus omits both keys
    entirely instead (see HPKeySchema's docstring).
    """

    def _sort_key(k: str):
        order = HP_REGISTRY[k].log_order if k in HP_REGISTRY else None
        return (0, order) if order is not None else (1, k)

    ordered = sorted(keys, key=_sort_key)
    return "  ".join(f"{_alias(k)}={_format_hp_value(hp.get(k))}" for k in ordered)


def _coerce(value: str | None) -> object:
    """A stored param string back to int/float where it is one."""
    if value is None:
        return None
    try:
        num = float(value)
    except ValueError:
        return value
    return int(num) if num.is_integer() and not any(c in value.lower() for c in ".e") else num


def format_stored(values: Mapping[str, str | None]) -> str:
    """`format_hp` for params as MLflow stores them: {stored name: string value}. A name
    HP_REGISTRY has no row for prints under its own name."""
    by_stored = {entry.stored_name or key: key for key, entry in HP_REGISTRY.items()}
    hp = {by_stored.get(name, name): _coerce(value) for name, value in values.items()}
    return format_hp(hp, hp.keys())


def _alias(key: str) -> str:
    entry = HP_REGISTRY.get(key)
    return (entry.log_alias if entry and entry.log_alias else None) or key


def _format_hp_value(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool):  # before the float check - bool is an int subclass
        return str(val)
    if isinstance(val, float):
        # Learning rates live at 1e-5..5e-4, where %g would print 3.2e-05 as
        # "3.2e-05" anyway but a dropout of 0.25 must not become "2.5e-01".
        return f"{val:.2e}" if abs(val) < 1e-2 else f"{val:g}"
    return str(val)
