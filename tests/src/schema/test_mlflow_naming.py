"""Tests for src/schema/mlflow_naming.py: the canonical MLflow naming/vocabulary
contract (stage codes, the MetricKey/TestMetricKey/DistributionMetricKey metric-name
shapes, param renaming/classification).

_coerce_mlflow_param/coerce_scalar are already covered by
tests/src/tracking/test_logging_schemas.py::test_coerce_mlflow_param -- not
duplicated here.

The metric/param name literals below are the naming contract itself (the strings
MLflow rows carry), so they are spelled out rather than rebuilt from the module.

Also covers: targets and levels.
"""

from __future__ import annotations

import re

import pytest

from src.schema.hp_registry import canon_level, is_continuous, is_log_scale, normalize_layer_agg
from src.schema.mlflow_naming import (
    ALL_DIST_DIMENSIONS,
    ARCH_SHARED_TEACHER_FORCED,
    ARCHITECTURES,
    KPI_METRIC_BASES,
    METRIC_LOSS_PREFIX,
    METRICS_UNTOUCHED,
    NON_HP_PARAMS,
    ORACLE_PARENT_METRIC_PREFIX,
    STAGES,
    STAGES_INDEPENDENT,
    STAGES_SHARED,
    STAGES_TFIDF,
    TAG_ARCH,
    TEACHER_FORCING_TAGS,
    DistributionMetricKey,
    KpiMetricKey,
    MetricCategory,
    MetricKey,
    OracleParentMetricKey,
    ParamCategory,
    TestMetricKey as MlflowTestMetricKey,
    arch_of_stage,
    classify_metric_key,
    classify_param_key,
    corpus_run_name,
    heads_in,
    is_tfidf_pipeline_param,
    kpi_metric_key,
    metric_key,
    resolve_target,
    run_override_params,
    scoped_metrics,
    stage_prefixes,
    test_metric_key as build_test_metric_key,
    trial_run_name,
)
from tests.conftest import checked


# ── stage vocabulary and metric keys ──────────────────────────────────────────────────────────


# Both aliased above: pytest auto-collects any imported name matching
# test_*/Test* as a test item, which would otherwise misfire on these two
# (mlflow_naming's own naming convention, not a test-writing mistake).


def _expect_value_error(violations: list[str], label: str, fn, match: str | None = None) -> None:
    """Append a violation unless ``fn()`` raises ValueError whose message matches ``match``."""
    try:
        fn()
    except ValueError as exc:
        if match is not None and not re.search(match, str(exc)):
            violations.append(f"{label}: raised ValueError, but the message must mention {match!r}, got {exc!r}")
    else:
        violations.append(f"{label}: must raise ValueError, returned normally")


# ── arch_of_stage / stage vocab ──────────────────────────────────────────────


def test_arch_of_stage_maps_every_declared_stage():
    violations: list[str] = []
    expected = {
        **{s: "tfidf" for s in STAGES_TFIDF},
        **{s: "shared" for s in STAGES_SHARED},
        **{s: "independent" for s in STAGES_INDEPENDENT},
    }
    for stage, arch in expected.items():
        with checked(violations, stage):
            got = arch_of_stage(stage)
            if got != arch:
                violations.append(
                    f"{stage}: a stage maps to the family list it is declared in ({arch!r}), got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def arch_of_stage failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_stages_is_the_concatenation_of_the_three_families():
    violations: list[str] = []

    with checked(violations, "concatenation"):
        want = STAGES_TFIDF + STAGES_SHARED + STAGES_INDEPENDENT
        if STAGES != want:
            violations.append(
                f"concatenation: STAGES must be tfidf + shared + independent in that order, "
                f"expected {want!r}, got {STAGES!r}"
            )

    with checked(violations, "no_duplicates"):
        if len(set(STAGES)) != len(STAGES):
            violations.append(f"no_duplicates: no stage code may appear in more than one family, got {STAGES!r}")

    if violations:
        raise AssertionError(
            f"Validation def STAGES failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_run_name_builders_keep_the_logged_shapes():
    violations: list[str] = []
    ts = "2026-10-31 12:00:00"

    with checked(violations, "parent_without_head"):
        got = corpus_run_name("multi_lang", "xlmr", "sh3", ts=ts)
        if got != "hpo__multi_lang__xlmr__sh3_2026-10-31 12:00:00":
            violations.append(f"parent_without_head: corpus, model and stage joined by '__', got {got!r}")

    with checked(violations, "parent_with_head"):
        got = corpus_run_name("linux_bugs", "tfidf", "tf2", head="queue", ts=ts)
        if got != "hpo__linux_bugs__queue_tfidf__tf2_2026-10-31 12:00:00":
            violations.append(f"parent_with_head: the head prefixes the model name, got {got!r}")

    with checked(violations, "parent_default_ts_is_utc_seconds"):
        got = corpus_run_name("multi_lang", "mbert", "uh1")
        if not re.fullmatch(r"hpo__multi_lang__mbert__uh1_\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", got):
            violations.append(f"parent_default_ts_is_utc_seconds: the timestamp is to the second, got {got!r}")

    with checked(violations, "trial_zero_padded"):
        got = (trial_run_name(7), trial_run_name(1234))
        if got != ("trial__007", "trial__1234"):
            violations.append(f"trial_zero_padded: three digits at least, got {got!r}")

    with checked(violations, "trial_failed_suffix"):
        got = trial_run_name(7, failed=True)
        if got != "trial__007_FAILED":
            violations.append(f"trial_failed_suffix: a failure record ends in _FAILED, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def run name builders failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── METRICS_UNTOUCHED ─────────────────────────────────────────────────────────


def test_metrics_untouched_covers_the_cost_metrics_plan_keys():
    """The cost/deployment-metrics logging additions (peak VRAM and model
    footprint) are flat metrics
    with no head/lang, so they must bypass the canonical MetricKey builder the
    same way elapsed_seconds/val_loss do, or mlflow_logging._validate_trial_metrics
    raises on the very first trial that logs one."""
    expected = {
        "val_loss",
        "elapsed_seconds",
        "batch_size_effective",
        "peak_vram_mb",
        "peak_vram_reserved_mb",
        "param_count",
        "artefact_bytes",
    }
    missing = expected - METRICS_UNTOUCHED
    assert not missing, f"METRICS_UNTOUCHED is missing expected keys: {sorted(missing)}"


# ── MetricKey ─────────────────────────────────────────────────────────────────


def test_metric_key_construction():
    violations: list[str] = []

    with checked(violations, "str_is_double_underscore_joined"):
        got = str(MetricKey("f1", "global", "all", "m"))
        if got != "f1__global__all__m":
            violations.append(f"str_is_double_underscore_joined: the four segments join with '__', got {got!r}")

    with checked(violations, "defaults_lang_all_and_agg_mean"):
        got = str(MetricKey("f1", "type"))
        if got != "f1__type__all__m":
            violations.append(f"defaults_lang_all_and_agg_mean: lang defaults to 'all', agg to 'm', got {got!r}")

    with checked(violations, "function_matches_dataclass_str"):
        got = metric_key("f1", "global")
        want = str(MetricKey("f1", "global"))
        if got != want:
            violations.append(
                f"function_matches_dataclass_str: metric_key() must equal str(MetricKey(...)) {want!r}, got {got!r}"
            )

    rejections = [
        ("rejects_unknown_base", lambda: MetricKey("not_a_real_base", "type"), "unknown metric base"),
        ("rejects_unknown_lang", lambda: MetricKey("f1", "type", lang="not_a_real_lang"), "unknown metric lang"),
        ("rejects_unknown_agg", lambda: MetricKey("f1", "type", agg="not_a_real_agg"), "unknown metric agg"),
        ("rejects_double_underscore_in_head", lambda: MetricKey("f1", "ty__pe"), "head"),
        ("rejects_empty_head", lambda: MetricKey("f1", ""), "head"),
        # KPI_METRIC_BASES and ALL_METRIC_BASES must stay disjoint namespaces --
        # a kpi_* name must never also construct as an ordinary MetricKey.
        ("rejects_a_kpi_base", lambda: MetricKey("kpi_completion", "all"), None),
    ]
    for label, fn, match in rejections:
        with checked(violations, label):
            _expect_value_error(violations, label, fn, match)

    if violations:
        raise AssertionError(
            f"Validation def MetricKey failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_metric_key_with_agg_returns_sibling_with_only_agg_changed():
    violations: list[str] = []
    base = MetricKey("f1", "type", "all", "m")

    with checked(violations, "sibling_differs_only_in_agg"):
        sibling = base.with_agg("s")
        if sibling != MetricKey("f1", "type", "all", "s"):
            violations.append(f"sibling_differs_only_in_agg: with_agg must change agg only, got {sibling!r}")

    with checked(violations, "original_not_mutated"):
        if base.agg != "m":
            violations.append(
                f"original_not_mutated: with_agg must not mutate the frozen original, got agg={base.agg!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def MetricKey.with_agg failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_metric_key_parse():
    violations: list[str] = []

    with checked(violations, "round_trips_str"):
        key = MetricKey("recall", "priority", "de", "w")
        got = MetricKey.parse(str(key))
        if got != key:
            violations.append(f"round_trips_str: parse(str(key)) must return key, got {got!r}")

    for label, name in (
        ("rejects_three_segments", "f1__global__all"),
        ("rejects_five_segments", "f1__global__all__m__extra"),
        ("rejects_invalid_content", "not_a_real_base__type__all__m"),
    ):
        with checked(violations, label):
            got = MetricKey.parse(name)
            if got is not None:
                violations.append(
                    f"{label}: {name!r} is not a valid 4-segment metric key and must parse to None, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def MetricKey.parse failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_scoped_metrics_builds_one_key_per_base():
    out = scoped_metrics({"f1": 0.8, "accuracy": 0.9}, head="type", lang="en", agg="m")
    assert out == {
        "f1__type__en__m": 0.8,
        "accuracy__type__en__m": 0.9,
    }, f"every base must become one '<base>__<head>__<lang>__<agg>' key carrying its value, got {out!r}"


# ── TestMetricKey ─────────────────────────────────────────────────────────────


def test_test_metric_key():
    violations: list[str] = []

    with checked(violations, "str_prefixes_test_dunder"):
        got = str(MlflowTestMetricKey(MetricKey("f1", "global")))
        if got != "test__f1__global__all__m":
            violations.append(f"str_prefixes_test_dunder: a test metric is 'test__' + the MetricKey, got {got!r}")

    with checked(violations, "function_matches_class"):
        got = build_test_metric_key("f1", "global")
        want = str(MlflowTestMetricKey(MetricKey("f1", "global")))
        if got != want:
            violations.append(
                f"function_matches_class: test_metric_key() must equal str(TestMetricKey(...)) {want!r}, got {got!r}"
            )

    with checked(violations, "parse_round_trips"):
        key = MlflowTestMetricKey(MetricKey("accuracy", "priority", "all", "bm"))
        got = MlflowTestMetricKey.parse(str(key))
        if got != key:
            violations.append(f"parse_round_trips: parse(str(key)) must return key, got {got!r}")

    for label, name in (
        ("parse_rejects_missing_prefix", "f1__global__all__m"),
        ("parse_rejects_invalid_inner_key", "test__not_a_real_base__type__all__m"),
    ):
        with checked(violations, label):
            got = MlflowTestMetricKey.parse(name)
            if got is not None:
                violations.append(
                    f"{label}: {name!r} is not a valid test metric key and must parse to None, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def TestMetricKey failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── DistributionMetricKey ─────────────────────────────────────────────────────


def test_distribution_metric_key():
    violations: list[str] = []

    with checked(violations, "str"):
        got = str(DistributionMetricKey("train"))
        if got != "dist__train":
            violations.append(f"str: a distribution metric is 'dist__' + the dimension, got {got!r}")

    with checked(violations, "rejects_empty_dimension"):
        _expect_value_error(violations, "rejects_empty_dimension", lambda: DistributionMetricKey(""), "non-empty")

    for dim in ALL_DIST_DIMENSIONS:
        with checked(violations, f"parse_round_trips/{dim}"):
            got = DistributionMetricKey.parse(f"dist__{dim}")
            if got != DistributionMetricKey(dim):
                violations.append(f"parse_round_trips/{dim}: every named dimension must round-trip, got {got!r}")

    with checked(violations, "parse_accepts_open_ended_remainder"):
        # dist__ is deliberately open-ended (e.g. dist__lang_de, dist__label_type_3)
        got = DistributionMetricKey.parse("dist__lang_de")
        if got != DistributionMetricKey("lang_de"):
            violations.append(
                f"parse_accepts_open_ended_remainder: any non-empty remainder is a dimension, got {got!r}"
            )

    for label, name in (
        ("parse_rejects_missing_prefix", "train"),
        ("parse_rejects_empty_dimension_after_prefix", "dist__"),
    ):
        with checked(violations, label):
            got = DistributionMetricKey.parse(name)
            if got is not None:
                violations.append(f"{label}: {name!r} must parse to None, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def DistributionMetricKey failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── KpiMetricKey ────────────────────────────────────────────────────────────────


def test_kpi_metric_key():
    violations: list[str] = []

    with checked(violations, "str_matches_design_doc_worked_example"):
        got = str(KpiMetricKey("kpi_completion", "all", "de", "m"))
        if got != "kpi_completion__all__de__m":
            violations.append(
                f"str_matches_design_doc_worked_example: the class str must match the documented key format, got {got!r}"
            )
        got = kpi_metric_key("kpi_completion", "all", "de")
        if got != "kpi_completion__all__de__m":
            violations.append(
                f"str_matches_design_doc_worked_example: kpi_metric_key() must match the class str, got {got!r}"
            )

    with checked(violations, "rejects_a_model_performance_base"):
        _expect_value_error(violations, "rejects_a_model_performance_base", lambda: KpiMetricKey("f1", "type"))

    for base in KPI_METRIC_BASES:
        with checked(violations, f"round_trips/{base}"):
            key = KpiMetricKey(base, "type", "en", "m")
            got = KpiMetricKey.parse(str(key))
            if got != key:
                violations.append(f"round_trips/{base}: every KPI base must round-trip through parse, got {got!r}")

    for label, name in (
        ("parse_rejects_unknown_base", "not_a_kpi_base__all__all__m"),
        ("parse_rejects_wrong_segment_count", "kpi_completion__all__m"),
    ):
        with checked(violations, label):
            got = KpiMetricKey.parse(name)
            if got is not None:
                violations.append(f"{label}: {name!r} must parse to None, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def KpiMetricKey failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── classify_metric_key ───────────────────────────────────────────────────────


def test_classify_metric_key():
    violations: list[str] = []
    cases = [
        ("loss_series", f"{METRIC_LOSS_PREFIX}batch_train_loss", MetricCategory.LOGGING_SERIES),
        ("test_evaluation", "test__f1__global__all__m", MetricCategory.TEST_EVALUATION),
        ("distribution", "dist__train", MetricCategory.DISTRIBUTION),
        ("evaluation", "f1__global__all__m", MetricCategory.EVALUATION),
        # a MetricKey whose base is in METRIC_DIAGNOSTIC_BASES is DIAGNOSTIC, not EVALUATION
        ("diagnostic", "support__type__all__ho", MetricCategory.DIAGNOSTIC),
        ("kpi_evaluation", "kpi_completion__all__de__m", MetricCategory.KPI_EVALUATION),
        ("unrecognized_returns_none", "totally_unrecognized_key", None),
    ]
    for label, name, want in cases:
        with checked(violations, label):
            got = classify_metric_key(name)
            if got != want:
                violations.append(f"{label}: {name!r} must classify as {want!r}, got {got!r}")

    # test__* and dist__* would also fail MetricKey.parse's 4-segment check for
    # different reasons -- this asserts the priority order itself, not just each
    # branch in isolation.
    for name in ("test__f1__global__all__m", "dist__train"):
        with checked(violations, f"prefix_checked_before_plain_metric_key/{name}"):
            got = classify_metric_key(name)
            if got == MetricCategory.EVALUATION:
                violations.append(
                    f"prefix_checked_before_plain_metric_key/{name}: the test__/dist__ prefix must win "
                    f"over the plain MetricKey branch, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def classify_metric_key failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── the teacher-forcing variant: oracle_parent__ keys, arch, tags ─────────────


def test_oracle_parent_metric_key_round_trips_and_keeps_standard_keys_apart():
    """oracle_parent__{MetricKey}: parses back to the same key, wraps only canonical inner
    keys, classifies under its own category, and a standard key never parses as one."""
    violations: list[str] = []
    inner = MetricKey("f1", "l2")
    key = str(OracleParentMetricKey(inner))
    with checked(violations, "round_trip"):
        parsed = OracleParentMetricKey.parse(key)
        if parsed is None or parsed.inner != inner or str(parsed) != key:
            violations.append(f"round_trip: {key!r} must parse back to {inner!r}, got {parsed!r}")
    with checked(violations, "prefix"):
        if not key.startswith(ORACLE_PARENT_METRIC_PREFIX) or key[len(ORACLE_PARENT_METRIC_PREFIX):] != str(inner):
            violations.append(f"prefix: {key!r} must be {ORACLE_PARENT_METRIC_PREFIX!r} + {str(inner)!r}")
    with checked(violations, "standard_key_not_oracle"):
        if OracleParentMetricKey.parse(str(inner)) is not None or MetricKey.parse(key) is not None:
            violations.append("standard_key_not_oracle: the standard and oracle key families must not parse as each other")
    with checked(violations, "malformed_inner_rejected"):
        if OracleParentMetricKey.parse(f"{ORACLE_PARENT_METRIC_PREFIX}f1__l2") is not None:
            violations.append("malformed_inner_rejected: a non-canonical inner key must not parse")
    with checked(violations, "classified"):
        got = classify_metric_key(key)
        if got is not MetricCategory.ORACLE_PARENT_EVALUATION:
            violations.append(f"classified: {key!r} must classify as ORACLE_PARENT_EVALUATION, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def OracleParentMetricKey failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_teacher_forcing_arch_is_not_derivable_from_any_stage():
    """The variant keeps the sh3 stage code, so its arch must be a value no stage derives
    (readers branch on arch) and its tags must carry that arch."""
    violations: list[str] = []
    with checked(violations, "arch_not_derived"):
        derived = {arch_of_stage(s) for s in STAGES}
        if ARCH_SHARED_TEACHER_FORCED in derived or ARCH_SHARED_TEACHER_FORCED in ARCHITECTURES:
            violations.append(f"arch_not_derived: {ARCH_SHARED_TEACHER_FORCED!r} collides with a derived arch {derived}")
    with checked(violations, "tags_carry_arch"):
        if TEACHER_FORCING_TAGS.get(TAG_ARCH) != ARCH_SHARED_TEACHER_FORCED:
            violations.append(f"tags_carry_arch: TEACHER_FORCING_TAGS must set {TAG_ARCH}, got {TEACHER_FORCING_TAGS!r}")

    if violations:
        raise AssertionError(
            f"Validation def teacher-forcing arch failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── run_override_params ───────────────────────────────────────────────────────


def test_run_override_params():
    violations: list[str] = []
    cases = [
        ("no_args_yield_nothing", {}, {}),
        ("empty_inputs_yield_nothing", dict(fixed={}, clipped={}, dropped=[], bounds={}), {}),
        ("fixed_renders_str_value", dict(fixed={"batch_size": 32}), {"run__fixed_batch_size": "32"}),
        (
            "clipped_renders_lo_hi_pair",
            dict(clipped={"learning_rate": (1e-5, 5e-4)}),
            {"run__clip_learning_rate": "1e-05,0.0005"},
        ),
        (
            "dropped_renders_true",
            dict(dropped=["dropout", "pooling"]),
            {"run__drop_dropout": "true", "run__drop_pooling": "true"},
        ),
        (
            "bounds_renders_lo_hi_pair",
            dict(bounds={"learning_rate": (2e-5, 3e-4)}),
            {"run__bound_learning_rate": "2e-05,0.0003"},
        ),
        # _range()'s fallback for a bounds/clipped value that isn't a 2-element tuple/list.
        ("non_pair_value_falls_back_to_str", dict(clipped={"dropout": 0.3}), {"run__clip_dropout": "0.3"}),
    ]
    for label, kwargs, want in cases:
        with checked(violations, label):
            got = run_override_params(**kwargs)
            if got != want:
                violations.append(f"{label}: run_override_params(**{kwargs!r}) expected {want!r}, got {got!r}")

    with checked(violations, "combines_all_four_kinds"):
        out = run_override_params(
            fixed={"batch_size": 32},
            clipped={"learning_rate": (1e-5, 5e-4)},
            dropped=["dropout"],
            bounds={"learning_rate": (2e-5, 3e-4)},
        )
        want_keys = {
            "run__fixed_batch_size",
            "run__clip_learning_rate",
            "run__drop_dropout",
            "run__bound_learning_rate",
        }
        if set(out) != want_keys:
            violations.append(
                f"combines_all_four_kinds: each kind must contribute its own key, got {sorted(out)!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def run_override_params failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── classify_param_key ────────────────────────────────────────────────────────


def test_classify_param_key():
    violations: list[str] = []
    cases = [
        ("sweep_override", "run__fixed_batch_size", ParamCategory.SWEEP_OVERRIDE),
        ("provenance_marker", "sample_abs__source", ParamCategory.PROVENANCE_MARKER),
        ("hyperparameter_default", "model__lr", ParamCategory.HYPERPARAMETER),
        # a run__ param that (hypothetically) also ended in __source must still be a
        # SWEEP_OVERRIDE -- the prefix check runs first.
        ("run_prefix_beats_provenance_suffix", "run__fixed_foo__source", ParamCategory.SWEEP_OVERRIDE),
    ]
    for label, key, want in cases:
        with checked(violations, label):
            got = classify_param_key(key)
            if got != want:
                violations.append(f"{label}: {key!r} must classify as {want!r}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def classify_param_key failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


@pytest.mark.parametrize("key", ["tfidf__min_df", "tfidf__ngram_range", "clf__C", "clf__estimator__C"])
def test_is_tfidf_pipeline_param_accepts_step_addressed_keys(key):
    assert is_tfidf_pipeline_param(key), f"{key!r} targets a TF-IDF Pipeline step and must be accepted"


@pytest.mark.parametrize(
    "key",
    ["trial__seed", "model__pool", "model__input", "run__fixed_foo", "f1__global__all__m__source",
     "clf__C__source", "seed", "tfidf", "clf"],
)
def test_is_tfidf_pipeline_param_rejects_bookkeeping_keys(key):
    assert not is_tfidf_pipeline_param(key), f"{key!r} is bookkeeping, not a Pipeline step param"


# ── targets and levels ────────────────────────────────────────────────────────────────────────
#
# Name-level target resolution and stage-prefix helpers in src/schema/mlflow_naming.py, and
# the level helpers beside the registry in src/schema/hp_registry.py.


_NAMES = ["f1__global__all__m", "f1__priority__all__m", "f1__type__all__m", "accuracy__queue__all__m", "f1__priority__de__m"]


def test_resolve_target():
    violations: list[str] = []
    cases = [
        # (label, args, kwargs, expected, invariant)
        ("global_objective", (_NAMES,), {}, "f1__global__all__m",
         "the global F1 column is the default objective"),
        ("head_objective", (_NAMES,), {"head": "priority"}, "f1__priority__all__m",
         "head= must pick that head's all-language F1"),
        ("absent_head", (_NAMES,), {"head": "absent"}, None,
         "a head that was never logged must resolve to None"),
        ("head_never_promoted_to_global", (["f1__priority__all__m"],), {}, None,
         "a head column must never be promoted to the global objective"),
        ("metric_without_global_column", (_NAMES,), {"metric": "accuracy"}, None,
         "a metric with no global column must resolve to None"),
    ]
    for label, args, kwargs, want, invariant in cases:
        with checked(violations, label):
            got = resolve_target(*args, **kwargs)
            if got != want:
                violations.append(f"{label}: {invariant}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def resolve_target failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_heads_in_reads_logged_heads_only():
    violations: list[str] = []
    cases = [
        ("f1_heads", (_NAMES,), {}, ["priority", "type"],
         "only heads with an all-language f1 column count, global excluded"),
        ("accuracy_heads", (_NAMES,), {"metric": "accuracy"}, ["queue"],
         "metric= must restrict to that metric's logged heads"),
        ("empty", ([],), {}, [], "no names means no heads"),
    ]
    for label, args, kwargs, want, invariant in cases:
        with checked(violations, label):
            got = heads_in(*args, **kwargs)
            if got != want:
                violations.append(f"{label}: {invariant}, got {got!r}")

    if violations:
        raise AssertionError(
            f"Validation def heads_in failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_stage_prefixes_cover_both_transformer_architectures():
    violations: list[str] = []
    for family, want in (("tfidf", ("tf",)), ("mbert", ("sh", "uh")), ("xlmr", ("sh", "uh")), ("byt5", ("sh", "uh"))):
        with checked(violations, family):
            got = stage_prefixes(family)
            if got != want:
                violations.append(
                    f"{family}: tfidf stages are tf*, every transformer family has both shared (sh) "
                    f"and independent (uh) stages, expected {want!r}, got {got!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def stage_prefixes failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_non_hp_params_are_bookkeeping_not_axes():
    violations: list[str] = []

    with checked(violations, "bookkeeping_keys_included"):
        missing = {"trial__seed", "trial_seed", "model__precision"} - NON_HP_PARAMS
        if missing:
            violations.append(
                f"bookkeeping_keys_included: seed/precision params are bookkeeping, not search axes, "
                f"missing {sorted(missing)!r}"
            )

    with checked(violations, "real_axis_excluded"):
        if "model__lr" in NON_HP_PARAMS:
            violations.append("real_axis_excluded: model__lr is a real HP axis and must not be in NON_HP_PARAMS")

    if violations:
        raise AssertionError(
            f"Validation def NON_HP_PARAMS failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_level_helpers():
    violations: list[str] = []

    with checked(violations, "canon_level"):
        for raw, want in ((3, "3"), (3.0, "3"), ("3", "3"), (None, "None"), ("mean", "mean"), (0.25, "0.25")):
            got = canon_level(raw)
            if got != want:
                violations.append(
                    f"canon_level: int/float/str spellings of one level must canonicalise to one "
                    f"string, canon_level({raw!r}) expected {want!r}, got {got!r}"
                )

    with checked(violations, "is_continuous"):
        for dist, want in (("uniform", True), ("log_uniform", True), ("choice", False)):
            if is_continuous(dist) is not want:
                violations.append(f"is_continuous: {dist!r} must be continuous={want}, got {is_continuous(dist)!r}")

    with checked(violations, "is_log_scale"):
        for dist, want in (("log_uniform", True), ("uniform", False)):
            if is_log_scale(dist) is not want:
                violations.append(f"is_log_scale: {dist!r} must be log-scale={want}, got {is_log_scale(dist)!r}")

    with checked(violations, "normalize_layer_agg_last_forces_one_layer"):
        got = normalize_layer_agg({"layer_aggregation": "last", "n_layers": 4})
        if got != {"layer_aggregation": "last", "n_layers": 1}:
            violations.append(
                f"normalize_layer_agg_last_forces_one_layer: 'last' reads one layer whatever "
                f"n_layers says, got {got!r}"
            )

    with checked(violations, "normalize_layer_agg_mean_keeps_n_layers"):
        got = normalize_layer_agg({"layer_aggregation": "mean", "n_layers": 4})["n_layers"]
        if got != 4:
            violations.append(
                f"normalize_layer_agg_mean_keeps_n_layers: 'mean' must keep the swept n_layers, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def level helpers failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
