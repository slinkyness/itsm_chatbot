"""Post-August missing-param repairs (2026-10-16 report):

  * tfidf children whose parent dropped an axis (--drop_params) are not "missing" it:
    exempt from the soft-delete finder, backfilled with the pipeline default, and the
    live logger now records that default on each child;
  * tfidf parents that lost `seed` get it back from their children's trial__seed
    (tf1/tf2) or their own trial__seed (tf3);
  * sh4/uh4 are evaluation stages and never owe a `sample_abs`; tf4 (test scoring) and the
    uh2/uh3 ensemble parents (cached embeddings) owe none of the parent params either;
  * the June/July parents with no source left (closed set, 2026-11-11) get an
    "unrecoverable" `{key}__source` marker, and the required-param check counts a marked
    key as accounted for.

Every db_migrate step here is a @_lazy_io function: LazyFrame in -> LazyFrame out, and the
same rows as the eager (DataFrame) call.
"""

import json
import re
from datetime import datetime, timezone

import numpy as np
import polars as pl

from src.config.model import FAMILY_KIND
from src.hpo.hpo_param_contract import (
    required_parent_params,
    tfidf_dropped_axis_defaults,
)
from src.model.tfidf_model import TFIDF_SCORERS
from src.schema.mlflow_naming import STAGES
from src.tracking import db_migrate
from src.tracking import db_migrate_transforms
from src.tracking import db_migrate_log_backfills
from src.tracking.mlflow_logging import log_candidate_trials
from tests.conftest import checked
from tests.src.model.conftest import configure_mlflow_run_ctx, patch_lazy_mlflow

_KV = {"run_id": pl.String, "key": pl.String, "value": pl.String}


def _params(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_KV, orient="row")


def _same_rows(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    cols = sorted(a.columns)
    return cols == sorted(b.columns) and a.select(cols).sort(cols).equals(b.select(cols).sort(cols))


# ── dropped-axis defaults ──────────────────────────────────────────────────────


def test_real_pipeline_defaults_honour_each_models_own_pin():
    """The default is read from the BUILT pipeline: ComplementNB forces sublinear_tf=False
    in build(), so a config-level default (True) would be wrong for it."""
    defaults = tfidf_dropped_axis_defaults()
    violations: list[str] = []
    with checked(violations, "cnb_pins_sublinear_tf_false"):
        if defaults["cnb"]["tfidf__sublinear_tf"] != "False":
            violations.append(
                f"cnb_pins_sublinear_tf_false: ComplementNB's build() forces sublinear_tf=False, so its "
                f"default must be read from the built pipeline, got {defaults['cnb']['tfidf__sublinear_tf']!r}"
            )
    with checked(violations, "svm_uses_config_defaults"):
        got = {k: defaults["svm"][k] for k in ("tfidf__max_df", "tfidf__max_features", "tfidf__sublinear_tf")}
        want = {"tfidf__max_df": "0.95", "tfidf__max_features": "200000", "tfidf__sublinear_tf": "True"}
        if got != want:
            violations.append(
                f"svm_uses_config_defaults: a model that pins nothing must report the config defaults, "
                f"want {want!r}, got {got!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def tfidf_dropped_axis_defaults failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def _dropped_fixture():
    runs = pl.DataFrame(
        {
            "run_id": ["p1", "c1", "c2", "p2", "c3"],
            "parent_id": [None, "p1", "p1", None, "p2"],
            "run_type": ["parent", "child", "child", "parent", "child"],
            "lc": ["active"] * 5,
        }
    )
    tags = pl.DataFrame(
        {
            "run_id": ["c1", "c1", "c2", "c2", "c3", "c3"],
            "key": ["model_family", "model_name"] * 3,
            "value": ["tfidf", "cnb", "tfidf", "svm", "tfidf", "svm"],
        }
    )
    params = _params(
        [
            ("p1", "run__drop_tfidf__max_df", "true"),
            ("p1", "run__drop_tfidf__sublinear_tf", "true"),
            ("p1", "run__fixed_tfidf__min_df", "2"),
            # c2 already carries a directly-logged max_df: must not be rewritten.
            ("c2", "tfidf__max_df", "0.5"),
            ("c3", "clf__C", "1.0"),
        ]
    )
    return runs, tags, params


# ── parent seed ────────────────────────────────────────────────────────────────


def test_backfill_tfidf_parent_seed():
    violations: list[str] = []
    runs = pl.DataFrame(
        {
            "run_id": ["a", "a1", "a2", "b", "b1", "b2", "c", "c1", "d", "e", "e1", "x", "x1"],
            "parent_id": [None, "a", "a", None, "b", "b", None, "c", None, None, "e", None, "x"],
            "run_type": ["parent", "child", "child", "parent", "child", "child", "parent", "child",
                         "parent", "parent", "child", "parent", "child"],
            "lc": ["active"] * 13,
        }
    )  # fmt: skip
    stage = {"a": "tf1", "b": "tf2", "c": "tf3", "d": "tf1", "e": "tf1", "x": "tf1"}
    tag_rows = [(r, k, v) for r, st in stage.items() for k, v in (("model_family", "tfidf"), ("stage", st))]
    tags = _params(tag_rows)
    params = _params(
        [
            ("a1", "trial__seed", "42"),  # tf1: children agree
            ("a2", "trial__seed", "42"),
            ("b1", "trial__seed", "1"),  # tf2: children disagree -> left missing
            ("b2", "trial__seed", "2"),
            ("c", "trial__seed", "7"),  # tf3: the parent's own value ...
            ("c1", "trial__seed", "99"),  # ... never the derived worker_seed on its child
            # d: no children at all -> left missing
            ("e1", "trial__seed", "5"),  # e already has a directly-logged seed
            ("e", "seed", "5"),
            ("x1", "trial__seed", "8"),
            ("x", "seed", "3"),  # x's seed is a prior guess (has a marker): stays eligible
            ("x", "seed__source", "backfill:old"),
        ]
    )
    out = db_migrate_transforms._backfill_tfidf_parent_seed(runs, tags, params)
    got = {(r, k): v for r, k, v in out.iter_rows()}
    want = {
        ("a", "seed"): "42",
        ("a", "seed__source"): db_migrate_transforms._TFIDF_SEED_FROM_CHILDREN_SOURCE,
        ("c", "seed"): "7",
        ("c", "seed__source"): db_migrate_transforms._TFIDF_SEED_FROM_OWN_SOURCE,
        ("x", "seed"): "8",
        ("x", "seed__source"): db_migrate_transforms._TFIDF_SEED_FROM_CHILDREN_SOURCE,
    }
    with checked(violations, "backfill_write_exactly"):
        if not (got == want):
            violations.append(f"backfill_write_exactly: the backfill must write exactly the expected values, got {got!r}, want {want!r}")

    lazy = db_migrate_transforms._backfill_tfidf_parent_seed(runs.lazy(), tags.lazy(), params.lazy())
    with checked(violations, "lazy_path_return_lazyframe"):
        if not (isinstance(lazy, pl.LazyFrame)):
            violations.append(f"lazy_path_return_lazyframe: the lazy path must return a LazyFrame, got {type(lazy).__name__}")
    with checked(violations, "lazy_eager_paths_produce_same_rows"):
        if not (_same_rows(lazy.collect(), out)):
            violations.append("lazy_eager_paths_produce_same_rows: the lazy and eager paths must produce the same rows")

    if violations:
        raise AssertionError(
            f"Validation def backfill_tfidf_parent_seed failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── requirement + live logger ──────────────────────────────────────────────────


def test_sh4_uh4_owe_no_sample_abs():
    violations: list[str] = []
    for family, stage, want in (
        ("xlmr", "sh4", frozenset()),
        ("mbert", "sh4", frozenset()),
        ("xlmr", "uh4", frozenset()),
        ("xlmr", "sh2", frozenset({"sample_abs"})),
        ("byt5", "sh3", frozenset({"sample_abs"})),
    ):
        with checked(violations, f"{family}_{stage}"):
            got = required_parent_params(family, stage)
            if got != want:
                violations.append(
                    f"{family}_{stage}: sample_abs is owed only by sampling stages, never by sh4/uh4, "
                    f"want {sorted(want)}, got {sorted(got)}"
                )

    if violations:
        raise AssertionError(
            f"Validation def required_parent_params failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_eval_and_ensemble_parents_owe_no_search_or_sample_params():
    """tf4 only scores tf3's saved winners, and a "{family}-ensemble" parent trains its
    combiner on cached embeddings: neither logs a search, fold, seed or sample param, so the
    required-param check must not report them as missing one. The searched stages keep
    their requirement."""
    violations: list[str] = []
    for family, stage in (
        ("tfidf", "tf4"),
        ("xlmr-ensemble", "uh2"),
        ("byt5-ensemble", "uh3"),
        ("mbert-ensemble", "uh4"),
    ):
        with checked(violations, f"{family}_{stage}_owes_nothing"):
            got = required_parent_params(family, stage)
            if got:
                violations.append(
                    f"{family}_{stage}_owes_nothing: this parent never logs a search or sample "
                    f"param, got {sorted(got)}"
                )

    tf1 = required_parent_params("tfidf", "tf1")
    with checked(violations, "tfidf_search_stages_keep_their_set"):
        if "sample_abs" not in tf1 or required_parent_params("tfidf", "tf2") != tf1:
            violations.append(
                "tfidf_search_stages_keep_their_set: tf1 and tf2 sample and must owe the same "
                f"set with sample_abs in it, got tf1={sorted(tf1)}, "
                f"tf2={sorted(required_parent_params('tfidf', 'tf2'))}"
            )
    with checked(violations, "tf3_keeps_its_search_params"):
        tf3 = required_parent_params("tfidf", "tf3")
        if not tf3 or not tf3 < tf1:
            violations.append(
                "tf3_keeps_its_search_params: tf3 searches on the full split, so it owes a "
                f"non-empty subset of tf1's set without the sample params, got {sorted(tf3)}"
            )
    for family, stage in (("xlmr", "uh1"), ("byt5", "sh2")):
        with checked(violations, f"{family}_{stage}_still_owes_sample_abs"):
            if "sample_abs" not in required_parent_params(family, stage):
                violations.append(
                    f"{family}_{stage}_still_owes_sample_abs: a raw-text sampling stage must "
                    f"still report a lost sample_abs, got {sorted(required_parent_params(family, stage))}"
                )

    if violations:
        raise AssertionError(
            f"Validation def required_parent_params failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── unrecoverable legacy parents ───────────────────────────────────────────────

_UNRECOVERABLE = db_migrate_transforms._UNRECOVERABLE_PARAMS_SOURCE
_SUFFIX = db_migrate_transforms._PROVENANCE_SUFFIX
_ENDED = datetime(2026, 6, 23, tzinfo=timezone.utc)


def _parent_runs(lc_by_run: dict[str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run_id": list(lc_by_run),
            "run_type": ["parent"] * len(lc_by_run),
            "lc": list(lc_by_run.values()),
            "ended": [_ENDED] * len(lc_by_run),
        }
    )


def _parent_tags(shape_by_run: dict[str, tuple[str, str]]) -> pl.DataFrame:
    """stage/model_family/model_name/corpus tags for {run_id: (family, stage)}."""
    rows = []
    for run_id, (family, stage) in shape_by_run.items():
        rows += [
            (run_id, "stage", stage),
            (run_id, "model_family", family),
            (run_id, "model_name", family),
            (run_id, "corpus", "multi_lang"),
        ]
    return _params(rows)


def test_mark_unrecoverable_parent_params_marks_only_closed_pairs_still_missing():
    """A closed-set pair gets an unrecoverable marker (and no value row) only while its run
    is not deleted and its key is still missing after this pass's backfills; a run outside
    the closed set is never marked, however much it lacks."""
    runs = _parent_runs(
        {"p_marked": "active", "p_backfilled": "active", "p_deleted": "deleted", "p_outside": "active"}
    )
    pairs = pl.DataFrame(
        {
            "run_id": ["p_marked", "p_backfilled", "p_backfilled", "p_deleted"],
            "key": ["sample_abs", "seed", "n_trials", "sample_abs"],
        }
    )
    df_p = _params([("p_backfilled", "cv_splits", "5")])
    params_child = _params([])
    params_parent = _params([("p_backfilled", "seed", "42")])  # recovered in this very pass
    params_to_drop = _params([])

    violations: list[str] = []
    out = db_migrate_transforms._mark_unrecoverable_parent_params(
        runs, df_p, params_child, params_parent, params_to_drop, pairs=pairs
    )
    got = set(zip(out["run_id"].to_list(), out["key"].to_list()))
    want = {("p_marked", f"sample_abs{_SUFFIX}"), ("p_backfilled", f"n_trials{_SUFFIX}")}
    with checked(violations, "marks_exactly_the_still_missing_pairs"):
        if got != want:
            violations.append(
                "marks_exactly_the_still_missing_pairs: only closed-set pairs of live runs whose key "
                f"is still missing get a marker (not the backfilled seed, the deleted run or a run "
                f"outside the set), want {sorted(want)}, got {sorted(got)}"
            )
    with checked(violations, "marker_value_is_the_unrecoverable_source"):
        values = set(out["value"].to_list())
        if values != {_UNRECOVERABLE}:
            violations.append(
                f"marker_value_is_the_unrecoverable_source: every marker must carry {_UNRECOVERABLE!r}, "
                f"got {sorted(values)}"
            )
    with checked(violations, "no_value_row_is_written"):
        bare = [k for k in out["key"].to_list() if not k.endswith(_SUFFIX)]
        if bare:
            violations.append(
                f"no_value_row_is_written: the step must never invent a value, got value rows {bare}"
            )
    with checked(violations, "lazy_and_eager_paths_agree"):
        lazy = db_migrate_transforms._mark_unrecoverable_parent_params(
            runs.lazy(), df_p.lazy(), params_child.lazy(), params_parent.lazy(),
            params_to_drop.lazy(), pairs=pairs.lazy(),
        )
        if not isinstance(lazy, pl.LazyFrame) or not _same_rows(lazy.collect(), out):
            violations.append(
                "lazy_and_eager_paths_agree: lazy input must stay lazy and produce the same rows"
            )

    if violations:
        raise AssertionError(
            f"Validation def _mark_unrecoverable_parent_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_required_check_counts_unrecoverable_keys_as_accounted_for():
    """A key with an unrecoverable marker (stored, or proposed in this pass) leaves the
    missing-params report; an unmarked key, or a marker from any other source, stays in it."""
    shapes = {
        "stored": ("xlmr", "sh1"),
        "proposed": ("xlmr", "sh1"),
        "unmarked": ("xlmr", "sh1"),
        "other_source": ("xlmr", "sh1"),
        "partly": ("tfidf", "tf1"),
    }
    runs = _parent_runs({run_id: "active" for run_id in shapes})
    tags = _parent_tags(shapes)
    df_p = _params(
        [
            ("stored", f"sample_abs{_SUFFIX}", _UNRECOVERABLE),
            ("other_source", f"sample_abs{_SUFFIX}", "backfill:some_guess"),
            ("partly", f"n_trials{_SUFFIX}", _UNRECOVERABLE),
            ("partly", "cv_splits", "5"),
            ("partly", "seed", "42"),
        ]
    )
    params_parent = _params([("proposed", f"sample_abs{_SUFFIX}", _UNRECOVERABLE)])

    out = db_migrate_transforms._missing_required_params(
        runs, tags, df_p, _params([]), params_parent, _params([])
    )
    got = {r["run_id"]: set(r["missing_params"]) for r in out.iter_rows(named=True)}
    want = {
        "unmarked": set(required_parent_params("xlmr", "sh1")),
        "other_source": set(required_parent_params("xlmr", "sh1")),
        "partly": set(required_parent_params("tfidf", "tf1")) - {"n_trials", "cv_splits", "seed"},
    }
    violations: list[str] = []
    for run_id in shapes:
        with checked(violations, f"{run_id}_report"):
            if got.get(run_id, set()) != want.get(run_id, set()):
                violations.append(
                    f"{run_id}_report: want missing {sorted(want.get(run_id, set()))}, "
                    f"got {sorted(got.get(run_id, set()))}"
                )

    if violations:
        raise AssertionError(
            f"Validation def _missing_required_params failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unrecoverable_closed_set_is_well_formed():
    """The measured file holds distinct (run_id, key) pairs of MLflow run ids, every key one a
    parent can be required to log, and its measuring date is the one the marker records."""
    pairs = db_migrate_transforms._unrecoverable_param_pairs()
    measured = json.loads(
        db_migrate_transforms._UNRECOVERABLE_PARAMS_FILE.read_text(encoding="utf-8")
    )["measured"]
    any_required = frozenset().union(
        *(required_parent_params(family, stage) for family in (*FAMILY_KIND, "tfidf") for stage in STAGES)
    )
    violations: list[str] = []
    with checked(violations, "pairs_are_distinct"):
        if pairs.height != pairs.unique().height or pairs.height == 0:
            violations.append(
                f"pairs_are_distinct: want a non-empty set of distinct pairs, got {pairs.height} rows, "
                f"{pairs.unique().height} distinct"
            )
    with checked(violations, "run_ids_are_mlflow_ids"):
        bad = [r for r in pairs["run_id"].unique().to_list() if not re.fullmatch(r"[0-9a-f]{32}", r)]
        if bad:
            violations.append(f"run_ids_are_mlflow_ids: not a 32-hex MLflow run id: {bad[:5]}")
    with checked(violations, "keys_are_required_parent_params"):
        stray = set(pairs["key"].unique().to_list()) - any_required
        if stray:
            violations.append(
                f"keys_are_required_parent_params: no parent is ever required to log {sorted(stray)}"
            )
    with checked(violations, "marker_names_the_measuring_date"):
        if not _UNRECOVERABLE.endswith(measured):
            violations.append(
                f"marker_names_the_measuring_date: the marker {_UNRECOVERABLE!r} must end with the "
                f"file's measuring date {measured!r}"
            )

    if violations:
        raise AssertionError(
            f"Validation def _unrecoverable_param_pairs failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_log_candidate_trials_records_constant_params_but_sampled_wins():
    violations: list[str] = []
    seen: list[dict] = []
    with patch_lazy_mlflow() as mock_mlflow:
        configure_mlflow_run_ctx(mock_mlflow)
        mock_mlflow.log_params.side_effect = lambda p: seen.append(dict(p))
        cv_results = {
            "mean_test_f1_macro": np.array([0.8, 0.6]),
            "params": [{"clf__C": 1.0, "tfidf__max_df": 0.7}, {"clf__C": 0.1}],
        }
        log_candidate_trials(
            cv_results,
            seed=0,
            cv_splits=1,
            scorer_bases=TFIDF_SCORERS,
            tags={"head": "queue", "lang": "en"},
            constant_params={"tfidf__max_df": "0.95", "tfidf__max_features": "200000"},
        )
    per_child = [p for p in seen if "clf__C" in p]
    with checked(violations, "one_params_dict_per_logged_candidate"):
        if not (len(per_child) == 2):
            violations.append(f"one_params_dict_per_logged_candidate: one params dict per logged candidate child is expected, got {len(per_child)}")
    best, other = per_child
    with checked(violations, "sampled_value_beat_constant_default"):
        if not (best["tfidf__max_df"] == "0.7"):
            violations.append("sampled_value_beat_constant_default: a sampled value must beat the constant default")
    with checked(violations, "constant_param_recorded_on_every_child"):
        if not (best["tfidf__max_features"] == "200000"):
            violations.append(f"constant_param_recorded_on_every_child: a constant param must be recorded on every child, got {best.get('tfidf__max_features')!r}")
    with checked(violations, "sampled_value_win_over_constant"):
        if not (other["tfidf__max_df"] == "0.95" and other["tfidf__max_features"] == "200000"):
            violations.append("sampled_value_win_over_constant: a sampled value must win over the constant, and constants still be recorded, got "
                f"{other!r}")

    if violations:
        raise AssertionError(
            f"Validation def log_candidate_trials_records_constant_params_but_sampled_wins failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── pass-span matching ─────────────────────────────────────────────────────────

_LOG = (
    "2026-08-23 10:00:00,000 - INFO - Model: Pass start  dataset=linux-bugs  seed=111  sample_frac=0.20  n_trials=1000\n"
    "2026-08-23 18:00:00,000 - INFO - Model: Pass complete  dataset=linux_bugs  seed=111  elapsed=1.0s\n"
    "2026-08-24 09:00:00,000 - INFO - Model: Pass start  dataset=linux_bugs  seed=222  sample_frac=0.20  n_trials=200\n"
    "2026-08-25 09:00:00,000 - INFO - Model: Pass start  dataset=linux_bugs  seed=333  sample_frac=0.50  n_trials=100  top_k=20\n"
    "2026-08-26 09:00:00,000 - INFO - Model: Phase 3 start  dataset=linux_bugs  seed=444  n_trials=50\n"
    "2026-07-01 09:00:00,000 - INFO - Model: Pass start  dataset=linux_bugs  seed=9  sample_frac=0.20  n_iter=30  lang=all\n"
)


def _utc_naive(s: str) -> datetime:
    """A parent `started` the way the log's local wall clock reads, converted like the scan does."""
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S").astimezone(timezone.utc)


def test_scan_reads_both_spellings_seed_frac_and_complete_line(tmp_path):
    log = tmp_path / "model_pipeline.log"
    log.write_text(_LOG, encoding="utf-8")
    spans = sorted(db_migrate_log_backfills._scan_model_pipeline_log(log).tfidf_pass_spans)
    got = [(sp[2], sp[3], sp[4], sp[5], sp[6], sp[1] is not None) for sp in spans]
    assert got == [
        ("tf1", "linux_bugs", "9", "30", "0.2", False),  # old n_iter spelling
        ("tf1", "linux_bugs", "111", "1000", "0.2", True),  # corpus normalised, complete line paired
        ("tf1", "linux_bugs", "222", "200", "0.2", False),
        ("tf2", "linux_bugs", "333", "100", "0.5", False),  # top_k -> tf2
        ("tf3", "linux_bugs", "444", "50", None, False),  # Phase 3 has no sample_frac
    ], f"the scan must read both spellings, the seed/frac and pair the complete line, got {got!r}"


def test_backfill_tfidf_params_from_pass_spans(tmp_path):
    violations: list[str] = []
    log = tmp_path / "model_pipeline.log"
    log.write_text(_LOG, encoding="utf-8")
    scan = db_migrate_log_backfills._scan_model_pipeline_log(log)

    parents = {
        # (stage, started local) -> expectation
        "in_closed": ("tf1", "2026-08-23 15:00:00"),  # inside 111's complete-bounded span
        "after_close": ("tf1", "2026-08-23 20:00:00"),  # complete line passed, 222 not started: unplaced
        "in_open": ("tf1", "2026-08-24 20:00:00"),  # 222 runs until the next tf1 banner (none) -> cap
        "tf2_run": ("tf2", "2026-08-25 12:00:00"),
        "tf3_run": ("tf3", "2026-08-26 12:00:00"),
        "n_disagrees": ("tf1", "2026-08-24 21:00:00"),  # stored n_trials=999 vs banner 200
    }
    runs = pl.DataFrame(
        {
            "run_id": list(parents),
            "run_type": ["parent"] * len(parents),
            "started": [_utc_naive(v[1]) for v in parents.values()],
        }
    )
    tag_rows = [(r, k, v) for r, (st, _) in parents.items() for k, v in (("model_family", "tfidf"), ("stage", st), ("corpus", "linux_bugs"))]
    tags = _params(tag_rows)
    params = _params([("n_disagrees", "n_trials", "999"), ("in_closed", "sample_prc", "0.2")])
    exclude = _params([("in_open", "seed", "x")])

    out = db_migrate_log_backfills._backfill_tfidf_params_from_pass_spans(runs, tags, params, scan, exclude)
    got = {(r, k): v for r, k, v in out.iter_rows() if not k.endswith("__source")}
    want = {
        ("in_closed", "seed"): "111",
        ("in_closed", "n_trials"): "1000",  # sample_prc already stored -> not rewritten
        ("in_open", "n_trials"): "200",  # seed excluded: another step owns it
        ("in_open", "sample_prc"): "0.2",
        ("tf2_run", "seed"): "333",
        ("tf2_run", "n_trials"): "100",
        ("tf2_run", "sample_prc"): "0.5",
        ("tf3_run", "seed"): "444",
        ("tf3_run", "n_trials"): "50",  # tf3 owes no sample_prc
    }
    with checked(violations, "backfill_write_exactly"):
        if not (got == want):
            violations.append(f"backfill_write_exactly: the backfill must write exactly the expected values, got {got!r}, want {want!r}")
    with checked(violations, "span_closed_early_or_with_disagreeing"):
        if not (all(r not in {"after_close", "n_disagrees"} for r, _ in got)):
            violations.append(f"span_closed_early_or_with_disagreeing: a span closed early or with disagreeing values must not be backfilled, got {got!r}")

    lazy = db_migrate_log_backfills._backfill_tfidf_params_from_pass_spans(
        runs.lazy(), tags.lazy(), params.lazy(), scan, exclude.lazy()
    )
    with checked(violations, "lazy_path_return_lazyframe"):
        if not (isinstance(lazy, pl.LazyFrame)):
            violations.append(f"lazy_path_return_lazyframe: the lazy path must return a LazyFrame, got {type(lazy).__name__}")
    with checked(violations, "lazy_eager_paths_produce_same_rows"):
        if not (_same_rows(lazy.collect(), out)):
            violations.append("lazy_eager_paths_produce_same_rows: the lazy and eager paths must produce the same rows")

    if violations:
        raise AssertionError(
            f"Validation def backfill_tfidf_params_from_pass_spans failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
