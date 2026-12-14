# pylint: disable=too-many-lines
# Every transform of one migration pass; further splits would follow responsibility
# (runs/tags/params/metrics), which needs the user's sign-off on the file list.
"""Lazy, side-effect-free transforms of src/tracking/db_migrate.py: the run, tag, param
and metric steps, the required-key checks and the provenance helpers, plus the lazy-frame
plumbing they share (_lazy_io). Each function takes and returns polars frames; eager in,
eager out (see _lazy_io). The migration order and every write live in db_migrate.py."""

import functools
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypeAlias

import polars as pl

from src.hpo.hpo_param_contract import (
    _C_PARAMS_HIERARCHICAL,
    required_child_params,
    required_parent_params,
)
from src.schema.cohort import (
    LR_NOMINAL_PARAM,
    LR_SCHED_ON,
    LR_SCHED_PARAM,
    LR_SCHED_PEAK_PARAM,
)
from src.schema.mlflow_naming import (
    _TRIAL_PARAM_RENAME,
    AGG_MEAN,
    LANG_ALL,
    METRICS_UNTOUCHED,
    STAGE_RENAME_INDEPENDENT,
    STAGE_RENAME_SHARED,
    STAGE_RENAME_TFIDF,
)
from src.schema.mlflow_naming import STAGES as _STAGES
from src.schema.mlflow_naming import (
    ARCH_TFIDF_CHAR,
    ARCH_TFIDF_SHARED,
    TAG_ARCH,
    TAG_LINEAGE,
    arch_of_stage,
)
from utils.logging_setup import load_all_vocabs
from utils.paths import CLEANED_DATA


Frame: TypeAlias = pl.DataFrame | pl.LazyFrame


def _lazy(x: Any) -> Any:
    return x.lazy() if isinstance(x, pl.DataFrame) else x


def _eager(x: Any) -> Any:
    if isinstance(x, pl.LazyFrame):
        return x.collect(engine="streaming")
    if isinstance(x, tuple):
        return tuple(_eager(v) for v in x)
    return x


def _lazy_io(fn: Any) -> Any:
    """Run `fn` on LazyFrames. Callers passing only DataFrames (tests, audit
    scripts) get DataFrames back; any LazyFrame argument keeps the result lazy."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        frames = [
            v for v in (*args, *kwargs.values()) if isinstance(v, (pl.DataFrame, pl.LazyFrame))
        ]
        eager = bool(frames) and not any(isinstance(v, pl.LazyFrame) for v in frames)
        out = fn(*map(_lazy, args), **{k: _lazy(v) for k, v in kwargs.items()})
        return _eager(out) if eager else out

    return wrapper


def _height(lf: Frame) -> int:
    """Row count of a (possibly lazy) frame, streamed."""
    if isinstance(lf, pl.DataFrame):
        return lf.height
    return int(lf.select(pl.len()).collect(engine="streaming").item())


def _ids(lf: Frame, col: str = "run_id") -> pl.LazyFrame:
    """Distinct values of `col` as a one-column (run_id) frame, for semi/anti joins."""
    return lf.lazy().select(pl.col(col).alias("run_id")).unique()


@functools.lru_cache(maxsize=1)
def _int_lang_map() -> dict[str, str]:
    """{corpus:int_id -> lang} vocab lookup, built lazily (not at import time)
    from real ETL output on disk: this module is otherwise pure-Polars/DB
    logic with no data-directory dependency, and eagerly reading vocab files
    at import time made every function here (even the ones under test in
    tests/src/tracking/test_db_migrate_transforms.py, which never touch this map)
    fail to import in any checkout without processed corpus data on disk."""
    corpus_vocabs = {
        "multi_lang": load_all_vocabs(CLEANED_DATA / "multi_lang"),
        "linux_bugs": load_all_vocabs(CLEANED_DATA / "linux_bugs"),
    }
    return {
        f"{corpus}:{k}": v
        for corpus, vocabs in corpus_vocabs.items()
        for k, v in vocabs["language_encoded"].items()
    }

_PARAM_DROP = frozenset({"rank", "run_ts", "trial_idx"})

_SKIP_TAGS = ["head", "model_name", "model_family", "corpus"]

_NOW = datetime.now(tz=timezone.utc).replace(microsecond=0)

_STALE_CUTOFF = _NOW - timedelta(hours=3)


# runs.started/ended are stored tz-naive (UTC); use this instead of _NOW when
# writing an "ended"/"started"-shaped column so it doesn't collide with the
# naive dtype on concat (see _update_stale_children / _update_finished_parents).
_NOW_NAIVE = _NOW.replace(tzinfo=None)


# A parent started within this window may belong to a live launch: its first trial can take
# 3-15 h to log a child, so "no active children" / "no unfinished children" says nothing about it
# yet. 2026-10-16: a migration run mid-sweep retired (soft-deleted) and FINISHED the parent of a
# live sh3 launch, whose first trial then crashed on logging. Longer than the longest launch on
# record (an lb loop of 8 x 8.5 h); a childless parent older than this is stale.
#
# Status is NOT a liveness signal: sh3/uh1 launches create their parent and mark it FINISHED in
# the same second (ended == started), then log trial children hours later. The 2026-10-18 dry run
# slated the parent of a training uh1 launch (e8d8543c, first trial still running) for
# retirement because the old guard required status RUNNING.
_LIVE_PARENT_WINDOW = timedelta(days=14)


def _live_parent() -> pl.Expr:
    """True for a parent of a launch that may still be running (see _LIVE_PARENT_WINDOW): any
    parent started inside the window, whatever its status."""
    return (pl.col("run_type") == "parent") & (
        pl.col("started").dt.replace_time_zone(None) >= _NOW_NAIVE - _LIVE_PARENT_WINDOW
    )


# Head-value rename, corpus-scoped. linux_bugs' 83-class label_encoded head was
# logged as "queue" before "flattened" entered CorpusSpec.head_classes /
# CORPUS_ENSEMBLE_HEADS; CORPUS_HEAD_MAP maps both names to label_encoded, so the
# two tags name the same problem and the history should pool under the canonical
# one that sh/uh also emit.
#
# CORPUS-SCOPED IS THE WHOLE POINT: multi_lang has 12,764 runs tagged head='queue'
# where "queue" is a genuinely DIFFERENT head (10-class label_encoded, not
# linux_bugs' 83-class one). An unscoped rename would silently merge two unrelated
# heads. The tag rename itself is done (retired 2026-11-05); the metric keys that
# embed the old head are still rewritten by _rewrite_head_in_metric_key.
_HEAD_RENAME_CORPUS = "linux_bugs"

_HEAD_RENAME: dict[str, str] = {"queue": "flattened"}


# Historical test-set leakage: tf3 used to load the test split, score the refit
# pipeline on it and log test__* metrics - during phase 3, before tf4 ever ran.
# The automatic best_for_head selection never read those numbers, but a human
# steering --fixed_params/--clip_ranges between passes could see them in the
# MLflow UI, which is leakage through researcher degrees of freedom. TF3Stage no
# longer touches the test split at all; these are the rows that fix left behind.
# Scoped to tf3: tf4/sh4/uh4
# are the evaluation stages and their test__* metrics are legitimate output.
_LEAKED_TEST_STAGE = "tf3"

_LEAKED_TEST_RE = r"^test__"


# test__accuracy__{head}__{lang}__bm / test__f1__{head}__{lang}__br (uninformed
# baseline: majority-class / random-guess) are exempt from
# every pattern below: they carry the test__ prefix, and _BASES never matches
# "test" at ^, so they never enter _rename_metrics' dispatch at all (same
# exemption as tf4/sh4/uh4's other legitimate test__* output - see
# _LEAKED_TEST_RE above). _M_PAT7's __[ms]$ also only matches a single
# trailing char, so bm/br (2 chars) couldn't collide with it even if that
# exemption were ever lifted.
_BASES = r"(f1|recall|accuracy)"

_HEADS = r"(priority|type|queue|l1|l2|label)"

_LANGS = r"([a-z]{2})"

_M_PAT1 = rf"^{_BASES}_mean$"

_M_PAT2 = rf"^{_BASES}_macro$"

_M_PAT3 = r"^std_(f1)_macro$"

_M_PAT4 = rf"^{_BASES}_{_HEADS}$"

_M_PAT5 = rf"^{_BASES}_lang{_LANGS}_{_HEADS}$"

_M_PAT5D = rf"^{_BASES}_lang(\d+)_{_HEADS}$"  # integer-encoded lang, mapped via _int_lang_map()

_M_PAT6 = rf"^lang_{_LANGS}_macro_{_BASES}$"


# NOTE the tail alternation, not a character class: `ho` (holdout, tf-idf's
# per-language 75/25 refit) and the `bm`/`br` baselines are two characters. Any
# agg missing from here is DELETED, not passed through - _rename_metrics' chain
# ends in .otherwise(None) followed by a not-null filter, so an unregistered
# suffix silently loses its rows on the next migration. Keep in lockstep with
# METRIC_AGGS (src/schema/mlflow_naming.py) and mlflow_logging._M_FMT_RE.
_M_PAT7 = rf"^{_BASES}__\w+__\w+__(?:[ms]|ho)$"


# Per-trial diagnostics sharing the canonical 4-segment shape but not the
# f1/recall/accuracy bases - passed through verbatim, same as _M_PAT7's branch.
_M_PAT9 = r"^(?:converged|fit_seconds)__\w+__\w+__[ms]$"


# Mis-shaped output of this migration's own earlier PAT1 rename ("__global_all__"
# collapsed head and lang into one segment); re-renamed to the canonical form.
_M_PAT8 = rf"^{_BASES}__global_all__([ms])$"


# Legacy summary metrics that only ever lived on old-schema parent runs; these
# (and only these) may be deleted from parents. Everything else on a parent is
# either current-pipeline output (corpus lang distributions) or was created by
# an earlier run of this migration (dist__*, clipped_params) and must survive
# re-runs.
_LEGACY_PARENT_METRICS = frozenset(
    {
        "best_f1_mean",
        "final_best_f1_mean",
        "n_failed_trials",
        "candidate_f1_macro",
    }
)

_LEGACY_PARENT_RE = r"^p1_"

_CHILD_NAME = r"^trial__\d{3,4}$"


# Migration-only param aliases: old HP keys that the live logger no longer emits
# but that still appear on historical runs and must be folded into the current
# canonical param name. Kept here (not in mlflow_logging._TRIAL_PARAM_RENAME,
# which is the in-use map) so the live logger carries only currently-emitted keys.
#   l2_conditioning / head_order → model__cascade_mode: renamed to `cascade_mode`
#     in the shared encoder-config unification, then re-canonicalized 2026-08-09
#     from model__l2_cond to model__cascade_mode once the cascade gained a second
#     edge (flattened<-l1, alongside l2<-l1; see src/config/etl.py's linux_bugs
#     CorpusSpec); an "l2"-specific stored
#     name was actively misleading once one value governs both edges.
#   model__l2_cond / model__l2_weight → model__cascade_mode / model__cascade_weight:
#     rows already logged under the OLD canonical name (i.e. most historical
#     sh3/uh2 runs, which stored the canonical name directly, not a raw HP key)
#     also need remapping; check how many rows carry the old name before running
#     this against production.
_LEGACY_PARAM_RENAME: dict[str, str] = {
    "l2_conditioning": "model__cascade_mode",
    "head_order": "model__cascade_mode",
    "model__l2_cond": "model__cascade_mode",
    "model__l2_weight": "model__cascade_weight",
    "freeze_encoder": "model__train_layers",
    # Pre-rename spelling of the ByT5 parent-signal hp key, AND the pre-rename
    # (2026-08-10) stored param name itself - both now fold into the current
    # canonical stored name, byt5__parent_signal (_TRIAL_PARAM_RENAME), so the
    # value carries over unchanged, only the key changes.
    "l1_signal": "byt5__parent_signal",
    "byt5__l1_signal": "byt5__parent_signal",
}

_C_PARAMS_RENAMING = {**_TRIAL_PARAM_RENAME, **_LEGACY_PARAM_RENAME}


# Parent-param renames. n_iter/n_splits -> n_trials/cv_splits (2026-08-22): two
# similarly-spelled `n_*` params meaning "search iterations" and "CV folds" had
# to be told apart from memory at every read site. val_frac/val_prc is NOT here:
# it never affected fold size (StratifiedKFold folds are 1/cv_splits), recorded a
# constant 0.2 that described nothing, and is deleted outright (_PARAM_DROP).
_P_PARAMS_RENAMING = {
    "sample_frac": "sample_prc",
    "n_iter": "n_trials",
    "n_splits": "cv_splits",
}

_P_PARAMS = {"n_trials", "cv_splits", "seed", "sample_prc", "sample_abs", "lang_filter", "top_k"}

_P_REQUIRED_TAGS = frozenset({"stage", "corpus", "model_name", "model_family"})

_C_REQUIRED_TAGS = frozenset(
    {
        "stage",
        "corpus",
        "model_family",
        "model_name",
        "head",
        "lang",
    }
)

_KV_SCHEMA = {"run_id": pl.String, "key": pl.String, "value": pl.String}


def _pivot_tags(df: pl.LazyFrame, keys: list[str]) -> pl.LazyFrame:
    """One row per run_id, one String column per tag key in `keys` (null where
    the run has no such tag). A lazy group_by rather than DataFrame.pivot,
    which is eager-only and drops columns for keys absent from the input."""
    return (
        df.filter(pl.col("key").is_in(keys))
        .group_by("run_id")
        .agg(pl.col("value").filter(pl.col("key") == k).first().alias(k) for k in keys)
    )


def _flag(lf: pl.LazyFrame, ids: pl.LazyFrame, name: str, col: str = "run_id") -> pl.LazyFrame:
    """`lf` plus a boolean column `name`: whether lf[col] is in `ids` (a one-column
    run_id frame). The lazy replacement for `.is_in(other["run_id"].implode())`."""
    hits = ids.select(pl.col("run_id").alias(col)).unique().with_columns(pl.lit(True).alias(name))
    return lf.join(hits, on=col, how="left").with_columns(pl.col(name).fill_null(False))


# evaluation/voting.py's ENSEMBLE_TAG, repeated as a literal so this module does not import the
# evaluation package (and torch-adjacent code) just to read one tag value.
_VOTING_ARCH = "voting"


# arch values a run carries on purpose although its stage maps to another one: the voting
# ensemble, and the shared and character n-gram TF-IDF arms (tf3/tf4 stage, arch tfidf_shared /
# tfidf_char). The arms' experiments are already out of scope (_NON_HPO_EXPERIMENTS); this keeps
# their arch should such a run ever sit in an in-scope experiment.
_STAGE_INDEPENDENT_ARCHS: tuple[str, ...] = (_VOTING_ARCH, ARCH_TFIDF_SHARED, ARCH_TFIDF_CHAR)


@_lazy_io
def _rewrite_stage_tags(tags: pl.LazyFrame) -> pl.LazyFrame:
    """Migrate the stage vocabulary in the tags frame:

      * rewrite legacy `stage` values to the <arch><phase> codes: arch-dependent:
        old s1/s2/s3 → tf* for tfidf runs, sh* otherwise; s0/se1/se2 → uh* always;
      * backfill the `arch` tag (tfidf|shared|independent) from the new stage code;
      * drop the retired `lineage` tag (superseded by `arch`).

    Idempotent: values already on new codes fall through unchanged, and the `arch`
    row is recomputed (old one dropped first) so re-runs never duplicate it.
    """
    fam = tags.filter(pl.col("key") == "model_family").select(
        "run_id", pl.col("value").alias("_family")
    )
    is_tfidf = pl.col("_family").fill_null("").str.starts_with("tfidf")

    rewritten = (
        tags.join(fam, on="run_id", how="left")
        .with_columns(
            pl.when(pl.col("key") != "stage")
            .then(pl.col("value"))
            .when(pl.col("value").is_in(list(STAGE_RENAME_INDEPENDENT)))
            .then(pl.col("value").replace(STAGE_RENAME_INDEPENDENT))
            .when(is_tfidf & pl.col("value").is_in(list(STAGE_RENAME_TFIDF)))
            .then(pl.col("value").replace(STAGE_RENAME_TFIDF))
            .when((~is_tfidf) & pl.col("value").is_in(list(STAGE_RENAME_SHARED)))
            .then(pl.col("value").replace(STAGE_RENAME_SHARED))
            .otherwise(pl.col("value"))
            .alias("value")
        )
        .drop("_family")
        .filter(pl.col("key") != TAG_LINEAGE)
    )

    # A voting ensemble run carries the stage of its components but arch="voting" on purpose
    # (evaluation/voting.py sets it after create_corpus_run stamped the stage's own arch).
    # Recomputing it from the stage would silently demote the ensemble to a component's arch.
    # The same holds for every arch in _STAGE_INDEPENDENT_ARCHS.
    voting_ids = rewritten.filter(
        (pl.col("key") == TAG_ARCH) & pl.col("value").is_in(list(_STAGE_INDEPENDENT_ARCHS))
    ).select("run_id")

    arch_rows = (
        rewritten.filter((pl.col("key") == "stage") & pl.col("value").is_in(list(_STAGES)))
        .join(voting_ids, on="run_id", how="anti")
        .select(
            "run_id",
            pl.lit(TAG_ARCH).alias("key"),
            pl.col("value")
            .replace_strict({stage: arch_of_stage(stage) for stage in _STAGES})
            .alias("value"),
        )
    )

    kept = (
        _flag(rewritten, voting_ids, "_voting")
        .filter((pl.col("key") != TAG_ARCH) | pl.col("_voting"))
        .drop("_voting")
    )
    return pl.concat([kept, arch_rows]).unique(subset=["run_id", "key"])


@_lazy_io
def _extend_transformer_tags(runs: pl.LazyFrame, tags: pl.LazyFrame) -> pl.LazyFrame:
    return (
        runs.join(
            _pivot_tags(tags, _SKIP_TAGS),
            on="run_id",
            how="left",
        )
        .filter(
            pl.col("model_family").is_null()
            | pl.col("head").is_null()
            | pl.col("model_name").is_null()
        )
        .with_columns(
            pl.when(~pl.col("model_family").str.starts_with("tfidf"))
            .then(pl.lit("all"))
            .otherwise(pl.col("head"))
            .alias("head"),
            pl.when(~pl.col("model_family").str.starts_with("tfidf"))
            .then(pl.coalesce(["model_name", "model_family"]))
            .alias("model_name"),
        )
        .filter(
            pl.col("model_family").is_not_null()
            & pl.col("head").is_not_null()
            & pl.col("model_name").is_not_null()
        )
        .select("run_id", "head", "model_name")
        .unpivot(index="run_id", on=["head", "model_name"], variable_name="key")
        .filter(pl.col("value").is_not_null())
        .join(tags, on=["run_id", "key"], how="anti")
    )


@_lazy_io
def _find_childless_parents(runs: pl.LazyFrame) -> pl.LazyFrame:
    """Top-level parents with zero ACTIVE children or orphans pointing at them:
    a launch that died before its first trial, or a parent whose children were all
    soft-deleted. Soft-deleted, like every retired run. A live launch's parent
    (`_live_parent`) is skipped: it has no child until its first trial logs.

    `lc != "deleted"` on the referencing side is required: a soft-deleted child
    keeps its parent_id, so without it such a parent reads as "referenced" forever
    (seen in the 2026-08-19 audit)."""
    referenced = (
        runs.filter(pl.col("run_type").is_in(["child", "orphan"]) & (pl.col("lc") != "deleted"))
        .select(pl.col("parent_id").alias("run_id"))
        .drop_nulls()
        .unique()
    )
    return (
        runs.filter(
            (pl.col("run_type") == "parent") & (pl.col("lc") != "deleted") & ~_live_parent()
        )
        .join(referenced, on="run_id", how="anti")
        .select("run_id")
    )


def _tagged(tags: pl.LazyFrame, key: str, value: str) -> pl.LazyFrame:
    """run_ids whose `key` tag equals `value` (one-column frame)."""
    return _ids(tags.filter((pl.col("key") == key) & (pl.col("value") == value)))

_TFIDF_FAMILY = "tfidf"


@_lazy_io
def _parent_shaped_run_ids(runs: pl.LazyFrame) -> pl.LazyFrame:
    """run_id frame for every run carrying parent-level bookkeeping params: true
    parents plus "unexpected_parent" orphans (top-level, outside the active-
    experiment scope, but still parents). Without the orphan half, their old
    n_iter/n_splits/val_prc params were never renamed or dropped (2026-08-24)."""
    return runs.filter(
        (pl.col("run_type") == "parent")
        | ((pl.col("run_type") == "orphan") & (pl.col("reason") == "unexpected_parent"))
    ).select("run_id")


# Transformer-only params observed on live tfidf runs (DB inspection, 2026-08-31):
# model__input/model__pool on 20 trials from the retired tf_idf_* scripts, and
# model__cascade_mode(__source) on ~59,100 multi_lang trials from a since-fixed
# backfill scoping bug. Reporter's base-axis set is global, not
# per family, so any left in place can split a tfidf cell on a spurious base_key.
_TFIDF_TRANSFORMER_ONLY_PARAM_KEYS = frozenset(
    {
        "model__input",
        "model__pool",
        "model__cascade_mode",
        "model__cascade_mode__source",
    }
)


@_lazy_io
def _drop_transformer_only_params_from_tfidf(
    tags: pl.LazyFrame, params: pl.LazyFrame
) -> pl.LazyFrame:
    """(run_id, key) pairs to delete outright: transformer-only param keys
    (_TFIDF_TRANSFORMER_ONLY_PARAM_KEYS) logged on a model_family=="tfidf"
    run of any run_type. Not provenance-tagged -- this is a straight
    cross-family cleanup, not a value to potentially supersede later."""
    return (
        params.join(_tagged(tags, "model_family", _TFIDF_FAMILY), on="run_id", how="semi")
        .filter(pl.col("key").is_in(_TFIDF_TRANSFORMER_ONLY_PARAM_KEYS))
        .select("run_id", "key")
        .unique()
    )

_LANGUAGE_TAG_KEY = "data__language_tag"

_LANGUAGE_TAG_SOURCE = "backfill:pre_language_tag_cleaning"


@_lazy_io
def _backfill_language_tag(runs: pl.LazyFrame, params: pl.LazyFrame) -> pl.LazyFrame:
    """`data__language_tag = false` on every trial run that lacks the key.

    The live loggers (mlflow_logging.log_transformer_trial / log_candidate_trials) write the
    key since 2026-10-18 from the corpus's cleaning_meta.json. Every trial logged before then
    read text WITHOUT the <xx> language tag: cleaning's markup rule removed it (0 of 75,930
    cleaned training rows carry it), and a corpus cleaned before the fix has no
    cleaning_meta.json, which the live logger also reads as false. So a missing key means
    false; this is measured from the data, not assumed from a date. Trials are children and
    the trial-like orphans (grandchildren, children of a missing parent), never parents or
    "unexpected_parent" orphans, matching where the live loggers write it.
    Provenance-tagged, so a directly logged value always wins and a later correction can
    supersede this guess."""
    trials = runs.filter(
        (pl.col("lc") != "deleted")
        & (
            (pl.col("run_type") == "child")
            | ((pl.col("run_type") == "orphan") & (pl.col("reason") != "unexpected_parent"))
        )
    ).select("run_id")
    rows = (
        trials.join(_authoritative_run_ids(params, _LANGUAGE_TAG_KEY), on="run_id", how="anti")
        .with_columns(pl.lit(_LANGUAGE_TAG_KEY).alias("key"), pl.lit("false").alias("value"))
        .select("run_id", "key", "value")
    )
    return _with_provenance(rows, _LANGUAGE_TAG_SOURCE)

_TFIDF_SEED_FROM_CHILDREN_SOURCE = "backfill:tfidf_seed_from_children_trial_seed"

_TFIDF_SEED_FROM_OWN_SOURCE = "backfill:tfidf_tf3_seed_from_own_trial_seed"


@_lazy_io
def _backfill_tfidf_parent_seed(
    runs: pl.LazyFrame, tags: pl.LazyFrame, params: pl.LazyFrame
) -> pl.LazyFrame:
    """Recover the parent-level `seed` of tfidf parents that lost or never logged it.

      tf1/tf2: every child's trial__seed IS the pass's args.seed (_log_candidate_children
               is handed args.seed), so a parent whose children agree on exactly one
               value gets it. Disagreeing or childless parents stay missing.
      tf3:     the parent logs args.seed itself as trial__seed (its children carry the
               derived worker_seed instead, which must NOT be used).

    Exact copies, but provenance-tagged since the source is another param, not the
    lost row. Lazy: a group_by over the children, then a join."""
    parents = (
        runs.filter((pl.col("run_type") == "parent") & (pl.col("lc") != "deleted"))
        .join(_tagged(tags, "model_family", _TFIDF_FAMILY), on="run_id", how="semi")
        .join(_pivot_tags(tags, ["stage"]), on="run_id", how="left")
        .join(_authoritative_run_ids(params, "seed"), on="run_id", how="anti")
        .select("run_id", "stage")
    )
    child_seed = (
        runs.filter(pl.col("run_type") == "child")
        .select("run_id", "parent_id")
        .join(
            params.filter(pl.col("key").is_in(["trial__seed", "seed"])).select("run_id", "value"),
            on="run_id",
            how="inner",
        )
        .group_by("parent_id")
        .agg(pl.col("value").n_unique().alias("n"), pl.col("value").first().alias("value"))
        .filter(pl.col("n") == 1)
        .select(pl.col("parent_id").alias("run_id"), "value")
    )
    own_seed = params.filter(pl.col("key") == "trial__seed").select("run_id", "value")

    def _as_seed(frame: pl.LazyFrame) -> pl.LazyFrame:
        return frame.select("run_id", pl.lit("seed").alias("key"), "value")

    from_children = _as_seed(
        parents.filter(pl.col("stage").is_in(["tf1", "tf2"])).join(child_seed, on="run_id")
    )
    from_own = _as_seed(parents.filter(pl.col("stage") == "tf3").join(own_seed, on="run_id"))
    return pl.concat(
        [
            _with_provenance(from_children, _TFIDF_SEED_FROM_CHILDREN_SOURCE),
            _with_provenance(from_own, _TFIDF_SEED_FROM_OWN_SOURCE),
        ]
    )

_MISSING_LANG_SOURCE = "backfill:missing_lang_default"


@_lazy_io
def _backfill_missing_lang(runs: pl.LazyFrame, tags: pl.LazyFrame) -> pl.LazyFrame:
    """Child runs with no directly-logged 'lang' tag predate the lang-tagging
    convention: confirmed via production query: 100% of the gap is stage
    s1/s2, 0% s3, matching exactly when 'lang' was added to candidate-logging
    (log_candidate_traces' extra_tags in src/tracking/mlflow_db.py, and log_trial's
    tags in src/tracking/mlflow_logging.py). Default to 'all', the value every one of
    these would have gotten if tagged live (none show evidence of --lang
    filtering). Provenance-tagged (see _with_provenance) since this is a
    guess, not a recovered value."""
    authoritative = _authoritative_run_ids(tags, "lang")
    rows = (
        runs.filter(pl.col("run_type") == "child")
        .join(authoritative, on="run_id", how="anti")
        .select("run_id")
        .with_columns(pl.lit("lang").alias("key"), pl.lit("all").alias("value"))
    )
    return _with_provenance(rows, _MISSING_LANG_SOURCE)

_GIT_COMMIT_TAG = "mlflow.source.git.commit"


# cv_splits history, from git archaeology (2026-08-31). Three regimes:
#   era A (before a9fc696, 2026-07-19T19:59:58Z): tf1/tf2 shared
#     phase1_2_n_split=3; tf3 used phase3_cv_folds=5 -> tf1=3, tf2=3, tf3=5.
#   era B (a9fc696 .. 3800f12, 2026-07-26T16:41:20Z): the new _N_SPLITS dict
#     shipped {"tf1": 1, "tf2": 3, "tf3": 1}, a short regression.
#   era C (from 3800f12): all three raised to 5.
# tf3's era-A value is 5, NOT 1: 3800f12's comment groups tf1/tf3 but describes
# era B only.
_TFIDF_N_SPLITS_ERA_B_START = datetime(2026, 7, 19, 19, 59, 58, tzinfo=timezone.utc)

_TFIDF_N_SPLITS_ERA_C_START = datetime(2026, 7, 26, 16, 41, 20, tzinfo=timezone.utc)

_TFIDF_N_SPLITS_DEFAULT_ERA_A = {"tf1": "3", "tf2": "3", "tf3": "5"}

_TFIDF_N_SPLITS_DEFAULT_ERA_B = {"tf1": "1", "tf2": "3", "tf3": "1"}

_TFIDF_N_SPLITS_DEFAULT_ERA_C = "5"

# The stages that run a CV search at all. tf4 only scores tf3's saved winners on test, so
# no era has a fold count for it and a guessed "5" there would describe nothing.
_TFIDF_CV_STAGES = tuple(_TFIDF_N_SPLITS_DEFAULT_ERA_A)

_TFIDF_N_SPLITS_SOURCE = "backfill:tfidf_n_splits_stage_era_default"


@_lazy_io
def _backfill_tfidf_n_splits(
    runs: pl.LazyFrame, tags: pl.LazyFrame, params: pl.LazyFrame
) -> pl.LazyFrame:
    """Backfill cv_splits onto tfidf parent runs with no directly-logged
    value, defaulting by (stage, era) per the three-regime history above.
    Provenance-tagged (see _with_provenance) since this is a reconstruction,
    not a directly-logged value: a run whose cv_splits is currently just an
    earlier guess (not a directly-logged value) stays eligible for a future,
    better-informed default to supersede it."""
    candidates = (
        runs.filter((pl.col("run_type") == "parent") & pl.col("started").is_not_null())
        .join(
            tags.filter((pl.col("key") == "model_family") & (pl.col("value") == "tfidf")).select(
                "run_id"
            ),
            on="run_id",
            how="inner",
        )
        .join(_pivot_tags(tags, ["stage"]), on="run_id", how="left")
        .select("run_id", "stage", "started")
    )
    # Written directly as "cv_splits" (the current stored name, post 2026-08-22
    # rename) rather than "n_splits" + a later rename pass: this step runs AFTER
    # _rename_parent_params in apply_migrations, so a row written under the old
    # key here would never be renamed and would sit alongside the real
    # "cv_splits" params under a retired name.
    authoritative = _authoritative_run_ids(params, "cv_splits")
    started_epoch_s = pl.col("started").dt.epoch("s")
    rows = (
        candidates.join(authoritative, on="run_id", how="anti")
        .with_columns(
            pl.lit("cv_splits").alias("key"),
            pl.when(started_epoch_s < int(_TFIDF_N_SPLITS_ERA_B_START.timestamp()))
            .then(
                pl.col("stage").replace_strict(
                    _TFIDF_N_SPLITS_DEFAULT_ERA_A, default=None, return_dtype=pl.String
                )
            )
            .when(started_epoch_s < int(_TFIDF_N_SPLITS_ERA_C_START.timestamp()))
            .then(
                pl.col("stage").replace_strict(
                    _TFIDF_N_SPLITS_DEFAULT_ERA_B, default=None, return_dtype=pl.String
                )
            )
            .when(pl.col("stage").is_in(_TFIDF_CV_STAGES))
            .then(pl.lit(_TFIDF_N_SPLITS_DEFAULT_ERA_C))
            .alias("value"),
        )
        .drop_nulls("value")
        .select("run_id", "key", "value")
    )
    return _with_provenance(rows, _TFIDF_N_SPLITS_SOURCE)


@_lazy_io
def _update_ended_parents(runs: pl.LazyFrame) -> pl.LazyFrame:
    """RUNNING parents that already carry an end time become FINISHED. FAILED and KILLED
    parents keep their status: MLflow set it when the stage raised, and relabelling them
    made crashed runs look finished to every reader (three tf3 crash parents, 2026-10-21)."""
    return runs.filter(
        (pl.col("run_type") == "parent")
        & pl.col("ended").is_not_null()
        & (pl.col("status") == "RUNNING")
    ).select("run_id", pl.lit("FINISHED").alias("status"), "ended")


# ── runs:correct_naive_utc_end_times ──────────────────────────────────────────
# Until 2026-11-01, _inject wrote end_time as `ended.timestamp()` on a naive UTC value, which
# Python reads as local time: under the migration host's Europe/Zurich every end time it wrote
# moved back by the UTC offset of that date (2 h in summer time, 1 h after 2026-10-25). Where a
# run is short, the stored end now precedes its start. MEASURED on production (read-only,
# 2026-11-01): 24 runs have end_time < start_time; 10 of them (5 parents, 5 children) by less
# than a second, which is MLflow's own millisecond rounding and not this bug. The 14 parents
# below are the rest, every one 0.6 to 2.0 h, so each is exactly one shift. The set is CLOSED:
# extend it only with another measured run, never with a date range or a duration test.
_NAIVE_UTC_SHIFTED_PARENTS = frozenset(
    {
        "b2b8102968d143bcbf36ff0723e25498",
        "af9736c53a0a49c58bb6d87fccf09570",
        "2261d6d795484f1fbc92ea803a5b1758",
        "0b955692a98d48889eab29b5bf2a0687",
        "7084167713754ac4aed584eea7f17ef8",
        "6b59aafda3c643d1bf75ecc7bdc52748",
        "3246e11317304698b2953090ef13a7ad",
        "9a8573cfaed849b58a955bf47244e7cc",
        "e6ec86e8682d47f8bf5992ea9bc498d1",
        "6a2a006e153e427c964d2e51ec733b3a",
        "c0cb76907f13410d9ac088cf33eb7728",
        "a84d6ff5cb9248a2a2a89a06ba9095b4",
        "7016e1d49bce40a2bc49782b49d037a8",
        "6e079f8c37204522bd9185267648d457",
    }
)


# Shifted like the parents above, but the stored end still follows the start, so the
# `ended < started` gate cannot see it: 9ca4725b (tf4 multi_lang, 2026-10-27, CET) is 1 h early,
# MEASURED by its FAILED child, which ended 3,600.2 s after the stored parent end. Gated instead on
# the migrator's whole-second end (see _fetch_stored_run_ends). CLOSED, like the set above.
_NAIVE_UTC_SHIFTED_AFTER_START = frozenset({"9ca4725bee6c4e729a2641b767418047"})

_MIGRATION_HOST_TZ = "Europe/Zurich"


# "end_time" + _PROVENANCE_SUFFIX, spelled out because that constant is defined further down.
_END_TIME_SOURCE_KEY = "end_time__source"

_NAIVE_UTC_END_SOURCE = "correction:naive_utc_offset"


# ── runs:restore_relabelled_failed_status ─────────────────────────────────────
# Until 2026-11-01, _update_ended_parents set every ended parent that was not FINISHED to
# FINISHED, so parents MLflow had marked FAILED read as finished. Neither the change log nor a tag
# recorded which; the migrator's write is recognisable by its whole-second end_time (MLflow writes
# milliseconds). The parents below are MEASURED crashes (read-only, 2026-11-01): a whole-second
# end and a traceback in their queue log. CLOSED: extend only with a measured run. Left alone on
# purpose: cfbeebbd (tf2, 22 June: relabelled, but all 22 children FINISHED) and b568e52b (uh1,
# 30 October: whole-second end within the chance rate, complete), both ambiguous; and 21
# soft-deleted crash parents, which no reader reads and whose MLflow status (FAILED or KILLED)
# the database cannot tell. The per-run evidence is in the 2026-11-01 open-questions read-out.
_RELABELLED_FAILED_PARENTS: dict[str, str] = {
    # tf3 multi_lang/type/logreg_saga, 2026-10-21: scipy loguniform "Domain error" from a
    # zero-width clf__C range, one or two seconds after start (fixed by ab3861a).
    "c0cb76907f13410d9ac088cf33eb7728": "correction:queue_log_traceback_tf3_zero_width_bound",
    "a84d6ff5cb9248a2a2a89a06ba9095b4": "correction:queue_log_traceback_tf3_zero_width_bound",
    "7016e1d49bce40a2bc49782b49d037a8": "correction:queue_log_traceback_tf3_zero_width_bound",
    # tf4 multi_lang and linux_bugs, 2026-10-27: MlflowException from mlflow.sklearn.log_model
    # (skops untrusted types); each child FAILED (fixed by 998c1d5).
    "9ca4725bee6c4e729a2641b767418047": "correction:queue_log_traceback_tf4_skops",
    "6e079f8c37204522bd9185267648d457": "correction:queue_log_traceback_tf4_skops",
}


# "status" + _PROVENANCE_SUFFIX, spelled out for the same reason as _END_TIME_SOURCE_KEY.
_STATUS_SOURCE_KEY = "status__source"


def _whole_second_end() -> pl.Expr:
    return pl.col("end_ms").is_not_null() & (pl.col("end_ms") % 1000 == 0)


@_lazy_io
def _correct_naive_utc_end_times(
    runs: pl.LazyFrame, tags: pl.LazyFrame, stored: pl.LazyFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """(run_id, ended) rows that put the end time of every run in _NAIVE_UTC_SHIFTED_PARENTS
    and _NAIVE_UTC_SHIFTED_AFTER_START back, and the `end_time__source` tag each corrected run
    gets. `stored` is _fetch_stored_run_ends of at least the second set.

    The stored end is the true UTC wall time read as Europe/Zurich local time, so the true
    end is the stored instant's Zurich wall time read as UTC (exact across the DST change).
    Status is not touched here (runs:restore_relabelled_failed_status). Gated on the provenance
    tag (`tags` is what the database holds), and on the shift still being visible (an end before
    the start, or for the second set the whole-second end), so the step applies once.
    Soft-deleted runs are corrected too: their record is wrong in the same way."""
    whole_second = stored.filter(_whole_second_end()).select("run_id")
    corrected_already = tags.filter(pl.col("key") == _END_TIME_SOURCE_KEY).select("run_id")
    before_start = runs.filter(
        pl.col("run_id").is_in(list(_NAIVE_UTC_SHIFTED_PARENTS))
        & pl.col("ended").is_not_null()
        & (pl.col("ended") < pl.col("started"))
    )
    after_start = runs.filter(
        pl.col("run_id").is_in(list(_NAIVE_UTC_SHIFTED_AFTER_START)) & pl.col("ended").is_not_null()
    ).join(whole_second, on="run_id", how="semi")
    rows = (
        pl.concat([before_start, after_start])
        .join(corrected_already, on="run_id", how="anti")
        .select(
            "run_id",
            pl.col("ended")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(_MIGRATION_HOST_TZ)
            .dt.replace_time_zone(None)
            .alias("ended"),
        )
    )
    provenance = rows.select(
        "run_id",
        pl.lit(_END_TIME_SOURCE_KEY).alias("key"),
        pl.lit(_NAIVE_UTC_END_SOURCE).alias("value"),
    )
    return rows, provenance


@_lazy_io
def _restore_relabelled_failed_status(
    stored: pl.LazyFrame, tags: pl.LazyFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """(run_id, status=FAILED) for every run of _RELABELLED_FAILED_PARENTS that the runs table
    still holds as FINISHED with a whole-second end and that carries no `status__source` tag,
    and that tag (the run's evidence) for each. `stored` is _fetch_stored_run_ends of the set.
    A run whose status changed since, or a second run of the step, is untouched."""
    restored_already = tags.filter(pl.col("key") == _STATUS_SOURCE_KEY).select("run_id")
    rows = (
        stored.filter(
            pl.col("run_id").is_in(list(_RELABELLED_FAILED_PARENTS))
            & (pl.col("status") == "FINISHED")
            & _whole_second_end()
        )
        .join(restored_already, on="run_id", how="anti")
        .select("run_id", pl.lit("FAILED").alias("status"))
    )
    provenance = rows.select(
        "run_id",
        pl.lit(_STATUS_SOURCE_KEY).alias("key"),
        pl.col("run_id")
        .replace_strict(_RELABELLED_FAILED_PARENTS, return_dtype=pl.String)
        .alias("value"),
    )
    return rows, provenance


@_lazy_io
def _merge_run_corrections(
    runs: pl.LazyFrame, end_rows: pl.LazyFrame, status_rows: pl.LazyFrame
) -> pl.LazyFrame:
    """One (run_id, status, ended) row per run either correction touches: the corrected end
    and status where a step gives one, the stored value otherwise. _inject keeps one row per
    run, so the two steps must reach it as one row, not two competing ones."""
    ids = pl.concat([end_rows.select("run_id"), status_rows.select("run_id")]).unique()
    return (
        ids.join(runs.select("run_id", "status", "ended"), on="run_id", how="inner")
        .join(end_rows.rename({"ended": "_ended"}), on="run_id", how="left")
        .join(status_rows.rename({"status": "_status"}), on="run_id", how="left")
        .select(
            "run_id",
            pl.coalesce("_status", "status").alias("status"),
            pl.coalesce("_ended", "ended").alias("ended"),
        )
    )


@_lazy_io
def _update_stale_children(runs: pl.LazyFrame) -> pl.LazyFrame:
    return runs.filter(
        (pl.col("run_type") != "parent")
        & pl.col("ended").is_null()
        & (pl.col("started").dt.epoch("s") < int(_STALE_CUTOFF.timestamp()))
    ).select(
        "run_id",
        pl.lit("FINISHED").alias("status"),
        pl.lit(_NOW_NAIVE).alias("ended"),
    )


# A TF-IDF search parent logs its head score and its children only when its search completes, so
# a dead one with neither was killed mid-search (313f94f2, tf3, 2026-10-25), not finished.
_TFIDF_SEARCH_STAGES = ("tf1", "tf2", "tf3")

_KILLED_PARENT_SOURCE = "correction:dead_tfidf_parent_without_head_score"


def _head_score_key() -> pl.Expr:
    """metric_key("f1", head) of each row's `head`: the key TF3Stage logs on its parent and
    passes to mlflow_db.load_cross_pass_scores (lang LANG_ALL, agg AGG_MEAN)."""
    return pl.concat_str(
        [pl.lit("f1__"), pl.col("head"), pl.lit(f"__{LANG_ALL}__{AGG_MEAN}")]
    )


@_lazy_io
def _update_finished_parents(
    runs: pl.LazyFrame, tags: pl.LazyFrame, metrics: pl.LazyFrame
) -> pl.LazyFrame:
    """Dead parents (RUNNING without an end, older than the live window, no unfinished child)
    closed now: FINISHED, except a TF-IDF tf1-tf3 parent with neither its head score nor any
    child, which is KILLED. Transformer parents stay FINISHED: they are closed at creation by
    design, so their status carries no information."""
    stage_head = _pivot_tags(tags, ["stage", "head"])
    completed = (
        metrics.join(stage_head, on="run_id", how="inner")
        .filter(pl.col("key") == _head_score_key())
        .select("run_id")
    )
    has_child = (
        runs.filter(pl.col("run_type") != "parent")
        .select(pl.col("parent_id").alias("run_id"))
    )
    killed = (
        stage_head.filter(pl.col("stage").is_in(_TFIDF_SEARCH_STAGES))
        .select("run_id", pl.lit(True).alias("_killed"))
        .join(pl.concat([completed, has_child]).unique(), on="run_id", how="anti")
    )
    return (
        runs.filter((pl.col("run_type") == "parent") & pl.col("ended").is_null() & ~_live_parent())
        .join(
            runs.filter((pl.col("run_type") != "parent") & pl.col("ended").is_null())
            .select(pl.col("parent_id").alias("run_id"))
            .unique(),
            on="run_id",
            how="anti",
        )
        .join(killed, on="run_id", how="left")
        .select(
            "run_id",
            pl.when(pl.col("_killed").fill_null(False))
            .then(pl.lit("KILLED"))
            .otherwise(pl.lit("FINISHED"))
            .alias("status"),
            pl.lit(_NOW_NAIVE).alias("ended"),
        )
    )


@_lazy_io
def _killed_status_provenance(finished: pl.LazyFrame) -> pl.LazyFrame:
    """The `status__source` tag of every parent _update_finished_parents closes as KILLED."""
    return finished.filter(pl.col("status") == "KILLED").select(
        "run_id",
        pl.lit(_STATUS_SOURCE_KEY).alias("key"),
        pl.lit(_KILLED_PARENT_SOURCE).alias("value"),
    )


@_lazy_io
def _update_failed_runs(runs: pl.LazyFrame) -> pl.LazyFrame:
    return runs.filter(
        pl.col("name").str.to_lowercase().str.ends_with("_failed") & (pl.col("lc") != "deleted")
    ).select("run_id", pl.lit("deleted").alias("lc"))


def _rewrite_head_in_metric_key(key: pl.Expr, corpus: pl.Expr) -> pl.Expr:
    """Apply _HEAD_RENAME to the head segment of an already-canonical
    ``base__head__lang__m|s`` metric key, on _HEAD_RENAME_CORPUS runs only.

    Canonical keys embed the head name rather than reading it from the tag:
    _rename_metrics' _M_PAT7 branch passes them through unchanged, and its
    _M_PAT4/_M_PAT5 branches extract the head from the old key, not the tag.
    Applying this once to the chain's output covers every branch uniformly.
    """
    out = key
    for old, new in _HEAD_RENAME.items():
        out = (
            pl.when(corpus == _HEAD_RENAME_CORPUS)
            .then(out.str.replace_all(f"__{old}__", f"__{new}__", literal=True))
            .otherwise(out)
        )
    return out.alias("key")


@_lazy_io
def _rename_metrics(
    runs: pl.LazyFrame,
    tags: pl.LazyFrame,
    metrics: pl.LazyFrame,
    *,
    existing_metrics: pl.LazyFrame | None = None,
) -> pl.LazyFrame:
    """Rename old-format child metrics to the canonical ``metric__head__lang__s/m`` schema.

    ``metrics`` is the source (old-format rows from the DB).
    ``existing_metrics`` is the anti-join target: rows whose (run_id, key) already
    exist in the destination and should not be re-inserted.  Defaults to ``metrics``
    when omitted, which is the original single-DataFrame behaviour.

    Paired with _drop_metrics, which deletes the originals this re-inserts under
    the canonical name: the drop is only lossless while this step runs with it.
    """
    k = pl.col("key")
    h = pl.col("head")
    dedup_target = existing_metrics if existing_metrics is not None else metrics
    return (
        metrics.filter(~pl.col("key").is_in(METRICS_UNTOUCHED))
        .join(runs.filter(pl.col("run_type") != "parent"), on="run_id", how="inner")
        .join(
            _pivot_tags(tags, ["head", "corpus", "model_family"]),
            on="run_id",
            how="left",
        )
        .with_columns(
            pl.when(k.str.contains(_M_PAT1))
            .then(k.str.extract(_M_PAT1, 1) + "__global__all__m")
            .when(k.str.contains(_M_PAT8))
            .then(k.str.extract(_M_PAT8, 1) + "__global__all__" + k.str.extract(_M_PAT8, 2))
            .when(k.str.contains(_M_PAT2) & h.is_not_null())
            .then(k.str.extract(_M_PAT2, 1) + "__" + h + "__all__m")
            .when(k.str.contains(_M_PAT3) & h.is_not_null())
            .then(pl.lit("f1") + "__" + h + "__all__s")
            .when(k.str.contains(_M_PAT4))
            .then(k.str.extract(_M_PAT4, 1) + "__" + k.str.extract(_M_PAT4, 2) + "__all__m")
            .when(k.str.contains(_M_PAT5))
            .then(
                k.str.extract(_M_PAT5, 1)
                + "__"
                + k.str.extract(_M_PAT5, 3)
                + "__"
                + k.str.extract(_M_PAT5, 2)
                + "__m"
            )
            .when(k.str.contains(_M_PAT5D))
            .then(
                k.str.extract(_M_PAT5D, 1)
                + "__"
                + k.str.extract(_M_PAT5D, 3)
                + "__"
                + (pl.col("corpus") + ":" + k.str.extract(_M_PAT5D, 2)).replace(_int_lang_map())
                + "__m"
            )
            .when(k.str.contains(_M_PAT6) & h.is_not_null())
            .then(k.str.extract(_M_PAT6, 2) + "__" + h + "__" + k.str.extract(_M_PAT6, 1) + "__m")
            .when(k.str.contains(_M_PAT7))
            .then(k)
            .when(k.str.contains(_M_PAT9))
            .then(k)
            .otherwise(pl.lit(None))
            .alias("key")
        )
        .filter(pl.col("key").is_not_null())
        # Head rename applied to the chain's output, not as another branch, see
        # _rewrite_head_in_metric_key. test__* keys never reach here (no branch
        # matches them, so they are already None above), which is what keeps the
        # leakage purge in _drop_metrics from being undone by a rename-to-new-name.
        .with_columns(_rewrite_head_in_metric_key(pl.col("key"), pl.col("corpus")))
        .select("run_id", "key", "value")
        .join(dedup_target, on=["run_id", "key"], how="anti")
    )


@_lazy_io
def _drop_metrics(runs: pl.LazyFrame, tags: pl.LazyFrame, metrics: pl.LazyFrame) -> pl.LazyFrame:
    k = pl.col("key")
    h = pl.col("head")
    # Canonical keys embedding a renamed head on the scoped corpus: _rename_metrics
    # re-inserts them under the new head name, so the originals are superseded and
    # must go. Unlike the legacy _M_PAT* keys these already match _M_PAT7 (the
    # identity branch), which is exactly why they need naming here explicitly.
    #
    # test__* is excluded deliberately: _rename_metrics has no branch for those
    # keys, so dropping one here would delete it with nothing re-inserted. The
    # only test__* rows in the history are tf3 leaks, which leaked_test_key below
    # deletes outright (correct - they must not survive under any name). A future
    # stage that legitimately logs test__* under a renamed head would need a
    # matching rename branch added first; today tf4 has never run.
    renamed_head_key = (
        (pl.col("corpus") == _HEAD_RENAME_CORPUS)
        & ~k.str.contains(_LEAKED_TEST_RE)
        & pl.any_horizontal([k.str.contains(f"__{old}__", literal=True) for old in _HEAD_RENAME])
    )
    # Leaked tf3 test-set metrics - deleted outright, never renamed. See
    # _LEAKED_TEST_STAGE.
    leaked_test_key = (pl.col("stage") == _LEAKED_TEST_STAGE) & k.str.contains(_LEAKED_TEST_RE)
    return pl.concat(
        [
            metrics.filter(~pl.col("key").is_in(METRICS_UNTOUCHED))
            .join(runs.filter(pl.col("run_type") != "parent"), on="run_id", how="inner")
            .join(
                _pivot_tags(tags, ["head", "corpus", "model_family", "stage"]),
                on="run_id",
                how="left",
            )
            .filter(
                k.str.contains(_M_PAT1)
                | (k.str.contains(_M_PAT2) & h.is_not_null())
                | (k.str.contains(_M_PAT3) & h.is_not_null())
                | k.str.contains(_M_PAT4)
                | k.str.contains(_M_PAT5)
                | k.str.contains(_M_PAT5D)
                | (k.str.contains(_M_PAT6) & h.is_not_null())
                | k.str.contains(_M_PAT8)
                | renamed_head_key
                | leaked_test_key
            )
            .select("run_id", "key"),
            # Parents: drop ONLY known-legacy summary keys. A blanket drop here
            # destroyed current-pipeline parent metrics (corpus lang dists) and
            # this migration's own previous output (dist__*, clipped_params) on
            # re-runs - the source tags are deleted in _inject step 5, so they
            # could never be re-derived.
            metrics.join(runs.filter(pl.col("run_type") == "parent"), on="run_id", how="inner")
            .filter(
                k.is_in(_LEGACY_PARENT_METRICS)
                | k.str.contains(_LEGACY_PARENT_RE)
                | k.str.contains(_M_PAT1)
                | k.str.contains(_M_PAT2)
                | k.str.contains(_M_PAT3)
                | k.str.contains(_M_PAT4)
                | k.str.contains(_M_PAT5)
                | k.str.contains(_M_PAT5D)
                | k.str.contains(_M_PAT6)
            )
            .select("run_id", "key"),
        ]
    ).unique()


@_lazy_io
def _rename_child_runs(runs: pl.LazyFrame, tags: pl.LazyFrame) -> pl.LazyFrame:
    return (
        runs.filter(pl.col("run_type") == "child")
        .join(
            tags.filter(pl.col("key") == "model_name").select(
                "run_id", pl.col("value").alias("model_name")
            ),
            on="run_id",
            how="left",
        )
        .join(
            runs.filter(pl.col("run_type") == "parent").select(pl.col("run_id").alias("parent_id")),
            on="parent_id",
            how="inner",
        )
        .sort(["parent_id", "model_name", "started", "run_id"])
        .with_columns(pl.int_range(pl.len()).over("parent_id").alias("trial_nr"))
        .with_columns(
            pl.concat_str(
                [
                    pl.lit("trial__"),
                    pl.col("trial_nr").cast(pl.String).str.zfill(3),
                ]
            ).alias("new_name")
        )
        .filter(~pl.col("name").str.contains(_CHILD_NAME) | (pl.col("name") != pl.col("new_name")))
        .select("run_id", pl.col("new_name").alias("name"))
    )


@_lazy_io
def _rename_child_params(
    runs: pl.LazyFrame, tags: pl.LazyFrame, params: pl.LazyFrame
) -> pl.LazyFrame:
    return (
        params.join(
            runs.filter(pl.col("run_type") != "parent").select("run_id"),
            on="run_id",
            how="inner",
        )
        .with_columns(
            pl.col("key").replace(_C_PARAMS_RENAMING),
            pl.when(pl.col("key") == "freeze_encoder")
            .then(pl.lit(0).alias("value"))
            .when(pl.col("key") == "head_order")
            .then(pl.lit("soft").alias("value"))
            .when((pl.col("key") == "model__input") & (pl.col("value") == "fuLl"))
            .then(pl.lit("full").alias("value"))
            .otherwise(pl.col("value")),
        )
        .join(
            tags.filter((pl.col("key") == "corpus") & (pl.col("value") != "multi_lang")).select(
                "run_id", pl.lit(True).alias("is_hierarchical")
            ),
            on="run_id",
            how="left",
        )
        .with_columns(pl.col("is_hierarchical").fill_null(False))
        # multi_lang (flat corpus) never had a real "soft"/"hard" cascade edge to
        # condition on - sample_stage_hp's corpus_force sets cascade_mode to the
        # constant "independent" for a flat corpus today, but trials sampled
        # before that guard existed could have logged "soft"/"hard" on a
        # multi_lang run despite it changing nothing at train time. Coerce those
        # to the value they should have had, rather than nulling (unlike
        # child_weight/fusion_point below, cascade_mode is always meaningful).
        .with_columns(
            pl.when(
                ~pl.col("is_hierarchical")
                & (pl.col("key") == "model__cascade_mode")
                & pl.col("value").is_in(["soft", "hard"])
            )
            .then(pl.lit("independent"))
            .otherwise(pl.col("value"))
            .alias("value")
        )
        .with_columns(
            pl.when(~pl.col("is_hierarchical") & pl.col("key").is_in(_C_PARAMS_HIERARCHICAL))
            .then(pl.lit(None))
            .otherwise(pl.col("value"))
            .alias("value")
        )
        .filter(pl.col("value").is_not_null())
        .filter(pl.col("key").str.contains("__"))
        .select("run_id", "key", "value")
    )


@_lazy_io
def _rename_parent_params(runs: pl.LazyFrame, params: pl.LazyFrame) -> pl.LazyFrame:
    return (
        params.join(_parent_shaped_run_ids(runs), on="run_id", how="inner")
        .with_columns(
            pl.when((pl.col("key") == "lang_filter") & (pl.col("value") == "all"))
            .then(pl.lit(None))
            .otherwise(pl.col("value"))
            .alias("value"),
            pl.col("key").replace(_P_PARAMS_RENAMING),
        )
        .filter(pl.col("key").is_in(_P_PARAMS) & pl.col("value").is_not_null())
    )


@_lazy_io
def _enforce_required_tags(runs: pl.LazyFrame, tags: pl.LazyFrame) -> pl.LazyFrame:
    _all_tags = list(_P_REQUIRED_TAGS | _C_REQUIRED_TAGS)
    live_tags = tags.join(
        runs.filter(pl.col("lc") != "deleted").select("run_id", "run_type"),
        on="run_id",
        how="inner",
    )
    return (
        live_tags.select("run_id", "run_type")
        .unique()
        .join(pl.LazyFrame({"key": _all_tags}), how="cross")
        .filter(
            pl.when(pl.col("run_type") == "parent")
            .then(pl.col("key").is_in(list(_P_REQUIRED_TAGS)))
            .otherwise(pl.col("key").is_in(list(_C_REQUIRED_TAGS)))
        )
        .join(live_tags.select("run_id", "key"), on=["run_id", "key"], how="anti")
        .group_by("run_id")
        .agg(pl.col("key").alias("missing_tags"))
        .sort("run_id")
    )


@_lazy_io
def _final_params_for_required_check(
    df_p: pl.LazyFrame,
    runs: pl.LazyFrame,
    params_child: pl.LazyFrame,
    params_parent: pl.LazyFrame,
    params_to_drop: pl.LazyFrame,
) -> pl.LazyFrame:
    """Approximate final (run_id, key) set for the required-param check: df_p renamed
    the way the _rename_*_params steps rename it, minus params_to_drop, plus this
    pass's own new rows (params_child/params_parent). Value-only rewrites never add
    or remove a key, so params_value_changes is irrelevant.

    The drop is subtracted from the stored rows BEFORE the union, mirroring
    _inject's delete-then-insert order: a dropped row this pass also re-inserts (a
    recovered sample_abs replacing the fabricated one) must still count as present."""
    parent_ids = runs.filter(pl.col("run_type") == "parent").select("run_id")
    child_ids = runs.filter(pl.col("run_type") != "parent").select("run_id")
    drop_keys = params_to_drop.select("run_id", "key")
    return pl.concat(
        [
            df_p.join(parent_ids, on="run_id", how="inner")
            .with_columns(pl.col("key").replace(_P_PARAMS_RENAMING))
            .select("run_id", "key")
            .join(drop_keys, on=["run_id", "key"], how="anti"),
            df_p.join(child_ids, on="run_id", how="inner")
            .with_columns(pl.col("key").replace(_C_PARAMS_RENAMING))
            .select("run_id", "key")
            .join(drop_keys, on=["run_id", "key"], how="anti"),
            params_child.select("run_id", "key"),
            params_parent.select("run_id", "key"),
        ],
        how="diagonal_relaxed",
    ).unique()


@_lazy_io
def _enforce_required_params(
    runs: pl.LazyFrame, tags: pl.LazyFrame, params: pl.LazyFrame
) -> pl.LazyFrame:
    """Params analog of _enforce_required_tags: per run, the params it
    should have logged given its (stage, model_family, model_name,
    hierarchical-ness): via src.hpo.hpo_param_contract's
    required_child_params/required_parent_params: versus what's actually
    present. Runs already missing stage/model_family/
    model_name entirely (caught by _enforce_required_tags) have no signal to
    compute a required set from and are skipped here rather than
    double-reported under a misleading "missing every param" entry.

    Excludes runs with no `ended` timestamp (same signal _update_stale_children
    uses for "still running or abandoned mid-run"): an in-flight trial hasn't
    reached the point of sampling/logging its later-stage params yet, which is
    not a data gap to report."""
    shapes = (
        runs.filter((pl.col("lc") != "deleted") & pl.col("ended").is_not_null())
        .select("run_id", "run_type")
        .join(
            _pivot_tags(tags, ["stage", "model_family", "model_name", "corpus"]),
            on="run_id",
            how="left",
        )
        .filter(
            pl.col("stage").is_not_null()
            & pl.col("model_family").is_not_null()
            & pl.col("model_name").is_not_null()
        )
        .with_columns((pl.col("corpus") != "multi_lang").fill_null(False).alias("is_hierarchical"))
    )
    shapes_key_cols = ["run_type", "stage", "model_family", "model_name", "is_hierarchical"]
    distinct_shapes = shapes.select(shapes_key_cols).unique().collect()
    required_rows = [
        (
            row["run_type"],
            row["stage"],
            row["model_family"],
            row["model_name"],
            row["is_hierarchical"],
            key,
        )
        for row in distinct_shapes.iter_rows(named=True)
        for key in (
            required_parent_params(row["model_family"], row["stage"])
            if row["run_type"] == "parent"
            else required_child_params(
                row["stage"], row["model_family"], row["model_name"], row["is_hierarchical"]
            )
        )
    ]
    required_df = pl.LazyFrame(
        required_rows,
        schema={
            "run_type": pl.String,
            "stage": pl.String,
            "model_family": pl.String,
            "model_name": pl.String,
            "is_hierarchical": pl.Boolean,
            "key": pl.String,
        },
        orient="row",
    )
    return (
        shapes.join(required_df, on=shapes_key_cols, how="inner")
        .join(params.select("run_id", "key"), on=["run_id", "key"], how="anti")
        .group_by("run_id")
        .agg(pl.col("key").alias("missing_params"))
        .sort("run_id")
    )


@_lazy_io
def _missing_required_params(
    runs: pl.LazyFrame,
    tags: pl.LazyFrame,
    df_p: pl.LazyFrame,
    params_child: pl.LazyFrame,
    params_parent: pl.LazyFrame,
    params_to_drop: pl.LazyFrame,
) -> pl.LazyFrame:
    """_enforce_required_params over _final_params_for_required_check: the
    params:enforce_required report, one row per run still missing a required param. A key
    marked unrecoverable (params:mark_unrecoverable_parent_params, stored or proposed in
    this pass) counts as accounted for, so the report lists only gaps nobody has looked at."""
    final_params = _final_params_for_required_check(
        df_p, runs, params_child, params_parent, params_to_drop
    )
    accounted = pl.concat([final_params, _unrecoverable_marked_keys(df_p, params_parent)])
    return _enforce_required_params(runs, tags, accounted)


# ── params:mark_unrecoverable_parent_params ───────────────────────────────────
# Parent params the required-param check still found missing on 2026-11-11 on 655 parents
# started in June and July 2026, with no source left: the 2026-10-16 pass recovered what the
# children and logs hold, and the 440 xlmr sh1 parents carry no params at all. A closed set
# of (run_id, key) pairs measured on that date and stored beside this module: each pair whose
# key is still missing gets a `{key}__source` marker and no value, so the check reports it
# apart from new gaps. A marked run never counts as authoritative (_authoritative_run_ids
# needs the value row), so a source found later still writes the value and its own marker.
_UNRECOVERABLE_PARAMS_FILE = Path(__file__).with_name("db_migrate_unrecoverable_params.json")

_UNRECOVERABLE_PARAMS_SOURCE = "unrecoverable:no_source_measured_2026-11-11"


@functools.lru_cache(maxsize=1)
def _unrecoverable_param_pairs() -> pl.DataFrame:
    """The closed (run_id, key) set, read once from _UNRECOVERABLE_PARAMS_FILE."""
    measured = json.loads(_UNRECOVERABLE_PARAMS_FILE.read_text(encoding="utf-8"))["missing"]
    return pl.DataFrame(
        [(run_id, key) for run_id, keys in measured.items() for key in keys],
        schema={"run_id": pl.String, "key": pl.String},
        orient="row",
    )


@_lazy_io
def _mark_unrecoverable_parent_params(
    runs: pl.LazyFrame,
    df_p: pl.LazyFrame,
    params_child: pl.LazyFrame,
    params_parent: pl.LazyFrame,
    params_to_drop: pl.LazyFrame,
    pairs: pl.LazyFrame | None = None,
) -> pl.LazyFrame:
    """`{key}__source` marker rows, value _UNRECOVERABLE_PARAMS_SOURCE, for every closed-set
    pair (`pairs`, default the measured file) whose run is not deleted and whose key is still
    missing after this pass's backfills (params_child/params_parent). Every input is cut to
    the closed set's runs first, so the final-params union stays a few hundred runs wide."""
    pairs = _unrecoverable_param_pairs().lazy() if pairs is None else pairs
    ids = _ids(pairs)

    def scoped(lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.join(ids, on="run_id", how="semi")

    present = _final_params_for_required_check(
        scoped(df_p), scoped(runs), scoped(params_child), scoped(params_parent), scoped(params_to_drop)
    )
    return (
        pairs.join(_ids(runs.filter(pl.col("lc") != "deleted")), on="run_id", how="semi")
        .join(present.select("run_id", "key"), on=["run_id", "key"], how="anti")
        .select(
            "run_id",
            (pl.col("key") + _PROVENANCE_SUFFIX).alias("key"),
            pl.lit(_UNRECOVERABLE_PARAMS_SOURCE).alias("value"),
        )
        .unique()
    )


@_lazy_io
def _unrecoverable_marked_keys(*params: pl.LazyFrame) -> pl.LazyFrame:
    """(run_id, key) for every `{key}__source` marker that says the value is unrecoverable,
    across the given params frames (stored rows and this pass's proposed ones)."""
    return (
        pl.concat([p.select("run_id", "key", "value") for p in params])
        .filter(
            (pl.col("value") == _UNRECOVERABLE_PARAMS_SOURCE)
            & pl.col("key").str.ends_with(_PROVENANCE_SUFFIX)
        )
        .select("run_id", pl.col("key").str.strip_suffix(_PROVENANCE_SUFFIX))
        .unique()
    )


@_lazy_io
def _changed_rows(before: pl.LazyFrame, after: pl.LazyFrame) -> pl.LazyFrame:
    """Rows in `after` not already present identically in `before` (anti-join on
    run_id/key/value). Used to report real diffs for steps whose output is a
    full rewritten frame rather than a pre-filtered candidate set.

    `before` is first cut to the runs in `after`: the join key includes run_id, so
    no other row can match, and the anti-join's hash table then holds the candidate
    runs' rows instead of the whole params or tags table."""
    before = before.join(_ids(after), on="run_id", how="semi")
    return after.join(before, on=["run_id", "key", "value"], how="anti")


@_lazy_io
def _split_param_upserts(
    before: pl.LazyFrame, diff: pl.LazyFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Split a `_changed_rows(before, ...)` params diff into rows that are
    genuinely new (run_id, key) pairs: safe as an `INSERT ... ON CONFLICT DO
    NOTHING`: vs. rows whose (run_id, key) already exists in `before` with a
    different value. The params table's conflict target is (run_uuid, key), so
    the second group would silently keep the OLD value under a plain insert
    (e.g. a key rename target that happens to already exist, or a value
    coercion on an already-canonically-named key) and needs an explicit UPDATE
    instead. `before` is cut to the runs in `diff` first, as in _changed_rows."""
    existing_keys = (
        before.join(_ids(diff), on="run_id", how="semi").select("run_id", "key").unique()
    )
    new_rows = diff.join(existing_keys, on=["run_id", "key"], how="anti")
    value_changes = diff.join(existing_keys, on=["run_id", "key"], how="inner")
    return new_rows, value_changes


# Provenance convention for backfill steps that write a *guessed* value (a
# hardcoded default or heuristic, as opposed to something recovered straight
# from logs/model_pipeline.log). Without this, a
# presence-only skip-gate treats a prior guess as indistinguishable from a
# directly-logged value, so a later fix to the guess's own logic (a corrected
# default, a newly-added log parser) can never reach rows the earlier,
# wrong guess already wrote - exactly the bug that let sample_abs="2000"
# fabricate ~35 production runs for a month.
_PROVENANCE_SUFFIX = "__source"


@_lazy_io
def _authoritative_run_ids(existing: pl.LazyFrame, key: str) -> pl.LazyFrame:
    """run_ids where `key` already holds a directly-logged (non-guessed) value in
    `existing` (params or tags, same run_id/key/value schema), the set every
    provenance-aware backfill's candidate query anti-joins against. A row backfilled
    by a prior guess (tagged via `{key}__source`, see _with_provenance) is NOT
    authoritative and stays eligible for a stronger guess to supersede it."""
    marker_key = f"{key}{_PROVENANCE_SUFFIX}"
    guessed = existing.filter(pl.col("key") == marker_key).select("run_id").unique()
    return (
        existing.filter(pl.col("key") == key)
        .select("run_id")
        .unique()
        .join(guessed, on="run_id", how="anti")
    )


@_lazy_io
def _with_provenance(rows: pl.LazyFrame, source: str) -> pl.LazyFrame:
    """Append a `{key}__source` marker row for every (run_id, key) pair in `rows`,
    tagging it as a guess from `source` rather than a directly-logged value."""
    markers = (
        rows.select("run_id", "key")
        .unique()
        .with_columns(
            (pl.col("key") + _PROVENANCE_SUFFIX).alias("key"), pl.lit(source).alias("value")
        )
    )
    return pl.concat([rows, markers])


# ── runs:restore_eval_parents ─────────────────────────────────────────────────
# The two sh4 runs runs:retire_childless_parents wrongly soft-deleted (see the
# deletion-safety block above). Closed list: a run is restored only while it is still
# soft-deleted AND still carries the stage it was retired with, so the step is a no-op
# once applied and can never revive anything else.
_EVAL_PARENTS_TO_RESTORE: dict[str, str] = {
    "00b3a2a65a05468eb63e552ce709cf97": "sh4",  # xlmr
    "39e9837f9c994630a88a4693f475e491": "sh4",  # mbert
}

_RESTORE_SOURCE_KEY = "lifecycle_stage" + _PROVENANCE_SUFFIX

_RESTORE_SOURCE = "restore:eval_parent_retired_as_childless"


@_lazy_io
def _find_eval_parents_to_restore(runs: pl.LazyFrame, tags: pl.LazyFrame) -> pl.LazyFrame:
    """run_id, lc="active" for every _EVAL_PARENTS_TO_RESTORE run still soft-deleted
    whose `stage` tag still matches."""
    expected = pl.LazyFrame(
        {
            "run_id": list(_EVAL_PARENTS_TO_RESTORE),
            "stage": list(_EVAL_PARENTS_TO_RESTORE.values()),
        },
        schema={"run_id": pl.String, "stage": pl.String},
    )
    return (
        runs.filter(pl.col("lc") == "deleted")
        .select("run_id")
        .join(_pivot_tags(tags, ["stage"]), on="run_id", how="inner")
        .join(expected, on=["run_id", "stage"], how="semi")
        .select("run_id", pl.lit("active").alias("lc"))
    )


@_lazy_io
def _restore_provenance_tags(restored: pl.LazyFrame) -> pl.LazyFrame:
    """The `lifecycle_stage__source` tag every restored run carries (a tag, not a param:
    a run's params are its training config)."""
    return restored.select(
        "run_id", pl.lit(_RESTORE_SOURCE_KEY).alias("key"), pl.lit(_RESTORE_SOURCE).alias("value")
    )


# ── params:applied_lr_peak ────────────────────────────────────────────────────
# Under the LR scheduler the optimiser peaks at train__lr_sched_peak and the sampled
# model__lr is inert (src/schema/cohort.py). Legacy scheduler trials (mostly sh3/uh1,
# 2026-09-20/22, peak from evidence_default) logged the sampled value as model__lr, so
# anything reading model__lr saw an LR that never reached the optimiser. A correction
# through the provenance machinery (_apply_guessed_backfill): the sampled value
# survives in the `model__lr__source` marker.
_APPLIED_LR_PEAK_SOURCE = "correction:applied_lr_peak:sampled="


@_lazy_io
def _correct_applied_lr_peak(runs: pl.LazyFrame, params: pl.LazyFrame) -> pl.LazyFrame:
    """Rewrite model__lr to train__lr_sched_peak on active runs with train__lr_sched=on
    whose two values differ numerically, the original kept in `model__lr__source`
    ("correction:applied_lr_peak:sampled=3e-05"). Idempotent: a corrected run holds the
    peak, so it no longer differs."""
    wide = (
        runs.filter(pl.col("lc") != "deleted")
        .select("run_id")
        .join(
            _pivot_tags(params, [LR_NOMINAL_PARAM, LR_SCHED_PARAM, LR_SCHED_PEAK_PARAM]),
            on="run_id",
            how="inner",
        )
        .with_columns(
            pl.col(LR_NOMINAL_PARAM).cast(pl.Float64, strict=False).alias("_lr"),
            pl.col(LR_SCHED_PEAK_PARAM).cast(pl.Float64, strict=False).alias("_peak"),
        )
    )
    wrong = wide.filter(
        (pl.col(LR_SCHED_PARAM) == LR_SCHED_ON)
        & pl.col("_lr").is_not_null()
        & pl.col("_peak").is_not_null()
        & ((pl.col("_lr") - pl.col("_peak")).abs() > 1e-9 * pl.col("_peak").abs())
    )
    corrected = wrong.select(
        "run_id", pl.lit(LR_NOMINAL_PARAM).alias("key"), pl.col(LR_SCHED_PEAK_PARAM).alias("value")
    )
    markers = wrong.select(
        "run_id",
        pl.lit(LR_NOMINAL_PARAM + _PROVENANCE_SUFFIX).alias("key"),
        (pl.lit(_APPLIED_LR_PEAK_SOURCE) + pl.col(LR_NOMINAL_PARAM)).alias("value"),
    )
    return pl.concat([corrected, markers])
