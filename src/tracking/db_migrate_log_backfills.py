"""The log-derived backfills of src/tracking/db_migrate.py: one pass over
logs/model_pipeline.log (_scan_model_pipeline_log) and the steps that match its trial
lines and pass banners to runs (trial f1 scores, pooling/input, tfidf n_trials and
pass spans)."""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from src.schema.mlflow_naming import AGG_MEAN, LANG_ALL, MetricKey, trial_run_name
from src.tracking.db_migrate_transforms import (
    _KV_SCHEMA,
    _PROVENANCE_SUFFIX,
    _TFIDF_FAMILY,
    _authoritative_run_ids,
    _ids,
    _lazy_io,
    _pivot_tags,
    _tagged,
    _with_provenance,
)
from utils.logging_setup import model_logger as log


# src/hpo/transformer_stage_base.py's trial-summary log line. Matches e.g.:
#   "2026-08-12 02:28:22,449 - INFO - Model: [015]  corpus=linux_bugs  f1_mean=0.0637
#    f1_priority=0.1802  f1_l1=0.0500  f1_l2=0.0084  f1_flattened=0.0162  59.7s"
_LOG_TRIAL_SUMMARY_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - Model: "
    r"\[(?P<idx>\d{3})\]\s+corpus=(?P<corpus>\S+)\s+f1_mean=(?P<mean>[\d.]+)\s+"
    r"(?P<scores>.*?)\s+[\d.]+s"
)


# Every per-head score on the same trial-summary line, e.g. "f1_priority=0.1802", used
# by _backfill_trial_f1_from_logs to recover the f1 scores that never reached MLflow
# between 2026-08-22 and the canonical-key fix (see that function's docstring).
_LOG_HEAD_SCORE_RE = re.compile(r"f1_(?P<head>\w+)=(?P<val>[\d.]+)")


# Old-format trial-summary lines (removed in commit e0249bb, 2026-08-08) also
# carried pooling/input - and sometimes model - directly, e.g.:
#   "... pooling=mean  model=mbert  input=truncated  318.8s"
#   "... pooling=max  input=truncated  311.9s"  (model= not always present)
# Current-format lines never match this at all, so no date cutoff is needed,
# see _scan_model_pipeline_log.
_LOG_POOLING_INPUT_RE = re.compile(
    r"pooling=(?P<pooling>\S+)\s+(?:model=(?P<model>\S+)\s+)?input=(?P<input>\S+)"
)

_FLATTENED_LOG_MATCH_TOLERANCE_S = 120


# A parent-run banner is matched to its parent's `started` within this window: setup
# between run creation and the banner is usually seconds, but there is only one banner
# per invocation to miss, so it is more generous than the per-trial window above.
_SAMPLE_ABS_MATCH_TOLERANCE_S = 300


# TF1Stage.run()/TF2Stage.run()/TF3Stage.run()'s own "Pass start"/"Phase 3
# start" banners (src/hpo/hpo_stage_tfidf.py) - one per parent-run invocation,
# carrying the real n_iter for that specific historical sweep. Three format
# generations coexist in logs/model_pipeline.log: the oldest omits `dataset=`
# entirely (out of scope here - no reliable corpus signal on the line itself,
# same "don't guess" stance as an unmatched sample_abs banner), a middle
# generation has `dataset=` but no trailing `lang=`, and the current one has
# both - this regex accepts any of them by only requiring `dataset=`/`n_iter=`
# and treating everything after n_iter as opaque (`rest`, used only to tell
# tf1 from tf2 via the presence of `top_k=`). `dataset=` values are
# hyphenated in the log ("multi-lang") but underscored in the DB
# ("multi_lang") - normalized when parsed, not in the regex.
# Same banner, but keeping seed / sample_frac and accepting both spellings of the
# iteration count (n_iter before the 2026-08-22 rename, n_trials after), plus the
# matching "Pass complete" / "Phase 3 complete" line. Together they bound a pass in
# time, which is what lets a parent that started hours after the banner be placed.
_LOG_TFIDF_SPAN_START_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - Model: "
    r"(?P<kind>Pass start|Phase 3 start)\s+dataset=(?P<corpus>\S+)\s+seed=(?P<seed>\d+)"
    r"(?:\s+sample_frac=(?P<frac>[\d.]+))?\s+(?:n_iter|n_trials)=(?P<n>\d+)(?P<rest>.*)$"
)

_LOG_TFIDF_SPAN_END_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - Model: "
    r"(?:Pass complete|Phase 3 complete)\s+dataset=(?P<corpus>\S+)\s+seed=(?P<seed>\d+)"
)

_LOG_TFIDF_PASS_START_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ - INFO - Model: "
    r"(?P<kind>Pass start|Phase 3 start)\s+dataset=(?P<corpus>\S+)\s+seed=\d+"
    r"(?:\s+sample_frac=[\d.]+)?\s+n_iter=(?P<n_iter>\d+)(?P<rest>.*)$"
)

_TFIDF_PASS_SPAN_SOURCE = "backfill:tfidf_pass_span_from_logs"


# A pass with no complete line (interrupted, or still the last one in the log) is taken
# to end at the next pass of the same (stage, corpus), but never later than this.
_TFIDF_PASS_OPEN_SPAN_MAX_S = 7 * 86400


# A parent is created just after its pass banner; allow for clock rounding either side.
_TFIDF_PASS_SPAN_SLACK_S = 120


@_lazy_io
def _backfill_tfidf_params_from_pass_spans(
    runs: pl.LazyFrame,
    tags: pl.LazyFrame,
    params: pl.LazyFrame,
    scan: "_ModelLogScan",
    exclude: pl.LazyFrame,
) -> pl.LazyFrame:
    """Recover `seed`, `n_trials` and (tf1/tf2) `sample_prc` for tfidf parents from the
    pass-start banner whose time span contains the parent's `started`.

    _backfill_tfidf_n_iter_from_logs only pairs a banner with a parent started within
    300 s of it, but a pass creates its (model, head) parents one after another for
    hours or days, so almost none match. A pass is bounded instead by its banner and its
    complete line (or, when the log has none, the next banner of the same stage and
    corpus, capped at _TFIDF_PASS_OPEN_SPAN_MAX_S). A parent is placed only when
      * its (stage, corpus) match the span, and
      * its n_trials / sample_prc, where already stored, agree with the banner (a
        concurrent pass of another size is the failure this guards against).
    Anything else stays missing. `exclude` is the (run_id, key) rows other steps already
    produce in this pass (n_iter banner match, seed from children), so a stronger source
    is never duplicated. Provenance-tagged. Lazy: join_asof over the ~parents-sized side."""
    spans = scan.tfidf_pass_spans
    if not spans:
        return pl.LazyFrame(schema=_KV_SCHEMA)

    span_lf = (
        pl.LazyFrame(
            [
                (int(a.timestamp()), None if b is None else int(b.timestamp()), st, co, sd, n, fr)
                for a, b, st, co, sd, n, fr in spans
            ],
            schema={
                "start_s": pl.Int64, "end_s": pl.Int64, "stage": pl.String, "corpus": pl.String,
                "span_seed": pl.String, "span_n": pl.String, "span_frac": pl.String,
            },
            orient="row",
        )  # fmt: skip
        .sort("start_s")
        .with_columns(
            pl.col("start_s").shift(-1).over(["stage", "corpus"]).alias("_next_start"),
        )
        .with_columns(
            pl.coalesce(
                "end_s",
                pl.min_horizontal(
                    pl.coalesce("_next_start", pl.col("start_s") + _TFIDF_PASS_OPEN_SPAN_MAX_S),
                    pl.col("start_s") + _TFIDF_PASS_OPEN_SPAN_MAX_S,
                ),
            ).alias("end_eff")
        )
        .select("start_s", "end_eff", "stage", "corpus", "span_seed", "span_n", "span_frac")
    )

    wanted = ("seed", "n_trials", "sample_prc")
    have = {
        k: _authoritative_run_ids(params, k).with_columns(pl.lit(True).alias(f"has_{k}"))
        for k in wanted
    }
    parents = (
        runs.filter((pl.col("run_type") == "parent") & pl.col("started").is_not_null())
        .join(_tagged(tags, "model_family", _TFIDF_FAMILY), on="run_id", how="semi")
        .join(_pivot_tags(tags, ["stage", "corpus"]), on="run_id", how="left")
        .filter(pl.col("stage").is_in(["tf1", "tf2", "tf3"]) & pl.col("corpus").is_not_null())
        .select("run_id", "stage", "corpus", pl.col("started").dt.epoch("s").alias("started_s"))
    )
    for k in wanted:
        parents = parents.join(have[k], on="run_id", how="left").with_columns(
            pl.col(f"has_{k}").fill_null(False)
        )
    parents = parents.filter(
        ~(pl.col("has_seed") & pl.col("has_n_trials") & pl.col("has_sample_prc"))
    )
    known_n = params.filter(pl.col("key") == "n_trials").select(
        "run_id", pl.col("value").cast(pl.Int64, strict=False).alias("known_n")
    )
    known_prc = params.filter(pl.col("key") == "sample_prc").select(
        "run_id", pl.col("value").cast(pl.Float64, strict=False).alias("known_prc")
    )
    matched = (
        parents.sort("started_s")
        .join_asof(
            span_lf,
            left_on="started_s",
            right_on="start_s",
            by=["stage", "corpus"],
            strategy="backward",
            # Both sides are sorted on the key above (span_lf and parents), so sorted within
            # every by-group; polars cannot verify that with by= and would only warn.
            check_sortedness=False,
        )
        .filter(
            pl.col("start_s").is_not_null()
            & (pl.col("started_s") <= pl.col("end_eff") + _TFIDF_PASS_SPAN_SLACK_S)
        )
        .join(known_n, on="run_id", how="left")
        .join(known_prc, on="run_id", how="left")
        .filter(
            (pl.col("known_n").is_null() | (pl.col("known_n") == pl.col("span_n").cast(pl.Int64)))
            & (
                pl.col("known_prc").is_null()
                | pl.col("span_frac").is_null()
                | ((pl.col("known_prc") - pl.col("span_frac").cast(pl.Float64)).abs() < 1e-9)
            )
        )
    )
    out = pl.concat(
        [
            matched.filter(~pl.col("has_seed")).select(
                "run_id", pl.lit("seed").alias("key"), pl.col("span_seed").alias("value")
            ),
            matched.filter(~pl.col("has_n_trials")).select(
                "run_id", pl.lit("n_trials").alias("key"), pl.col("span_n").alias("value")
            ),
            matched.filter(
                ~pl.col("has_sample_prc")
                & (pl.col("stage") != "tf3")
                & pl.col("span_frac").is_not_null()
            ).select(
                "run_id", pl.lit("sample_prc").alias("key"), pl.col("span_frac").alias("value")
            ),
        ]
    ).join(exclude.select("run_id", "key"), on=["run_id", "key"], how="anti")
    return _with_provenance(out, _TFIDF_PASS_SPAN_SOURCE)


# Two candidate runs within tolerance of a log line, but this close to EACH
# OTHER, are treated as an unresolvable tie rather than guessing the nearer one.
_FLATTENED_AMBIGUITY_MARGIN_S = 5


@dataclass
class _ModelLogScan:
    """Every log-derived backfill's parsed rows, from one pass over
    logs/model_pipeline.log, see _scan_model_pipeline_log."""

    pooling_input: list[tuple[datetime, int, str, str]]
    tfidf_pass_starts: list[tuple[datetime, str, str, int]] = field(default_factory=list)
    # (ts, idx, {head: f1}) - every f1_<head>= score on a trial-summary line, with
    # the line's own f1_mean= field folded in under the canonical "global" head.
    trial_f1s: list[tuple[datetime, int, dict[str, float]]] = field(default_factory=list)
    # (start, end | None, stage, corpus, seed, n_trials, sample_frac | None): one row per
    # tfidf pass-start banner, `end` from the matching complete line when the log has one.
    tfidf_pass_spans: list[tuple[datetime, datetime | None, str, str, str, str, str | None]] = (
        field(default_factory=list)
    )


def _scan_model_pipeline_log(log_path: Path) -> _ModelLogScan:
    """Single pass over logs/model_pipeline.log (182MB+ and growing, see
    utils/logging_setup.py's un-rotated FileHandler) feeding every
    log-derived backfill this migration performs, so the file is read once
    total instead of once per backfill. Each line is tried against the
    trial-summary pattern (yielding the f1 scores and, depending on log era,
    pooling/input) and the TFIDF pass patterns: mutually exclusive per line by
    construction (trial lines start "[NNN]", pass lines "Pass start"/"Phase 3
    start" or their "complete" counterparts), so trying both per line is safe and
    never double-parses one line two ways.

    Timestamps in the log are local server wall-clock time (plain
    "%(asctime)s", no tz-aware formatter in utils/logging_setup.py); runs.ended/
    started in the migration's `runs` frame is UTC (see _STALE_CUTOFF's
    epoch-second comparison). strptime(...).astimezone(timezone.utc) on a
    naive datetime is interpreted by Python as system-local time, which is
    what we want here since the log and the migration run on the same
    host/timezone.
    """
    trial_f1s: list[tuple[datetime, int, dict[str, float]]] = []
    pooling_input: list[tuple[datetime, int, str, str]] = []
    tfidf_pass_starts: list[tuple[datetime, str, str, int]] = []
    # Mutable [start, end, stage, corpus, seed, n, frac] rows; `open_spans` maps
    # (corpus, seed) to the latest start still waiting for its complete line (a resumed
    # sweep re-logs the same seed, so a restart supersedes its interrupted predecessor).
    span_rows: list[list] = []
    open_spans: dict[tuple[str, str], int] = {}
    if not log_path.exists():
        return _ModelLogScan(pooling_input, tfidf_pass_starts, trial_f1s)

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _LOG_TRIAL_SUMMARY_RE.match(line)
            if m:
                ts_utc = _log_ts_utc(m.group("ts"))
                idx = int(m.group("idx"))
                scores = m.group("scores")
                # Collected for every corpus and family: the metric-key regression this
                # recovers from hit all of them. "mean" is the line's own f1_mean= field,
                # which the canonical schema calls the "global" head.
                head_scores = {
                    hm.group("head"): float(hm.group("val"))
                    for hm in _LOG_HEAD_SCORE_RE.finditer(scores)
                }
                head_scores[_GLOBAL_HEAD] = float(m.group("mean"))
                trial_f1s.append((ts_utc, idx, head_scores))
                pi_m = _LOG_POOLING_INPUT_RE.search(scores)
                if pi_m:
                    pooling_input.append((ts_utc, idx, pi_m.group("pooling"), pi_m.group("input")))
                continue
            tm = _LOG_TFIDF_PASS_START_RE.match(line)
            if tm:
                tfidf_pass_starts.append(
                    (
                        _log_ts_utc(tm.group("ts")),
                        _tfidf_pass_stage(tm.group("kind"), tm.group("rest")),
                        tm.group("corpus").replace("-", "_"),
                        int(tm.group("n_iter")),
                    )
                )
            if " Pass " in line or " Phase 3 " in line:
                _record_pass_span(line, span_rows, open_spans)
    return _ModelLogScan(
        pooling_input,
        tfidf_pass_starts,
        trial_f1s,
        tfidf_pass_spans=[tuple(r) for r in span_rows],  # type: ignore[misc]
    )


def _log_ts_utc(ts: str) -> datetime:
    """A log line's local wall-clock timestamp as UTC, see _scan_model_pipeline_log."""
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").astimezone(timezone.utc)


def _tfidf_pass_stage(kind: str, rest: str) -> str:
    """tf3 for a "Phase 3 start" banner; tf2 when the banner carries top_k=, else tf1."""
    if kind == "Phase 3 start":
        return "tf3"
    return "tf2" if "top_k=" in rest else "tf1"


def _record_pass_span(
    line: str, span_rows: list[list], open_spans: dict[tuple[str, str], int]
) -> None:
    """Open a span row for a pass-start banner, or close the open span of the same
    (corpus, seed) on its complete line."""
    sm = _LOG_TFIDF_SPAN_START_RE.match(line)
    if sm:
        corpus, frac = sm.group("corpus").replace("-", "_"), sm.group("frac")
        open_spans[(corpus, sm.group("seed"))] = len(span_rows)
        span_rows.append(
            [
                _log_ts_utc(sm.group("ts")),
                None,
                _tfidf_pass_stage(sm.group("kind"), sm.group("rest")),
                corpus,
                sm.group("seed"),
                sm.group("n"),
                str(float(frac)) if frac else None,
            ]
        )
        return
    em = _LOG_TFIDF_SPAN_END_RE.match(line)
    if em:
        span_idx = open_spans.pop((em.group("corpus").replace("-", "_"), em.group("seed")), None)
        if span_idx is not None:
            span_rows[span_idx][1] = _log_ts_utc(em.group("ts"))


_GLOBAL_HEAD = "global"


# Provenance marker source for _backfill_trial_f1_from_logs - see its docstring for
# why a log-recovered value is tagged here when the other log-derived backfills are not.
_TRIAL_F1_LOG_SOURCE = "trial_f1_from_logs"


def _match_log_lines_to_runs(
    parsed: "list[tuple[datetime, int, Any]]",
    by_name: "dict[str, list[tuple[str, int]]]",
) -> "tuple[list[tuple[str, Any]], int, int]":
    """Match parsed (timestamp, trial index, payload) log lines to candidate runs.

    A trial-summary log line carries no run_id, stage or model_family, only a
    per-stage-invocation trial index ([NNN], which resets every stage run) and a
    timestamp. So matching is: candidate child runs named "trial__{idx:03d}",
    disambiguated by nearest `ended` timestamp within
    _FLATTENED_LOG_MATCH_TOLERANCE_S. A line with no candidate in that window, or
    with two candidates within _FLATTENED_AMBIGUITY_MARGIN_S of each other, is
    skipped and counted rather than guessed.

    Returns (matches, n_unmatched, n_ambiguous). Matches are returned as a LIST of
    (run_id, payload) in log order rather than a dict, because callers disagree on
    what a repeat match for one run means: the flattened backfill keeps the max, the
    others keep the last. Extracted from the three backfills that each carried their
    own copy of this loop.
    """
    matches: list[tuple[str, Any]] = []
    n_unmatched = 0
    n_ambiguous = 0
    for ts_utc, idx, payload in parsed:
        pool = by_name.get(trial_run_name(idx))
        if not pool:
            n_unmatched += 1
            continue
        ts_epoch_s = int(ts_utc.timestamp())
        ranked = sorted((abs(ended_epoch_s - ts_epoch_s), run_id) for run_id, ended_epoch_s in pool)
        best_gap, best_run_id = ranked[0]
        if best_gap > _FLATTENED_LOG_MATCH_TOLERANCE_S:
            n_unmatched += 1
            continue
        if len(ranked) > 1 and (ranked[1][0] - best_gap) < _FLATTENED_AMBIGUITY_MARGIN_S:
            n_ambiguous += 1
            continue
        matches.append((best_run_id, payload))
    return matches, n_unmatched, n_ambiguous

_METRIC_ROW_SCHEMA = {"run_id": pl.String, "key": pl.String, "value": pl.Float64, "step": pl.Int64}


def _trials_by_name(candidates: pl.LazyFrame) -> dict[str, list[tuple[str, int]]]:
    """{run name: [(run_id, ended epoch s)]} for _match_log_lines_to_runs. Epoch
    seconds rather than datetime arithmetic: `ended` is naive-UTC while parsed
    log timestamps are tz-aware, so epoch seconds sidestep the mismatch."""
    by_name: dict[str, list[tuple[str, int]]] = defaultdict(list)
    rows = candidates.select(
        "run_id", "name", pl.col("ended").dt.epoch("s").alias("ended_epoch_s")
    ).collect()
    for run_id, name, ended_epoch_s in rows.iter_rows():
        by_name[name].append((run_id, ended_epoch_s))
    return by_name


def _trial_candidates(runs: pl.LazyFrame) -> pl.LazyFrame:
    return runs.filter(
        (pl.col("run_type") == "child")
        & pl.col("name").str.starts_with("trial__")
        & pl.col("ended").is_not_null()
    )


@_lazy_io
def _backfill_trial_f1_from_logs(
    runs: pl.LazyFrame, metrics: pl.LazyFrame, scan: _ModelLogScan
) -> "tuple[pl.LazyFrame, pl.LazyFrame]":
    """Recover the f1 scores transformer trials computed but never logged, from
    logs/model_pipeline.log's trial-summary lines.

    Between commit fecbd11 (2026-08-22) and the canonical-key fix, every transformer
    trial logged ZERO classification metrics: training_loop.py still emitted flat
    "f1_mean"/"f1_priority" names that mlflow_logging silently dropped. The console
    line is rendered from the in-memory dict and was unaffected, so local runs still
    have the scores on disk.

    Recoverable: f1__global__all__m (from f1_mean=) and f1__<head>__all__m per
    f1_<head>= token, ROUNDED to the log's %.4f. Never recoverable: accuracy__*,
    recall__* and every per-language metric (never printed). Colab runs are out of
    reach (they print to the notebook, not this FileHandler's log).

    Unscoped by corpus/family; idempotent per (run_id, key), since affected runs
    already hold val_loss and may since have gained some canonical metrics.

    Returns (metric_rows, provenance_param_rows). Unlike the other log backfills
    these ARE provenance-tagged, because a full-precision source (a saved notebook,
    a checkpoint's metrics dict) could legitimately supersede the rounded value; the
    markers are params because a metric row cannot hold a string."""
    parsed = scan.trial_f1s
    empty_metrics = pl.LazyFrame(schema=_METRIC_ROW_SCHEMA)
    empty_params = pl.LazyFrame(schema=_KV_SCHEMA)
    if not parsed:
        return empty_metrics, empty_params

    matches, n_unmatched, n_ambiguous = _match_log_lines_to_runs(
        parsed, _trials_by_name(_trial_candidates(runs))
    )
    # Per-(run, key) presence gate, built once, only for the matched runs.
    matched_ids = pl.LazyFrame({"run_id": [r for r, _ in matches]}, schema={"run_id": pl.String})
    already_have = set(
        metrics.filter(pl.col("key").str.starts_with("f1__"))
        .join(matched_ids.unique(), on="run_id", how="semi")
        .select("run_id", "key")
        .unique()
        .collect()
        .iter_rows()
    )
    best: dict[tuple[str, str], float] = {}
    n_skipped_present = 0
    for run_id, head_scores in matches:
        for head, value in head_scores.items():
            # Through MetricKey, not an f-string: a head token scraped off a log line
            # is untrusted, and a malformed one must raise here rather than be written
            # as a key db_migrate's own rename pass would later drop.
            key = str(MetricKey("f1", head, LANG_ALL, AGG_MEAN))
            if (run_id, key) in already_have:
                n_skipped_present += 1
                continue
            # Repeat matches for one run (a rerun writing the same trial index) keep
            # the max.
            best[(run_id, key)] = max(best.get((run_id, key), value), value)

    log.info(
        "trial_f1_log_backfill: %d log lines parsed, %d matched, %d unmatched "
        "(no candidate in window), %d ambiguous (tied candidates), %d metrics recovered, "
        "%d skipped (already present)",
        len(parsed),
        len(matches),
        n_unmatched,
        n_ambiguous,
        len(best),
        n_skipped_present,
    )
    if not best:
        return empty_metrics, empty_params

    metric_rows = pl.LazyFrame(
        [(run_id, key, value, 0) for (run_id, key), value in best.items()],
        schema=_METRIC_ROW_SCHEMA,
        orient="row",
    )
    provenance_rows = pl.LazyFrame(
        [(run_id, f"{key}{_PROVENANCE_SUFFIX}", _TRIAL_F1_LOG_SOURCE) for (run_id, key) in best],
        schema=_KV_SCHEMA,
        orient="row",
    )
    return metric_rows, provenance_rows


@_lazy_io
def _backfill_pooling_input_from_logs(
    runs: pl.LazyFrame, tags: pl.LazyFrame, params: pl.LazyFrame, scan: _ModelLogScan
) -> pl.LazyFrame:
    """Recover model__pool/model__input from OLD-format trial-summary lines, which
    printed "pooling=... [model=...] input=..." before commit e0249bb (2026-08-08)
    switched to the generic swept-keys rendering. Current-format lines never match
    _LOG_POOLING_INPUT_RE, so no date cutoff is needed. Same idx + timestamp
    matching, ambiguity handling and idempotency as _backfill_trial_f1_from_logs;
    not corpus-scoped. Tfidf trials are no candidates: both keys are transformer-only,
    and params:drop_transformer_only_params_from_tfidf deletes them from tfidf runs, so
    a match there was inserted and deleted on alternate passes."""
    parsed = scan.pooling_input
    if not parsed:
        return pl.LazyFrame(schema=_KV_SCHEMA)

    candidates = (
        _trial_candidates(runs)
        .join(_tagged(tags, "model_family", _TFIDF_FAMILY), on="run_id", how="anti")
        .join(
            _ids(params.filter(pl.col("key").is_in(["model__pool", "model__input"]))),
            on="run_id",
            how="anti",
        )
    )
    matches, n_unmatched, n_ambiguous = _match_log_lines_to_runs(
        [(ts_utc, idx, (pooling, inp)) for ts_utc, idx, pooling, inp in parsed],
        _trials_by_name(candidates),
    )
    best_per_run: dict[str, tuple[str, str]] = dict(matches)

    log.info(
        "pooling_input_log_backfill: %d log lines parsed, %d runs matched, "
        "%d unmatched (no candidate in window), %d ambiguous (tied candidates)",
        len(parsed),
        len(best_per_run),
        n_unmatched,
        n_ambiguous,
    )
    rows = [
        (run_id, key, value)
        for run_id, (pooling, inp) in best_per_run.items()
        for key, value in (("model__pool", pooling), ("model__input", inp))
    ]
    return pl.LazyFrame(rows, schema=_KV_SCHEMA, orient="row")


def _match_banners_to_parents(
    banners: "list[tuple[datetime, tuple, int]]",
    by_key: "dict[tuple, list[tuple[str, int]]]",
) -> "tuple[dict[str, int], int, int, int]":
    """Match stage-start banners (ts, key, value) to parent runs grouped by the same
    key ({key: [(run_id, started epoch s)]}) by nearest `started` within
    _SAMPLE_ABS_MATCH_TOLERANCE_S. A tie (candidates within
    _FLATTENED_AMBIGUITY_MARGIN_S of each other) is still recovered for every tied
    run when every banner of that key inside the tolerance window reports the same
    value: whichever pairing is right, the answer is identical. Used by the tfidf
    n_iter backfill. Returns (best_per_run, n_unmatched, n_ambiguous,
    n_ambiguous_recovered)."""
    banners_by_key: dict[tuple, list[tuple[datetime, int]]] = defaultdict(list)
    for ts_utc, key, value in banners:
        banners_by_key[key].append((ts_utc, value))

    best_per_run: dict[str, int] = {}
    n_unmatched = n_ambiguous = n_ambiguous_recovered = 0
    for ts_utc, key, value in banners:
        pool = by_key.get(key)
        if not pool:
            n_unmatched += 1
            continue
        ts_epoch_s = int(ts_utc.timestamp())
        ranked = sorted(
            (abs(started_epoch_s - ts_epoch_s), run_id) for run_id, started_epoch_s in pool
        )
        best_gap, best_run_id = ranked[0]
        if best_gap > _SAMPLE_ABS_MATCH_TOLERANCE_S:
            n_unmatched += 1
            continue
        tied = [run_id for gap, run_id in ranked if gap - best_gap < _FLATTENED_AMBIGUITY_MARGIN_S]
        if len(tied) == 1:
            best_per_run[best_run_id] = value
            continue
        n_ambiguous += 1
        nearby_values = {
            v
            for ts2, v in banners_by_key[key]
            if abs((ts2 - ts_utc).total_seconds()) <= _SAMPLE_ABS_MATCH_TOLERANCE_S
        }
        if len(nearby_values) == 1:
            n_ambiguous_recovered += 1
            for run_id in tied:
                best_per_run[run_id] = value
    return best_per_run, n_unmatched, n_ambiguous, n_ambiguous_recovered


def _parents_by_key(
    candidates: pl.LazyFrame, key_cols: list[str]
) -> "dict[tuple, list[tuple[str, int]]]":
    by_key: dict[tuple, list[tuple[str, int]]] = defaultdict(list)
    rows = candidates.select(
        "run_id", *key_cols, pl.col("started").dt.epoch("s").alias("started_epoch_s")
    ).collect()
    for run_id, *key, started_epoch_s in rows.iter_rows():
        by_key[tuple(key)].append((run_id, started_epoch_s))
    return by_key


@_lazy_io
def _backfill_tfidf_n_iter_from_logs(
    runs: pl.LazyFrame, tags: pl.LazyFrame, params: pl.LazyFrame, scan: _ModelLogScan
) -> pl.LazyFrame:
    """Recover n_trials for TFIDF parents missing it, from TF1/TF2/TF3's own "Pass
    start"/"Phase 3 start" banners (_LOG_TFIDF_PASS_START_RE), matched by (stage,
    corpus) and nearest `started` (_match_banners_to_parents). Log-recovered, so no
    provenance marker.

    Writes the canonical `n_trials` key directly, not the banner's `n_iter`: this
    runs after _rename_parent_params, so an `n_iter` row inserted here would sit
    unrenamed until the next pass (seen live 2026-08-30)."""
    parsed = scan.tfidf_pass_starts
    if not parsed:
        return pl.LazyFrame(schema=_KV_SCHEMA)

    candidates = (
        runs.filter((pl.col("run_type") == "parent") & pl.col("started").is_not_null())
        .join(_tagged(tags, "model_family", "tfidf"), on="run_id", how="semi")
        .join(_pivot_tags(tags, ["stage", "corpus"]), on="run_id", how="left")
        .filter(pl.col("stage").is_in(["tf1", "tf2", "tf3"]))
        .join(_ids(params.filter(pl.col("key") == "n_iter")), on="run_id", how="anti")
    )
    best_per_run, n_unmatched, n_ambiguous, n_ambiguous_recovered = _match_banners_to_parents(
        [(ts, (stage, corpus), n_iter) for ts, stage, corpus, n_iter in parsed],
        _parents_by_key(candidates, ["stage", "corpus"]),
    )

    log.info(
        "tfidf_n_iter_log_backfill: %d pass-start banners parsed, %d runs matched "
        "(%d via tied-but-agreeing candidates), %d unmatched (no candidate in "
        "window), %d ambiguous and disagreeing (left unmatched)",
        len(parsed),
        len(best_per_run),
        n_ambiguous_recovered,
        n_unmatched,
        n_ambiguous - n_ambiguous_recovered,
    )
    return pl.LazyFrame(
        [(run_id, "n_trials", str(value)) for run_id, value in best_per_run.items()],
        schema=_KV_SCHEMA,
        orient="row",
    )
