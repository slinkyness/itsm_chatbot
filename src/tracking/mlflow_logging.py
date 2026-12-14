"""
src/tracking/mlflow_logging.py: how HPO trials are written to MLflow: experiment names per
family (EXPERIMENT_BY_FAMILY), parent-run creation (create_corpus_run, base_tags), one child
run per transformer trial (log_transformer_trial) or failed trial (log_trial_failure), and
one child run per TF-IDF search candidate (log_candidate_trials), all in the unified
{base}__{head}__{lang}__{m|s} metric and model__/train__/trial__ param naming of
src/schema/mlflow_naming.py.

Callers are chiefly the HPO stages (src/hpo/hpo_stage_*.py); phase-four eval runs are logged
by the stages themselves. Readers: src/tracking/trial_frames.py and everything built on it.
mlflow and torch are imported lazily, so the EXPERIMENT_* constants stay importable from WASM
notebooks.
"""

from __future__ import annotations

import math
import re
import time
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional

import numpy as np

from src.config.model import ALL_CORPORA
from src.schema.mlflow_naming import (
    _TRIAL_PARAM_DROP,
    _TRIAL_PARAM_RENAME,
    AGG_MEAN,
    AGG_STD,
    EARLY_STOPPED_METRIC,
    EPOCHS_RUN_METRIC,
    LANG_ALL,
    METRIC_AGGS,
    METRIC_BASES,
    METRIC_BATCH_LOSS_KEY,
    METRIC_BATCH_LR_KEY,
    METRIC_CONVERGED,
    METRIC_DIAGNOSTIC_BASES,
    METRIC_FIT_SECONDS,
    METRIC_LOSS_PREFIX,
    METRICS_UNTOUCHED,
    ORACLE_PARENT_METRIC_PREFIX,
    TAG_ARCH,
    TAG_CONVERGED,
    TAG_ENSEMBLE_MEMBERS,
    MetricKey,
    OracleParentMetricKey,
    arch_of_stage,
    corpus_run_name,
    trial_run_name,
)
from utils.logging_setup import model_logger as log

if TYPE_CHECKING:
    from src.schema.training import TrainRuntime
    from src.schema.trial_request import TrialOutcome

# mlflow (plus mlflow.entities.Metric / mlflow.tracking.MlflowClient) is
# imported lazily inside log_transformer_trial (the only function here that
# needs it) rather than at module level - EXPERIMENT_TFIDF/MBERT/XLMR/BYT5/
# EXPERIMENT_BY_FAMILY below are plain string constants every eda/*.py WASM
# notebook imports just for experiment names, and mlflow (no WASM wheel)
# broke page bootstrap even for those DB-free constants. log_transformer_trial
# no longer needs src.model.train_runtime at all - its TrainRuntime/TrialOutcome
# are passed in by the caller now (see its signature) instead of being read
# back from a module-global, so the same eager-torch-import WASM-bootstrap
# hazard that used to apply to src.model.train_runtime here doesn't anymore.
# log_candidate_trials/log_trial_failure only need mlflow itself.
# create_corpus_run/find_or_create_run-style functions
# that only call methods on an already-constructed `client` param need no
# import at all - their `client: mlflow.MlflowClient` hints are lazy via
# `from __future__ import annotations` above.


# mlflow.tracking.MlflowClient.log_batch caps metrics per call - chunk large
# batch-loss series (one point per training batch) instead of one call each.
_LOG_BATCH_CHUNK = 1000

# ---------------------------------------------------------------------------
# Experiment names - one per model family
# ---------------------------------------------------------------------------

EXPERIMENT_TFIDF = "ticket_cls_tfidf"
EXPERIMENT_MBERT = "ticket_cls_mbert"
EXPERIMENT_XLMR = "ticket_cls_xlmr"
EXPERIMENT_BYT5 = "ticket_cls_byt5"

EXPERIMENT_BY_FAMILY: dict = {
    "tfidf": EXPERIMENT_TFIDF,
    "mbert": EXPERIMENT_MBERT,
    "xlmr": EXPERIMENT_XLMR,
    "byt5": EXPERIMENT_BYT5,
}

# ---------------------------------------------------------------------------
# MLflow logging helpers - unified {base}__{head}__{lang}__{m|s} schema
# ---------------------------------------------------------------------------

# Reverse of _TRIAL_PARAM_RENAME - used when reading params back from MLflow (the trial
# re-run tooling imports it from here).
_TRIAL_PARAM_REVERSE: dict[str, str] = {v: k for k, v in _TRIAL_PARAM_RENAME.items()}

_M_FMT_RE = re.compile(rf"^({'|'.join(METRIC_BASES)})__\w+__\w+__({'|'.join(METRIC_AGGS)})$")
# Per-trial diagnostics that share the canonical 4-segment shape but are not
# head-scoped scores (convergence fraction, per-candidate fit time). Recognized
# so they pass _validate_trial_metrics rather than being rejected as unknown.
_M_DIAG_RE = re.compile(rf"^({'|'.join(METRIC_DIAGNOSTIC_BASES)})__\w+__\w+__(m|s|ho)$")


def _rename_trial_params(hp: Dict) -> Dict:
    """Rename HP keys to the unified model__/trial__/byt5__ namespace."""
    out: Dict = {}
    for k, v in hp.items():
        if k in _TRIAL_PARAM_DROP:
            continue
        new_k = _TRIAL_PARAM_RENAME.get(k)
        if new_k is None:
            if "__" in k:
                # Already namespaced (e.g. a runtime param written directly
                # under its stored name - see mlflow_schema.py's comment on
                # train__* params) - nothing to rename, pass through as-is.
                out[k] = v
                continue
            log.warning("metric naming unknown %s", k)
            continue
        out[new_k] = v
    return out


def _validate_trial_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    """Check every metric key is one this schema recognises, and return them as-is.

    There is deliberately no renaming left here. Both producers build canonical
    `{base}__{head}__{lang}__{agg}` names through MetricKey at the source,
    src/hpo/hpo_stage_tfidf.py for tf*, src/model/training_loop.py's _compute_head_metrics /
    accumulate_lang_metrics for sh*/uh*, so a key arriving in any other shape means a
    producer is wrong, not that it needs translating.

    It raises rather than dropping because dropping is what hid the real bug: this
    function used to end in a silent `else: # unrecognised key: omit`, and when the
    transformer producer was left emitting flat `f1_mean`/`f1_priority` names, every
    transformer trial logged zero classification metrics for weeks with no exception,
    no warning and no tag. A wrong key must stop the trial, not vanish from it.
    """
    for k in metrics:
        if k in METRICS_UNTOUCHED:
            continue
        if _M_FMT_RE.match(k) or _M_DIAG_RE.match(k):
            continue
        # The teacher-forcing variant's true-parent scores: a canonical MetricKey under its
        # own prefix (OracleParentMetricKey), parsed by the same strict validator.
        if OracleParentMetricKey.parse(k) is not None:
            continue
        raise ValueError(
            f"non-canonical metric key {k!r}: expected a "
            "{base}__{head}__{lang}__{agg} name built via src.schema.mlflow_naming.MetricKey, "
            f"a diagnostic base {METRIC_DIAGNOSTIC_BASES}, its "
            f"{ORACLE_PARENT_METRIC_PREFIX} form, or one of {sorted(METRICS_UNTOUCHED)}"
        )
    return dict(metrics)


def device_name(cuda: bool = True, device: Any = None) -> str:
    """GPU model if CUDA is available on THIS process AND `cuda` is True, else the CPU model.

    `cuda=False` is for CPU-only training paths (TF-IDF): the process may sit on a
    CUDA-capable box, but the trial itself never touches the GPU, so tagging it with a
    GPU name would be misleading.

    `device` (a torch.device or its string) names the device the run actually used and
    takes precedence: a transformer trial forced onto the CPU on a GPU box gets the CPU
    model, and a cuda:N device gets GPU N's name rather than GPU 0's.

    Lazy torch import, same reasoning as mlflow above: this module must stay
    importable from a WASM notebook that only wants the EXPERIMENT_* constants.
    """
    import platform  # pylint: disable=import-outside-toplevel

    if device is not None:
        device = str(device)
        if not device.startswith("cuda"):
            return platform.processor() or platform.machine() or "unknown"
        try:
            import torch  # pylint: disable=import-outside-toplevel

            if torch.cuda.is_available():
                return torch.cuda.get_device_name(torch.device(device))
        except ImportError:
            pass
        return "cuda (unavailable)"
    if cuda:
        try:
            import torch  # pylint: disable=import-outside-toplevel

            if torch.cuda.is_available():
                return torch.cuda.get_device_name(0)
        except ImportError:
            pass
    return platform.processor() or platform.machine() or "unknown"


# ---------------------------------------------------------------------------
# Corpus parent run management
# ---------------------------------------------------------------------------


def base_tags(
    corpus: str,
    model_family: str,
    stage: str,
    **scope: Optional[str],
) -> Dict[str, str]:
    """Tag keys every corpus-run/trial-run tag dict shares: corpus, model_family,
    stage, arch (derived), plus ensemble_members when present.

    `**scope` carries the optional identity keys: `model_name`, `head`, `lang`,
    `status`, ...: that callers used to splice on by hand afterwards. A key
    whose value is None is omitted, so ONE call site can pass `head=head` on a
    per-head run and `head=None` on a run spanning every head without branching.

    That is what lets the tf-idf stages tag `head` on the PARENT run and keep the
    tree two levels deep (parent -> trial), instead of adding a third nesting
    level whose only purpose would be somewhere to hang the head tag."""
    if corpus not in ALL_CORPORA:
        # Flags a stray/legacy corpus value (e.g. a hyphenated "multi-lang")
        # before it becomes an inconsistent MLflow tag (such values turned up in
        # the restored MLflow history). A warning, not a
        # raise: src/tracking/db_migrate.py replays historical rows through this same
        # function, and a batch migration shouldn't abort on one bad legacy
        # value - it should surface it and keep going. The CLI already gates
        # --corpus via choices=ALL_CORPORA, so this mainly catches
        # non-CLI/programmatic callers and historical-data replay.
        log.warning("Unrecognized corpus %r — not in %s", corpus, ALL_CORPORA)
    tags = {
        "corpus": corpus,
        "model_family": model_family,
        "stage": stage,
        TAG_ARCH: arch_of_stage(stage),
    }
    tags.update({k: v for k, v in scope.items() if v is not None})
    return tags


def create_corpus_run(
    client: mlflow.MlflowClient,  # type: ignore[name-defined] # pylint: disable=undefined-variable
    experiment_id: str,
    corpus: str,
    stage: str,
    model_family: str,
    model_name: str,
    head: Optional[str] = None,
    ensemble_members: Optional[str] = None,
) -> str:
    """Create a new corpus parent run and return its run id.

    `client` is an mlflow.MlflowClient on the tracking store, `experiment_id` the family's
    experiment. Name format: ``hpo__{corpus}__{[head_]{model_name}__{stage}_{ts}``
    Tags set: base_tags (corpus, model_family, stage, arch) plus model_name
    (+ optional head, ensemble_members).
    """
    tags = base_tags(
        corpus,
        model_family,
        stage,
        ensemble_members=ensemble_members,
        model_name=model_name,
        head=head,
    )
    run = client.create_run(
        experiment_id=experiment_id,
        run_name=corpus_run_name(corpus, model_name, stage, head),
        tags=tags,
    )
    return run.info.run_id


# EarlyStopper supports a configurable target_key, but _fit's call site only ever
# passes val_loss, and EarlyStopper assumes lower-is-better, so a
# higher-is-better target would currently stop on IMPROVING scores. Recorded as a
# constant so the logged criterion stays honest if that ever changes.
_ES_TARGET = "val_loss"


# Each arg is a distinct piece of one trial's MLflow record (hp/outcome/
# timing/lineage/corpus scoping) - bundling hp/parent_run_id/idx/trial_seed/
# corpus into a config object too would touch every caller for no real gain.
# pylint: disable-next=too-many-arguments,too-many-locals
def log_transformer_trial(
    hp: Dict,
    outcome: "TrialOutcome",
    runtime: "TrainRuntime",
    parent_run_id: str,
    idx: int,
    trial_seed: int,
    corpus: str,
    *,
    model_family: str = "subword",
    stage: str = "sh1",
    head: str = "all",
    lang: str = "all",
    ensemble_members: Optional[str] = None,
    n_epochs: Optional[int] = None,
    lr_sched_peak: Optional[float] = None,
    lr_sched_peak_source: Optional[str] = None,
    device: Any = None,
    extra_tags: Optional[Dict[str, str]] = None,
) -> None:
    """Log one successful trial as a nested child run under the corpus parent.

    `hp` is the trial's raw hp dict (renamed to stored param names here, plus the seed),
    `outcome` its TrialOutcome (metrics, loss curve, batch series), `parent_run_id` the
    corpus parent from create_corpus_run, `idx` the 0-based trial index (run name
    trial__NNN), `model_family` the family tag ("mbert" | "xlmr" | "byt5", or
    "<family>-ensemble" for uh2/uh3 combiner trials), `stage` the stage code.

    `runtime` is the launch's already-resolved TrainRuntime, so `runtime.early_stop` /
    `runtime.lr_sched` are already this launch's final answer, not a stage default
    needing further resolution. `lr_sched_peak`/
    `lr_sched_peak_source` are likewise already resolved for this specific
    (model_family[, head]) by the caller: a plain dict lookup against
    runtime.lr_sched_peak_by_head/.lr_sched_peak, done once at
    TrialContext-construction time in hpo_stage_transformer.py, not re-derived
    here from `head` (this function has no independent way to know which tier
    fired; `head` exists for tagging, not for that). Only meaningful when
    `runtime.lr_sched` is True. `n_epochs` is the stage's epoch CEILING,
    recorded so a reader can tell whether a trial stopped on the
    early-stopping criterion or ran out of budget. `device` is the device the
    trial trained on, tagged as `device_name` (see device_name()). `extra_tags` are set
    over the derived ones (a variant arm's arch and variant tags), as in log_trial_failure.
    """
    # pylint: disable=import-outside-toplevel
    import mlflow
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    # pylint: enable=import-outside-toplevel
    params = _rename_trial_params({**hp, "seed": trial_seed})
    # Runtime settings affect throughput/numerics - record them for cross-machine
    # comparability (fp32 home runs vs bf16 Colab runs).
    params["model__precision"] = runtime.precision
    params["model__tf32"] = str(runtime.tf32)
    # The specialist combiner's soft conditioning detaches the parent logits since
    # 2026-10-17 (src/model/ensemble_base.py). Written on every uh trial so the
    # behaviour is readable from the run itself: earlier uh soft trials lack the key.
    if stage.startswith("uh"):
        params["ens__soft_detach"] = "true"
    # Early-stopping mechanism + outcome, on EVERY trial - not only ByT5, and not only
    # when stopping fired. "How long did this train, and what decided that" was
    # previously unrecoverable from the DB for any run: the criterion lived in CLI
    # flags and the outcome only in a DEBUG log line. Without it the ByT5 epoch
    # enlargement cannot be defended, because there is no evidence distinguishing "the
    # stated criterion ended training" from "the ceiling did".
    #
    # These are runtime params, not hyperparameters, so they are written under their
    # stored names directly (like model__precision above) rather than through
    # _TRIAL_PARAM_RENAME, which maps hp keys whose spelling differs from their stored
    # name. They already carry the __ namespace _rename_trial_params requires.
    params["train__early_stop"] = "on" if runtime.early_stop else "off"
    if runtime.early_stop:
        params["train__es_patience"] = str(runtime.early_stop_patience)
        params["train__es_min_delta"] = repr(runtime.early_stop_min_delta)
        params["train__es_min_delta_rel"] = repr(runtime.early_stop_min_delta_rel)
        params["train__es_min_epochs"] = str(runtime.early_stop_min_epochs)
        params["train__es_target"] = _ES_TARGET
    # LR-schedule mechanism + resolved config, on every trial - same
    # "must be DB-recoverable" reasoning as early-stopping above.
    params["train__lr_sched"] = "on" if runtime.lr_sched else "off"
    if runtime.lr_sched:
        peak = lr_sched_peak if lr_sched_peak is not None else runtime.lr_sched_peak
        params["train__lr_sched_peak"] = repr(peak)
        params["train__lr_sched_floor"] = repr(peak * runtime.lr_sched_floor_ratio)
        # warmup_ratio, not an exact step count: the exact count also depends on
        # batches-per-epoch, which this function has no access to (only _fit
        # does) - the ratio is fully DB-recoverable on its own and is what
        # every trial under this runtime shares.
        params["train__lr_sched_warmup_ratio"] = repr(runtime.lr_sched_warmup_ratio)
        params["train__lr_sched_plateau_patience"] = str(runtime.lr_sched_plateau_patience)
        params["train__lr_sched_plateau_factor"] = repr(runtime.lr_sched_plateau_factor)
        if lr_sched_peak_source is not None:
            params["train__lr_sched_peak_source"] = lr_sched_peak_source
    if n_epochs is not None:
        params["train__n_epochs_max"] = str(int(n_epochs))
    # Data protocol (src.schema.training.TrainRuntime): which seed drew the subsample and the
    # validation subset, and how large that subset was. data_seed is written only when set,
    # so its absence keeps meaning "trial__seed drew the split" (the legacy protocol, read
    # as the `per_trial` level by src/schema/cohort.py); val_frac is always written.
    if runtime.data_seed is not None:
        params["train__data_seed"] = str(int(runtime.data_seed))
    params["train__val_frac"] = repr(runtime.val_frac)
    params.update(outcome.params)
    # Derived from the loss curve rather than returned by _fit: it already holds exactly
    # one entry per COMPLETED epoch, so its length is the epochs actually run - no
    # signature change to _fit and none of its three call sites move.
    n_run = len(outcome.loss_curve or [])
    renamed = _validate_trial_metrics(outcome.metrics)
    # Added AFTER the rename, not before: these already carry their stored spelling,
    # and _validate_trial_metrics would reject them as non-canonical.
    if n_run:
        renamed[EPOCHS_RUN_METRIC] = float(n_run)
        if n_epochs is not None:
            renamed[EARLY_STOPPED_METRIC] = float(n_run < int(n_epochs))
    tags = base_tags(corpus, model_family, stage, ensemble_members=ensemble_members)
    tags["model_name"] = hp.get("model_name", "")
    tags["head"] = head
    tags["lang"] = lang
    tags["device_name"] = device_name(device=device)
    tags.update(extra_tags or {})
    with mlflow.start_run(
        run_name=trial_run_name(idx),
        nested=True,
        parent_run_id=parent_run_id,
    ):
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(renamed)
        # dist__* - dataset-composition diagnostics (src.schema.mlflow_naming.
        # DistributionMetricKey), computed every trial now (training_loop.evaluate())
        # rather than backfilled after the fact - outside the strict MetricKey
        # contract by design (not a model-performance score), so logged through
        # its own explicit TrialOutcome field instead of _validate_trial_metrics.
        if outcome.distribution:
            mlflow.log_metrics(outcome.distribution)
        # Loss curve as step-indexed DB metrics -- NOT also a loss_curve.json
        # artifact (dropped 2026-09-20): a file:// artifact only exists on the
        # machine that created the run, so it silently disappeared for every
        # Colab-trained trial, while these travel through the tracking DB and
        # survive remote runs. src.tracking.trial_frames.loss_curves_from_artifacts
        # and db_migrate's historical backfill still read pre-existing
        # loss_curve.json files written before this change; nothing writes new
        # ones going forward.
        for i, entry in enumerate(outcome.loss_curve or []):
            step = entry.get("step", entry.get("epoch", i))
            step_metrics = {
                f"{METRIC_LOSS_PREFIX}{k}": float(v)
                for k, v in entry.items()
                if k not in ("step", "epoch")
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
            }
            if step_metrics:
                mlflow.log_metrics(step_metrics, step=int(step))

        # Batch-level series (loss/lr): flushed in one shot via log_batch (chunked)
        # instead of one mlflow call per batch - every point was already computed
        # for free during training (see train_epoch's batch_loss_sink/lr_sink), so
        # the only cost paid here is a handful of network round-trips at trial end.
        # outcome.batch_series is empty for whichever series wasn't collected
        # (e.g. "lr" whenever the LR schedule was off) - nothing to log there.
        for series_name, metric_key_name in (
            ("loss", METRIC_BATCH_LOSS_KEY),
            ("lr", METRIC_BATCH_LR_KEY),
        ):
            series = outcome.batch_series.get(series_name)
            if not series:
                continue
            run_id = mlflow.active_run().info.run_id
            now_ms = int(time.time() * 1000)
            key = f"{METRIC_LOSS_PREFIX}{metric_key_name}"
            metrics_batch = [
                Metric(key=key, value=float(v), timestamp=now_ms, step=int(step))
                for step, v in series
                if math.isfinite(float(v))
            ]
            client = MlflowClient()
            for i in range(0, len(metrics_batch), _LOG_BATCH_CHUNK):
                client.log_batch(run_id, metrics=metrics_batch[i : i + _LOG_BATCH_CHUNK])


def candidate_metric_columns(
    cv_results_: Mapping[str, Any],
    scorer_bases: Mapping[str, str],
    head: str,
    lang: str,
    cv_splits: int,
) -> dict[str, np.ndarray]:
    """metric key -> one value per candidate, for every scorer (and the fit time) present
    in a cv_results_-shaped dict, keyed under `head`/`lang`."""
    columns: dict[str, np.ndarray] = {}
    for scorer, base in scorer_bases.items():
        mean_col = f"mean_test_{scorer}"
        if mean_col not in cv_results_:
            continue
        columns[str(MetricKey(base, head, lang, AGG_MEAN))] = np.asarray(
            cv_results_[mean_col], dtype=float
        )
        std_col = f"std_test_{scorer}"
        # A single fold has no meaningful spread - sklearn still emits zeros,
        # which would read as "perfectly stable" rather than "not measured".
        if cv_splits > 1 and std_col in cv_results_:
            columns[str(MetricKey(base, head, lang, AGG_STD))] = np.asarray(
                cv_results_[std_col], dtype=float
            )
    for timing_col, agg in (("mean_fit_time", AGG_MEAN), ("std_fit_time", AGG_STD)):
        if timing_col in cv_results_:
            columns[str(MetricKey(METRIC_FIT_SECONDS, head, lang, agg))] = np.asarray(
                cv_results_[timing_col], dtype=float
            )
    return columns


def log_candidate_trials(
    cv_results_: dict,
    seed: int,
    cv_splits: int,
    scorer_bases: Mapping[str, str],
    tags: Mapping[str, str],
    rank_base: str = "f1",
    constant_params: Mapping[str, str] | None = None,
    head_cv_results: Mapping[str, dict] | None = None,
) -> None:
    """Log every RandomizedSearchCV candidate as a nested child run, best-first.

    The TF-IDF counterpart of `log_transformer_trial` above, and it lives HERE for that
    reason: this module owns what a trial run looks like in MLflow, for both
    architectures.

    `cv_results_` is the fitted search's cv_results_ dict, `seed` the search seed,
    `cv_splits` its fold count, `rank_base` the metric base candidates are ordered by.

    Must be called inside an active `mlflow.start_run` context. `tags` supplies
    the scope (corpus/head/lang/model_name/..., see `base_tags`); `head` and
    `lang` are read back out of it to build the canonical metric keys, so the
    tags and the metric names cannot disagree.

    `scorer_bases` maps a `scoring`-dict key to its canonical metric base
    (src.model.tfidf_model.TFIDF_SCORERS). Every scorer present is logged the same
    way: none is privileged.

    `constant_params` are stored-form values every candidate ran with but the search
    never sampled (an axis dropped via --drop_params runs at its pipeline default),
    logged on each child under the same keys a sampled value would use so a
    dropped-axis trial is as complete as a sampled one. A sampled value wins.

    `head_cv_results` maps a target to that target's own cv_results_-shaped dict
    (same candidates, same order), for a run whose `head` scores several targets
    at once; each child then also carries every target's metrics under its keys.
    """
    import mlflow  # pylint: disable=import-outside-toplevel

    head = tags.get("head", LANG_ALL)
    lang = tags.get("lang", LANG_ALL)

    # ---- vectorised: one column per metric, one row per candidate ----------
    # Everything below is numpy column algebra over cv_results_'s own arrays;
    # the only per-candidate Python work left is creating the MLflow run, which
    # is unavoidable (one run per candidate) and I/O-bound anyway.
    columns = candidate_metric_columns(cv_results_, scorer_bases, head, lang, cv_splits)
    if not columns:
        log.warning("log_candidate_trials: no scorer columns in cv_results_ — nothing logged")
        return
    # A run scored on several targets (head `global`) also carries each target's own
    # columns under that target's keys; ranking stays on the run's own head.
    for target, target_results in (head_cv_results or {}).items():
        columns.update(
            candidate_metric_columns(target_results, scorer_bases, target, lang, cv_splits)
        )

    keys = list(columns)
    matrix = np.column_stack([columns[k] for k in keys])
    # Best-first on `rank_base` so the run's `trial__NNN` index IS the ranking,
    # the same ordering the search's own selection uses (see
    # src.model.tfidf_model.REFIT_SCORER, whose base the caller passes here).
    rank_key = str(MetricKey(rank_base, head, lang, AGG_MEAN))
    order = np.argsort(-columns[rank_key]) if rank_key in columns else np.arange(len(matrix))
    ordered = matrix[order]

    conv_key = str(MetricKey(METRIC_CONVERGED, head, lang, AGG_MEAN))
    conv_col = keys.index(conv_key) if conv_key in columns else None
    params_list: list[dict] = cv_results_["params"]

    for rank, idx in enumerate(order):
        row = dict(zip(keys, ordered[rank].tolist()))
        run_tags = dict(tags)
        if conv_col is not None and ordered[rank][conv_col] < 1.0:
            # Queryable without pulling metrics, and visible at a glance in the
            # MLflow UI. The score itself is kept: a solver-limited candidate's
            # params are exactly the signal about which region of the space
            # fails, so expressing the flag by withholding the score would throw
            # that evidence away.
            run_tags[TAG_CONVERGED] = "false"
        with mlflow.start_run(nested=True, run_name=trial_run_name(rank), tags=run_tags):
            mlflow.log_params({"trial__seed": seed, "cv_splits": cv_splits})
            mlflow.log_params(
                {**(constant_params or {}), **{k: str(v) for k, v in params_list[idx].items()}}
            )
            mlflow.log_metrics(row)


# Mirrors log_trial's args - same rationale.
# pylint: disable-next=too-many-arguments
def log_trial_failure(
    hp: Dict,
    exc: Exception,
    elapsed: float,
    parent_run_id: str,
    idx: int,
    trial_seed: int,
    corpus: str,
    *,
    model_family: str = "subword",
    stage: str = "sh1",
    head: str = "all",
    lang: str = "all",
    ensemble_members: Optional[str] = None,
    n_epochs: Optional[int] = None,
    lr_sched_peak: Optional[float] = None,
    lr_sched_peak_source: Optional[str] = None,
    device: Any = None,
    extra_tags: Optional[Dict[str, str]] = None,
) -> None:
    """Log a failed trial as a nested child run.

    `n_epochs`/`lr_sched_peak`/`lr_sched_peak_source` are accepted because the
    stage runner builds one `log_extra` dict shared with log_transformer_trial;
    they are recorded under the same `train__*` names so a failed run keeps its
    schedule context (the success path's runtime-gated extras are not repeated).
    `extra_tags` are set over the derived ones (a variant arm's arch and variant tag)."""
    import mlflow  # pylint: disable=import-outside-toplevel

    params = _rename_trial_params({**hp, "seed": trial_seed, "failure_reason": str(exc)[:500]})
    if n_epochs is not None:
        params["train__n_epochs_max"] = str(int(n_epochs))
    if lr_sched_peak is not None:
        params["train__lr_sched_peak"] = repr(lr_sched_peak)
    if lr_sched_peak_source is not None:
        params["train__lr_sched_peak_source"] = lr_sched_peak_source
    tags = base_tags(corpus, model_family, stage, ensemble_members=ensemble_members)
    tags["head"] = head
    tags["lang"] = lang
    tags["status"] = "FAILED"
    tags["exception_type"] = type(exc).__name__
    tags["device_name"] = device_name(device=device)
    tags.update(extra_tags or {})
    with mlflow.start_run(
        run_name=trial_run_name(idx, failed=True),
        nested=True,
        parent_run_id=parent_run_id,
    ):
        mlflow.log_params(params)
        mlflow.log_metrics({"elapsed_seconds": elapsed})
        mlflow.set_tags(tags)
        log.warning("Trial %03d FAILED [%s]: %s", idx, type(exc).__name__, exc)
