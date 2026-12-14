"""
src/evaluation/agent_system_one.py
────────────────────────────────────────
Scores a System One model as a classifier on a corpus split, with no training:
src/model/system_one_classifier.py poses each prediction head as one choice
question over the head's labels, and this module runs it over every row and
reports the same figures phase four reports for the fine-tuned classifiers.
See the thesis, Section 5.13, for how System One's typed decision models fit
the agent.

What it writes, under <out>/<corpus>/<run label>/:

  summary_<split>.json      run settings, the model version(s) the provider
                            reported, token usage, request latency, and per
                            head: accuracy, macro-F1, macro recall, the
                            uninformed baseline, expected calibration error,
                            and the same per language
  metrics_<split>.csv       the per-head and per-language figures, flat
  predictions_<split>.npz   per-head y_true / y_pred / row_id / proba in the
                            shape src/evaluation/model_significance.py's
                            save_predictions_artifact defines, so McNemar's
                            test and src/evaluation/model_voting.py can read it
                            next to a tf4/sh4/uh4 run's artefact

The splits and the figures are src/evaluation/agent_system_one_scoring.py's;
the response cache (an interrupted run resumes from it, a finished one is
re-scored without any request) and the handling of failed requests are
src/evaluation/agent_system_one_requests.py's.

Provider settings come from config.yaml's system_one: block; each can be
overridden on the command line, so two models can be compared without editing
the file. The block's `mode` is not read here, and neither is its `timeout`:
that one is sized for a user's turn, and a locally served model can need far
longer for a request than a turn may take (--timeout, default 120 s).

MLflow: unless --no-mlflow is given, a run that answered at least one row is
logged to the experiment MLFLOW_EXPERIMENT: one MLflow run per corpus,
split, provider, model, question plan and --limit, updated in place when the
same command is run again. Scores carry the names the phase-four stages use
(src/schema/mlflow_naming.py: test__f1__<head>__<lang>__m on the test split,
f1__<head>__<lang>__m on the validation slice), so a System One run and an
sh4 run can be laid side by side. The experiment is outside
src/tracking/db_migrate.py's scope (_NON_HPO_EXPERIMENTS): its runs carry no
stage, and the cost and calibration figures logged next to the scores have
names of their own.

The classifier to compare against is named by a file (--compare), an MLflow
run (--compare-run), or a model family (--compare-family xlmr: the latest
finished phase-four run of that family on the corpus). Without one that can
be loaded, the run is still scored and logged; the same command run again
later adds the comparison from the cache.

Run:
    python -m src.evaluation.agent_system_one --check
    python -m src.evaluation.agent_system_one --corpus multi_lang --limit 20
    python -m src.evaluation.agent_system_one --corpus multi_lang
    python -m src.evaluation.agent_system_one --corpus linux_bugs \\
        --provider ollama --base-url http://localhost:11434 --model tev1
    python -m src.evaluation.agent_system_one --corpus linux_bugs --split val \\
        --provider ollama --base-url http://localhost:11434 --model tev1 \\
        --beam-width 3 --catch-all
    python -m src.evaluation.agent_system_one --corpus multi_lang \\
        --compare-family xlmr
    python -m src.evaluation.agent_system_one --corpus multi_lang --split val \\
        --descriptions data/system_one_descriptions/multi_lang/k2.json
    python -m src.evaluation.agent_system_one --corpus multi_lang --split val \\
        --provider llm_adapter --base-url http://localhost:11434 --model llama3.2:3b

--provider llm_adapter asks a generative LLM served by Ollama the same
questions, through lib/system_one_llm_adapter.py (thesis Appendix D, the
generative arm); it gets the open-weight models' option width.

--check sends two requests about a made-up ticket (no corpus text) and says
what came back: the shape of the body, the model version, the token count,
and whether the route accepts an option described by an object.

--beam-width and --catch-all change how a head too wide for the model is
asked within its parent's classes (src/model/system_one_classifier.py).
--descriptions shows the model example tickets of every class, and on a head
with a cascade parent the parent classes each label exists under
(src/model/system_one_descriptions.py). All three are choices to make on
--split val and then keep for the test split.

Text from the corpus is sent to the configured provider. With the
"cloudflare" or "typesafe" provider that is an external service: use it on
the open corpora only.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from lib.system_one_client import SystemOneClient
from src.config.app import SYSTEM_ONE_PROVIDERS
from src.config.model import SUPPORTED_BACKBONES
from src.evaluation.agent_system_one_requests import (
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_S,
    CachedEvaluator,
    cache_model_identity,
    check,
    provider_config,
    run,
)
from src.evaluation.agent_system_one_scoring import (
    SCORE_FIELDS,
    SPLITS,
    _slug,
    compare_with,
    global_comparison,
    load_rows,
    run_label,
    write_outputs,
)
from src.evaluation.model_runs import eval_runs
from src.evaluation.model_predictions import (
    _fetch_predictions,
    load_predictions_artifact,
    log_predictions_artifact,
)
from src.evaluation.scoring import consistency_test_metric
from src.evaluation.stats_utils import percentile
from src.model.system_one_classifier import (
    ARCH,
    DESCRIPTION_FORMATS,
    SystemOneClassifier,
    default_max_options,
)
from src.model.system_one_descriptions import load_descriptions
from src.schema.mlflow_naming import (
    ALL_LANG,
    CLEANED_SPLIT,
    HEAD_GLOBAL,
    LANG_ALL,
    SYSTEM_ONE_EXPERIMENT,
    MetricKey,
    TestMetricKey,
    predictions_logged_tag,
)
from src.tracking.mlflow_db import find_or_create_run, get_mlflow_client, setup_mlflow
from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY
from utils.paths import DATA_DIR, DOCS_DIR

# The MLflow experiment these runs are logged to. Listed in
# src/tracking/db_migrate.py::_NON_HPO_EXPERIMENTS - a test holds the two together.
MLFLOW_EXPERIMENT = SYSTEM_ONE_EXPERIMENT
# Families --compare-family can name: the transformer backbones, whose phase-four stage logs
# one run for every head (tf4 logs one run per head).
_COMPARE_FAMILIES = tuple(SUPPORTED_BACKBONES)
_COMPARE_STAGES = ("sh4", "uh4")

_DEFAULT_OUT_DIR = DOCS_DIR / "results" / "system_one"
_DEFAULT_CACHE_DIR = DATA_DIR / "system_one_cache"


# ── MLflow ────────────────────────────────────────────────────────────────────


def _score_key(split: str, base: str, head: str, lang: str = LANG_ALL, agg: str = "m") -> str:
    """The canonical name of a score: test__<base>__<head>__<lang>__<agg> on
    the test split, the same without the prefix on the validation slice."""
    key = MetricKey(base, head, lang, agg)
    return str(TestMetricKey(key)) if split == "test" else str(key)


def mlflow_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """What a finished run's summary logs as MLflow metrics.

    Scores go under the names the phase-four stages use: per head and per
    language, the two uninformed baselines, and the mean over heads under the
    "global" head. What has no canonical name is logged under a plain one:
    calibration (ece__<head>, mean_confidence__<head>), what the run took
    (rows, requests, tokens, latency), and per compared head the macro-F1
    difference to the other classifier (delta_f1__<head>, this one minus the
    other) with McNemar's p-value (mcnemar_p__<head>)."""
    split = summary["split"]
    metrics: dict[str, float] = {}

    for head, figures in summary["heads"].items():
        for base, field in SCORE_FIELDS.items():
            metrics[_score_key(split, base, head)] = figures[field]
            for language, values in figures.get("by_language", {}).items():
                # A language id the vocabulary does not name has no metric slot.
                if language in ALL_LANG:
                    metrics[_score_key(split, base, head, language)] = values[field]
        metrics[_score_key(split, "accuracy", head, agg="bm")] = figures["majority_accuracy"]
        metrics[_score_key(split, "f1", head, agg="br")] = figures["random_macro_f1"]
        for name in ("ece", "mean_confidence"):
            if name in figures:
                metrics[f"{name}__{head}"] = figures[name]

    for base, field in SCORE_FIELDS.items():
        if HEAD_GLOBAL in summary:
            metrics[_score_key(split, base, HEAD_GLOBAL)] = summary[HEAD_GLOBAL][field]

    for name in (
        "n_rows",
        "n_answered",
        "n_failed",
        "requests",
        "input_tokens",
        "output_tokens",
        "wall_clock_s",
        "request_latency_ms_p50",
        "request_latency_ms_p95",
    ):
        # A run answered from the cache alone made no request and has no latency.
        if summary.get(name) is not None:
            metrics[name] = float(summary[name])

    for row in summary.get("comparison", []):
        metrics[f"delta_f1__{row['head']}"] = (
            row["system_one"]["macro_f1"] - row["other"]["macro_f1"]
        )
        metrics[f"mcnemar_p__{row['head']}"] = row["p_value"]
    paired = summary.get("comparison_global")
    if paired:
        metrics[f"delta_f1__{HEAD_GLOBAL}"] = (
            paired["system_one"]["macro_f1"] - paired["other"]["macro_f1"]
        )
    return {name: float(value) for name, value in metrics.items()}


def mlflow_identity(summary: Mapping[str, Any], label: str) -> dict[str, str]:
    """The tags that say which MLflow run a benchmark run is. Running the same
    command again finds its run by them; a change to any is another run."""
    return {
        "corpus": summary["corpus"],
        "split": summary["split"],
        "provider": summary["provider"],
        "model_name": summary["model_requested"],
        "template_version": summary["template_version"],
        "run_label": label,
        "max_options": str(summary["max_options"]),
        "limit": "all" if summary["limit"] is None else str(summary["limit"]),
    }


def log_to_mlflow(
    experiment_id: str,
    summary: Mapping[str, Any],
    predictions: Mapping[str, Mapping[str, np.ndarray]],
    paths: Mapping[str, Path],
    label: str,
) -> str:
    """Log one benchmark run to the MLflow tracking server already set
    (mlflow.set_tracking_uri) and return its run id. The run is found by
    mlflow_identity, so a repeated command updates it: metrics and artefacts
    are replaced by the newer ones, and params, which MLflow refuses to
    change, are all fixed by the identity."""
    import mlflow  # pylint: disable=import-outside-toplevel

    corpus, split = summary["corpus"], summary["split"]
    described = summary.get("descriptions") or {}
    records = {head: dict(record) for head, record in predictions.items()}
    run_id, _ = find_or_create_run(
        mlflow.MlflowClient(),
        experiment_id,
        mlflow_identity(summary, label),
        run_name=f"system_one__{corpus}__{label}__{split}",
    )
    with mlflow.start_run(run_id=run_id):
        tags = {
            "arch": ARCH,
            "complete": str(summary["complete"]).lower(),
            "model_resolved": ",".join(sorted(summary["models_resolved"])),
            "compare_run_id": summary.get("compare_run_id"),
            "descriptions": described.get("name"),
            "descriptions_sha256": described.get("sha256"),
        }
        mlflow.set_tags({key: value for key, value in tags.items() if value})
        params = {
            "heads_asked": ",".join(summary["heads_asked"]),
            "first_request": ",".join(summary["first_request"]),
            "second_request": ",".join(summary["second_request"]),
            "option_shift": summary["option_shift"],
            "beam_width": summary["beam_width"],
            "catch_all": summary["catch_all"],
            "description_format": described.get("format"),
            **{
                f"descriptions__{key}": value
                for key, value in (described.get("source") or {}).items()
                if isinstance(value, (str, int, float, bool))
            },
        }
        mlflow.log_params({key: value for key, value in params.items() if value is not None})
        metrics = mlflow_metrics(summary)
        if split == "test":
            # The share of predicted (parent, child) pairs seen in training, as
            # the phase-four stages log it; {} on a corpus without the pair.
            metrics.update(consistency_test_metric(corpus, records))
        mlflow.log_metrics(metrics)
        for name in ("summary", "metrics"):
            mlflow.log_artifact(str(paths[name]), artifact_path="benchmark")
        log_predictions_artifact(
            records,
            corpus=corpus,
            arch=ARCH,
            family=_slug(summary["model_requested"]),
            split=split,
        )
    return run_id


def reference_run_id(
    client: Any, family: str, corpus: str, stage: str, split: str
) -> Optional[str]:
    """The newest finished run of `stage` for `family` on `corpus` that logged
    predictions for `split`, or None; never a seed replicate (model_runs.eval_runs).
    `client` is an mlflow.MlflowClient."""
    experiment = client.get_experiment_by_name(EXPERIMENT_BY_FAMILY[family])
    if experiment is None:
        return None
    runs = eval_runs(
        client,
        experiment.experiment_id,
        corpus,
        stage,
        tags={predictions_logged_tag(split): "true"},
    )
    return runs[0].info.run_id if runs else None


# ── Driver ────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """CLI: the rows (--corpus, --split, --limit), the question design (--max-options,
    --option-shift, --beam-width, --catch-all, --descriptions, --description-format), the provider
    (--provider, --base-url, --account-id, --model, --timeout, --max-attempts, --concurrency;
    --check sends two requests about a made-up ticket and exits), the output (--out, --cache-dir,
    --no-mlflow) and another classifier's predictions for McNemar's test (--compare,
    --compare-run, --compare-family, --compare-stage)."""
    parser = argparse.ArgumentParser(
        description="Score a System One model as a zero-shot classifier on a corpus split."
    )
    parser.add_argument(
        "--corpus",
        choices=["multi_lang", "linux_bugs"],
        default=None,
        help="Required unless --check is given.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Send two requests about a made-up ticket to the configured provider, report "
        "what came back, and exit. No corpus text is sent.",
    )
    parser.add_argument("--split", choices=SPLITS, default=CLEANED_SPLIT)
    parser.add_argument("--limit", type=int, default=None, help="Score the first N rows only.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument(
        "--max-options",
        type=int,
        default=None,
        help="Widest choice per question. A head with more labels is asked within its parent "
        "class in a second request. Defaults per provider.",
    )
    parser.add_argument(
        "--option-shift",
        type=int,
        default=0,
        help="Rotate the order of each question's options by this many places.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=1,
        help="Ask a head that is narrowed within its parent's class under this many of the most "
        "probable parent classes, not the predicted one only. Decide on --split val.",
    )
    parser.add_argument(
        "--catch-all",
        action="store_true",
        help="Offer 'None of the above' in every question narrowed within a parent's class. "
        "Decide on --split val.",
    )
    parser.add_argument(
        "--descriptions",
        type=Path,
        default=None,
        help="A file written by scripts/build_eval_data.py system-one-descriptions: every option then "
        "carries example tickets of its class and, on a head with a cascade parent, the "
        "parent classes it exists under. Decide on --split val.",
    )
    parser.add_argument(
        "--description-format",
        choices=DESCRIPTION_FORMATS,
        default="object",
        help="How an option built from --descriptions is sent: as an object, or as one string "
        "for a route that refuses objects (--check says which).",
    )
    parser.add_argument("--provider", choices=[p for p in SYSTEM_ONE_PROVIDERS if p], default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--account-id", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"Seconds per request (default {DEFAULT_TIMEOUT_S:.0f}; config.yaml's own "
        "timeout is the agent's and is not used here).",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=DEFAULT_MAX_ATTEMPTS,
        help="Attempts per row for failures that waiting can cure (rate limit, overload, "
        "timeout, connection).",
    )
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=_DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="A predictions .npz of another classifier on the same split (a phase-four "
        "artefact) to run McNemar's test against, head by head.",
    )
    parser.add_argument(
        "--compare-run",
        default=None,
        help="The same, read from the MLflow run with this id.",
    )
    parser.add_argument(
        "--compare-family",
        choices=_COMPARE_FAMILIES,
        default=None,
        help="The same, read from the newest finished --compare-stage run of this model "
        "family on the corpus.",
    )
    parser.add_argument("--compare-stage", choices=_COMPARE_STAGES, default="sh4")
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Skip MLflow logging; write the files only."
    )
    return parser


def _reference(
    args: argparse.Namespace,
) -> tuple[Optional[dict[str, dict[str, np.ndarray]]], Optional[str], Optional[str]]:
    """The other classifier's predictions for the run's split, as the command
    line names them: (predictions, MLflow run id, why there are none). A file
    takes precedence over a run id, a run id over a family. All three are None
    when no comparison was asked for."""
    if args.compare:
        return load_predictions_artifact(args.compare), None, None
    if not (args.compare_run or args.compare_family):
        return None, None, None

    client = get_mlflow_client()
    run_id = args.compare_run
    if run_id is None:
        run_id = reference_run_id(
            client, args.compare_family, args.corpus, args.compare_stage, args.split
        )
        if run_id is None:
            return (
                None,
                None,
                f"no finished {args.compare_stage} run of {args.compare_family} on {args.corpus} "
                f"has logged {args.split} predictions",
            )
    return _fetch_predictions(client, run_id, args.split), run_id, None


async def _main_async(args: argparse.Namespace) -> None:
    config = provider_config(args)
    if args.check:
        raise SystemExit(await check(config))
    if args.corpus is None:
        raise SystemExit("--corpus is required unless --check is given.")
    client = SystemOneClient(config)
    cache = CachedEvaluator(
        client,
        args.cache_dir / args.corpus / f"{config.provider}__{_slug(config.model)}.jsonl",
        provider=config.provider,
        model=cache_model_identity(config),
    )
    classifier = SystemOneClassifier.for_corpus(
        args.corpus,
        cache,
        max_options=args.max_options or default_max_options(config.provider),
        option_shift=args.option_shift,
        beam_width=args.beam_width,
        catch_all=args.catch_all,
        descriptions=load_descriptions(args.descriptions) if args.descriptions else None,
        description_format=args.description_format,
    )
    rows = load_rows(args.corpus, args.split, args.limit)

    start = time.perf_counter()
    try:
        summary, predictions = await run(
            classifier,
            rows,
            concurrency=args.concurrency,
            max_attempts=args.max_attempts,
            # About twenty reports over a run, and none for a trial of a few rows.
            progress_every=max(25, len(rows.texts) // 20),
        )
    finally:
        await client.aclose()

    summary.update(
        {
            "split": args.split,
            "limit": args.limit,
            "provider": config.provider,
            "model_requested": config.model,
            "wall_clock_s": time.perf_counter() - start,
            "cache_hits": cache.hits,
            # Requests the provider answered in this run; a failed one is not counted.
            "requests_answered": cache.misses,
            "request_latency_ms_p50": percentile(cache.latencies_ms, 50),
            "request_latency_ms_p95": percentile(cache.latencies_ms, 95),
        }
    )
    # The comparison never costs the run its results: what was scored is
    # written and logged whether or not the other classifier could be read.
    no_reference: Optional[str] = None
    try:
        reference, compare_run_id, no_reference = _reference(args)
        if reference is not None:
            summary["comparison"] = compare_with(predictions, reference)
            summary["comparison_global"] = global_comparison(summary["comparison"])
            if compare_run_id is not None:
                summary["compare_run_id"] = compare_run_id
    except Exception as exc:  # noqa: BLE001 -- reported below, and in the summary
        no_reference = f"{type(exc).__name__}: {exc}"
    if no_reference is not None:
        summary["comparison_error"] = no_reference

    label = run_label(config.provider, config.model, classifier)
    out_dir = args.out / args.corpus / label
    paths = write_outputs(out_dir, args.split, summary, predictions)

    print(
        f"{args.corpus} {args.split}: {summary['n_answered']}/{summary['n_rows']} rows answered by "
        f"{summary['models_resolved'] or 'no model'} "
        f"({cache.misses} requests answered by the provider, {cache.hits} from the cache)"
    )
    if summary["n_answered"]:
        print(
            f"  {summary['input_tokens']} input tokens, "
            f"{summary['input_tokens'] / summary['n_answered']:.0f} per answered row"
        )
    for head, figures in summary["heads"].items():
        print(
            f"  {head:<10} n={figures['n']:<6} accuracy={figures['accuracy']:.3f} "
            f"macro-F1={figures['macro_f1']:.3f}  (majority accuracy "
            f"{figures['majority_accuracy']:.3f})"
        )
    for row in summary.get("comparison", []):
        print(
            f"  against the other classifier, {row['head']:<10} n={row['n_rows']:<6} macro-F1 "
            f"{row['system_one']['macro_f1']:.3f} vs {row['other']['macro_f1']:.3f}  "
            f"(McNemar p={row['p_value']:.4f})"
        )
    if no_reference is not None:
        print(f"  No comparison: {no_reference}")
    if summary["stopped_early"]:
        print(f"  Stopped early: {summary['stopped_early']}")
    elif summary["n_failed"]:
        print(
            f"  {summary['n_failed']} row(s) failed, e.g. {summary['failures'][0]} — run the same "
            "command again to request only those."
        )
    for name, path in paths.items():
        print(f"Wrote {name}: {path}")

    # A run that answered nothing has no score to track.
    if not args.no_mlflow and predictions:
        run_id = log_to_mlflow(setup_mlflow(MLFLOW_EXPERIMENT), summary, predictions, paths, label)
        print(f"Logged to MLflow experiment {MLFLOW_EXPERIMENT!r}: run {run_id}")


def main() -> None:
    """CLI entry: parse the arguments and run the benchmark."""
    asyncio.run(_main_async(build_parser().parse_args()))


if __name__ == "__main__":
    main()
