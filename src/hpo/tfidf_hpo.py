"""
tfidf_hpo.py: unified entry point for the TF-IDF HPO pipeline and its two arms.

Runs one stage once via --stage tf1/tf2/tf3/tf4. Repeated/cycling runs (e.g. the full
tf1->tf2->tf3 cycle, or overnight repetition of a single stage) are driven by an external shell
loop, not by this script:

  while true; do
    python -m src.hpo.tfidf_hpo --stage tf1 --corpus multi_lang
    python -m src.hpo.tfidf_hpo --stage tf2 --corpus multi_lang
    python -m src.hpo.tfidf_hpo --stage tf3 --corpus multi_lang
  done

Usage
-----
  # Phase 1: broad search:
  python -m src.hpo.tfidf_hpo --stage tf1 --corpus multi_lang

  # Phase 2: IQR-narrowed, fix a known param:
  python -m src.hpo.tfidf_hpo --stage tf2 --corpus multi_lang \\
      --fixed_params tfidf__sublinear_tf=True

  # Phase 2: clip one param's range, drop a weak model:
  python -m src.hpo.tfidf_hpo --stage tf2 --corpus multi_lang \\
      --clip_ranges tfidf__max_features=10000,200000 \\
      --drop_models cnb

  # Phase 3: final training on the full train split (CV-only selection):
  python -m src.hpo.tfidf_hpo --stage tf3 --corpus multi_lang \\
      --drop_models cnb

The TF-IDF arms (src/hpo/tfidf_arms.py) take a subcommand instead of --stage:

  python -m src.hpo.tfidf_hpo shared search --corpus multi_lang --variant shared_c --n_trials 50
  python -m src.hpo.tfidf_hpo shared {status,select,score} --corpus multi_lang [--variant ...]
  python -m src.hpo.tfidf_hpo char carried --corpus multi_lang
  python -m src.hpo.tfidf_hpo char search --corpus multi_lang --head type --n_trials 5
  python -m src.hpo.tfidf_hpo char {status,select,score} --corpus multi_lang
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Needed below sys.path.insert so this still resolves when run standalone from
# a relative path (e.g. Colab's %cd /content/ITSM) - see module docstring.
# pylint: disable=wrong-import-position
import src.hpo.hpo_stage_tfidf  # noqa: F401 - registers tf* stages via __init_subclass__
from src.config.model import ALL_CORPORA, all_head_names, heads_for_corpus
from src.hpo import tfidf_arms as arms
from src.model.tfidf_model import STABILITY_K
from src.model.tfidf_worker import (
    load_proposed_bounds,
    parse_clip_ranges,
    parse_fixed_params,
)
from src.schema.hp_registry import (
    PRIOR_STAGE,
    SEED_BOUND,
    TFIDF_CV_SPLITS,
    TFIDF_N_TRIALS,
    TFIDF_SAMPLE_FRAC,
    TFIDF_TOP_K,
)
from src.schema.hpo_report import TrialFrames
from src.schema.hpo_stage import HPOStage
from src.schema.mlflow_naming import (
    AGG_STD,
    FAMILY_TFIDF,
    HEAD_GLOBAL,
    TFIDF_CHAR_EXPERIMENT,
    TFIDF_SHARED_EXPERIMENT,
    _coerce_mlflow_param,
    is_tfidf_pipeline_param,
    metric_key,
)
from src.tracking import mlflow_db
from src.tracking.mlflow_db import get_pg_connection, setup_mlflow
from src.tracking.mlflow_logging import EXPERIMENT_TFIDF
from src.tracking.trial_frames import load_trial_pair_raw
from utils.logging_setup import model_logger as log

# pylint: enable=wrong-import-position
EXPERIMENT_NAME = EXPERIMENT_TFIDF
ARM_COMMANDS = ("shared", "char")



def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="TF-IDF HPO pipeline — phases 1–4 via --stage tf1/tf2/tf3/tf4.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── General ───────────────────────────────────────────────────────────────
    g = p.add_argument_group("General")
    g.add_argument(
        "--stage",
        default=None,
        choices=["tf1", "tf2", "tf3", "tf4"],
        help="Which search phase to run.",
    )
    g.add_argument(
        "--corpus",
        default=None,
        choices=ALL_CORPORA,
        help="Corpus to run. tf1 picks randomly when omitted; tf2/tf3 default to multi_lang.",
    )
    g.add_argument(
        "--head",
        nargs="+",
        default=None,
        # Union across corpora, because the corpus is not known at parse time.
        # main() narrows/validates against heads_for_corpus(corpus) once it is,
        # this list is deliberately NOT the per-corpus answer.
        choices=all_head_names(),
        help=(
            "Heads to train. Defaults to the heads the chosen corpus actually declares "
            "(CorpusSpec.head_names). A head this corpus does not declare is an error, "
            "not a silent skip."
        ),
    )
    g.add_argument(
        "--n-trials",
        "--n_trials",
        dest="n_trials",
        type=int,
        default=None,
        help=(
            f"RandomizedSearchCV iterations per (head, model). Stored as the `n_trials` "
            f"MLflow param — renamed from `n_iter` to match this flag's own name and to "
            f"read unambiguously beside `cv_splits`. "
            f"Stage defaults: tf1={TFIDF_N_TRIALS['tf1']}, tf2={TFIDF_N_TRIALS['tf2']}, "
            f"tf3={TFIDF_N_TRIALS['tf3']}."
        ),
    )
    g.add_argument(
        "--cv-splits",
        "--cv_splits",
        # Old spellings kept as aliases: the repo's kebab/snake back-compat
        # convention (see test_tfidf_hpo_main's flag-alias case), plus these two
        # were the only spelling until this rename.
        "--n-splits",
        "--n_splits",
        dest="cv_splits",
        type=int,
        default=None,
        help=(
            f"CV splits per candidate (StratifiedKFold). Stored as the `cv_splits` "
            f"MLflow param — renamed from `n_splits` so it is unambiguous against "
            f"`n_trials` (the search's own iteration count). "
            f"Stage defaults: tf1={TFIDF_CV_SPLITS['tf1']}, tf2={TFIDF_CV_SPLITS['tf2']}, "
            f"tf3={TFIDF_CV_SPLITS['tf3']}."
        ),
    )
    g.add_argument("--n-jobs", "--n_jobs", dest="n_jobs", type=int, default=1)
    g.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed; omit to draw a fresh seed every pass.",
    )
    g.add_argument(
        "--drop-models",
        "--drop_models",
        dest="drop_models",
        nargs="*",
        default=[],
        metavar="FAMILY",
        help=(
            "Short family names to skip in all stages. "
            "Choices: svm, logreg_saga, logreg_lbfgs, cnb. "
            "Example: --drop_models cnb logreg_lbfgs"
        ),
    )
    g.add_argument("--experiment", default=EXPERIMENT_NAME)
    g.add_argument(
        "--sample-frac",
        "--sample_frac",
        dest="sample_frac",
        type=float,
        default=None,
        help=(
            f"Fraction of training rows sampled per pass (stratified). "
            f"Stage defaults: tf1={TFIDF_SAMPLE_FRAC['tf1']}, tf2={TFIDF_SAMPLE_FRAC['tf2']}."
        ),
    )
    # ── tf2 / tf3 - prior-phase inputs ──────────────────────────────────────────
    g_prior = p.add_argument_group("tf2 / tf3 — prior-phase inputs")
    g_prior.add_argument(
        "--top-k",
        "--top_k",
        dest="top_k",
        type=int,
        default=None,
        help=(
            f"Top-K candidates from prior phase for distribution narrowing. "
            f"Default {TFIDF_TOP_K['tf2']}."
        ),
    )
    g_prior.add_argument(
        "--phase-experiment",
        "--phase_experiment",
        dest="phase_experiment",
        default=EXPERIMENT_NAME,
        help="MLflow experiment to read prior-phase results from.",
    )
    g_prior.add_argument(
        "--phase-run-id",
        "--phase_run_id",
        dest="phase_run_id",
        default=None,
        help="Pin to a specific prior-phase parent run ID instead of aggregating all.",
    )

    # ── search overrides ─────────────────────────────────────────────────────
    g_s2 = p.add_argument_group("search space overrides")
    # pylint: disable=duplicate-code
    # dest/nargs/default/metavar shape mirrors transformer_hpo.py's equivalent
    # args, but the two CLIs' argument groups and help text are intentionally
    # independent - not worth a parametrized helper for 3 short calls.
    g_s2.add_argument(
        "--fixed-params",
        "--fixed_params",
        dest="fixed_params",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "[tf1/tf3] Pin hyperparameters to a constant on top of the model's raw "
            "default distributions (tf1 has no prior phase to narrow from; tf3 "
            "applies it after its own phase-2-narrowed/fallback distributions). "
            "[tf2] Pin to a constant within the IQR-narrowed search from phase-1 "
            "candidates, removing that param from the sweep. Same flag either way — "
            "primarily for reproducing a historical trial's exact hyperparameters "
            "rather than steering a live sweep. "
            "Example: --fixed_params tfidf__sublinear_tf=True tfidf__max_df=0.95"
        ),
    )
    g_s2.add_argument(
        "--drop-params",
        "--drop_params",
        dest="drop_params",
        nargs="*",
        default=[],
        metavar="KEY",
        help=(
            "Exclude params from search entirely (pipeline default is used). "
            "Example: --drop_params tfidf__min_df"
        ),
    )
    g_s2.add_argument(
        "--clip-ranges",
        "--clip_ranges",
        dest="clip_ranges",
        nargs="*",
        default=[],
        metavar="KEY=LO,HI",
        help=(
            "Override the IQR-derived range for specific float params. "
            "Example: --clip_ranges tfidf__max_features=10000,200000"
        ),
    )
    g_s2.add_argument(
        "--proposed-bounds",
        "--proposed_bounds",
        dest="proposed_bounds",
        default=None,
        metavar="PATH",
        help=(
            "Path to a proposed-bounds JSON — a pl.DataFrame.write_json() dump of "
            "Reporter.build(...).range_resolution() rows concatenated across cells "
            "(src.evaluation.hpo_report.Reporter). Rows matching this (stage, corpus) whose "
            "range_action is CLIP or WIDEN override the IQR-derived range for that "
            "(head, model_name, param); everything else keeps build_distributions' own "
            "range. An explicit --clip_ranges wins over this file. Unlike the IQR "
            "heuristic these bounds can WIDEN a range, which is the point: the heuristic "
            "narrows within the previous phase's range and so can never discover that the "
            "optimum lies outside it."
        ),
    )

    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Prior-phase candidates for the tf2/tf3 IQR narrowing
# ---------------------------------------------------------------------------

# Fewer distinct seeds than this in a (head, model) pool gets a thin-evidence warning.
_MIN_DISTINCT_SEEDS = 3


def _rank_candidates(group: list[dict]) -> None:
    """Sort one (head, model) pool in place by score - STABILITY_K * std, imputing the pool's
    median std where none was measured; raw score when the pool has no measured std."""
    stds = [c["std"] for c in group if c["std"] is not None]
    median_std = float(np.median(stds)) if stds else None
    for c in group:
        c["std_imputed"] = c["std"] is None
        if c["std"] is None:
            c["std"] = median_std
    if median_std is None:
        group.sort(key=lambda c: c["score"], reverse=True)
    else:
        group.sort(key=lambda c: c["score"] - STABILITY_K * c["std"], reverse=True)


def prior_phase_candidates(
    frames: TrialFrames, corpus: str, prior_run_id: str | None = None
) -> dict[tuple[str, str], list[dict]]:
    """The prior stage's CV candidates per (head, model_name), ranked best-first, from the
    cohort-gated trial frames `_run_stage` already loads (one read for both consumers).

    Each candidate is ``{"params", "score", "std", "std_imputed", "seed"}``: the TF-IDF
    pipeline params, the run's own-head ``f1__{head}__all__m`` (0.0 when absent) and
    ``__s``. The head is the child's own `head` tag, which every tf1/tf2/tf3 child carries
    (production, 2026-11-01), so no parent fallback is needed. `prior_run_id` keeps the
    children of that one parent. Ranking is stability
    adjusted (score - STABILITY_K * std): a candidate without a measured std borrows its
    group's median std rather than a fabricated 0 (which would make a single-fold draw look
    risk-free) or being dropped; a group with no measured std at all ranks on raw score.
    """
    runs = frames.runs
    if runs.is_empty():
        return {}
    if prior_run_id:
        runs = runs.filter(pl.col("parent_run_id") == prior_run_id)
    run_ids = runs["run_id"].to_list()

    params: dict[str, dict[str, object]] = {}
    seeds: dict[str, str] = {}
    for rid, key, value in (
        frames.params.filter(pl.col("run_id").is_in(run_ids))
        .select("run_id", "param", "value")
        .iter_rows()
    ):
        if is_tfidf_pipeline_param(key):
            params.setdefault(rid, {})[key] = _coerce_mlflow_param(value)
        elif key == "trial__seed":
            seeds[rid] = value

    measured: dict[tuple[str, str], float] = {
        (rid, key): value
        for rid, key, value in frames.metrics.filter(
            pl.col("run_id").is_in(run_ids) & pl.col("value").is_not_nan()
        )
        .select("run_id", "metric", "value")
        .iter_rows()
    }

    results: dict[tuple[str, str], list[dict]] = {}
    for rid, head, short in runs.select("run_id", "head", "model_name").iter_rows():
        if rid not in params:
            continue
        results.setdefault((head, short), []).append(
            {
                "params": params[rid],
                "score": measured.get((rid, metric_key("f1", head)), 0.0),
                "std": measured.get((rid, metric_key("f1", head, agg=AGG_STD))),
                "seed": seeds.get(rid),
            }
        )

    for (head, short), group in results.items():
        _rank_candidates(group)
        n_seeds = len({c["seed"] for c in group if c["seed"] is not None})
        if 0 < n_seeds < _MIN_DISTINCT_SEEDS:
            log.warning(
                "(%s, %s): top-K pool for corpus=%s spans only %d distinct seed(s) "
                "(< %d); the narrowing rests on thin cross-seed evidence",
                head,
                short,
                corpus,
                n_seeds,
                _MIN_DISTINCT_SEEDS,
            )

    log.info(
        "Loaded %d prior-phase candidates across %d (head, model) groups for corpus=%s",
        sum(len(g) for g in results.values()),
        len(results),
        corpus,
    )
    return results


# ---------------------------------------------------------------------------
# Stage dispatch - one (stage, corpus) pass, mirrors transformer_hpo.py's
# _run_stage_block shape (one function, dispatches internally on stage)
# ---------------------------------------------------------------------------


def _run_stage(
    stage: str,
    corpus: str,
    seed: int,
    label_cols: list[str],
    experiment_id: str,
    args: argparse.Namespace,
) -> None:
    """Run one (stage, corpus) pass via the HPOStage registry (src/schema/hpo_stage.py).

    For tf2/tf3, the prior stage's candidates are loaded once, here, before the stage is
    constructed (as transformer_hpo.py loads its base_config), not re-queried by each stage.
    """

    if stage in ("tf2", "tf3"):
        prior_stage = PRIOR_STAGE[stage]
        # One Postgres round trip per (stage, corpus), shared across every
        # (head, model) cell's hpo_config_selection.resolve_tfidf_overrides
        # call inside TF2Stage/TF3Stage.run - cells fetching it individually
        # (up to ~24 for tf2's 6 heads x 4 models) would repeat the same query.
        # The IQR-narrowing candidates come from the same cohort-gated frames.
        prior_trial_frames = load_trial_pair_raw(
            get_pg_connection, args.phase_experiment, {"stage": prior_stage, "corpus": corpus}
        )
        prior_results = prior_phase_candidates(prior_trial_frames, corpus, args.phase_run_id)
    else:
        prior_results = None
        prior_trial_frames = None

    HPOStage.get(FAMILY_TFIDF, stage)(
        corpus=corpus,
        label_cols=label_cols,
        sample_frac=args.sample_frac or TFIDF_SAMPLE_FRAC.get(stage),
        n_trials=args.n_trials or TFIDF_N_TRIALS.get(stage),
        cv_splits=args.cv_splits or TFIDF_CV_SPLITS.get(stage),
        top_k=args.top_k or TFIDF_TOP_K.get(stage),
        seed=seed,
        n_jobs=args.n_jobs,
        experiment_id=experiment_id,
        drop_models=args.drop_models or [],
        drop_params=set(args.drop_params),
        fixed_params=parse_fixed_params(args.fixed_params),
        clip_ranges=parse_clip_ranges(args.clip_ranges),
        proposed_bounds=(
            load_proposed_bounds(args.proposed_bounds, stage, corpus)
            if args.proposed_bounds
            else {}
        ),
        proposed_bounds_path=args.proposed_bounds,
        prior_results=prior_results,
        prior_source=args.phase_run_id or args.phase_experiment,
        prior_trial_frames=prior_trial_frames,
    ).run()


def _resolve_heads(requested: list[str] | None, corpus: str) -> list[str]:
    """The heads to sweep for `corpus`: its own declared set, or the requested
    subset validated against it.

    Resolved per-corpus and only once the corpus is known (tf1 may pick its corpus at random).
    An explicitly-requested head the corpus does not declare is an error rather than a silent
    skip, which would look like a normal run in MLflow.
    """
    declared = heads_for_corpus(corpus)
    if requested is None:
        return declared
    unknown = [h for h in requested if h not in declared]
    if unknown:
        raise SystemExit(
            f"error: --head {' '.join(unknown)} not declared by corpus {corpus!r}. "
            f"Available heads: {' '.join(declared)}."
        )
    return list(requested)


def _draw_seed(seed: Optional[int]) -> int:
    """`seed`, or a fresh draw below SEED_BOUND (as tf3)."""
    return seed if seed is not None else int(np.random.default_rng().integers(0, SEED_BOUND))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: parse args and dispatch to the requested tf-idf HPOStage, or to a TF-IDF
    arm when the first argument is one of ARM_COMMANDS."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] in ARM_COMMANDS:
        arm_main(argv_list)
        return
    args = _parse(argv_list)

    if args.stage is None:
        raise SystemExit("error: --stage {tf1,tf2,tf3} is required.")

    experiment_id = setup_mlflow(args.experiment)

    stage = args.stage
    corpus = args.corpus
    if stage in ("tf2", "tf3", "tf4") and corpus is None:
        corpus = "multi_lang"
        log.info("--corpus not set; defaulting to multi_lang for stage %s", stage)

    # Only tf1 may still pick its corpus at random (tf2/tf3/tf4 defaulted to multi_lang above).
    rng = np.random.default_rng(args.seed)
    seed = args.seed if args.seed is not None else int(rng.integers(0, SEED_BOUND))
    run_corpus = corpus if corpus is not None else str(rng.choice(ALL_CORPORA))

    try:
        _run_stage(
            stage,
            run_corpus,
            seed,
            _resolve_heads(args.head, run_corpus),
            experiment_id,
            args,
        )
    except KeyboardInterrupt:
        log.info("Interrupted during %s — partial results may have been logged.", stage)


# ---------------------------------------------------------------------------
# TF-IDF arms: `shared ...` and `char ...` (src/hpo/tfidf_arms.py)
# ---------------------------------------------------------------------------


def build_arm_parser() -> argparse.ArgumentParser:
    """The arms' CLI: `shared {search,status,score,select}` and
    `char {carried,search,status,select,score}` (see the module docstring)."""
    p = argparse.ArgumentParser(prog="python -m src.hpo.tfidf_hpo", description="TF-IDF arms")
    arm_sub = p.add_subparsers(dest="arm", required=True)
    shared = arm_sub.add_parser("shared", help="one vectorizer shared by every target")
    sub = shared.add_subparsers(dest="cmd", required=True)
    for name in ("search", "status", "score", "select"):
        s = sub.add_parser(name)
        s.add_argument("--corpus", required=True, choices=ALL_CORPORA)
        if name in ("search", "score", "select"):
            s.add_argument("--variant", required=True, choices=list(arms.VARIANTS))
        if name == "search":
            _arm_search_args(s, n_trials=arms.CHUNK_MAX, min_free_gb=2.0, counts_cache_gb=1.5)
            s.add_argument(
                "--heads", nargs="+", default=None,
                help="per_target_c: only these targets' cells (default every target)",
            )
    char = arm_sub.add_parser("char", help="character n-gram vectorizer per target")
    sub = char.add_subparsers(dest="cmd", required=True)
    for name in ("carried", "search", "status", "select", "score"):
        s = sub.add_parser(name)
        s.add_argument("--corpus", required=True, choices=ALL_CORPORA)
        if name == "score":
            s.add_argument(
                "--heads", nargs="+", default=None,
                help="score only these targets (default every target; each target is read once)",
            )
        if name == "search":
            s.add_argument("--head", required=True)
            _arm_search_args(s, n_trials=5, min_free_gb=1.0, counts_cache_gb=0.0)
            s.add_argument(
                "--bounds", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                help="regularisation range replacing the tf3 range (the plan's edge extension)",
            )
    return p


def _arm_search_args(
    s: argparse.ArgumentParser, *, n_trials: int, min_free_gb: float, counts_cache_gb: float
) -> None:
    """The flags both arms' `search` takes; the folds default to tf3's."""
    s.add_argument("--n_trials", type=int, default=n_trials)
    s.add_argument("--cv_splits", type=int, default=TFIDF_CV_SPLITS["tf3"])
    s.add_argument("--seed", type=int, default=None, help="omit to draw a fresh seed (as tf3)")
    s.add_argument(
        "--min_free_gb", type=float, default=min_free_gb,
        help="stop the pass, logging its finished trials, below this MemAvailable (0: off)",
    )
    s.add_argument(
        "--counts_cache_gb", type=float, default=counts_cache_gb,
        help="byte budget of the cached count matrices, one per ngram_range (0: newest only)",
    )


def arm_main(argv: Sequence[str]) -> None:
    """Parse `argv` (`shared ...` / `char ...`) and run one arm subcommand against the arm's
    MLflow experiment."""
    args = build_arm_parser().parse_args(list(argv))
    heads = heads_for_corpus(args.corpus)
    if args.arm == "char" and args.cmd == "carried":  # checkpoints only, no MLflow
        for head, c in arms.load_carried(args.corpus, heads).items():
            print(
                f"CARRIED {args.corpus} {head} solver={c.solver} {c.reg_key}={c.reg_tf4:.6g} "
                f"{c.vectorizer} tf3_run={c.source_run_id}"
            )
        return
    print(mlflow_db.db_target_banner())
    experiment = TFIDF_SHARED_EXPERIMENT if args.arm == "shared" else TFIDF_CHAR_EXPERIMENT
    experiment_id = mlflow_db.setup_mlflow(experiment)
    client = mlflow_db.get_mlflow_client()
    try:
        if args.arm == "shared":
            _shared_command(args, heads, experiment_id, client)
        else:
            _char_command(args, heads, experiment_id, client)
    except arms.LowMemory as exc:
        log.error("search stopped before any trial finished: %s", exc)
        raise SystemExit(arms.EXIT_LOW_MEMORY) from exc


def _shared_command(args: argparse.Namespace, heads: list[str], eid: str, client: Any) -> None:
    if args.cmd == "search":
        if args.heads and args.variant == "shared_c":
            raise SystemExit("--heads applies to per_target_c only: shared_c scores every target")
        space = arms.load_tf3_space(args.corpus)
        log.info("search space (tf3 hull, %s): %s", args.corpus, space)
        search = arms.SharedSearchArgs(
            args.corpus, args.variant, args.n_trials, args.cv_splits, _draw_seed(args.seed),
            args.heads or heads, min_free_gb=args.min_free_gb,
            counts_cache_gb=args.counts_cache_gb,
        )
        ids = arms.run_shared_search(search, eid, client, space)
        print("logged parents:", ", ".join(ids))
    elif args.cmd == "status":
        for variant in arms.VARIANTS:
            frames = arms.load_shared_frames(args.corpus, variant)
            for head in [HEAD_GLOBAL] if variant == "shared_c" else heads:
                try:
                    n = arms.shared_trial_table(client, eid, args.corpus, variant, head).height
                except Exception:  # pylint: disable=broad-exception-caught
                    n = 0
                settled, unresolved = (
                    arms.shared_cell_status(args.corpus, variant, head, frames)
                    if n
                    else (False, {})
                )
                closed = settled and n >= arms.SHARED_SETTLED_MIN
                print(
                    f"STATUS {args.corpus} {variant} {head} n={n} settled={settled} "
                    f"closed={closed} unresolved={','.join(sorted(unresolved)) or '-'}"
                )
    elif args.cmd == "select":
        selections = arms.select_variant(client, eid, args.corpus, args.variant, heads)
        for head, sel in selections.items():
            print(
                head, f"m={sel.f1_m:.4f} s={sel.f1_s:.4f} n={sel.n_trials}", sel.params,
                sel.trial_run_id,
            )
    else:
        print("eval run:", arms.run_shared_score(args.corpus, args.variant, heads, eid, client))


def _char_command(args: argparse.Namespace, heads: list[str], eid: str, client: Any) -> None:
    if args.cmd == "search":
        if args.head not in heads:
            raise SystemExit(f"--head must be one of {heads}")
        carried = arms.load_carried(args.corpus, [args.head])[args.head]
        search = arms.CharSearchArgs(
            args.corpus, args.head, args.n_trials, args.cv_splits, _draw_seed(args.seed),
            args.min_free_gb, args.counts_cache_gb, tuple(args.bounds) if args.bounds else None,
        )
        print("logged parent:", arms.run_char_search(search, eid, client, carried))
    elif args.cmd in ("status", "select"):
        carried_all = arms.load_carried(args.corpus, heads)
        frames = arms.load_char_frames(args.corpus) if args.cmd == "status" else None
        for head in heads:
            c = carried_all[head]
            table = arms.char_trial_table(client, eid, args.corpus, head, c.reg_key)
            if args.cmd == "select":
                if table.is_empty():
                    print(head, "no trials: not run")
                    continue
                sel = arms.select_from_table(table, args.corpus, head, c.reg_key)
                print(
                    head, f"m={sel.f1_m:.4f} s={sel.f1_s:.4f} n={sel.n_trials}", sel.ngram_range,
                    f"{c.reg_key}={sel.reg_value:.6g}", sel.trial_run_id,
                )
                continue
            n = table.height
            settled, unresolved = (
                arms.char_cell_status(frames, args.corpus, head, c) if n else (False, {})
            )
            hull = arms.load_reg_hull(args.corpus, head, c.solver, c.reg_key)
            best = arms.select_from_table(table, args.corpus, head, c.reg_key) if n else None
            edge = arms.at_edge(best.reg_value, hull) if best is not None else None
            print(
                f"STATUS {args.corpus} char {head} n={n} settled={settled} "
                f"closed={arms.char_closed(settled, n)} edge={edge or '-'} "
                f"hull={hull[0]:.6g},{hull[1]:.6g} "
                f"unresolved={','.join(sorted(unresolved)) or '-'}"
            )
    else:
        if args.heads and set(args.heads) - set(heads):
            raise SystemExit(f"--heads must be among {heads}")
        print("eval run:", arms.run_char_score(args.corpus, args.heads or heads, eid, client))


if __name__ == "__main__":
    main()
