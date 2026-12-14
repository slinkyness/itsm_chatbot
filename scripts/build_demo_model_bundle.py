"""
build_demo_model_bundle.py: the offline model bundle the demo model service serves.

The model service normally resolves its models through the MLflow tracking database. A demo
on a laptop has no such database, so this script copies what the service needs into one
directory, which docker/docker-compose.demo.yml mounts read-only:

  <out>/manifests/<backend>.json      one manifest per backend, no mlflow_tracking_uri
  <out>/cache/<run_id>/final_model/   each run's promoted model (MODEL_CACHE_DIR)
  <out>/vocab/*_vocab.json            the corpus label vocabularies
  <out>/models/<family>/              tokenizer and config files of each transformer family
                                      (the weights travel inside final_model)

Which run serves each backend is the run unit phase four reports for that design
(`phase4_runs.select_units`, the same choice the thesis tables make): tf4's per-head promote
runs for TF-IDF and the sh4 run for mBERT, XLM-R and ByT5 (with `--specialists`, the uh4 run
of the specialist set instead). `--run backend=<run_id>` overrides one choice (a transformer
backend only). The tracking database is only read; artifacts are copied, never moved.

Usage (from the repo root, PYTHONPATH=.):
  python scripts/build_demo_model_bundle.py --dry-run
  python scripts/build_demo_model_bundle.py
  python scripts/build_demo_model_bundle.py --backends tfidf xlmr --run xlmr=<run_id>
  python scripts/build_demo_model_bundle.py --specialists --backends mbert xlmr byt5 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from src.config.model import FAMILY_KIND
from src.schema.display_names import FAMILY_ORDER
from src.schema.mlflow_naming import BEST_FOR_HEAD_TAG, PARAM_LANGUAGE_TAG
from src.tracking.final_model_store import FINAL_MODEL, final_model_locations, local_model_dir
from utils.paths import CLEANED_DATA, LOCAL_MODELS, ROOT_DIR

DEFAULT_OUT = ROOT_DIR / "docker" / "artifacts" / "demo"
# Where docker-compose.demo.yml mounts the bundle inside the container.
CONTAINER_ROOT = "/bundle"
BACKENDS = FAMILY_ORDER
# (stage, arch tag) each backend is served from; the arch tag is what select_units keys on:
# TF-IDF from tf4, every transformer family (FAMILY_KIND) from its shared sh4 model.
_SOURCE = {family: ("sh4", "shared") if family in FAMILY_KIND else ("tf4", "tfidf") for family in BACKENDS}
# With --specialists a transformer backend is served from its uh4 specialist set instead.
_SPECIALIST_SOURCE = ("uh4", "independent")


def source_of(name: str, specialists: bool = False) -> tuple[str, str]:
    """(stage, arch tag) a backend is served from: _SOURCE, or the uh4 specialist set for a
    transformer backend when `specialists`."""
    return _SPECIALIST_SOURCE if specialists and _SOURCE[name][1] != "tfidf" else _SOURCE[name]
# Weight files a tokenizer directory may hold next to its tokenizer; the pickled final_model
# already carries the weights, so the bundle leaves these out.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".h5", ".msgpack", ".ckpt", ".onnx")


@dataclass
class BackendPlan:
    """What one backend needs: its runs (head -> run id for TF-IDF, one run otherwise)."""

    name: str
    arch: str
    run_ids: dict[str, str] = field(default_factory=dict)
    language_tag: bool = False
    problem: Optional[str] = None

    @property
    def all_run_ids(self) -> list[str]:
        """The backend's run ids, deduplicated and sorted."""
        return sorted(set(self.run_ids.values()))


def plan_backend(
    name: str, unit: Optional[Sequence[Any]], override: Optional[str] = None, specialists: bool = False
) -> BackendPlan:
    """The runs a backend is served from, given the phase-four unit select_units chose for its
    design (EvalRun records). TF-IDF takes one promote run per head (tagged best_for_head);
    a transformer takes the unit's top-level run, or `override`."""
    stage, arch = source_of(name, specialists)
    plan = BackendPlan(name=name, arch=arch)
    if override is not None:
        if arch == "tfidf":
            plan.problem = "--run applies to a single-run backend; TF-IDF has one run per head"
        else:
            plan.run_ids = {"model": override}
        return plan
    if not unit:
        plan.problem = f"no phase-four {stage} unit for this design"
        return plan
    if arch == "tfidf":
        plan.run_ids = {r.tags[BEST_FOR_HEAD_TAG]: r.run_id for r in unit if r.tags.get(BEST_FOR_HEAD_TAG)}
        if not plan.run_ids:
            plan.problem = "the tf4 unit has no per-head promote runs"
    else:
        top = [r for r in unit if "mlflow.parentRunId" not in r.tags] or list(unit)
        plan.run_ids = {"model": max(top, key=lambda r: r.start_time).run_id}
    return plan


def manifest_for(plan: BackendPlan, corpus: str, container_root: str = CONTAINER_ROOT) -> dict:
    """The model service manifest of one backend, with no tracking URI (offline)."""
    manifest: dict[str, Any] = {
        "arch": plan.arch,
        "corpus": corpus,
        "family": plan.name,
        "vocab_dir": f"{container_root}/vocab",
        "language_tag": plan.language_tag,
    }
    if plan.arch == "tfidf":
        manifest["tfidf"] = {"run_ids": dict(sorted(plan.run_ids.items()))}
    else:
        manifest[plan.arch] = {"run_id": plan.run_ids["model"]}
    return manifest


def tokenizer_files(model_dir: Path) -> list[Path]:
    """Files of a local HF model directory the service needs to build its tokenizer:
    everything except weight files."""
    return sorted(
        p for p in model_dir.rglob("*") if p.is_file() and not p.name.endswith(_WEIGHT_SUFFIXES)
    )


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _language_tag(client: Any, run_ids: Sequence[str]) -> bool:
    """Whether the runs were trained on language-tagged text (MLflow param data__language_tag);
    the service must then prefix the tag, as the manifest's language_tag says."""
    return any(client.get_run(r).data.params.get(PARAM_LANGUAGE_TAG) == "true" for r in run_ids)


def _plans(
    client: Any, corpus: str, backends: Sequence[str], overrides: dict[str, str], specialists: bool = False
) -> list[BackendPlan]:
    from src.evaluation.model_runs import eval_runs, select_units, to_eval_run  # pylint: disable=import-outside-toplevel
    from src.tracking.mlflow_logging import EXPERIMENT_BY_FAMILY  # pylint: disable=import-outside-toplevel

    plans = []
    for name in backends:
        stage, arch = source_of(name, specialists)
        experiment = client.get_experiment_by_name(EXPERIMENT_BY_FAMILY[name])
        unit = None
        if experiment is not None and name not in overrides:
            runs = [to_eval_run(r, stage) for r in eval_runs(client, experiment.experiment_id, corpus=corpus, stage=stage)]
            unit = select_units(runs, corpus).get((arch, name))
        plan = plan_backend(name, unit, overrides.get(name), specialists)
        if plan.problem is None:
            # tf4 logs its params on the parent, not on the per-head promote runs.
            plan.language_tag = _language_tag(client, [r.run_id for r in unit] if unit else plan.all_run_ids)
        plans.append(plan)
    return plans


def _source_dirs(client: Any, plan: BackendPlan) -> dict[str, Optional[Path]]:
    """run id -> the local final_model directory to copy (None when not on this machine)."""
    out: dict[str, Optional[Path]] = {}
    for run_id in plan.all_run_ids:
        local = None
        for location in final_model_locations(client, run_id):
            local = local_model_dir(location)
            if local is not None:
                break
        out[run_id] = local
    return out


def _copy_bundle(out: Path, corpus: str, plans: list[BackendPlan], sources: dict[str, dict[str, Optional[Path]]], force: bool) -> None:
    for plan in plans:
        for run_id, src in sources[plan.name].items():
            dst = out / "cache" / run_id / FINAL_MODEL
            if src is None or ((dst / "MLmodel").is_file() and not force):
                continue
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
        if plan.arch != "tfidf":
            for model_dir in sorted(LOCAL_MODELS.glob(f"{plan.name}*")):
                for path in tokenizer_files(model_dir):
                    target = out / "models" / model_dir.name / path.relative_to(model_dir)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
        manifest_path = out / "manifests" / f"{plan.name}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest_for(plan, corpus), indent=2) + "\n", encoding="utf-8")
    vocab_out = out / "vocab"
    vocab_out.mkdir(parents=True, exist_ok=True)
    for vocab in sorted((CLEANED_DATA / corpus).glob("*_vocab.json")):
        shutil.copy2(vocab, vocab_out / vocab.name)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry: choose the runs per backend (_plans, MLflow read-only) and print each run's
    local artifact size. Unless --dry-run, copy into --out the final_model directories (an
    existing one is kept unless --force), the tokenizer files of transformer backends, one
    manifest per backend and the corpus vocab; a backend with a run not on this machine is left
    out. Returns 1 when a backend was skipped or an artifact is not on disk, else 0."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--corpus", default="multi_lang")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--run", action="append", default=[], metavar="BACKEND=RUN_ID", help="serve a transformer backend from this run")
    parser.add_argument(
        "--specialists", action="store_true",
        help="serve the transformer backends from their uh4 specialist sets instead of sh4 (use a separate --out)",
    )
    parser.add_argument("--dry-run", action="store_true", help="list the chosen runs and sizes, copy nothing")
    parser.add_argument("--force", action="store_true", help="copy final_model dirs again even if present")
    args = parser.parse_args(argv)

    overrides = dict(item.split("=", 1) for item in args.run)
    unknown = sorted(set(overrides) - set(args.backends))
    if unknown:
        parser.error(f"--run names backends not being built: {unknown}")

    from src.tracking.mlflow_db import db_target_banner, get_mlflow_client  # pylint: disable=import-outside-toplevel

    print(f"Reading (read-only): {db_target_banner()}")
    client = get_mlflow_client()
    plans = _plans(client, args.corpus, args.backends, overrides, args.specialists)
    sources = {p.name: _source_dirs(client, p) if p.problem is None else {} for p in plans}

    missing = False
    for plan in plans:
        if plan.problem is not None:
            missing = True
            print(f"  {plan.name:6s} SKIPPED: {plan.problem}")
            continue
        for head, run_id in sorted(plan.run_ids.items()):
            src = sources[plan.name][run_id]
            size = f"{_dir_bytes(src) / 1e6:8.0f} MB" if src is not None else "  NOT LOCAL (sync the artifact first)"
            missing |= src is None
            print(f"  {plan.name:6s} {head:8s} {run_id}  {size}  language_tag={plan.language_tag}")
    if args.dry_run:
        return 1 if missing else 0

    built = [p for p in plans if p.problem is None and all(sources[p.name].values())]
    _copy_bundle(args.out, args.corpus, built, sources, args.force)
    print(f"Wrote {len(built)} backend(s) to {args.out}: {', '.join(p.name for p in built) or 'none'}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
