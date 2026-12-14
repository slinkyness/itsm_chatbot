"""Deterministic synthetic MLflow tables for db_migrate pipeline-parity tests.

Shaped like what MlflowMigrator.prepare() fetches: a run scaffold (parents with
their experiment_id in parent_id, children, grandchildren and the three orphan
classes) plus whole-table tags/params/metric history, including legacy stage
codes, legacy metric names and loss curves. Some shapes (relogging parents,
"missing_parent" orphans, exact duplicate rows) fed steps retired on 2026-11-05;
they stay so the frozen change log of the remaining steps is computed on the
same tables as before.
"""

import random
from datetime import datetime, timedelta

import polars as pl

RUN_SCHEMA = {
    "run_id": pl.String,
    "name": pl.String,
    "status": pl.String,
    "lc": pl.String,
    "parent_id": pl.String,
    "started": pl.Datetime,
    "ended": pl.Datetime,
    "run_type": pl.String,
    "reason": pl.String,
}
KV_SCHEMA = {"run_id": pl.String, "key": pl.String, "value": pl.String}
RAW_SCHEMA = {
    "run_id": pl.String,
    "key": pl.String,
    "value": pl.Float64,
    "step": pl.Int64,
    "timestamp": pl.Int64,
}
FAMILIES = ["tfidf", "mbert", "xlmr", "byt5"]
LOG_TEXT = (
    "2026-07-01 03:00:10,000 - INFO - Model: [000]  corpus=linux_bugs  f1_mean=0.0637  "
    "f1_priority=0.1802  f1_flattened=0.0162  59.7s\n"
    "2026-07-01 07:00:05,000 - INFO - Model: [sh1] family=mbert corpus=multi_lang trials=5 "
    "sample_n=1234 n_epochs=10 device=cuda\n"
    "2026-07-01 14:00:02,000 - INFO - Model: Pass start  dataset=multi-lang  seed=1  "
    "sample_frac=0.20  n_iter=60\n"
)


# pylint: disable-next=too-many-locals,too-many-branches,too-many-statements
def build(n_parents: int = 20, seed: int = 1234):
    """(runs, all_tags, all_params, raw_metrics) as eager DataFrames."""
    rng = random.Random(seed)
    base = datetime(2026, 7, 1)
    runs, tags, params, raw = [], [], [], []

    def tag(r, k, v):
        tags.append((r, k, v))

    def param(r, k, v):
        params.append((r, k, str(v)))

    def metric(r, k, v, step=0, ts=0):
        raw.append((r, k, float(v), int(step), int(ts)))

    ci = 0
    for p in range(n_parents):
        pid = f"p{p:06d}"
        fam = rng.choice(FAMILIES)
        corpus = rng.choice(["multi_lang", "linux_bugs", "multi-lang"])
        stage = rng.choice(
            ["tf1", "tf2", "tf3", "s1", "s2"] if fam == "tfidf" else ["sh1", "sh2", "sh3", "uh1", "uh2", "s3"]
        )
        started = base + timedelta(hours=p * 7 + rng.randint(0, 5))
        status = rng.choice(["FINISHED", "RUNNING", "FAILED"])
        ended = started + timedelta(hours=3) if status != "RUNNING" else None
        name = rng.choice(
            [f"hpo__{corpus}__{fam}__{stage}_{started:%Y-%m-%d %H:%M:%S}", "old_style_run_name", "pass_1"]
        )
        lc = "deleted" if rng.random() < 0.05 else "active"
        runs.append((pid, name, status, lc, str(1 + FAMILIES.index(fam) % 3), started, ended, "parent", None))
        tag(pid, "corpus", corpus)
        tag(pid, "model_family", fam)
        tag(pid, "stage", stage)
        model_name = (
            rng.choice(["svm", "cnb", "logreg_saga", "byt5-small"]) if fam == "tfidf" else fam
        )
        if rng.random() < 0.9:
            tag(pid, "model_name", model_name)
        if rng.random() < 0.7:
            tag(pid, "head", rng.choice(["priority", "type", "queue", "l1", "l2", "all"]))
        if rng.random() < 0.3:
            tag(pid, "lang", rng.choice(["0", "1", "all", "en"]))
        if rng.random() < 0.3:
            tag(pid, "mlflow.source.name", rng.choice(["/content/x.py", "/home/u/train.py"]))
        if rng.random() < 0.2:
            tag(pid, "fixed_params", "lr=1e-5, bs=8,flag")
        if rng.random() < 0.3:
            tag(pid, "lang_en_macro_f1", str(rng.random()))
        if rng.random() < 0.3:
            tag(pid, "lang_de", "120")
        for k, v in [("n_iter", 30), ("n_splits", 3), ("sample_prc", 0.2), ("val_frac", 0.1),
                     ("seed", 1), ("sample_abs", rng.choice([2000, 500]))]:  # fmt: skip
            if rng.random() < 0.5:
                param(pid, k, v)
        if rng.random() < 0.5:
            for k in ["dist__lang_en", "dist__de", "best_f1_mean"]:
                metric(pid, k, rng.randint(10, 500), 0, 1)
        for c in range(rng.randint(0, 6)):
            cid = f"c{ci:06d}"
            ci += 1
            cstart = started + timedelta(minutes=c * 10 + rng.randint(0, 5))
            cstatus = rng.choice(["FINISHED", "FINISHED", "RUNNING", "FAILED"])
            cend = cstart + timedelta(minutes=rng.randint(1, 60)) if cstatus != "RUNNING" else None
            cname = rng.choice([f"trial__{c:03d}", f"candidate_{c}", "trial_failed"])
            clc = "deleted" if rng.random() < 0.05 else "active"
            runs.append((cid, cname, cstatus, clc, pid, cstart, cend, "child", None))
            for k, v, pr in [("corpus", corpus, 0.85), ("model_family", fam, 0.85), ("stage", stage, 0.85),
                             ("model_name", model_name, 0.6)]:  # fmt: skip
                if rng.random() < pr:
                    tag(cid, k, v)
            if rng.random() < 0.8:
                tag(cid, "head", rng.choice(["priority", "type", "queue", "flattened", "label_encoded"]))
            if rng.random() < 0.3:
                tag(cid, "best_for_head", rng.choice(["queue", "flattened"]))
            if rng.random() < 0.5:
                tag(cid, "lang", rng.choice(["0", "1", "all", "en"]))
            if rng.random() < 0.2:
                tag(cid, "arch", rng.choice(["voting", "shared"]))
            if rng.random() < 0.4:
                tag(cid, "mlflow.source.name", rng.choice(["/content/x.py", "/home/u/train_runtime.py"]))
            if rng.random() < 0.2:
                tag(cid, "mlflow.source.git.commit", "60b1f2935395a3f972ad2339bc4a9d8eeabf161c")
            tag(cid, "mlflow.parentRunId", pid)
            for k, v in [("clf__estimator__C", 1.0), ("clf__alpha", 0.1),
                         ("model__input", rng.choice(["truncated", "full"])), ("model__pool", "mean"),
                         ("model__cascade_mode", "soft"), ("model__fusion_point", "pre"),
                         ("model__cascade_weight", 0.5), ("sample_abs", 2000), ("rank", 1),
                         ("byt5__emb_dim", 64), ("l2_conditioning", "soft")]:  # fmt: skip
                if rng.random() < 0.35:
                    param(cid, k, v)
            for k in ["f1__global__all__m", "f1_mean", "f1__priority__all__m", "f1__queue__all__m",
                      "lang_en_macro_f1", "f1_lang0_priority", "test__f1__queue__all__m",
                      "candidate_f1_macro", "f1__flattened__all__m", "f1__type__all__m"]:  # fmt: skip
                if rng.random() < 0.35:
                    for s in range(rng.randint(1, 3)):
                        metric(cid, k, round(rng.random(), 3), s, 1000 + s)
            if fam != "tfidf" and rng.random() < 0.7:
                for s in range(rng.randint(2, 10)):
                    v = round(1 / (s + 1), 3)
                    metric(cid, "loss__train_loss", v, s, 2000 + s)
                    metric(cid, "loss__val_loss", v + 0.1, s, 2000 + s)
                    if rng.random() < 0.15:  # exact duplicate under a later timestamp
                        metric(cid, "loss__val_loss", v + 0.1, s, 2050 + s)
                for s in range(6):
                    metric(cid, "loss__batch_loss", 0.5, s, 3000 + s)
            if rng.random() < 0.05:
                gid = f"g{ci:06d}"
                ci += 1
                runs.append((gid, "trial__000", "FINISHED", "active", cid, cstart, cend, "child", "grandchild"))
                for k, v in [("stage", stage), ("corpus", corpus), ("model_family", fam),
                             ("model_name", model_name), ("head", "all")]:  # fmt: skip
                    tag(gid, k, v)

    for o in range(4):
        oid = f"o{o:06d}"
        runs.append((oid, "trial__001", "FINISHED", "active", None, base, base + timedelta(hours=1),
                     "orphan", "unexpected_parent"))  # fmt: skip
        tag(oid, "corpus", "multi_lang")
        param(oid, "n_iter", 20)
    for o in range(6):
        oid, old = f"m{o:06d}", f"old{o % 3:06d}"
        runs.append((oid, f"trial__{o:03d}", "FINISHED", "active", old, base, base + timedelta(hours=1),
                     "orphan", "missing_parent"))  # fmt: skip
        if o % 2:
            tag(oid, "stage", "sh1")
        tag(oid, "head", "priority")
    for o in range(3):
        old = f"old{o:06d}"
        for k, v in [("corpus", "multi_lang"), ("model_family", ["mbert", "tfidf", "xlmr"][o]),
                     ("stage", "s1"), ("model_name", "svm")]:  # fmt: skip
            tag(old, k, v)
        param(old, "n_iter", 40)
        param(old, "sample_frac", 0.2)

    return (
        pl.DataFrame(runs, schema=RUN_SCHEMA, orient="row"),
        pl.DataFrame(tags, schema=KV_SCHEMA, orient="row").unique(["run_id", "key"], keep="first"),
        pl.DataFrame(params, schema=KV_SCHEMA, orient="row").unique(["run_id", "key"], keep="first"),
        pl.DataFrame(raw, schema=RAW_SCHEMA, orient="row"),
    )


# The two sh4 runs a pre-guard migration soft-deleted (db_migrate_transforms._EVAL_PARENTS_TO_RESTORE).
SH4_XLMR, SH4_MBERT = "00b3a2a65a05468eb63e552ce709cf97", "39e9837f9c994630a88a4693f475e491"
# Eval-stage runs and the sh3 trials they came from: none may ever be deleted.
EVAL_PROTECTED = frozenset(
    {SH4_XLMR, SH4_MBERT, "e_rep_sh4", "e_uh4", "e_uh4_nopred", "e_tf4", "e_tf4_c1",
     "e_tf4_c2_failed", "e_sh3p", "e_sh3_promoted", "e_sh3_src", "e_promote"}
)  # fmt: skip
# Runs a deleting step must still delete (positive control next to the protected ones).
EVAL_DELETABLE = frozenset({"e_sh3_empty"})
# The run_id a checkpoint manifest names (written by the tests under tmp checkpoints/).
MANIFEST_RUN_ID = "e_sh3_promoted"


def eval_stage_fixture():
    """(runs, tags, params, raw) for the shapes that read as deletable to the pre-guard
    finders: sh4/uh4 = one top-level run with no children, a `replicate_of` replicate,
    tf4 = parent + per-head children without their own stage tag (one also legacy-metric
    and `_failed`-named), and an sh3 sweep whose promoted trial (manifest) and source
    trial (`source_run_id`) must stay protected. Experiment ids follow the pipeline test's
    enumeration: 1 tfidf, 2 mbert, 3 xlmr."""
    t0 = datetime(2026, 9, 1)
    runs, tags, params, raw = [], [], [], []

    def run(rid, name, lc, parent, run_type="parent"):
        runs.append((rid, name, "FINISHED", lc, parent, t0, t0 + timedelta(hours=1), run_type, None))

    def tag_all(rid, **kv):
        tags.extend((rid, k, v) for k, v in kv.items())

    def eval_run(rid, family, stage, lc="active", exp="3", **extra):
        run(rid, f"hpo__multi_lang__{family}__{stage}_2026-09-01 00:00:00", lc, exp)
        tag_all(rid, stage=stage, corpus="multi_lang", model_family=family, model_name=family,
                arch="independent" if stage == "uh4" else "shared", head="all", lang="all", **extra)  # fmt: skip

    eval_run(SH4_XLMR, "xlmr", "sh4", lc="deleted", predictions_logged="true", source_run_id="e_sh3_src")
    raw.append((SH4_XLMR, "test__pr_auc__type__all__m", 0.61, 0, 1))
    eval_run(SH4_MBERT, "mbert", "sh4", lc="deleted", exp="2", predictions_logged="true")
    eval_run("e_rep_sh4", "mbert", "sh4", exp="2", predictions_logged="true", replicate_of=SH4_MBERT)
    eval_run("e_uh4", "xlmr", "uh4", predictions_logged="true")
    eval_run("e_uh4_nopred", "xlmr", "uh4")

    run("e_tf4", "hpo__multi_lang__svm__tf4_2026-09-01 00:00:00", "active", "1")
    tag_all("e_tf4", stage="tf4", corpus="multi_lang", model_family="tfidf", model_name="svm", arch="tfidf")
    for cid in ("e_tf4_c1", "e_tf4_c2_failed"):
        run(cid, "trial__000" if cid == "e_tf4_c1" else "trial_failed", "active", "e_tf4", "child")
        tag_all(cid, model_family="tfidf", model_name="svm", head="queue")
        raw.append((cid, "candidate_f1_macro", 0.4, 0, 1))
        raw.append((cid, "pr_auc_en", 0.5, 0, 1))

    run("e_sh3p", "hpo__multi_lang__xlmr__sh3_2026-09-01 00:00:00", "active", "3")
    tag_all("e_sh3p", stage="sh3", corpus="multi_lang", model_family="xlmr", model_name="xlmr", arch="shared")
    for i, cid in enumerate(("e_sh3_promoted", "e_sh3_src", "e_sh3_sibling")):
        run(cid, f"trial__{i:03d}", "active", "e_sh3p", "child")
        tag_all(cid, stage="sh3", corpus="multi_lang", model_family="xlmr", model_name="xlmr",
                arch="shared", head="all", lang="all")  # fmt: skip
        params.append((cid, "model__lr", "3e-05"))
    # A serving-promotion run: childless, top-level, no stage tag.
    run("e_promote", "promote_multi_lang_xlmr", "active", "3")
    tag_all("e_promote", purpose="serving_promotion", source_run_id="e_sh3_src", corpus="multi_lang",
            model_family="xlmr", model_name="xlmr", arch="shared")  # fmt: skip
    run("e_sh3_empty", "hpo__multi_lang__xlmr__sh3_2026-09-02 00:00:00", "active", "3")
    tag_all("e_sh3_empty", stage="sh3", corpus="multi_lang", model_family="xlmr", model_name="xlmr", arch="shared")

    return (
        pl.DataFrame(runs, schema=RUN_SCHEMA, orient="row"),
        pl.DataFrame(tags, schema=KV_SCHEMA, orient="row"),
        pl.DataFrame(params, schema=KV_SCHEMA, orient="row"),
        pl.DataFrame(raw, schema=RAW_SCHEMA, orient="row"),
    )
