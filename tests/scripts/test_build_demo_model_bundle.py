"""
tests/scripts/test_build_demo_model_bundle.py
─────────────────────────────────────────────
scripts/build_demo_model_bundle.py: which runs serve each backend, the offline manifest it
writes, and which tokenizer files it copies. No tracking database: units are EvalRun records.
"""

from src.evaluation.model_runs import EvalRun
from src.schema.mlflow_naming import BEST_FOR_HEAD_TAG
from tests.conftest import checked

from scripts.build_demo_model_bundle import manifest_for, plan_backend, tokenizer_files


def _run(run_id, start, **tags):
    return EvalRun(run_id=run_id, corpus="multi_lang", stage="", arch="", family="", start_time=start, metrics={}, tags=tags)


def test_plan_backend_picks_per_head_promote_runs_and_top_level_runs():
    violations: list[str] = []
    tf4_unit = [
        _run("parent", 1),
        _run("child_type", 2, **{"mlflow.parentRunId": "parent", BEST_FOR_HEAD_TAG: "type"}),
        _run("child_queue", 3, **{"mlflow.parentRunId": "parent", BEST_FOR_HEAD_TAG: "queue"}),
    ]
    sh4_unit = [_run("sh4_old", 1), _run("sh4_new", 5)]
    cases = [
        ("tfidf_per_head", plan_backend("tfidf", tf4_unit).run_ids, {"type": "child_type", "queue": "child_queue"}),
        ("transformer_newest_top_level", plan_backend("xlmr", sh4_unit).run_ids, {"model": "sh4_new"}),
        ("override_wins", plan_backend("byt5", sh4_unit, override="chosen").run_ids, {"model": "chosen"}),
    ]
    for label, got, want in cases:
        with checked(violations, label):
            if got != want:
                violations.append(f"{label}: expected run ids {want}, got {got}")
    arch_cases = [
        ("specialists_serve_independent", plan_backend("mbert", sh4_unit, specialists=True).arch, "independent"),
        ("specialists_leave_tfidf", plan_backend("tfidf", tf4_unit, specialists=True).arch, "tfidf"),
        ("default_serves_shared", plan_backend("mbert", sh4_unit).arch, "shared"),
    ]
    for label, got, want in arch_cases:
        with checked(violations, label):
            if got != want:
                violations.append(f"{label}: expected arch {want}, got {got}")
    problems = [
        ("no_unit_is_reported", plan_backend("mbert", None)),
        ("tfidf_override_refused", plan_backend("tfidf", tf4_unit, override="x")),
        ("tfidf_without_promote_runs", plan_backend("tfidf", [_run("parent", 1)])),
    ]
    for label, plan in problems:
        with checked(violations, label):
            if plan.problem is None:
                violations.append(f"{label}: the plan must carry a problem instead of run ids, got {plan.run_ids}")

    if violations:
        raise AssertionError(
            f"Validation def plan_backend failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_manifest_for_is_offline_and_matches_the_arch_block():
    violations: list[str] = []
    tfidf = plan_backend("tfidf", [_run("c", 1, **{BEST_FOR_HEAD_TAG: "type"})])
    xlmr = plan_backend("xlmr", [_run("r", 1)])
    xlmr.language_tag = True

    for label, plan, block in (("tfidf", tfidf, {"run_ids": {"type": "c"}}), ("xlmr", xlmr, {"run_id": "r"})):
        manifest = manifest_for(plan, "multi_lang", "/bundle")
        with checked(violations, f"{label}_no_tracking_uri"):
            if "mlflow_tracking_uri" in manifest:
                violations.append(f"{label}_no_tracking_uri: an offline manifest must not name a tracking server")
        with checked(violations, f"{label}_arch_block"):
            if manifest.get(plan.arch) != block:
                violations.append(f"{label}_arch_block: expected {plan.arch}={block}, got {manifest}")
        with checked(violations, f"{label}_vocab_in_bundle"):
            if manifest["vocab_dir"] != "/bundle/vocab":
                violations.append(f"{label}_vocab_in_bundle: vocab_dir must point into the bundle, got {manifest['vocab_dir']}")
    with checked(violations, "language_tag_carried"):
        if manifest_for(xlmr, "multi_lang")["language_tag"] is not True:
            violations.append("language_tag_carried: a tagged model's manifest must say language_tag=true")

    if violations:
        raise AssertionError(
            f"Validation def manifest_for failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_tokenizer_files_leave_weights_out(tmp_path):
    for name in ("config.json", "tokenizer.json", "sentencepiece.bpe.model", "model.safetensors", "pytorch_model.bin"):
        (tmp_path / name).write_text("x")
    got = [p.name for p in tokenizer_files(tmp_path)]
    assert got == ["config.json", "sentencepiece.bpe.model", "tokenizer.json"], (
        f"only tokenizer and config files belong in the bundle (weights travel in final_model), got {got}"
    )
