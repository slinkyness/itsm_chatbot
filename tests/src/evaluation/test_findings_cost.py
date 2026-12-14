"""findings_cost: the findings notebook's cost table from synthetic source rows."""

import polars as pl
import pytest

from src.evaluation import findings_cost as fc
from tests.conftest import checked


def _trial(family: str, stage: str, device: str, precision, seconds: float, corpus: str = "multi_lang") -> dict:
    return {"model_family": family, "stage": stage, "corpus": corpus, "device": device,
            "precision": precision, "elapsed_seconds": seconds}


def test_training_hours_convert_home_trials_by_family_and_precision():
    violations: list[str] = []
    ratios = fc.ratio_by_precision([
        {"family": "xlmr", "home_precision": "fp16", "time_ratio": 3.0},
        {"family": "xlmr", "home_precision": "fp16", "time_ratio": 5.0},
        {"family": "xlmr", "home_precision": "fp32", "time_ratio": 8.0},
        {"family": "byt5", "home_precision": None, "time_ratio": None},  # Colab only
    ])
    trials = pl.DataFrame([
        _trial("xlmr", "sh1", "local", "fp16", 3600 * 8),   # 8 h / 4 (median of 3 and 5) = 2
        _trial("xlmr", "sh2", "local", "auto", 3600 * 4),   # auto at home runs fp16: 1
        _trial("xlmr", "sh3", "local", "fp32", 3600 * 8),   # 8 h / 8 = 1
        _trial("xlmr", "sh4", "local", "fp16", 3600 * 100),  # phase four: not a training trial
        _trial("byt5", "uh1", "colab", "bf16", 3600 * 2),   # Colab counts as it ran
        _trial("mbert", "uh2", "local", "fp16", 3600),      # no mBERT ratio: home hours beside
        _trial("mbert", "uh3", "colab", "bf16", 3600),
        _trial("byt5", "sh1", "local", "fp32", 1800),       # no ByT5 ratio: home hours beside
        _trial("byt5", "sh2", "colab", "bf16", 7200),
        _trial("xlmr", "uh1", "unknown", "fp16", 3600),     # device unknown: total pending
    ])
    rows = {(r["family"], r["stage"]): r for r in fc.training_rows(trials, ratios)}

    with checked(violations, "ratio_is_median_per_family_and_precision"):
        if ratios != pytest.approx({("xlmr", "fp16"): 4.0, ("xlmr", "fp32"): 8.0}):
            violations.append(f"ratio_is_median_per_family_and_precision: got {ratios}")

    with checked(violations, "home_trials_divided_phase_four_left_out"):
        got = rows[("xlmr", "sh4")]
        if got["training_a100_h"] != pytest.approx(4.0) or got["n_trials"] != 3:
            violations.append(f"home_trials_divided_phase_four_left_out: got {got}")

    with checked(violations, "colab_trials_count_as_they_ran"):
        if rows[("byt5", "uh4")]["training_a100_h"] != pytest.approx(2.0):
            violations.append(f"colab_trials_count_as_they_ran: got {rows[('byt5', 'uh4')]}")

    with checked(violations, "unratioed_home_hours_shown_beside"):
        for key, a100, home in ((("mbert", "uh4"), 1.0, 1.0), (("byt5", "sh4"), 2.0, 0.5)):
            got = rows[key]
            if got["training_a100_h"] != pytest.approx(a100) or got["training_home_h"] != pytest.approx(home):
                violations.append(f"unratioed_home_hours_shown_beside {key}: got {got}")

    with checked(violations, "unknown_device_leaves_the_total_pending"):
        got = rows[("xlmr", "uh4")]
        if got["training_a100_h"] is not None or got["n_unconverted"] != 1:
            violations.append(f"unknown_device_leaves_the_total_pending: got {got}")

    assert not violations, "\n".join(violations)


def _tf(corpus: str, stage: str, fit, folds=5.0, device: str = "local", clf: str = "clf_logreg",
        ngram2: int = 0) -> dict:
    drivers = {c: int(c == clf) for c in ("clf_nb_sgd", "clf_logreg", "clf_svc")}
    return {"corpus": corpus, "stage": stage, "fit_seconds": fit, "cv_splits": folds, "device": device,
            **drivers, "ngram_ge2": ngram2}


def test_unrepresentative_timed_trials_give_a_lower_bound_only():
    violations: list[str] = []
    # tf1: the timed trials are all the fast family, the untimed ones the slow one (gap 1.0)
    trials = pl.DataFrame([
        _tf("linux_bugs", "tf1", 10.0, clf="clf_nb_sgd"), _tf("linux_bugs", "tf1", 10.0, clf="clf_nb_sgd"),
        _tf("linux_bugs", "tf1", None, clf="clf_svc"), _tf("linux_bugs", "tf1", None, clf="clf_svc"),
        # helpdesk: timed and untimed alike
        _tf("multi_lang", "tf1", 10.0), _tf("multi_lang", "tf1", None),
    ])
    rows = {r["corpus"]: r for r in fc.tfidf_training_rows(trials)}

    with checked(violations, "unrepresentative_total_not_resolvable"):
        got = rows["linux_bugs"]
        if got["training_cpu_h"] is not None or got["training_cpu_logged_h"] != pytest.approx(100 / 3600):
            violations.append(f"unrepresentative_total_not_resolvable: got {got}")

    with checked(violations, "gap_recorded"):
        if rows["linux_bugs"]["training_driver_gap"] <= fc.REPRESENTATIVE_GAP:
            violations.append(f"gap_recorded: got {rows['linux_bugs']['training_driver_gap']}")

    with checked(violations, "representative_corpus_still_scaled"):
        if rows["multi_lang"]["training_cpu_h"] != pytest.approx(100 / 3600):
            violations.append(f"representative_corpus_still_scaled: got {rows['multi_lang']}")

    assert not violations, "\n".join(violations)


def test_tfidf_hours_scale_each_stage_from_its_logged_fit_times():
    violations: list[str] = []
    trials = pl.DataFrame([
        # tf1: two timed trials (72 s and 144 s of fitting each: 14.4 s / 28.8 s mean x 5 folds), two untimed
        _tf("multi_lang", "tf1", 14.4), _tf("multi_lang", "tf1", 28.8, device="colab"),
        _tf("multi_lang", "tf1", None), _tf("multi_lang", "tf1", None),
        # tf2: one timed trial of 360 s (3 folds), one untimed
        _tf("multi_lang", "tf2", 120.0, folds=3.0), _tf("multi_lang", "tf2", None),
        _tf("multi_lang", "tf4", 9999.0),  # phase four: not a search trial
        _tf("linux_bugs", "tf1", None),
    ])
    rows = {r["corpus"]: r for r in fc.tfidf_training_rows(trials)}
    got = rows["multi_lang"]

    with checked(violations, "each_stage_scaled_to_all_its_trials"):
        want = ((72 + 144) / 2 * 4 + 360 * 2) / 3600
        if got["training_cpu_h"] != pytest.approx(want):
            violations.append(f"each_stage_scaled_to_all_its_trials: got {got['training_cpu_h']}, want {want}")

    with checked(violations, "logged_sum_beside_it"):
        if got["training_cpu_logged_h"] != pytest.approx((72 + 144 + 360) / 3600):
            violations.append(f"logged_sum_beside_it: got {got['training_cpu_logged_h']}")

    with checked(violations, "phase_four_left_out_untimed_counted"):
        if got["n_trials"] != 6 or got["n_unconverted"] != 3:
            violations.append(f"phase_four_left_out_untimed_counted: got {got}")

    with checked(violations, "machines_listed"):
        if got["training_devices"] != "colab:1, local:2":
            violations.append(f"machines_listed: got {got['training_devices']!r}")

    with checked(violations, "no_duration_leaves_null"):
        if rows["linux_bugs"]["training_cpu_h"] is not None:
            violations.append(f"no_duration_leaves_null: got {rows['linux_bugs']}")

    assert not violations, "\n".join(violations)


def test_specialist_design_counts_every_specialist_file(tmp_path):
    from src.config.model import resolve_head_families
    from src.schema.checkpoint_layout import specialist_checkpoint

    violations: list[str] = []
    heads = resolve_head_families("multi_lang", "xlmr")
    first = next(iter(heads))
    for head, family in heads.items():
        path = specialist_checkpoint(tmp_path, "multi_lang", family, head)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 2_000_000)
    combiner = {"corpus": "multi_lang", "arch": "independent", "family": "xlmr", "artefact_bytes": 1_000_000}
    shared = {"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "artefact_bytes": 5_000_000}
    entries = fc.specialist_entries([combiner, shared], tmp_path)
    rows = {(r["family"], r["stage"]): r for r in fc.footprint_rows([combiner, shared, *entries])}

    with checked(violations, "one_entry_per_head_for_the_specialists_only"):
        if sorted(e["head"] for e in entries) != sorted(heads):
            violations.append(f"one_entry_per_head_for_the_specialists_only: got {[e['head'] for e in entries]}")

    with checked(violations, "combiner_plus_specialists_summed"):
        want = (1_000_000 + 2_000_000 * len(heads)) / 1e6
        if rows[("xlmr", "uh4")]["file_mb"] != pytest.approx(want) or rows[("xlmr", "sh4")]["file_mb"] != pytest.approx(5.0):
            violations.append(f"combiner_plus_specialists_summed: got {rows}")

    with checked(violations, "missing_specialist_leaves_size_pending"):
        specialist_checkpoint(tmp_path, "multi_lang", heads[first], first).unlink()
        partial = fc.footprint_rows([combiner, *fc.specialist_entries([combiner], tmp_path)])
        if partial[0]["file_mb"] is not None:
            violations.append(f"missing_specialist_leaves_size_pending: got {partial}")

    assert not violations, "\n".join(violations)


def test_bench_row_without_its_key_fields_is_skipped():
    from src.evaluation import model_cost_bench as ccb

    base = {"kind": ccb.KIND_CELL, "device_label": "home_1660ti", "precision": "fp16", "cell_started_at": "2026-11-15",
            **{k: 1 for k in ccb.CELL_KEY}}
    broken = {k: v for k, v in base.items() if k != "batch_size"}
    got = ccb.newest_cells([base, broken])
    assert got == [base], f"broken_row_skipped: got {got}"


def test_cost_rows_merge_the_sources_per_design():
    violations: list[str] = []
    latency = fc.latency_rows([
        {"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "device": "cuda", "param_count": 2.8e8,
         "p50_ms_bs1": 5.0, "p95_ms_bs1": 6.0, "p50_ms_bs32": 50.0, "p95_ms_bs32": 60.0},
        {"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "device": "cpu", "param_count": 2.8e8,
         "p50_ms_bs1": 40.0, "p95_ms_bs1": 55.0, "p50_ms_bs32": 900.0, "p95_ms_bs32": 1000.0},
        # param_count 0: logged before the TF-IDF wrapper was unwrapped; must not beat the footprint
        *({"corpus": "multi_lang", "arch": "tfidf", "family": "tfidf", "head": h, "device": "cpu",
           "param_count": 0, "p50_ms_bs1": 1.0, "p95_ms_bs1": 2.0, "p50_ms_bs32": 3.0, "p95_ms_bs32": 4.0}
          for h in ("type", "queue")),
    ])
    footprint = fc.footprint_rows([
        {"corpus": "multi_lang", "arch": "tfidf", "family": "tfidf", "head": h, "artefact_bytes": 2e6, "param_count": 5e5}
        for h in ("type", "queue")
    ] + [{"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "artefact_bytes": 1.1e9, "param_count": None}])
    peak_bytes = 5_000_000_000
    memory = fc.memory_rows(pl.DataFrame([
        {"model_family": "xlmr", "arch": "shared", "stage": "sh3", "corpus": "multi_lang",
         "peak_vram_mb": peak_bytes / 2**20},  # logged as torch's peak bytes / 2**20
    ]))
    rows = {(r["family"], r["stage"]): r for r in fc.cost_rows(latency, memory, footprint)}

    with checked(violations, "cpu_latency_preferred"):
        got = rows[("xlmr", "sh4")]
        if got["latency_device"] != "cpu" or got["latency_1_p50_ms"] != pytest.approx(40.0):
            violations.append(f"cpu_latency_preferred: got {got}")

    with checked(violations, "tfidf_targets_summed"):
        got = rows[("tfidf", "tf4")]
        if got["latency_1_p50_ms"] != pytest.approx(2.0) or got["file_mb"] != pytest.approx(4.0) \
                or got["params_m"] != pytest.approx(1.0):
            violations.append(f"tfidf_targets_summed: got {got}")

    with checked(violations, "recipe_memory_mapped_to_phase_four_in_gb"):
        if rows[("xlmr", "sh4")]["memory_gb"] != pytest.approx(peak_bytes / 1e9):
            violations.append(f"recipe_memory_mapped_to_phase_four_in_gb: expected {peak_bytes / 1e9} GB, "
                              f"got {rows[('xlmr', 'sh4')]}")

    with checked(violations, "transformer_params_from_latency_kept"):
        if rows[("xlmr", "sh4")]["params_m"] != pytest.approx(280.0):
            violations.append(f"transformer_params_from_latency_kept: got {rows[('xlmr', 'sh4')]}")

    assert not violations, "\n".join(violations)
