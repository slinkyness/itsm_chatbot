"""Tests for src/tracking/latency_bench.py: the transformer path must feed the
model tokenized tensors (keyword input_ids/attention_mask), as the serving
runners do, not raw strings. The model/tokenizer are stubs so no weights load."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from src.model import training_loop
from src.schema.mlflow_naming import LATENCY_METRIC_KEYS, METRICS_UNTOUCHED
from src.tracking import latency_bench
from tests.conftest import checked


class _KwargsOnlyModel(torch.nn.Module):
    """Mimics SubwordEncoder.forward's signature: tensors in, never a list of str."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)
        self.cfg = SimpleNamespace(model_name="stub", max_seq_length=4)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        assert isinstance(input_ids, torch.Tensor), "forward must receive tokenized tensors"
        return {"logits": {"priority": self.linear(input_ids.float() * attention_mask)}}


def _stub_tokenizer(texts, max_length, **_):
    n = len(texts)
    return {
        "input_ids": torch.ones((n, max_length), dtype=torch.long),
        "attention_mask": torch.ones((n, max_length), dtype=torch.long),
    }


def test_measure_one_tokenizes_before_forward_and_reports_latency(monkeypatch):
    violations: list[str] = []
    loads: list[dict] = []
    monkeypatch.setattr(
        training_loop,
        "load_transformer_checkpoint",
        lambda path, **kw: loads.append(kw) or _KwargsOnlyModel(),
    )
    monkeypatch.setattr(latency_bench, "ensure_local_model", lambda name: name)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda name: _stub_tokenizer
    )
    monkeypatch.setattr(latency_bench, "_test_texts", lambda corpus: [f"t{i}" for i in range(40)])

    row = latency_bench.measure_one(
        {"corpus": "multi_lang", "arch": "shared", "family": "mbert", "path": "x.pt"}, "cpu"
    )

    with checked(violations, "row_has_error_bs1"):
        if not ("error_bs1" not in row and "error_bs32" not in row):
            violations.append("row_has_error_bs1: " + str(row))
    with checked(violations, "latencies_non_negative_with_p95_p50"):
        if not (row["p50_ms_bs1"] >= 0 and row["p95_ms_bs32"] >= row["p50_ms_bs32"]):
            violations.append(f"latencies_non_negative_with_p95_p50: latencies must be non-negative with p95 >= p50, got {row!r}")
    with checked(violations, "param_count_count_weight_bias"):
        if not (row["param_count"] == 4 * 2 + 2):
            violations.append(f"param_count_count_weight_bias: param_count must count weight and bias, got {row['param_count']}")
    with checked(violations, "loads_with_low_memory"):
        if loads != [{"low_memory": True}]:
            violations.append(f"loads_with_low_memory: the bench must load the checkpoint memory-mapped, got {loads}")

    if violations:
        raise AssertionError(
            f"Validation def measure_one_tokenizes_before_forward_and_reports_latency failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


# ── discovery + CLI ───────────────────────────────────────────────────────────


def test_discover_models_takes_canonical_tfidf_pickle_per_head_and_tags_arch(tmp_path):
    tfidf = tmp_path / "multi_lang" / "tfidf"
    tfidf.mkdir(parents=True)
    # tf3 keeps a dated file per pass; only the canonical best_{head}.pkl is benchmarked
    (tfidf / "type__20260101T000000Z__svm__aaaaaaaaaa.pkl").write_bytes(b"old")
    (tfidf / "type__20260201T000000Z__cnb__bbbbbbbbbb.pkl").write_bytes(b"new")
    (tfidf / "best_type.pkl").write_bytes(b"new")
    # the pipeline a later pass replaced is kept beside it, never benchmarked
    (tfidf / "best_type.prev.pkl").write_bytes(b"old")
    for family_dir in ("xlmr", "xlmr_ensemble", "mbert"):
        (tmp_path / "multi_lang" / family_dir).mkdir(parents=True)
    (tmp_path / "multi_lang" / "xlmr" / "best_mean.pt").write_bytes(b"x")
    (tmp_path / "multi_lang" / "xlmr_ensemble" / "best_mean.pt").write_bytes(b"x")

    found = latency_bench.discover_models(["multi_lang"], checkpoints_dir=tmp_path)

    labels = sorted((e["arch"], e["family"], e["path"].name) for e in found)
    assert labels == [
        ("independent", "xlmr", "best_mean.pt"),
        ("shared", "xlmr", "best_mean.pt"),
        ("tfidf", "tfidf", "best_type.pkl"),
    ], labels


def test_every_metric_name_is_registered_in_naming():
    """Every key the CLI can log must be in METRICS_UNTOUCHED, or db_migrate's
    rename/drop passes treat it as an unknown metric."""
    violations: list[str] = []
    produced = {
        latency_bench.metric_name(field, bs, device)
        for field in latency_bench._ROW_FIELDS  # pylint: disable=protected-access
        for bs in latency_bench._BATCH_SIZES  # pylint: disable=protected-access
        for device in ("cpu", "cuda")
    }
    with checked(violations, "every_produced_metric_registered_vice"):
        if not (produced == set(LATENCY_METRIC_KEYS)):
            violations.append(f"every_produced_metric_registered_vice: every produced metric must be registered and vice versa, diff {sorted(produced ^ set(LATENCY_METRIC_KEYS))}")
    with checked(violations, "latency_metrics_bypass_metrickey"):
        if not (produced <= METRICS_UNTOUCHED):
            violations.append(f"latency_metrics_bypass_metrickey: latency metrics must bypass MetricKey validation, missing {sorted(produced - METRICS_UNTOUCHED)}")
    with checked(violations, "metric_names_carry_stat_batch_size"):
        if not ("latency_p50_ms_bs1_cpu" in produced and "throughput_eps_bs32_cuda" in produced):
            violations.append(f"metric_names_carry_stat_batch_size: metric names must carry stat, batch size and device, got {sorted(produced)}")

    if violations:
        raise AssertionError(
            f"Validation def every_metric_name_is_registered_in_naming failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


_FAKE_ROWS = [
    {"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "path": "a.pt", "device": "cpu",
     "param_count": 10, "p50_ms_bs1": 5.0, "p95_ms_bs1": 7.0, "throughput_eps_bs1": 180.0,
     "error_bs32": "RuntimeError('oom')"},
    {"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "path": "a.pt", "device": "cuda",
     "param_count": 10, "p50_ms_bs1": 1.0, "p95_ms_bs1": 1.5, "throughput_eps_bs1": 900.0,
     "p50_ms_bs32": 8.0, "p95_ms_bs32": 9.0, "throughput_eps_bs32": 3800.0},
]
_FAKE_ENV = {"cpu": "x86_64", "torch": "2.9.0", "python": "3.12", "transformers": "4.57.0", "gpu_name": "GTX 1660 Ti"}


def test_cli_writes_csv_and_md_from_a_fake_entry_list(tmp_path, monkeypatch):
    violations: list[str] = []
    entries = [{"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "path": tmp_path / "a.pt"}]
    seen = {}
    monkeypatch.setattr(latency_bench, "discover_models", lambda corpora=None: entries)

    def _fake_measure_all(found, devices=None):
        seen["entries"], seen["devices"] = found, devices
        return _FAKE_ROWS

    monkeypatch.setattr(latency_bench, "measure_all", _fake_measure_all)
    monkeypatch.setattr(latency_bench, "environment_info", lambda device_str=None: _FAKE_ENV)
    monkeypatch.setattr(latency_bench, "log_to_mlflow", lambda *a, **k: pytest.fail("--no-mlflow given"))

    rc = latency_bench.main(
        ["--corpus", "multi_lang", "--device", "cpu", "cuda", "--out", str(tmp_path / "out"), "--no-mlflow"]
    )

    with checked(violations, "cli_succeed_when_entries_found"):
        if not (rc == 0):
            violations.append(f"cli_succeed_when_entries_found: the CLI must succeed when entries are found, got rc {rc}")
    with checked(violations, "cli_measure_every_entry_on_both_devices"):
        if not (seen == {"entries": entries, "devices": ["cpu", "cuda"]}):
            violations.append(f"cli_measure_every_entry_on_both_devices: the CLI must measure every entry on both devices, got {seen!r}")
    (csv_path,) = (tmp_path / "out").glob("latency_*.csv")
    (md_path,) = (tmp_path / "out").glob("latency_*.md")
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    with checked(violations, "csv_header_carry_device_latency"):
        if not ({"device", "p50_ms_bs1", "throughput_eps_bs32", "error_bs32"} <= set(header)):
            violations.append(f"csv_header_carry_device_latency: the CSV header must carry device, latency, throughput and error columns, got {header!r}")
    md = md_path.read_text(encoding="utf-8")
    with checked(violations, "report_record_device_library_versions"):
        if not ("- gpu_name: GTX 1660 Ti" in md and "- torch: 2.9.0" in md and "- transformers: 4.57.0" in md):
            violations.append(f"report_record_device_library_versions: the report must record device and library versions, got {md!r}")
    with checked(violations, "report_table_hold_measured_row"):
        if not ("| multi_lang/shared/xlmr | cpu | 10 | 5.00 |" in md):
            violations.append(f"report_table_hold_measured_row: the report table must hold the measured row, got {md!r}")
    with checked(violations, "failed_batch_size_reported_with_error"):
        if not ("error_bs32: RuntimeError('oom')" in md):
            violations.append(f"failed_batch_size_reported_with_error: a failed batch size must be reported with its error, got {md!r}")

    if violations:
        raise AssertionError(
            f"Validation def cli_writes_csv_and_md_from_a_fake_entry_list failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_cli_logs_to_mlflow_by_default(tmp_path, monkeypatch):
    entries = [{"corpus": "multi_lang", "arch": "shared", "family": "xlmr", "path": tmp_path / "a.pt"}]
    logged = []
    monkeypatch.setattr(latency_bench, "discover_models", lambda corpora=None: entries)
    monkeypatch.setattr(latency_bench, "measure_all", lambda found, devices=None: _FAKE_ROWS)
    monkeypatch.setattr(latency_bench, "environment_info", lambda device_str=None: _FAKE_ENV)
    monkeypatch.setattr(latency_bench, "log_to_mlflow", lambda rows, env: logged.append(rows) or {})

    latency_bench.main(["--out", str(tmp_path / "out")])

    assert logged == [_FAKE_ROWS], f"without --no-mlflow every measured row is logged, got {logged!r}"


def test_logged_rows_read_back_the_measured_shape():
    """run_rows is log_to_mlflow's inverse: the metrics on a promoted run come back as one
    measure_one-shaped row per device."""
    violations: list[str] = []
    metrics = {
        **latency_bench.row_metrics(_FAKE_ROWS[0]),
        **latency_bench.row_metrics(_FAKE_ROWS[1]),
        "param_count": 10.0,
        "test__f1__global__all__m": 0.8,
    }
    run = SimpleNamespace(
        data=SimpleNamespace(
            metrics=metrics,
            tags={"corpus": "multi_lang", "arch": "independent", "model_family": "xlmr-ensemble"},
        )
    )
    rows = latency_bench.run_rows(run)
    measured = ("p50_ms_bs1", "p95_ms_bs1", "throughput_eps_bs1", "p50_ms_bs32", "p95_ms_bs32", "throughput_eps_bs32")

    with checked(violations, "one_row_per_device"):
        if [r["device"] for r in rows] != ["cpu", "cuda"]:
            violations.append(f"one_row_per_device: got {[r['device'] for r in rows]}")
    with checked(violations, "identity_and_values"):
        for row, fake in zip(rows, _FAKE_ROWS):
            want = {k: fake[k] for k in measured if k in fake}
            got = {k: row[k] for k in measured if k in row}
            if got != want or (row["corpus"], row["arch"], row["family"], row["param_count"]) != (
                "multi_lang", "independent", "xlmr", 10.0
            ):
                violations.append(f"identity_and_values: {row['device']} expected {want}, got {row}")
    with checked(violations, "other_metrics_ignored"):
        if any("test__f1__global__all__m" in r or "f1" in r for r in rows):
            violations.append(f"other_metrics_ignored: got {rows}")
    with checked(violations, "tfidf_head_carried"):
        tf = SimpleNamespace(data=SimpleNamespace(
            metrics={"latency_p50_ms_bs1_cpu": 0.4},
            tags={"corpus": "linux_bugs", "arch": "tfidf", "model_family": "tfidf", "best_for_head": "queue"},
        ))
        if latency_bench.run_rows(tf) != [{"corpus": "linux_bugs", "arch": "tfidf", "family": "tfidf", "head": "queue",
                                           "device": "cpu", "param_count": None, "p50_ms_bs1": 0.4}]:
            violations.append(f"tfidf_head_carried: got {latency_bench.run_rows(tf)}")

    if violations:
        raise AssertionError(
            f"Validation def run_rows failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_cli_returns_nonzero_when_nothing_is_discovered(tmp_path, monkeypatch):
    monkeypatch.setattr(latency_bench, "discover_models", lambda corpora=None: [])
    monkeypatch.setattr(latency_bench, "measure_all", lambda *a, **k: pytest.fail("nothing to measure"))
    assert latency_bench.main(["--out", str(tmp_path)]) == 1, (
        "the CLI must return non-zero when nothing is discovered"
    )


def test_log_to_mlflow_puts_flat_metrics_on_the_promoted_run(monkeypatch):
    violations: list[str] = []
    mlflow = pytest.importorskip("mlflow")
    client = MagicMock()
    client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="7")
    client.search_runs.return_value = [
        SimpleNamespace(info=SimpleNamespace(run_id="newer"), data=SimpleNamespace(tags={})),
        SimpleNamespace(info=SimpleNamespace(run_id="promoted"), data=SimpleNamespace(tags={"source_run_id": "sh3-1"})),
    ]
    monkeypatch.setattr(
        "src.schema.checkpoint_layout.read_checkpoint_manifest", lambda path: {"run_id": "sh3-1"}
    )
    started, metrics, tags = [], [], []
    run_ctx = MagicMock()
    run_ctx.__enter__ = MagicMock(return_value=None)
    run_ctx.__exit__ = MagicMock(return_value=False)
    monkeypatch.setattr(mlflow, "start_run", lambda run_id: started.append(run_id) or run_ctx)
    monkeypatch.setattr(mlflow, "log_metrics", metrics.append)
    monkeypatch.setattr(mlflow, "set_tags", tags.append)

    logged = latency_bench.log_to_mlflow(_FAKE_ROWS, _FAKE_ENV, client=client)

    with checked(violations, "manifest_matched_sh4_run_wins_over"):
        if not (started == ["promoted", "promoted"]):
            violations.append("manifest_matched_sh4_run_wins_over: the manifest-matched sh4 run wins over the newest")
    with checked(violations, "each_device_metrics_go_promoted_run"):
        if not (logged == {"multi_lang/shared/xlmr [cpu]": "promoted", "multi_lang/shared/xlmr [cuda]": "promoted"}):
            violations.append(f"each_device_metrics_go_promoted_run: each device's metrics must go to the promoted run, got {logged!r}")
    filt = client.search_runs.call_args.kwargs["filter_string"]
    with checked(violations, "promoted_run_found_by_sh4_stage_best_for"):
        if not ("tags.stage = 'sh4'" in filt and "tags.best_for_corpus = 'multi_lang'" in filt):
            violations.append(f"promoted_run_found_by_sh4_stage_best_for: the promoted run must be found by its sh4 stage and best_for_corpus tags, got {filt!r}")
    with checked(violations, "cpu_row_become_flat_device_suffixed"):
        if not (metrics[0] == {"latency_p50_ms_bs1_cpu": 5.0, "latency_p95_ms_bs1_cpu": 7.0, "throughput_eps_bs1_cpu": 180.0}):
            violations.append(f"cpu_row_become_flat_device_suffixed: the cpu row must become flat device-suffixed metrics, got {metrics[0]!r}")
    with checked(violations, "cuda_row_log_all_six_metrics"):
        if not (metrics[1]["latency_p95_ms_bs32_cuda"] == 9.0 and len(metrics[1]) == 6):
            violations.append(f"cuda_row_log_all_six_metrics: the cuda row must log all six metrics, got {metrics[1]!r}")
    with checked(violations, "each_device_name_tagged"):
        if not (tags[1]["latency_device_cuda"] == "GTX 1660 Ti" and tags[0]["latency_device_cpu"] == "x86_64"):
            violations.append(f"each_device_name_tagged: each device's name must be tagged, got {tags!r}")

    if violations:
        raise AssertionError(
            f"Validation def log_to_mlflow_puts_flat_metrics_on_the_promoted_run failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
