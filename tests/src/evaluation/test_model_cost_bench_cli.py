"""src/evaluation/model_cost_bench_cli.py: the ratio table, session accounting and the CLI plan,
required flags and note. MLflow is a throwaway sqlite store (mlflow_scratch_client), never the
tracking database."""

import json

import pytest

from src.evaluation import model_cost_bench as ccb
from src.evaluation import model_cost_bench_cli as cli
from tests.conftest import checked
from tests.src.evaluation.test_model_cost_bench import CU_PER_HOUR, _colab, _home


@pytest.fixture
def scratch_client(mlflow_scratch_client, monkeypatch):
    """The scratch-store client, also returned by the CLI's get_mlflow_client."""
    monkeypatch.setattr(cli, "get_mlflow_client", lambda: mlflow_scratch_client)
    return mlflow_scratch_client


def test_ratio_markdown_marks_missing_and_names_chf():
    violations: list[str] = []
    pairs = ccb.ratio_rows([_colab([10.0]), _home("fp16", [40.0]), _colab([20.0], family="byt5", batch_size=16)])
    with checked(violations, "markdown_marks_missing_and_names_chf"):
        table = cli.ratio_markdown(pairs)
        if cli.MISSING not in table or "CHF" not in table or "EUR" in table or table.count("\n") != len(pairs) + 1:
            violations.append(f"markdown_marks_missing_and_names_chf: got {table!r}")

    if violations:
        raise AssertionError(
            f"Validation def ratio_markdown failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_session_units_by_rate_and_by_balance():
    violations: list[str] = []
    session = {"kind": ccb.KIND_SESSION, "device_label": "colab_a100", "session_started_at": "2026-10-30T10:00:00Z",
               "session_ended_at": "2026-10-30T11:00:00Z", "wall_seconds": 1800.0, "cu_per_hour": CU_PER_HOUR,
               "cu_balance_start": 100.0}
    before = {"kind": ccb.KIND_NOTE, "device_label": "colab_a100", "noted_at": "2026-10-30T09:00:00Z", "cu_balance_end": 1.0}
    after = {"kind": ccb.KIND_NOTE, "device_label": "colab_a100", "noted_at": "2026-10-30T11:05:00Z", "cu_balance_end": 96.5}
    (summary,) = cli.session_summary([session, before, after])

    with checked(violations, "cu_by_rate"):
        if abs(summary["cu_by_rate"] - CU_PER_HOUR / 2) > 1e-12:
            violations.append(f"cu_by_rate: expected {CU_PER_HOUR / 2}, got {summary['cu_by_rate']}")
    with checked(violations, "cu_by_balance_uses_note_after_session"):
        if summary["cu_by_balance"] != 3.5:
            violations.append(f"cu_by_balance_uses_note_after_session: expected 3.5, got {summary['cu_by_balance']}")

    if violations:
        raise AssertionError(
            f"Validation def session_summary failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_cli_plan_required_flags_and_note(tmp_path, capsys, scratch_client, monkeypatch):
    violations: list[str] = []
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    client = scratch_client

    with checked(violations, "dry_run_plans_recipe_cells"):
        code = cli.main(["measure", "--device-label", "home_1660ti", "--precision", "fp16", "fp32",
                         "--out", str(report_dir), "--dry-run"])
        out = capsys.readouterr().out
        if code != 0 or f"billing={ccb.BILLING_ELECTRICITY}" not in out:
            violations.append(f"dry_run_plans_recipe_cells: code {code}, output {out!r}")
        for family in ("mbert", "xlmr"):
            cell = ccb.RECIPE_CELLS[family]
            line = f"{family}: batch {cell.batch_size}, {cell.train_layers} trainable blocks, precision fp32"
            if line not in out:
                violations.append(f"dry_run_plans_recipe_cells: missing {line!r} in {out!r}")
        if list(report_dir.iterdir()):
            violations.append(f"dry_run_plans_recipe_cells: dry run wrote {list(report_dir.iterdir())}")
    with checked(violations, "colab_run_requires_cu_rate"):
        try:
            with pytest.raises(SystemExit):
                cli.main(["measure", "--device-label", "colab_a100", "--out", str(report_dir)])
        except BaseException as exc:  # pytest.raises' Failed is not an Exception
            violations.append(f"colab_run_requires_cu_rate: no usage error without --cu-per-hour ({exc!r})")
        capsys.readouterr()
    with checked(violations, "price_requires_date"):
        try:
            with pytest.raises(SystemExit):
                cli.main(["ratio", "--chf-per-kwh", "0.3"])
        except BaseException as exc:  # pytest.raises' Failed is not an Exception
            violations.append(f"price_requires_date: no usage error without --price-date ({exc!r})")
        capsys.readouterr()
    with checked(violations, "ratio_without_rows_fails"):
        if cli.main(["ratio"]) != 1:
            violations.append("ratio_without_rows_fails: expected exit 1 with nothing in MLflow")
    with checked(violations, "note_reaches_report_and_mlflow"):
        cli.main(["note", "--device-label", "colab_a100", "--cu-balance-end", "42.5", "--out", str(report_dir)])
        lines = (report_dir / "bench_colab_a100.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != 1 or json.loads(lines[0])["cu_balance_end"] != 42.5:
            violations.append(f"note_reaches_report_and_mlflow: report got {lines}")
        notes = [r for r in ccb.read_rows_mlflow(client) if r["kind"] == ccb.KIND_NOTE]
        if [n.get("cu_balance_end") for n in notes] != [42.5]:
            violations.append(f"note_reaches_report_and_mlflow: MLflow got {notes}")
    with checked(violations, "unreachable_mlflow_keeps_the_report"):
        def _unreachable():
            raise ConnectionError("no tunnel")

        monkeypatch.setattr(cli, "get_mlflow_client", _unreachable)
        code = cli.main(["note", "--device-label", "home_1660ti", "--cu-balance-end", "1.0", "--out", str(report_dir)])
        lines = (report_dir / "bench_home_1660ti.jsonl").read_text(encoding="utf-8").splitlines()
        if code != 0 or len(lines) != 1:
            violations.append(f"unreachable_mlflow_keeps_the_report: code {code}, report {lines}")

    if violations:
        raise AssertionError(
            f"Validation def main failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
