"""src/schema/staged_columns.py: the allowed-column check of the findings tables."""

import pytest

from src.schema import staged_columns as sc
from tests.conftest import checked


def test_check_columns_rejects_unlisted_files_and_columns():
    violations: list[str] = []
    name, columns = next(iter(sc.PARQUET_COLUMNS.items()))

    with checked(violations, "listed_columns_pass"):
        sc.check_columns(name, columns)
        sc.check_columns(name, [])  # an empty table has no columns

    for label, bad_name, bad_columns in (
        ("unknown_column", name, (*columns, "run_id")),
        ("unknown_file", "transcripts", columns),
    ):
        with checked(violations, label):
            try:
                sc.check_columns(bad_name, bad_columns)
            except ValueError as err:
                if bad_name not in str(err):
                    violations.append(f"{label}: the message does not name the file: {err}")
            else:
                violations.append(f"{label}: accepted")

    with checked(violations, "no_run_ids_or_folders_listed"):
        listed = {c for cols in sc.PARQUET_COLUMNS.values() for c in cols}
        leaked = sorted(listed & {"run_id", "source_run_id", "eval_run_ids", "source"})
        if leaked:
            violations.append(f"no_run_ids_or_folders_listed: {leaked}")

    if violations:
        pytest.fail("\n".join(violations))


def test_gpu_label_shortens_device_strings():
    violations: list[str] = []
    cases = {"NVIDIA GeForce GTX 1660 Ti": "GTX 1660 Ti", "NVIDIA A100-SXM4-40GB": "A100", None: "unknown"}
    for raw, short in cases.items():
        with checked(violations, f"label_of_{short}"):
            got = sc.gpu_label(raw)
            if got != short or sc.gpu_label(short) != (short if raw else "unknown") and raw:
                violations.append(f"label_of_{short}: {raw!r} gave {got!r}")

    if violations:
        pytest.fail("\n".join(violations))
