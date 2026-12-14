"""Unit tests for src/etl/extract_kaggle.py.

One test function per production callable, each collecting every failure into a
`violations` list and raising once at the end, see tests/README_TESTS.md.
"""

from tests.conftest import checked
from utils.paths import RAW_DATA


def test_kaggle_main(kaggle_src, tmp_path, run_kaggle_main):
    violations: list[str] = []

    with checked(violations, "nested_dir"):
        out = tmp_path / "deep" / "nested"
        run_kaggle_main(kaggle_src, out)
        if not out.is_dir():
            violations.append("nested_dir: out_dir's missing parent directories must be created automatically")
        if not (out / "data.csv").exists():
            violations.append("nested_dir: every file from the downloaded dataset must be copied to out_dir")
        if not (out / "readme.txt").exists():
            violations.append("nested_dir: non-data files (e.g. readme) must also be copied, not filtered out")

    with checked(violations, "empty_source"):
        src = tmp_path / "empty"
        src.mkdir()
        out = tmp_path / "out"
        run_kaggle_main(src, out)
        if not out.is_dir():
            violations.append("empty_source: out_dir must be created automatically even with nothing to copy")
        if list(out.iterdir()) != []:
            violations.append("empty_source: an empty source dataset must produce an empty (not missing) out_dir")

    if violations:
        raise AssertionError(
            f"Validation def main failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_kaggle_parser(tmp_path, reloaded_kaggle_module):
    args = reloaded_kaggle_module(tmp_path).build_parser().parse_args([])

    if args.out_dir != RAW_DATA:
        raise AssertionError(
            "Validation def build_parser failed with 1 error(s):\n"
            f"defaults: --out-dir must default to RAW_DATA ({RAW_DATA}), got {args.out_dir}"
        )
