"""eda/_data_statistics_helpers.py: the section readings of eda/data_statistics.py name what the
shown frames hold and stay silent, without raising, when they hold nothing; the language charts
draw one bar per split or per class, the classes counted as the reading counts them."""

from __future__ import annotations

import _data_statistics_helpers as hu
import polars as pl
from tests.conftest import checked


def _language_frame() -> pl.DataFrame:
    return pl.DataFrame({
        "label": ["net", "net", "net", "disk", "net", "disk"],
        "language": ["en", "en", "de", "en", "en", "de"],
        "_split": ["train", "train", "train", "train", "test", "test"],
    })


def test_head_language_reading():
    violations: list[str] = []
    df = _language_frame()
    top = df.group_by("language").len().sort("len", descending=True)["language"][0]

    with checked(violations, "share_range_per_split"):
        out = hu.head_language_reading(df, "label", "_split", "language")
        train = df.filter(pl.col("_split") == "train").group_by("label").agg((pl.col("language") == top).mean())
        expected = (f"`{top}`", f"{train['language'].min():.1%}", f"{train['language'].max():.1%}", "test")
        if not all(part in out for part in expected):
            violations.append(f"share_range_per_split: top language and its range per split, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.head_language_reading(df.head(0), "label", "_split", "language"),
                hu.head_language_reading(df, "absent", "_split", "language")]
        if any(outs):
            violations.append(f"nothing_to_describe: empty frame or column gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def head_language_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_language_charts():
    violations: list[str] = []
    df = _language_frame()
    domain = sorted(df["language"].unique().to_list())
    colours = hu.CATEGORICAL[:len(domain)]

    with checked(violations, "one_bar_per_split"):
        spec = hu.language_split_chart(df, "language", "_split", "t", domain, colours, False).to_dict()
        counts = next(c for c in spec["hconcat"] if c.get("title", {}).get("text", "").startswith("Tickets"))
        rows = spec["datasets"][counts["data"]["name"]]
        expected = [df.filter(pl.col("_split") == s).height for s in ("train", "test")]
        if [int(r["text"].split()[0]) for r in rows] != expected:
            violations.append(f"one_bar_per_split: ticket counts {expected}, got {rows}")

    with checked(violations, "classes_as_the_reading_counts_them"):
        train = df.filter(pl.col("_split") == "train")
        spec = hu.class_language_chart(train, "label", "language", "t", domain, colours, True, max_classes=1).to_dict()
        counts = next(c for c in spec["hconcat"] if c.get("title", {}).get("text", "").startswith("Tickets"))
        rows = spec["datasets"][counts["data"]["name"]]
        top = train.group_by("label").len().sort(["len", "label"], descending=[True, False]).row(0)
        if [r["row"] for r in rows] != [top[0]] or not rows[0]["text"].startswith(f"{top[1]:,}"):
            violations.append(f"classes_as_the_reading_counts_them: expected {top}, got {rows}")

    with checked(violations, "nothing_to_draw"):
        outs = [hu.language_split_chart(df.head(0), "language", "_split", "t", domain, colours, False),
                hu.class_language_chart(df.head(0), "label", "language", "t", domain, colours, False)]
        if any(o is not None for o in outs):
            violations.append("nothing_to_draw: an empty frame draws nothing")

    if violations:
        raise AssertionError(
            f"Validation def language charts failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_language_reading():
    violations: list[str] = []
    df = _language_frame()
    counts = df.group_by("language").len().sort("len", descending=True)

    with checked(violations, "multi_language_corpus"):
        single = df.filter(pl.col("language") == counts["language"][0])
        out = hu.language_reading({"mixed": df, "single": single})
        expected = ("**mixed**", f"`{counts['language'][0]}`", f"`{counts['language'][1]}`",
                    f"{counts['len'][0] / counts['len'][1]:.1f} times")
        if not all(part in out for part in expected) or "**single**" in out:
            violations.append(f"multi_language_corpus: only the mixed corpus is described, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.language_reading({}), hu.language_reading({"empty": df.head(0)})]
        if any(outs):
            violations.append(f"nothing_to_describe: no data gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def language_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_length_reading():
    violations: list[str] = []
    short = pl.DataFrame({"full": ["ab", "abcd"], "truncated": ["ab", "abcd"]})
    long = pl.DataFrame({"full": ["a" * 40, "a" * 60], "truncated": ["a" * 30, "a" * 60]})

    with checked(violations, "longer_corpus_and_truncation"):
        out = hu.length_reading({"short": short, "long": long})
        times = long["full"].str.len_bytes().median() / short["full"].str.len_bytes().median()
        cut = long.filter(pl.col("full") != pl.col("truncated")).height / long.height
        if not ("longest in **long**" in out and f"{times:.1f} times" in out and f"**long** ({cut:.1%})" in out):
            violations.append(f"longer_corpus_and_truncation: medians and cut shares compared, got {out!r}")

    with checked(violations, "single_corpus"):
        out = hu.length_reading({"short": short})
        if f"{short['full'].str.len_bytes().median():,.0f} bytes" not in out or "longest" in out:
            violations.append(f"single_corpus: no comparison with one corpus, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.length_reading({}), hu.length_reading({"empty": short.head(0)})]
        if any(outs):
            violations.append(f"nothing_to_describe: no data gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def length_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_coverage_reading():
    violations: list[str] = []
    table = pl.DataFrame({
        "corpus": ["c", "c", "c"],
        "family": ["mBERT", "XLM-R", "ByT5"],
        "covered_256": ["90.0%", "80.0%", "10.0%"],
    })

    with checked(violations, "highest_and_lowest_family"):
        out = hu.coverage_reading(table)
        first, last = table.row(0, named=True), table.row(-1, named=True)
        expected = (f"highest for {first['family']}, {first['covered_256']}",
                    f"lowest for {last['family']}, {last['covered_256']}")
        if not all(part in out for part in expected):
            violations.append(f"highest_and_lowest_family: names both ends, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.coverage_reading(table.head(0)), hu.coverage_reading(pl.DataFrame())]
        if any(outs):
            violations.append(f"nothing_to_describe: an empty table gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def coverage_reading failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_sizing_and_imbalance_readings():
    violations: list[str] = []
    sizes = pl.DataFrame({"corpus": ["a", "b"], "n_total": [300, 100], "median_bytes_full": [50.0, 70.0]})
    labels = pl.DataFrame({
        "corpus": ["a", "a", "b"],
        "label_column": ["label", "type", "label"],
        "split": ["pooled", "train", "pooled"],
        "imbalance_ratio": [12.5, 99.0, 2.0],
    })

    with checked(violations, "larger_and_longer_corpus"):
        out = hu.sizing_reading(sizes)
        big, small = sizes.row(0, named=True), sizes.row(1, named=True)
        expected = (f"**{big['corpus']}** has the most tickets", f"{big['n_total'] / small['n_total']:.1f} times",
                    f"longest in **{small['corpus']}**")
        if not all(part in out for part in expected):
            violations.append(f"larger_and_longer_corpus: size and median length leaders, got {out!r}")

    with checked(violations, "pooled_rows_only"):
        out = hu.imbalance_reading(labels)
        pooled = labels.filter(pl.col("split") == "pooled")
        expected = (f"{pooled['imbalance_ratio'].max():.1f}x", f"{pooled['imbalance_ratio'].min():.1f}x")
        other = labels.filter(pl.col("split") != "pooled")["imbalance_ratio"][0]
        if not all(part in out for part in expected) or f"{other:.1f}x" in out:
            violations.append(f"pooled_rows_only: ranks the pooled rows alone, got {out!r}")

    with checked(violations, "nothing_to_describe"):
        outs = [hu.sizing_reading(pl.DataFrame()), hu.imbalance_reading(labels.head(0))]
        if any(outs):
            violations.append(f"nothing_to_describe: an empty table gives no reading, got {outs!r}")

    if violations:
        raise AssertionError(
            f"Validation def sizing_reading/imbalance_reading failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
