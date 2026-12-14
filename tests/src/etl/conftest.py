"""
Fixtures shared across tests/src/etl/ only.
Each fixture yields a real production instance: no mocks, no wrappers,
except where the ETL step under test (e.g. Kaggle download, tokenizer) has
an external dependency that must be mocked at the boundary.
"""

import importlib
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import polars as pl
import pytest
import torch

from src.config.model import CORPUS_HEAD_MAP, heads_for_corpus
from src.etl.extract_bugzilla import BugzillaScraper, ScrapeConfig
from src.etl.load_model import PreTokenizer
from src.etl.transform_cleaning import CleanConfig, DataCleaner
from src.etl.transform_deduplication import DedupeConfig, Deduplicator

# Synthetic vocabularies for the scale-ladder frames, also imported by the bench files.
_LANGS = ["en", "de", "fr", "es", "pt"]
_LABELS = ["billing", "technical", "shipping", "returns", "general"]
_PRIOS = ["low", "normal", "high", "critical"]
_TYPES = ["question", "complaint", "request"]

# ── BugzillaScraper ───────────────────────────────────────────────────────────
#
# Plain helpers (not fixtures) shared between test_extract_bugzilla.py and
# test_extract_bugzilla_scraper.py.


def make_bugzilla_scraper(tmp_path, page_size: int = 5) -> BugzillaScraper:
    return BugzillaScraper(ScrapeConfig(out_dir=tmp_path, max_workers=2, page_size=page_size))


def make_bug(i: int, product: str = "Drivers", component: str = "Sound(ALSA)") -> dict:
    return {
        "id": i,
        "product": product,
        "component": component,
        "summary": f"Bug {i}",
        "severity": "normal",
    }


def mock_bugzilla_response(status: int, json_body=None, with_raise_for_status: bool = False):
    """A MagicMock aiohttp session whose .get() returns an async-context-manager response."""
    resp = MagicMock()
    resp.status = status
    if json_body is not None:
        resp.json = AsyncMock(return_value=json_body)
    if with_raise_for_status:
        resp.raise_for_status = MagicMock()
    resp.__aenter__ = AsyncMock(return_value=resp)
    resp.__aexit__ = AsyncMock(return_value=False)
    session = MagicMock()
    session.get = MagicMock(return_value=resp)
    return session, resp


@pytest.fixture()
def scraper(tmp_path):
    return BugzillaScraper(ScrapeConfig(out_dir=tmp_path, max_workers=2, page_size=5))


@pytest.fixture()
def checkpoint_path(tmp_path):
    return tmp_path / "cp.json"


@pytest.fixture()
def minimal_bugs() -> List[dict]:
    return [
        {
            "id": i,
            "product": "Drivers",
            "component": "Sound(ALSA)",
            "summary": f"Bug {i}: oops in subsystem",
            "severity": "normal",
        }
        for i in range(1, 4)
    ]


@pytest.fixture()
def mergeable_bug() -> dict:
    return {
        "id": 99,
        "product": "SCSI Drivers",
        "component": "Other",
        "summary": "SCSI timeout",
        "severity": "critical",
    }


@pytest.fixture()
def rare_label_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "product": ["A", "A", "A", "B"],
            "component": ["x", "x", "x", "y"],
            "text": ["t1", "t2", "t3", "t4"],
        }
    )


# ── DataCleaner ───────────────────────────────────────────────────────────────


def build_cleaner(
    max_length: int = CleanConfig.max_length,
    test_frac: float = CleanConfig.test_frac,
    seed: int = CleanConfig.seed,
) -> DataCleaner:
    """Single constructor for every DataCleaner a test needs.

    Defaults mirror `CleanConfig` itself rather than restating its numbers, so a
    change to the production defaults propagates here. Replaces the family of
    one-off `cleaner_budget_10` / `cleaner_tiny` / `dc_512` fixtures: a test that
    needs a specific byte budget asks for it at the call site instead of adding
    another fixture name.
    """
    return DataCleaner(CleanConfig(max_length=max_length, test_frac=test_frac, seed=seed))


def clean_texts(cleaner: DataCleaner, texts: list[str]) -> list[str]:
    """Run `DataCleaner._clean` over `texts` and return the cleaned strings."""
    return (
        pl.LazyFrame({"x": pl.Series(texts, dtype=pl.String)})
        .select(cleaner._clean(pl.col("x")))
        .collect()["x"]
        .to_list()
    )


def truncate_texts(cleaner: DataCleaner, texts: list[str]) -> list[str]:
    """Run `DataCleaner._add_truncated_column` over `texts` and return the truncated
    strings, in input order (the method itself restores original row order)."""
    return (
        cleaner._add_truncated_column(
            pl.LazyFrame({"t": pl.Series(texts, dtype=pl.String)}), "t", "truncated"
        )
        .collect()["truncated"]
        .to_list()
    )


def nfc_texts(cleaner: DataCleaner, texts: list[str]) -> list[str]:
    """Run `DataCleaner._nfc_normalize` over `texts` and return the normalized strings."""
    return (
        pl.LazyFrame({"t": pl.Series(texts, dtype=pl.String)})
        .select(cleaner._nfc_normalize(pl.col("t")))
        .collect()["t"]
        .to_list()
    )


@pytest.fixture()
def make_cleaner():
    """Factory fixture: `make_cleaner(max_length=32)` for any non-default budget."""
    return build_cleaner


@pytest.fixture()
def cleaner(request) -> DataCleaner:
    return build_cleaner(max_length=getattr(request, "param", 512), test_frac=0.2)


@pytest.fixture()
def cleaner_lf() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "raw_text": [
                "<en> Subject One|Body with https://example.com and user@test.org",
                "<de> Betreff Zwei|Nachricht mit Fehler AB-4321",
                None,
            ],
            "priority": ["low", "high", "low"],
            "label": ["billing", "technical", "billing"],
            "type": ["q", "r", "q"],
            "language": ["en", "de", "en"],
        }
    )


@pytest.fixture()
def split_df() -> pl.DataFrame:
    labels = list(range(5)) * 20
    return pl.DataFrame(
        {
            "label_encoded": labels,
            "full": [f"text_{i}" for i in range(len(labels))],
        }
    )


# ── Normalize / Kaggle ────────────────────────────────────────────────────────


@pytest.fixture()
def multilang_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "subject": ["Hallo", "Bonjour", "Hola"],
            "body": ["Text DE", "Text FR", "Text ES"],
            "queue": ["cat_a", "cat_b", "cat_a"],
            "language": ["de", "fr", "es"],
            "priority": ["low", "high", "normal"],
            "type": ["q", "r", "q"],
        }
    )


@pytest.fixture()
def multi_lang_files(tmp_path, multilang_df):
    files = []
    for i, lang in enumerate(["en", "de", "fr", "es", "pt"]):
        fp = tmp_path / f"corpus-multi_lang-{i}.csv"
        multilang_df.with_columns(pl.lit(lang).alias("language")).write_csv(fp)
        files.append(fp)
    return files, tmp_path / "out"


@pytest.fixture()
def kaggle_src(tmp_path):
    src = tmp_path / "kaggle_src"
    src.mkdir()
    (src / "data.csv").write_text("a,b\n1,2\n")
    (src / "readme.txt").write_text("readme")
    return src


@pytest.fixture()
def out_dir(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    return d


@pytest.fixture()
def normalize_main_in_dir(tmp_path, multilang_df):
    """Raw input directory with one multi_lang CSV that normalize main() picks up."""
    in_dir = tmp_path / "raw"
    in_dir.mkdir()
    multilang_df.write_csv(in_dir / "corpus-multi_lang-0.csv")
    return in_dir


@pytest.fixture()
def normalize_main_args(normalize_main_in_dir, tmp_path):
    """Namespace wired to normalize_main_in_dir, ready to pass to normalize main().

    Parsed by normalize's own build_parser(), so every flag main() reads (--suffix,
    --tag-language, ...) is present at its CLI default."""
    from src.etl.transform_normalize import build_parser

    return build_parser().parse_args(
        ["--in-dir", str(normalize_main_in_dir), "--out-dir", str(tmp_path / "normalized")]
    )


@pytest.fixture()
def reloaded_kaggle_module():
    """Factory: reload src.etl.extract_kaggle with kagglehub mocked to point at
    ``src``, returning the reloaded module for direct inspection (parser,
    main, etc.) rather than driving main() end-to-end."""

    def _reload(src: Path):
        mock = MagicMock()
        mock.dataset_download.return_value = str(src)
        with patch.dict("sys.modules", {"kagglehub": mock}):
            import src.etl.extract_kaggle as mod

            importlib.reload(mod)
            return mod

    return _reload


@pytest.fixture()
def run_kaggle_main(reloaded_kaggle_module):
    def _run(src: Path, out: Path) -> None:
        mod = reloaded_kaggle_module(src)
        mod.main(out_dir=out)

    return _run


@pytest.fixture()
def multilang_csv(tmp_path, multilang_df):
    """Multi-lang schema: already has language and type columns."""
    fp = tmp_path / "corpus-multi_lang-0.csv"
    multilang_df.write_csv(fp)
    return fp


@pytest.fixture()
def no_type_csv(tmp_path):
    """CSV without a 'type' column: exercises the null-default branch."""
    fp = tmp_path / "no_type.csv"
    pl.DataFrame(
        {
            "subject": ["s"],
            "body": ["b"],
            "queue": ["c"],
            "priority": ["low"],
            "language": ["en"],
        }
    ).write_csv(fp)
    return fp


@pytest.fixture()
def unfiltered_csv(tmp_path, multilang_df):
    """Name contains 'unfiltered': must be skipped by transform_raw."""
    fp = tmp_path / "corpus-unfiltered.csv"
    multilang_df.write_csv(fp)
    return fp


@pytest.fixture()
def single_csv(tmp_path, multilang_df):
    """Non-multi_lang name: must be written individually by transform_raw."""
    fp = tmp_path / "linux_bugs.csv"
    multilang_df.write_csv(fp)
    return fp


# ── PreTokenizer ──────────────────────────────────────────────────────────────


def _make_df(n: int, include_label_cols: bool = True, corpus: str = "multi_lang") -> pl.DataFrame:
    data: dict = {"full": [f"text {i}" for i in range(n)]}
    if include_label_cols:
        for head in heads_for_corpus(corpus):
            data[CORPUS_HEAD_MAP[head]] = list(range(n))
    return pl.DataFrame(data)


def _mock_tok(texts, **kwargs):
    b = len(texts)
    seq = kwargs.get("max_length", 64)
    return {
        "input_ids": torch.zeros(b, seq, dtype=torch.long),
        "attention_mask": torch.ones(b, seq, dtype=torch.long),
    }


@pytest.fixture(scope="session")
def fake_tokenizer():
    return MagicMock(side_effect=_mock_tok)


@pytest.fixture(scope="session")
def pre_tok(fake_tokenizer):
    return PreTokenizer("mbert", fake_tokenizer)


@pytest.fixture()
def cache_setup(tmp_path, fake_tokenizer):
    corpus = "multi_lang"
    cache_dir = tmp_path / corpus / "mbert_8_full"
    cache_dir.mkdir(parents=True)
    df = _make_df(4)
    dfs = {corpus: {"train": df, "test": df}}
    return cache_dir, dfs, PreTokenizer("mbert", fake_tokenizer)


@pytest.fixture(scope="session")
def sample_df_small():
    return _make_df(8)


@pytest.fixture(scope="session")
def sample_df_1k():
    return _make_df(1_000)


@pytest.fixture(scope="session")
def sample_df_10k():
    return _make_df(10_000)


@pytest.fixture(scope="session")
def sample_df_50k():
    return _make_df(50_000)

@pytest.fixture(scope="session")
def sample_df_100k():
    return _make_df(100_000)


def _make_lazy_frame(n: int) -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "raw_text": [
                f"<{_LANGS[i % 5]}> Subject {i}|Body https://example.com/{i} "
                f"user{i}@domain.org AB-{1000+i} {10**8+i}"
                for i in range(n)
            ],
            "priority": [_PRIOS[i % 4] for i in range(n)],
            "label": [_LABELS[i % 5] for i in range(n)],
            "type": [_TYPES[i % 3] for i in range(n)],
            "language": [_LANGS[i % 5] for i in range(n)],
        }
    )


def _make_clean_series(n: int) -> pl.DataFrame:
    return pl.Series(
        "x",
        [
            f"<en> Sub {i}|Body https://x.com user@y.com 0xdeadbeef AB-{1000+i} <b>html</b>"
            for i in range(n)
        ],
    ).to_frame()


def _make_split_df(n: int) -> pl.DataFrame:
    repeats, remainder = divmod(n, 10)
    labels = list(range(10)) * repeats + list(range(remainder))
    return pl.DataFrame(
        {
            "label_encoded": labels,
            "full": [f"text {i}" for i in range(n)],
            "truncated": [f"text {i}" for i in range(n)],
        }
    )


@pytest.fixture(scope="session")
def dc_default():
    return build_cleaner()


@pytest.fixture(scope="session")
def dc_512():
    return build_cleaner(max_length=512)


@pytest.fixture(scope="session")
def clean_df_1k():
    return _make_clean_series(1_000)


@pytest.fixture(scope="session")
def clean_df_10k():
    return _make_clean_series(10_000)


@pytest.fixture(scope="session")
def clean_df_50k():
    return _make_clean_series(50_000)


@pytest.fixture(scope="session")
def clean_df_100k():
    return _make_clean_series(100_000)


@pytest.fixture(scope="session")
def truncate_df_1k():
    return pl.Series("x", [f"Subject {i}|" + "B" * 800 for i in range(1_000)]).to_frame()


@pytest.fixture(scope="session")
def truncate_df_10k():
    return pl.Series("x", [f"Subject {i}|" + "B" * 800 for i in range(10_000)]).to_frame()


@pytest.fixture(scope="session")
def truncate_df_50k():
    return pl.Series("x", [f"Subject {i}|" + "B" * 800 for i in range(50_000)]).to_frame()


@pytest.fixture(scope="session")
def truncate_df_100k():
    return pl.Series("x", [f"Subject {i}|" + "B" * 800 for i in range(100_000)]).to_frame()


@pytest.fixture(scope="session")
def nfc_df_1k():
    return pl.Series("t", [f"café résumé naïve {i}" for i in range(1_000)]).to_frame()


@pytest.fixture(scope="session")
def nfc_df_10k():
    return pl.Series("t", [f"café résumé naïve {i}" for i in range(10_000)]).to_frame()


@pytest.fixture(scope="session")
def nfc_df_50k():
    return pl.Series("t", [f"café résumé naïve {i}" for i in range(50_000)]).to_frame()


@pytest.fixture(scope="session")
def nfc_df_100k():
    return pl.Series("t", [f"café résumé naïve {i}" for i in range(100_000)]).to_frame()


@pytest.fixture(scope="session")
def labels_df_1k():
    return pl.DataFrame({"label": [_LABELS[i % 5] for i in range(1_000)]})


@pytest.fixture(scope="session")
def labels_df_10k():
    return pl.DataFrame({"label": [_LABELS[i % 5] for i in range(10_000)]})


@pytest.fixture(scope="session")
def labels_df_50k():
    return pl.DataFrame({"label": [_LABELS[i % 5] for i in range(50_000)]})


@pytest.fixture(scope="session")
def labels_df_100k():
    return pl.DataFrame({"label": [_LABELS[i % 5] for i in range(100_000)]})


@pytest.fixture(scope="session")
def lazy_frame_1k():
    return _make_lazy_frame(1_000)


@pytest.fixture(scope="session")
def lazy_frame_10k():
    return _make_lazy_frame(10_000)


@pytest.fixture(scope="session")
def lazy_frame_50k():
    return _make_lazy_frame(50_000)


@pytest.fixture(scope="session")
def lazy_frame_100k():
    return _make_lazy_frame(100_000)


@pytest.fixture(scope="session")
def split_df_1k():
    return _make_split_df(1_000)


@pytest.fixture(scope="session")
def split_df_10k():
    return _make_split_df(10_000)


@pytest.fixture(scope="session")
def split_df_50k():
    return _make_split_df(50_000)


@pytest.fixture(scope="session")
def split_df_100k():
    return _make_split_df(100_000)


# ── Deduplicator ──────────────────────────────────────────────────────────────


@pytest.fixture()
def deduplicator():
    return Deduplicator(DedupeConfig(seed=0))


@pytest.fixture()
def deduplicator_lenient():
    return Deduplicator(DedupeConfig(threshold=0.8, seed=0))


@pytest.fixture()
def near_duplicate_pair() -> tuple[str, str]:
    """Two texts that differ only in the final word: a genuine near-duplicate.

    Shared by the dedup unit tests and the ordering tests, which previously each
    carried their own byte-identical copy (`near_pair` / `genuine_near_duplicate_pair`).
    """
    base = ("the quick brown fox jumps over the lazy dog " * 30).strip()
    near = (
        "the quick brown fox jumps over the lazy dog " * 29
        + "the quick brown fox jumps over the lazy cat"
    ).strip()
    return base, near


@pytest.fixture()
def distinct_incident_pair() -> tuple[str, str]:
    """
    Two genuinely distinct incident reports: identical boilerplate wording, but every
    piece of *content* (URL, email, error code, memory address, log path) is unique
    per report. Each of those fields is exactly what `DataCleaner._clean` masks with a
    fixed placeholder token.
    """
    a = (
        "System crash. See https://tracker.example.com/bug/48213 reported by "
        "user48213@example.com error AB-9214 at 0xdeadbeef1234 in path "
        "/var/log/kernel/module48213.log"
    )
    b = (
        "System crash. See https://tracker.example.com/bug/77501 reported by "
        "user77501@example.com error CD-3390 at 0xfeedface5678 in path "
        "/var/log/kernel/module77501.log"
    )
    return a, b
