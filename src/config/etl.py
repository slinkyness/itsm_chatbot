"""src/config/etl.py: the CORPUS_SPECS registry (built from src.schema.corpus.CorpusSpec,
which is also importable from here) plus shared ETL constants (schema markers, language
vocab, hierarchical-label concatenation rules) and the cleaning_meta.json helpers.
"""

import re
from typing import Dict

from src.schema.corpus import CorpusSpec

# Registry - keyed by the stem fragment that appears in the normalized CSV name.
CORPUS_SPECS: Dict[str, CorpusSpec] = {
    "multi_lang": CorpusSpec(
        type_col="type",
        hierarchical_cols=None,
        head_classes={"priority": 3, "type": 4, "queue": 10},
        strat_col="queue",
        label_encoded_cols=["label_encoded", "priority_encoded", "type_encoded"],
    ),
    "linux_bugs": CorpusSpec(
        type_col=None,
        hierarchical_cols=["label_l1", "label_l2"],
        # "type" omitted (absent for this corpus - cfg.num_classes.get("type", 0)
        # reads 0, same "absent" signal as an explicit 0 entry would); the old
        # standalone num_queue_classes=83 "backward-compat" value is dropped too
        # - confirmed unused (never reached cfg.num_classes, since linux_bugs is
        # always hierarchical, not flat).
        # "flattened" (label_encoded, 83 classes) is the pre-split L1[CONCAT]L2
        # column - already computed by transform_cleaning.py for every corpus,
        # just not previously wired to a head here. It's now a cascade level
        # (child of l1, alongside l2 - see `levels`/`cascade` below): under
        # fusion_point="pre" (HierarchicalHead), l1's signal can condition
        # flattened's prediction the same way it already conditions l2's,
        # per cascade_mode. PostClassifierHierarchicalHead (fusion_point="post",
        # the DH-BERT mirror) explicitly excludes "flattened" from its own
        # per-level blend-source loop (src/model/model_helpers.py) since it's the
        # blend's *target*, not a source, there.
        head_classes={"priority": 5, "l1": 17, "l2": 73, "flattened": 83},
        strat_col="l2",
        label_encoded_cols=[
            "label_l1_encoded",
            "label_l2_encoded",
            "priority_encoded",
            "label_encoded",
        ],
        cascade={"l2": "l1", "flattened": "l1"},
        levels=["l1", "l2", "flattened"],
    ),
}


def corpus_spec_for(stem: str) -> CorpusSpec:
    """Return the CorpusSpec whose registry key appears in *stem* (a file or directory name
    such as "linux_bugs_unfiltered"); falls back to the multi_lang spec when none matches."""
    for key, spec in CORPUS_SPECS.items():
        if key in stem:
            return spec
    return CORPUS_SPECS["multi_lang"]


# Constants for ETL pipeline
HIERARCHICAL_CONCATENATION = b"[CONCAT]"
BODY_SUBJECT_SEPARATOR = b"[JOIN]"
BODY_SUBJECT_SEPARATOR_ESCAPED = b"[JOIN_ESC]"
ABSENT_LABEL = -1

BUGZILLA_URL = "https://bugzilla.kernel.org/rest"
BUGZILLA_FIELDS = "id,product,component,summary,severity"
BUGZILLA_P_C_MERGE_MAP = {  # Parent - Child Merging map for rare classes in Bugzilla Dataset.
    ("Drivers", "network-wireless-intel"): ("Drivers", "network-wireless"),
    ("Power Management", "intel_idle"): ("Power Management", "cpuidle"),
    ("Power Management", "intel_pstate"): ("Power Management", "cpufreq"),
    ("Drivers", "Platform_x86"): ("Drivers", "Platform"),
    ("SCSI Drivers", "Other"): ("IO/Storage", "SCSI"),
    ("SCSI Drivers", "QLOGIC QLA2XXX"): ("IO/Storage", "SCSI"),
    ("Drivers", "Sound(OSS)"): ("Drivers", "Sound(ALSA)"),
    ("File System", "Reiser4"): ("File System", "ReiserFS"),
    ("File System", "ext2"): ("File System", "ext4"),
    ("File System", "ext3"): ("File System", "ext4"),
}

DATASETS = [
    "tobiasbueck/multilingual-customer-support-tickets",
]

# Global, corpus-agnostic language vocabulary. Every corpus's language_encoded
# column uses this SAME int<->code mapping. Previously each corpus fit its own
# ordinal encoding independently in transform_cleaning.py (e.g. "en" was int 1
# in multi_lang but int 0 in linux_bugs), which forced every training/eval
# consumer to load a per-corpus vocab JSON file just to translate an int back
# to an ISO code for reporting. language_encoded carries no model-architecture
# meaning (no embedding/head is sized on it - it's bookkeeping only), so a
# fixed global mapping is safe and removes that per-corpus JSON round-trip.
GLOBAL_LANG_VOCAB: dict[int, str] = {0: "en", 1: "de", 2: "es", 3: "fr", 4: "pt"}
GLOBAL_LANG_TO_ID: dict[str, int] = {v: k for k, v in GLOBAL_LANG_VOCAB.items()}

MULTI_LANG_PATTERN = re.compile(r"multi[_-]lang")
RAW_MARKER = "unfiltered"  # Marker for Bugzilla raw data pre min-bug filtering.

NORMALIZE_SCHEMA: set[str] = {"subject", "body", "language", "queue"}
# A leading language tag as transform_normalize writes it ("<en> ", "<de> ", ...); group 1 is
# the tag itself. transform_cleaning splits it off before cleaning and puts it back after.
LANGUAGE_TAG_PATTERN = r"^\s*(<[a-z]{2,3}>)\s*"
# Where transform_normalize takes the language tag's code from: the dataset's language column
# ("label", default) or langdetect on the ticket text ("detected"). The language column itself
# always keeps the label, which the per-language metrics use.
TAG_LANGUAGE_SOURCES = ("label", "detected")

# ── Cleaning settings manifest ─────────────────────────────────────────────────
# data/cleaned/<corpus>/cleaning_meta.json records cleaning settings that change what the
# models read, so that data cleaned with different settings is not mixed silently:
# transform_cleaning writes it, load_model stamps a copy into each pre-tokenised cache dir and
# warns (without rebuilding) when a complete cache's stamp disagrees with its cleaned corpus,
# ProcessedDataset.load reads the stamp's language_tag, and the trial loggers write it to
# MLflow (data__language_tag). A missing file means the
# defaults: the state of every corpus cleaned before 2026-10-18, whose cleaning removed the
# <xx> language tag. Kept here because every layer (etl, schema, tracking) imports this module.
CLEANING_META_FILE = "cleaning_meta.json"
_CLEANING_META_DEFAULTS = {"language_tag": False}


def read_cleaning_meta(directory) -> dict:
    """Settings recorded in `directory/cleaning_meta.json` (`directory`: str or Path, a cleaned
    corpus dir or a pre-tokenised cache dir), defaults where absent: {"language_tag": bool}."""
    import json  # pylint: disable=import-outside-toplevel
    from pathlib import Path  # pylint: disable=import-outside-toplevel

    path = Path(directory) / CLEANING_META_FILE
    meta = dict(_CLEANING_META_DEFAULTS)
    if path.exists():
        meta.update(json.loads(path.read_text(encoding="utf-8")))
    return meta


def write_cleaning_meta(directory, meta: dict) -> None:
    """Write `meta` (merged over the defaults) to `directory/cleaning_meta.json`."""
    import json  # pylint: disable=import-outside-toplevel
    from pathlib import Path  # pylint: disable=import-outside-toplevel

    path = Path(directory) / CLEANING_META_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({**_CLEANING_META_DEFAULTS, **meta}, indent=2, sort_keys=True), encoding="utf-8"
    )
