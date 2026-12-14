"""
display_names.py: the names, colours and orders every notebook and figure shows results under.

One family has one label and one colour everywhere; designs and targets keep one order and one
name. Standard library only, so notebooks can import it in the browser.
"""

from __future__ import annotations

FAMILY_ORDER: tuple[str, ...] = ("tfidf", "mbert", "xlmr", "byt5")
FAMILY_LABELS: dict[str, str] = {"tfidf": "TF-IDF", "mbert": "mBERT", "xlmr": "XLM-R", "byt5": "ByT5"}
# Okabe-Ito hues (colour-blind safe): reddish purple, orange, sky blue, bluish green.
FAMILY_COLOURS: dict[str, str] = {"tfidf": "#CC79A7", "mbert": "#E69F00", "xlmr": "#56B4E9", "byt5": "#009E73"}

# Targets as the thesis names them; l1, l2 and flattened are the bug-report targets.
HEAD_NAMES: dict[str, str] = {
    "type": "Type", "priority": "Priority", "queue": "Queue",
    "l1": "Product", "l2": "Component", "flattened": "Pair",
}
# Where a corpus names a head otherwise: the thesis calls the bug reports' priority head
# Severity; the head id (and every key built from it) stays "priority".
HEAD_NAMES_BY_CORPUS: dict[str, dict[str, str]] = {"linux_bugs": {"priority": "Severity"}}


def head_label(head: str, corpus: str | None = None) -> str:
    """The name of target `head` on `corpus`: HEAD_NAMES unless HEAD_NAMES_BY_CORPUS renames it there
    ('priority' is 'Severity' on linux_bugs, 'Priority' on multi_lang); an unknown head is returned as is."""
    return HEAD_NAMES_BY_CORPUS.get(corpus or "", {}).get(head) or HEAD_NAMES.get(head, head)


CORPUS_NAMES: dict[str, str] = {"multi_lang": "Helpdesk tickets", "linux_bugs": "Bug reports"}
LANGUAGE_NAMES: dict[str, str] = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "pt": "Portuguese"}

# The designs phase four scores. The two tf4_* stages are the shared TF-IDF arm (one vectorizer
# for every target), shown beside the per-target pipeline but outside the comparison families.
STAGE_LABELS: dict[str, str] = {
    "tf4": "pipeline", "sh4": "shared encoder", "uh4": "specialists",
    "tf4_shared_c": "shared, one C", "tf4_per_target_c": "shared, C per target",
}
ARCH_STAGE: dict[str, str] = {"tfidf": "tf4", "shared": "sh4", "independent": "uh4"}
# The baseline first, then each transformer family with its shared encoder and its specialists.
EXPECTED_DESIGNS: tuple[tuple[str, str], ...] = (
    ("tfidf", "tf4"),
    ("mbert", "sh4"), ("mbert", "uh4"),
    ("xlmr", "sh4"), ("xlmr", "uh4"),
    ("byt5", "sh4"), ("byt5", "uh4"),
)
SHARED_TFIDF_DESIGNS: tuple[tuple[str, str], ...] = (("tfidf", "tf4_shared_c"), ("tfidf", "tf4_per_target_c"))

# The evaluation's fixed settings: the margin of practical equivalence on macro F1 and the
# level a corrected p must stay below.
MARGIN = 0.02
ALPHA = 0.05
# What the scripted customer of the assistant evaluation knows, most to least.
KPI_LEVELS: tuple[str, ...] = ("knows", "partial", "none")
# What a generated table or report prints where a figure is missing, never a blank or a zero.
MISSING = "<MISSING DATA>"
