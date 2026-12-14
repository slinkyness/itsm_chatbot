"""src/schema/corpus.py: CorpusSpec, the single source of truth for one corpus's ETL/model/
training config shape (see the class's own docstring).

The instances live in src/config/etl.py's CORPUS_SPECS registry ("multi_lang", "linux_bugs");
this module holds only the shape. Kept dependency-free (stdlib only) so anything that needs
just the shape (e.g. the eda/ notebooks' browser export, via src/config/etl.py) does not pull
in ETL code.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class CorpusSpec:
    """
    Single source of truth for one corpus: used by every pipeline stage.

    ETL (normalize/clean): which heads and columns exist.
    Model (subword/ByT5): head sizes for classifier construction.
    Training (workers): stratification column and ByT5 batch-key mapping.

    Keeping all corpus-specific knowledge here means callers do a single
    registry lookup and never hardcode filename patterns or per-corpus dicts.
    """

    # ── ETL schema ────────────────────────────────────────────────────────────
    type_col: Optional[str]  # None → corpus has no type head
    hierarchical_cols: Optional[List[str]]  # None → corpus uses a flat label
    language_col: str = "language"  # name of the language column in normalised data
    language_default: str = "en"  # value to fill when language_col is absent

    # ── Model head sizes ──────────────────────────────────────────────────────
    # {head_name: num_classes} for every head this corpus predicts - "priority"
    # always, "type" when the corpus has one, "queue" for flat corpora, or one
    # entry per declared hierarchical level ("l1"/"l2"/... - see `levels`
    # below) otherwise. Single generic map replacing the previous five named
    # fields (num_priority_classes/num_type_classes/num_queue_classes/
    # num_l1_classes/num_l2_classes) - a corpus with new/different head names
    # (3+ hierarchical levels, or a head name other than type/priority/queue)
    # needs only a new entry here, no new named field anywhere in the
    # codebase. Not an HF convention either way - HF's own configs
    # (BertConfig/T5Config) only ever have a single flat num_labels, so
    # there's no precedent this could conflict with.
    head_classes: Dict[str, int] = field(default_factory=dict)

    # ── Training config ───────────────────────────────────────────────────────
    strat_col: str = "queue"  # head name for stratified train/val split
    label_encoded_cols: List[str] = field(default_factory=list)

    # ── UH ensemble combiner cascade ──────────────────────────────────────────
    # Cascade edge inside the combiner: {child_head: parent_head}. An empty mapping
    # means the corpus is flat (no level-k→level-k+1 LCpL feature), so its combiner
    # is always `independent`. Only the child head's input is conditioned; the
    # combiner's fused entry point (all specialist embeddings) stays unconditional.
    cascade: Dict[str, str] = field(default_factory=dict)

    # Every head that participates in the cascade (built by HierarchicalHead under
    # fusion_point="pre") - each level's parent, if any, comes from `cascade`, not
    # from list position, so this isn't necessarily a strict linear chain: e.g.
    # linux_bugs' ["l1", "l2", "flattened"] has `cascade={"l2": "l1", "flattened":
    # "l1"}` - l2 and flattened are parallel children of l1, not a 3-deep chain.
    # A strict chain (level[i] conditions on level[i-1]) is one valid shape this
    # supports, not the only one. Empty for flat corpora. Generalizes
    # SubwordEncoder/ByT5Classifier's hierarchical slot beyond the previously-
    # hardcoded exactly-two-levels (l1/l2) shape, which is what made wiring
    # l1 -> flattened into the cascade possible.
    levels: List[str] = field(default_factory=list)

    # ── Derived properties ────────────────────────────────────────────────────

    @property
    def is_hierarchical(self) -> bool:
        """True for a corpus with level labels (linux_bugs: l1/l2/flattened), False for a
        flat one (multi_lang: type/priority/queue)."""
        return self.hierarchical_cols is not None

    @property
    def head_names(self) -> list[str]:
        """Head names in `label_encoded_cols` order, derived from the encoded column names.

        Flat corpus: "<x>_encoded" -> "<x>", with "label" renamed "queue"
        (multi_lang: ["queue", "priority", "type"]). Hierarchical corpus: "label_<lvl>_encoded"
        -> "<lvl>", and the pre-split "label_encoded" column -> "flattened"
        (linux_bugs: ["l1", "l2", "priority", "flattened"]). These are
        the keys of `head_classes`, the `label_{head}` batch columns and the `{head}` slot of
        MLflow metric keys."""
        return [
            (
                col.removesuffix("_encoded").replace("label", "queue")
                if not self.is_hierarchical
                # "label_encoded" is the pre-split L1[CONCAT]L2 flattened column,
                # not a per-level one - the generic strip below would derive
                # "encoded" for it, so it's special-cased to the actual head name.
                else (
                    "flattened"
                    if col == "label_encoded"
                    else col.removeprefix("label_").removesuffix("_encoded")
                )
            )
            for col in self.label_encoded_cols
        ]
