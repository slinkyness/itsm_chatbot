"""src/schema/data_models_tfidf.py: the in-memory dataset the TF-IDF path trains and scores on.

`TFIDFDataset.load` reads one cleaned split (data/cleaned/<corpus>/<split>.parquet, written
by src/etl/transform_cleaning.py) into raw texts plus one int64 label array per head the
corpus declares. Used wherever cleaned rows are needed without a tokenizer, e.g. the TF-IDF
HPO stages (src/hpo/hpo_stage_tfidf*.py), the fixed validation slice
(src/evaluation/scoring.validation_row_ids), raw-test scoring and agent replay. Row order is the
parquet's, the same order ProcessedDataset's caches keep, which is what lets row indices
from one be used on the other. `_LabelsMixin` holds the label statistics it shares with the
torch datasets in src/schema/data_models_transformers.py (absent labels are ABSENT_LABEL = -1).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Union

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from src.config.etl import ABSENT_LABEL, read_cleaning_meta
from src.config.model import CORPUS_HEAD_MAP, heads_for_corpus
from utils.paths import CLEANED_DATA

if TYPE_CHECKING:
    import torch


class _LabelsMixin(ABC):
    """
    Shared label-statistics helpers for dataset classes whose labels dict
    contains one array per head.  Concrete subclasses implement _label_numpy
    to normalise the per-head value to a plain np.ndarray (torch tensors call
    .numpy(); numpy arrays are returned as-is).
    """

    labels: Dict[str, Any]

    @abstractmethod
    def _label_numpy(self, head: str) -> np.ndarray:
        raise NotImplementedError

    def _to_native(self, counts: np.ndarray) -> Union[np.ndarray, torch.Tensor]:
        """Convert a shared numpy bincount result to this class's native
        container type. Default: numpy, unchanged. Torch-backed subclasses
        (ProcessedDataset, EnsembleEmbeddingDataset) override to return a
        torch.Tensor, since downstream loss functions call torch-only methods
        (.float(), .to(device), .numel()) on class_counts()/class_counts_for()."""
        return counts

    @staticmethod
    def _bincount_excluding_absent(values: np.ndarray) -> np.ndarray:
        """Per-class sample counts for a 1-D int array, excluding ABSENT_LABEL rows."""
        valid = values[values != ABSENT_LABEL]
        if len(valid) == 0:
            return np.zeros(0, dtype=np.int64)
        n_classes = int(valid.max()) + 1
        return np.bincount(valid.astype(np.int64), minlength=n_classes).astype(np.int64)

    def valid_indices(self, head: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (indices, labels) for rows where head != ABSENT_LABEL.
        Pass directly into StratifiedKFold.split() or StratifiedShuffleSplit.split().
        """
        labels = self._label_numpy(head)
        valid_idx = np.where(labels != ABSENT_LABEL)[0]
        return valid_idx, labels[valid_idx]

    def is_trainable(self, head: str) -> bool:
        """
        Return False if this head should be skipped entirely:
          - the corpus does not declare this head at all, or
          - all labels are ABSENT_LABEL, or
          - only a single unique class is present (cannot do stratified splits).

        The not-declared branch keeps this a boolean question rather than a
        KeyError now that TFIDFDataset.load populates only the heads its corpus
        actually declares (src.config.model.heads_for_corpus): callers like
        agent/replay.py already guard on this method and raise their own clear
        message, which a KeyError from deep inside _label_numpy would bypass.
        """
        if head not in self.labels:
            return False
        _, valid_labels = self.valid_indices(head)
        if len(valid_labels) == 0:
            return False
        return int(np.unique(valid_labels).size) > 1

    def class_counts_for(
        self, head: str, indices: List[int] | Sequence[int]
    ) -> Union[np.ndarray, torch.Tensor]:
        """Per-class counts for a specific subset of indices (e.g. train split).
        ABSENT_LABEL rows are excluded. The vector has max(label in subset) + 1 entries, not
        the head's class count: a subset missing the highest class ids gives a shorter one."""
        vec = self._label_numpy(head)[np.asarray(indices)]
        return self._to_native(self._bincount_excluding_absent(vec))


class TFIDFDataset(_LabelsMixin, BaseModel):
    """
    Thin wrapper around the parquet for the TF-IDF / sklearn path.

    Attributes
    ----------
    texts    : List[str]: feed to TfidfVectorizer.fit_transform()
    labels   : dict[head, np.ndarray]: int64 per head; -1 if missing
    lang_ids : np.ndarray: language_encoded per row; 0 if column absent
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    texts: List[str]
    labels: Dict[str, np.ndarray]
    lang_ids: np.ndarray
    # Whether the texts keep the leading <xx> language tag: read from the cleaning_meta.json
    # next to the parquet (absent = False, every corpus cleaned before 2026-10-18).
    language_tag: bool = False

    def __len__(self) -> int:
        return len(self.texts)

    @classmethod
    def load(
        cls,
        corpus: str,
        inp_key: str = "truncated",
        split: str = "train",
    ) -> "TFIDFDataset":
        """
        Load directly from data/cleaned/<corpus>/<split>.parquet.

        Parameters
        ----------
        corpus  : "multi_lang" | "linux_bugs"
        inp_key : "full" | "truncated"  (column selector, same keys as neural)
        split   : "train" | "test"

        Returns a dataset whose `labels` hold exactly heads_for_corpus(corpus), each an
        int64 array (ABSENT_LABEL where the corpus lacks the column), `lang_ids` the
        language_encoded ids (0 when absent) and `language_tag` from cleaning_meta.json.
        Raises FileNotFoundError when the cleaned parquet does not exist.
        """
        path = CLEANED_DATA / corpus / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Cleaned parquet not found: {path}\n" f"Run the ETL pipeline first."
            )

        df = pl.read_parquet(path)
        texts = df[inp_key].to_list()

        labels: Dict[str, np.ndarray] = {}

        # Only the heads THIS corpus declares (CorpusSpec.head_names).
        # CORPUS_HEAD_MAP is corpus-agnostic and deliberately aliases "queue" and
        # "flattened" onto the same `label_encoded` column, so iterating its keys
        # here materialised both on every corpus: multi_lang got a "flattened"
        # head it does not have (a byte-identical duplicate of "queue"), and
        # linux_bugs got a "queue" head that is really the 83-class flattened
        # column. Both then passed is_trainable and were swept as real heads.
        # db_migrate collapses the duplicated heads this produced in older runs.
        for head in heads_for_corpus(corpus):
            col = CORPUS_HEAD_MAP[head]
            if col in df.columns:
                labels[head] = df[col].to_numpy().astype(np.int64)
            else:
                labels[head] = np.full(len(texts), ABSENT_LABEL, dtype=np.int64)

        lang_ids = (
            df["language_encoded"].to_numpy().astype(np.int64)
            if "language_encoded" in df.columns
            else np.zeros(len(texts), dtype=np.int64)
        )

        return cls(
            texts=texts,
            labels=labels,
            lang_ids=lang_ids,
            language_tag=read_cleaning_meta(path.parent)["language_tag"],
        )

    def _label_numpy(self, head: str) -> np.ndarray:
        return self.labels[head]

    def filter(self, mask: np.ndarray) -> "TFIDFDataset":
        """Return a new TFIDFDataset containing only rows where mask (bool, (n,)) is True.

        Example: single-language slice:
            ds.filter(ds.lang_ids == lang_id)
        Example: high-confidence rows:
            ds.filter(confidence_scores >= 0.9)
        """
        return TFIDFDataset(
            texts=[t for t, m in zip(self.texts, mask) if m],
            labels={head: arr[mask] for head, arr in self.labels.items()},
            lang_ids=self.lang_ids[mask],
            language_tag=self.language_tag,
        )

    def filter_language(self, lang_id: int) -> "TFIDFDataset":
        """Convenience wrapper: return only rows belonging to lang_id."""
        return self.filter(self.lang_ids == lang_id)
