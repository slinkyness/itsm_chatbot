"""src/schema/data_models_transformers.py: torch dataset containers for the sh/uh training and
evaluation code: ProcessedDataset (tokenised transformer inputs, written by
src/etl/load_model.py) and EnsembleEmbeddingDataset (cached frozen-specialist embeddings for
the uh2/uh3/uh4 combiner stages, written by transformer_worker.build_embedding_cache). Both
share _LabelsMixin's per-head label statistics with TFIDFDataset
(src/schema/data_models_tfidf.py). Items are dicts whose label keys are `label_{head}`, the
form src/model/training_loop.build_label_batch reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from torch.utils.data import Dataset

from src.config.etl import CORPUS_SPECS, read_cleaning_meta
from src.schema.data_models_tfidf import _LabelsMixin
from utils.paths import ENSEMBLE_DATA, PROCESSED_DATA


class ProcessedDataset(_LabelsMixin, BaseModel, Dataset):
    """
    Zero-copy wrapper around a .pt file produced by src/etl/load_model.py, at
    {root}/{corpus}/{model_key}_{max_len}_{inp_key}/{split}.pt.

    Attributes
    ----------
    input_ids      : LongTensor (N, L), L = the cache's max_len (tokens, or bytes for byt5)
    attention_mask : LongTensor (N, L), 1 for real tokens, 0 for padding
    labels         : dict[head, LongTensor (N,)]: (-1) if head absent, plus a
                     "language_encoded" entry (language ids, 0 when the corpus has none)

    `__getitem__` returns {"input_ids": (L,), "attention_mask": (L,), "label_{key}": ()} for
    every `labels` key, so items also carry "label_language_encoded".
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: Dict[str, torch.Tensor]
    # Whether the tokenised text kept the leading <xx> language tag: read from the
    # cleaning_meta.json load_model stamps into the cache dir (absent = False).
    language_tag: bool = False

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample: Dict[str, torch.Tensor] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        for head, tensor in self.labels.items():
            sample[f"label_{head}"] = tensor[idx]
        return sample

    @classmethod
    def load(
        cls,
        corpus: str,
        model_key: str,
        max_len: int,
        inp_key: str,
        split: str = "train",
        root: Optional[Path] = None,
    ) -> "ProcessedDataset":
        """
        Load a pre-tokenized tensor file produced by load_model.py.

        Parameters
        ----------
        corpus    : directory name under data/cleaned/  ("multi_lang" | "linux_bugs")
        model_key : "xlmr" | "mbert" | "byt5"
        max_len   : integer sequence length used during preprocessing
        inp_key   : "full" | "truncated"
        split     : "train" | "test"
        root      : directory holding the <corpus>/ caches (default PROCESSED_DATA)

        Raises FileNotFoundError when the cache is missing, ValueError when it lacks a
        head the corpus declares (see `_assert_fresh`).
        """
        cache_dir = (PROCESSED_DATA if root is None else root) / corpus
        path = cache_dir / f"{model_key}_{max_len}_{inp_key}" / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"Processed file not found: {path}\n" f"Run:  python -m src.etl.load_model --force"
            )

        data = torch.load(path, weights_only=True)
        cls._assert_fresh(data["labels"], corpus, path)
        return cls(
            input_ids=data["input_ids"],
            attention_mask=data["attention_mask"],
            labels=data["labels"],
            language_tag=read_cleaning_meta(path.parent)["language_tag"],
        )

    @staticmethod
    def _assert_fresh(labels: Dict[str, torch.Tensor], corpus: str, path: Path) -> None:
        """Fail loudly when a cache predates a head being added to the corpus.

        A head added to CorpusSpec.head_classes after a cache was written is
        absent from that cache's labels dict, and process_cache only rewrites
        with --force (src/etl/load_model.py), so the cache never self-heals. The
        downstream failure is SILENT: flat_head_loss gates on `key in labels`
        (deliberately, since training_loop filters labels down to active_heads),
        so the new head is built from head_classes, produces logits, and then
        receives no loss, no gradient and no metric. linux_bugs' "flattened"
        head sat untrained that way from 2026-07-31 until this check was added.

        Checked here rather than in flat_head_loss because this is the only
        point that sees the FULL label set, before any active_heads filtering,
        a missing key here is unambiguously a stale cache, not a filtered one.
        """
        spec = CORPUS_SPECS.get(corpus)
        if spec is None:  # test fixtures / ad-hoc corpora aren't in the registry
            return
        missing = sorted(set(spec.head_classes) - set(labels))
        if missing:
            raise ValueError(
                f"Stale processed cache: {path}\n"
                f"Missing label(s) for head(s) {missing}, which {corpus!r} declares in "
                f"CorpusSpec.head_classes. The cache predates those heads and would train "
                f"them with no supervision.\n"
                f"Run:  python -m src.etl.load_model --force --corpus {corpus}"
            )

    def _label_numpy(self, head: str) -> np.ndarray:
        return self.labels[head].numpy()

    def _to_native(self, counts: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(counts).long()


def torch_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """DataLoader collate for both datasets: a list of B item dicts (same keys, tensor values)
    -> one dict of the same keys with each value stacked along a new batch dim (B, ...)."""
    return {k: torch.stack([s[k] for s in batch]) for k in batch[0]}


class EnsembleEmbeddingDataset(_LabelsMixin, BaseModel, Dataset):
    """
    Zero-copy wrapper around the cached specialist embeddings produced by
    src/model/transformer_worker.py's build_embedding_cache() (UH / Option A: the
    combiner-only ensemble stages read these instead of running any encoder).

    Unlike ProcessedDataset (raw input_ids/attention_mask, re-tokenized per
    trial), this wraps the *already-encoded* (N, H) pooled embeddings from the
    frozen single-task specialists: one per head in CORPUS_ENSEMBLE_HEADS[corpus].
    Combiner trials read these directly with no encoder forward pass, which is
    what makes the combiner sweep cheap.

    Attributes
    ----------
    embeddings : dict[head, FloatTensor (N, H)]: pooled embedding per frozen specialist
    labels     : dict[head, LongTensor (N,)]: (-1) if head absent; includes
                 language_encoded for per-language ensemble metrics
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    embeddings: Dict[str, torch.Tensor]
    labels: Dict[str, torch.Tensor]
    # Train cache only: True where at least one specialist trained on the row (see
    # transformer_worker._seen_by_specialists); None when the specialists' rows are unknown.
    seen_by_specialist: Optional[torch.Tensor] = None
    # Carried over from the ProcessedDataset the cache was built from (build_embedding_cache);
    # absent in caches written before 2026-10-18, which read text without the tag.
    language_tag: bool = False

    def __len__(self) -> int:
        return next(iter(self.embeddings.values())).shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample: Dict[str, torch.Tensor] = {
            f"emb_{head}": tensor[idx] for head, tensor in self.embeddings.items()
        }
        for head, tensor in self.labels.items():
            sample[f"label_{head}"] = tensor[idx]
        return sample

    @classmethod
    def load(
        cls, corpus: str, family: str, split: str = "train", root: Optional[Path] = None
    ) -> "EnsembleEmbeddingDataset":
        """
        Load cached embeddings written by build_embedding_cache().

        Parameters
        ----------
        corpus  : "multi_lang" | "linux_bugs"
        family  : ensemble key, "mbert" | "xlmr" | "byt5" or a "+"-joined mixed key such as
                  "byt5+mbert" (config.model.ensemble_family_key); it names the directory
        split   : "train" | "test"
        root    : cache root (default ENSEMBLE_DATA); seed replicates and the raw-test twin
                  (RAW_TEST_ENSEMBLE_DATA/...) pass their own

        Reads {root}/{corpus}/{family}/{split}.pt; raises FileNotFoundError when absent.
        """
        path = (ENSEMBLE_DATA if root is None else root) / corpus / family / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"Cached embeddings not found: {path}\n"
                f"Run build_embedding_cache() first (src/model/transformer_worker.py) — "
                f"requires trained specialist checkpoints under checkpoints/{corpus}/{family}/."
            )
        data = torch.load(path, weights_only=True)
        return cls(
            embeddings=data["embeddings"],
            labels=data["labels"],
            seen_by_specialist=data.get("seen_by_specialist"),
            language_tag=bool(data.get("language_tag", False)),
        )

    def _label_numpy(self, head: str) -> np.ndarray:
        return self.labels[head].numpy()

    def _to_native(self, counts: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(counts).long()
