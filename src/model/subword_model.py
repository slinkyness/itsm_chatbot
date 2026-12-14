"""
src/model/subword_model.py: the mBERT / XLM-R classifier (SubwordEncoder) and its
frozen-specialist ensemble wrapper (EnsembleSubwordEncoder).

Both corpora share the same forward pass: heads are built entirely from
cfg.num_classes (src/config/etl.py's CorpusSpec.head_classes, a single
{head_name: num_classes} map) via model_helpers.build_head_dict:

  multi_lang (flat):
    MultiLabelHead builds a flat classifier for every entry in cfg.num_classes.
    Output keys: {"type", "priority", "queue"}

  linux_bugs (hierarchical):
    Heads for cfg.levels (["l1", "l2", "flattened"]) go through HierarchicalHead
    (or PostClassifierHierarchicalHead for fusion_point="post"); "priority" stays flat
    via MultiLabelHead.
    Output keys: {"priority", "l1", "l2", "flattened"}

The head modules are merged in forward(), so the training loop and loss
functions see a flat dict of logits regardless of which corpus is active.

Representation: pooling ("cls" | "mean" | "max", model_helpers.apply_pooling) over the
hidden layer(s) chosen by layer_aggregation ("last" | "avg_h" | "concat_h" of the last
n_layers). Zangari et al. (2023, Table 8) found [CLS] concatenated over the last 3 layers
best, which is why the layer-aggregation axis exists; both axes are swept in the HPO
stages rather than assumed.

Backbone: mBERT or XLM-R (configurable via model_name).
Child-level conditioning: independent | hard (one-hot concat) | soft (prob concat).
"""

from typing import Optional, Union

import torch
from torch import nn
from transformers import AutoModel

from src.model.ensemble_base import FrozenEnsembleBase
from src.model.model_helpers import (
    MultiHeadOutput,
    build_head_dict,
    configure_encoder,
    encoder_encode,
    encoder_forward,
    load_hf_encoder,
    pooled_hidden_size,
)
from src.schema.training import TransformerEncoderConfig

# ---------------------------------------------------------------------------
# SubwordEncoder - full model
# ---------------------------------------------------------------------------


class SubwordEncoder(nn.Module):
    """
    BERT-family encoder for ITSM ticket classification.

    Both cfg (pooling strategy, backbone) and the heads themselves
    (model_helpers.build_head_dict, driven by cfg.num_classes/cfg.levels) are
    resolved entirely from the TransformerEncoderConfig passed at construction:

    Kaggle   → SubwordEncoder(TransformerEncoderConfig(corpus="multi_lang"))
    Bugzilla → SubwordEncoder(TransformerEncoderConfig(corpus="linux_bugs"))

    Pooling is controlled by cfg.pooling: "cls" | "mean" | "max".

    Output keys reflect the corpus (via cfg.levels, see build_head_dict):
      flat corpus (no cfg.levels)   → {"type", "priority", "queue"}
      hierarchical corpus (levels)  → {"type", "priority", "l1", "l2"}
    """

    # pylint: disable=duplicate-code
    # Deliberate mirror of ByT5Classifier (src/model/byt5_model.py): the two
    # backbones' forward()/encode() shape is kept identical rather than unified, so
    # the ensemble code and the HF-style loss-in-forward contract treat both alike.

    def __init__(
        self,
        cfg: TransformerEncoderConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.pooling = cfg.pooling

        self.encoder, self.hidden_size, self.pad_token_id, num_layers = load_hf_encoder(
            cfg, AutoModel, "hidden_size", "num_hidden_layers"
        )
        if cfg.n_layers > num_layers:
            raise ValueError(
                f"n_layers={cfg.n_layers} exceeds {cfg.model_name}'s {num_layers} encoder layers"
            )
        configure_encoder(self.encoder, cfg)
        self.hidden_size = pooled_hidden_size(self.hidden_size, cfg.layer_aggregation, cfg.n_layers)
        self.heads = build_head_dict(self.hidden_size, cfg)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[dict[str, torch.Tensor]] = None,
        parent_labels: Optional[dict[str, torch.Tensor]] = None,
        class_counts: Optional[dict[str, torch.Tensor]] = None,
        child_weight: Union[float, list[float]] = 1.0,
    ) -> MultiHeadOutput:
        """
        Args:
            input_ids       : (B, T)
            attention_mask  : (B, T)
            token_type_ids  : (B, T): mBERT only; XLM-R ignores it
            parent_labels   : {level_name: (B,) true label}: hard-mode
                              hierarchical teacher-forcing, keyed per level so
                              an arbitrary-depth cascade can force every level
                              from its own immediate parent's ground truth.
            labels          : per-head label dict, when given, loss is computed
                              internally (HF ModelOutput-style contract) and
                              returned alongside logits; class_counts/child_weight
                              are call-scoped (never stored on self) so a
                              persisted checkpoint never carries trial-specific
                              loss config.
            child_weight:     one entry per non-root level
                              (len(levels)-1), or a single float broadcast to
                              all: how much each child's loss should
                              supersede its parent's, generalizing the old
                              single l2_weight (which only ever weighted the
                              deepest level). Distinct from cfg.parent_weight,
                              which scales the *signal* fed into a child's
                              input, not its loss, see
                              model_helpers.multilabel_loss/build_cascade_signal.

        Returns:
            MultiHeadOutput(logits={"type","priority","queue"} (multi_lang) |
                                   {"priority","l1","l2","flattened"} (linux_bugs),
                                   each (B, num_classes[head]),
                            loss=scalar tensor or None if labels was not given)
        """
        return encoder_forward(
            self.encoder,
            self.pooling,
            self.heads,
            self.cfg,
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            pad_token_id=self.pad_token_id,
            labels=labels,
            parent_labels=parent_labels,
            class_counts=class_counts,
            child_weight=child_weight,
        )

    # ------------------------------------------------------------------
    # Convenience encoder (no heads)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return (B, H) pooled embedding without running classification heads: Long (B, T)
        token ids and 0/1 mask in (mask derived from the pad id when None), H the backbone's
        hidden size (times n_layers for layer_aggregation="concat_h")."""
        return encoder_encode(
            self.encoder,
            self.pooling,
            self.cfg,
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            pad_token_id=self.pad_token_id,
        )


# ---------------------------------------------------------------------------
# N-specialist ensemble ("ML-BERT" / UH)
#
# Combines the *embeddings* of N independently-trained, frozen, single-task
# SubwordEncoder specialists (one per head in CORPUS_ENSEMBLE_HEADS[corpus], each
# trained with only its own head's loss active - see active_heads in
# src/model/training_loop.py), rather than the HierarchicalHead's cascade_mode signal,
# which is a compressed classification output (softmax/one-hot over l1 classes).
# This mirrors ML-BERT/ML-LM of Zangari et al. (2023), checked against the paper.
# ---------------------------------------------------------------------------


class EnsembleSubwordEncoder(FrozenEnsembleBase):
    """
    Wraps N frozen SubwordEncoder specialists and a trainable EnsembleHierarchicalHead.

    The specialists are trained separately (see src/model/training_loop.py's active_heads
    parameter) and passed in already-fitted; only the combiner head has
    requires_grad=True parameters here. __init__/train()/forward() are all shared
    via FrozenEnsembleBase: SubwordEncoder.encode() and ByT5Classifier.encode()
    now share one signature, so no subclass override is needed; this class exists
    purely as a distinct, family-specific name for transformer_worker.py's
    family dispatch.
    """
