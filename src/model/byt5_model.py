"""src/model/byt5_model.py: ByT5-encoder classification model (ByT5Classifier) and its
frozen-specialist ensemble wrapper (EnsembleByT5Classifier). Mirrors subword_model.py's
head layout (see ByT5Classifier's docstring below) but is built on T5EncoderModel with a
src.schema.training.TransformerEncoderConfig whose model_name="byt5" (inputs are UTF-8
bytes, so sequence lengths count bytes); shares pooling/head/loss building blocks with
subword_model.py via model_helpers.py. Byte-level inputs make sequences several times longer
than subword ones, so ByT5 needs considerably more GPU memory per batch.
"""

from typing import Optional, Union, cast

import torch
from torch import nn
from transformers import T5EncoderModel

from src.config.model import ByT5PoolingStrategy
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

# ── Main model ────────────────────────────────────────────────────────────────


class ByT5Classifier(nn.Module):
    """
    ByT5-encoder backbone with corpus-aware classification heads.

    Head layout mirrors SubwordEncoder:
      • non-level heads (type, priority, queue) are independent parallel heads.
      • the level chain of a hierarchical corpus (l1 -> l2, l1 -> flattened)
        is driven by cascade_mode / fusion_point.

    multi_lang  output keys: {"type", "priority", "queue"}
    linux_bugs  output keys: {"priority", "l1", "l2", "flattened"}   (type absent)

    Identical key structure to SubwordEncoder allows both models to share
    training loops and loss functions in src/model/training_loop.py.
    """

    # pylint: disable=duplicate-code
    # Deliberate mirror of SubwordEncoder (src/model/subword_model.py): the two
    # backbones' forward()/encode() shape is kept identical rather than unified, so
    # the ensemble code and the HF-style loss-in-forward contract treat both alike.

    def __init__(
        self, cfg: TransformerEncoderConfig = TransformerEncoderConfig(model_name="byt5")
    ) -> None:
        super().__init__()
        self.cfg = cfg

        # ── Encoder ──────────────────────────────────────────────────────────
        self.encoder, self.hidden_size, self.pad_token_id, num_layers = load_hf_encoder(
            cfg, T5EncoderModel, "d_model", "num_layers"
        )
        if cfg.n_layers > num_layers:
            raise ValueError(
                f"n_layers={cfg.n_layers} exceeds {cfg.model_name}'s {num_layers} encoder layers"
            )
        configure_encoder(self.encoder, cfg)

        # ── Pooling ──────────────────────────────────────────────────────────
        self.pooling: ByT5PoolingStrategy = cast(ByT5PoolingStrategy, cfg.pooling)
        self.hidden_size = pooled_hidden_size(self.hidden_size, cfg.layer_aggregation, cfg.n_layers)

        # No outer dropout module here - matches HF's T5ForSequenceClassification,
        # which feeds the pooled representation straight into the classification
        # head with no pre-head dropout. Dropout lives entirely inside each
        # ClassificationHead (dropout->dense->tanh->dropout->out_proj) via
        # make_flat_head. An outer self.dropout(pooled) here, on top of that,
        # was a stray regression from before ClassificationHead owned its own
        # dropout (the pre-refactor dropout topology).
        self.heads = build_head_dict(self.hidden_size, cfg)

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,  # (B, L)
        attention_mask: Optional[torch.Tensor] = None,  # (B, L)
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[dict[str, torch.Tensor]] = None,  # {level_name: (B,) true label}
        parent_labels: Optional[dict[str, torch.Tensor]] = None,
        class_counts: Optional[dict[str, torch.Tensor]] = None,
        child_weight: Union[float, list[float]] = 1.0,
    ) -> MultiHeadOutput:
        """
        multi_lang: logits keys {"type", "priority", "queue"}
        linux_bugs: logits keys {"priority", "l1", "l2", "flattened"}

        input_ids / attention_mask: Long (B, L) byte-token ids and 0/1 mask (the mask is
        derived from the pad id when None). Each logits value is (B, num_classes[head]).

        parent_labels: keyed per level (not a single tensor) so an
        arbitrary-depth cascade can teacher-force every level from its own
        immediate parent's ground truth, same as SubwordEncoder's
        HierarchicalHead (the hierarchy generalised to N levels).

        child_weight: one entry per non-root level (len(levels)-1), or a
        single float broadcast to all; generalizes the old single l2_weight.
        cfg.parent_weight is the architectural counterpart (scales the
        parent's signal into the child's input, not its loss), see
        model_helpers.build_cascade_signal/multilabel_loss.

        labels/class_counts/child_weight, see SubwordEncoder.forward()'s
        docstring; identical HF-style loss-in-forward contract, same
        class_counts/child_weight call-scoping rationale, same shared
        src.model.model_helpers.multilabel_loss as subword (full loss-formula
        parity).

        Returns MultiHeadOutput(logits={...}, loss=scalar tensor or None).
        token_type_ids is accepted (unused: T5EncoderModel has no such input)
        only so this signature matches SubwordEncoder.forward() exactly.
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

    # ── Convenience encoder (no heads) ───────────────────────────────────────

    @torch.no_grad()
    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return (B, H) pooled embedding without running classification heads (Long (B, L)
        inputs; H is d_model, times n_layers for layer_aggregation="concat_h").
        token_type_ids is accepted (unused) only to match SubwordEncoder.encode()'s
        signature, see FrozenEnsembleBase.forward()."""
        return encoder_encode(
            self.encoder,
            self.pooling,
            self.cfg,
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            pad_token_id=self.pad_token_id,
        )


# Two-specialist ensemble ("ML-BERT") ─────────────────────────────
#
# ByT5 analogue of EnsembleSubwordEncoder (src/model/subword_model.py): same frozen-
# specialists-plus-trainable-combiner shape, reusing the same combiner head class.
# This mirrors ML-BERT/ML-LM of Zangari et al. (2023), checked against the paper,
# with the two deviations recorded in EnsembleHierarchicalHead's docstring.


class EnsembleByT5Classifier(FrozenEnsembleBase):
    """Wraps N frozen ByT5Classifier specialists and a trainable
    EnsembleHierarchicalHead. __init__/train()/forward() are all shared via
    FrozenEnsembleBase: ByT5Classifier.encode() and SubwordEncoder.encode()
    now share one signature, so no subclass override is needed; this class
    exists purely as a distinct, family-specific name for
    transformer_worker.py's family dispatch."""


# ByT5HeadLoss removed - ByT5Classifier now computes loss internally via the
# shared src.model.model_helpers.multilabel_loss (same formula subword uses:
# inverse-frequency class weighting, no label smoothing) for full loss-formula
# parity between the two architectures.
