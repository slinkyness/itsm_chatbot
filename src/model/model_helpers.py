"""src/model/model_helpers.py: shared building blocks used by subword_model.py (mBERT/XLM-R) and
byt5_model.py (ByT5): pooling strategies, encoder loading/freezing, head classes
(LinearHead/ClassificationHead/HierarchicalHead/MultiLabelHead), per-head loss functions, and
run_multihead_forward, the common forward-pass driver both models call into.
"""

from dataclasses import dataclass
from typing import Any, NamedTuple, Optional, Tuple, Type, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig
from transformers.utils import ModelOutput

from src.config.etl import ABSENT_LABEL
from src.config.model import ByT5PoolingStrategy, SubWordPoolingStrategy, ensure_local_model
from src.schema.training import TransformerEncoderConfig

# ---------------------------------------------------------------------------
# Pooling strategies
# All four operate on the final encoder hidden state (B, T, H) + mask (B, T).
# ---------------------------------------------------------------------------


def pool_cls(
    last_hidden_state: torch.Tensor,
    _attention_mask: torch.Tensor,  # accepted for interface parity, not used
) -> torch.Tensor:
    """[CLS] / BOS token embedding: first position of final layer. (B, H)"""
    return last_hidden_state[:, 0, :]


def pool_mean(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Masked mean over non-padding tokens. (B, H)
    Denominator is clamped to avoid NaN on all-padding sequences.
    """
    mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
    summed = (last_hidden_state * mask).sum(dim=1)  # (B, H)
    counts = mask.sum(dim=1).clamp(min=1e-9)  # (B, 1)
    return summed / counts


def pool_max(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Masked max over non-padding tokens. (B, H)
    Padding positions are shifted by -1e9 so they never win the max.
    """
    mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
    # Replace padding positions with a large negative value
    filled = last_hidden_state + (1.0 - mask) * -1e9
    return filled.max(dim=1).values  # (B, H)


def pool_eos(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    EOS token pooling: the read-out position of T5ForSequenceClassification,
    taken here from the encoder's last state (that class reads the decoder's).

    Selects the last attended (non-padding) position per example.
    The ByT5 tokenizer always appends </s> at the end of each sequence;
    with bidirectional attention it accumulates information from all bytes.
    """
    lengths = attention_mask.sum(dim=1) - 1  # (B,) last real position
    batch_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
    return last_hidden_state[batch_idx, lengths, :]  # (B, H)


# Dispatch table - keeps forward() clean
_POOL_FN = {
    "cls": pool_cls,  # Only for mbert and xlmr architecture
    "mean": pool_mean,
    "max": pool_max,
    "eos": pool_eos,  # Only for byt5 architecture
}


def apply_pooling(
    strategy: Union[SubWordPoolingStrategy, ByT5PoolingStrategy],
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Route to the correct pooling function by strategy name ("cls" | "mean" | "max" |
    "eos"): last_hidden_state float (B, T, H), attention_mask 0/1 (B, T) -> (B, H)."""
    fn = _POOL_FN.get(strategy)
    if fn is None:
        raise ValueError(f"Unknown pooling strategy {strategy!r}. Choose from {list(_POOL_FN)}")
    return fn(last_hidden_state, attention_mask)


# ---------------------------------------------------------------------------
# Layer aggregation - which hidden layer(s) the pooling functions above read
# from, orthogonal to which position/basis (cls/mean/max/eos) they read.
# Zangari et al. (2023) §4.3's best result ("cls concat_3") comes entirely
# from this axis, not the pooling-basis axis.
# ---------------------------------------------------------------------------


def aggregate_hidden_layers(
    hidden_states: Tuple[torch.Tensor, ...],
    layer_aggregation: str,
    n_layers: int,
) -> torch.Tensor:
    """Reduce a HF encoder's full per-layer hidden_states tuple (embeddings +
    one tensor per encoder layer, each (B, T, H)) down to the single (B, T, H')
    tensor apply_pooling expects.

    "last"    → the final layer only, H'=H (bypassed entirely by callers,
                this branch exists mainly so the three modes share one entry
                point for tests).
    "avg_h"   → mean of the last n_layers layers, H'=H.
    "concat_h"→ concat of the last n_layers layers on the feature dim, H'=H*n_layers.

    Raises rather than silently truncating when n_layers exceeds the number of
    available layers: Python's [-n_layers:] slicing degrades silently on a
    too-large n_layers, which would otherwise corrupt the pre-computed
    hidden_size*n_layers head-input-width assumption into a confusing shape
    mismatch far from this function.
    """
    if n_layers > len(hidden_states):
        raise ValueError(
            f"n_layers={n_layers} exceeds the {len(hidden_states)} hidden-state layers "
            f"available (embeddings + encoder layers) for this backbone."
        )
    if layer_aggregation == "last":
        return hidden_states[-1]
    selected = hidden_states[-n_layers:]
    if layer_aggregation == "avg_h":
        return torch.stack(selected, dim=0).mean(dim=0)
    if layer_aggregation == "concat_h":
        return torch.cat(selected, dim=-1)
    raise ValueError(
        f"Unknown layer_aggregation {layer_aggregation!r}. "
        "Choose from ('last', 'avg_h', 'concat_h')"
    )


def pooled_hidden_size(base_hidden_size: int, layer_aggregation: str, n_layers: int) -> int:
    """Effective hidden_size after aggregate_hidden_layers, only concat_h
    changes it (multiplies by n_layers); last/avg_h both stay at base_hidden_size."""
    return base_hidden_size * n_layers if layer_aggregation == "concat_h" else base_hidden_size


def load_hf_encoder(
    cfg: TransformerEncoderConfig,
    model_cls: Type[nn.Module],
    hidden_size_attr: str,
    num_layers_attr: str,
) -> Tuple[nn.Module, int, int, int]:
    """Shared encoder-load preamble for SubwordEncoder/ByT5Classifier.

    model_cls/hidden_size_attr/num_layers_attr are the genuine differences
    between the two families (AutoModel + "hidden_size"/"num_hidden_layers"
    vs. T5EncoderModel + "d_model"/"num_layers") and are passed explicitly
    rather than guessed. pad_token_id is read off the same HF config (always
    present) so callers never hardcode a pad id: XLM-R's is 1, mBERT's/
    ByT5's is 0; see encode_pooled below. num_layers is the number of encoder
    layers (excluding the embeddings layer): callers use it to validate
    cfg.n_layers against the backbone's actual depth before constructing heads.

    Returns (encoder, hidden_size, pad_token_id, num_layers).
    """
    hf_path = ensure_local_model(cfg.model_name)
    hf_cfg = AutoConfig.from_pretrained(hf_path)
    encoder = model_cls.from_pretrained(hf_path, config=hf_cfg, use_safetensors=True)
    return (
        encoder,
        getattr(hf_cfg, hidden_size_attr),
        hf_cfg.pad_token_id,
        getattr(hf_cfg, num_layers_attr),
    )


def encode_pooled(
    encoder: nn.Module,
    pooling: Union[SubWordPoolingStrategy, ByT5PoolingStrategy],
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    token_type_ids: Optional[torch.Tensor] = None,
    pad_token_id: Optional[int] = None,
    layer_aggregation: str = "last",
    n_layers: int = 1,
) -> torch.Tensor:
    """Shared encoder-call + pooling tail for both families' forward()/encode().

    attention_mask, when omitted, is derived from input_ids != pad_token_id,
    the caller-supplied pad_token_id (from load_hf_encoder) is what lets this
    auto-derivation be correct for both families instead of hardcoding a
    single literal (ByT5's pad id is 0; XLM-R's is 1). token_type_ids is only
    ever passed by SubwordEncoder: omitted here, it's simply never added to
    the encoder call, so T5EncoderModel (which doesn't accept it) never sees it.

    layer_aggregation/n_layers select which hidden layer(s) feed the pooling
    function (see aggregate_hidden_layers): "last" (the default) never
    requests output_hidden_states, preserving today's performance exactly.
    """
    if attention_mask is None:
        attention_mask = input_ids.ne(pad_token_id).long()
    enc_kwargs: dict = {"input_ids": input_ids, "attention_mask": attention_mask}
    if token_type_ids is not None:
        enc_kwargs["token_type_ids"] = token_type_ids
    if layer_aggregation != "last":
        enc_kwargs["output_hidden_states"] = True
    outputs = encoder(**enc_kwargs)
    if layer_aggregation == "last":
        hidden = outputs.last_hidden_state
    else:
        hidden = aggregate_hidden_layers(outputs.hidden_states, layer_aggregation, n_layers)
    return apply_pooling(pooling, hidden, attention_mask)


def _get_encoder_layers(encoder: nn.Module) -> Any:
    """Return the encoder's list of transformer blocks, checking the
    attribute name each backbone family uses (.encoder.layer for BERT-family,
    .transformer.layers, or .block for T5-family), or None if none match."""
    layer_list = None
    candidates = [
        getattr(encoder, "encoder", None),
        getattr(encoder, "transformer", None),
        getattr(encoder, "block", None),
    ]
    for cand in candidates:
        if cand is None:
            continue
        if hasattr(cand, "layer"):
            layer_list = cand.layer
            break
        if hasattr(cand, "layers"):
            layer_list = cand.layers
            break
        if hasattr(cand, "block"):
            layer_list = cand.block
            break

    return layer_list


def unfreeze_layers(
    encoder: nn.Module, n_unfreeze: int = 0, freeze_embeddings: bool = True
) -> None:
    """Freeze all of encoder's parameters, then unfreeze the embeddings (unless
    freeze_embeddings) and the last n_unfreeze transformer blocks."""
    # Embedding attribute name differs by backbone family: BERT/XLM-R
    # (AutoModel) expose `.embeddings`; T5 (T5EncoderModel, used for ByT5)
    # has no `.embeddings` at all - its (tied) embedding lives at `.shared`.
    # Falling back to `.shared` when `.embeddings` is absent is what makes
    # this one function correct for all three backbones instead of only
    # BERT-family ones.
    embeddings = getattr(encoder, "embeddings", None)
    if embeddings is None:
        embeddings = getattr(encoder, "shared", None)
    if embeddings is not None:
        for p in embeddings.parameters():
            p.requires_grad = not freeze_embeddings

    layer_list = _get_encoder_layers(encoder)
    if layer_list is None:
        return

    total_layers = len(layer_list)

    # start_idx = total_layers when n_unfreeze=0 so every layer's condition
    # below (i >= start_idx) is false - explicitly freezing all of them,
    # rather than leaving them at whatever requires_grad state the freshly
    # constructed backbone happened to have (the previous `if n_unfreeze:`
    # gate skipped this loop entirely for n_unfreeze=0, silently leaving
    # every block trainable despite "0 = heads only" being the documented
    # contract).
    start_idx = max(0, total_layers - n_unfreeze) if n_unfreeze else total_layers
    for i, layer in enumerate(layer_list):
        trainable = i >= start_idx
        for p in layer.parameters():
            p.requires_grad = trainable

    if hasattr(encoder, "encoder"):
        final_norm = getattr(encoder.encoder, "final_layer_norm", None)
        if final_norm is not None:
            for p in final_norm.parameters():
                p.requires_grad = bool(n_unfreeze)


def configure_encoder(encoder: nn.Module, cfg: TransformerEncoderConfig) -> None:
    """Shared post-load encoder setup: gradient checkpointing + layer freezing.
    Both are call-site guards over already-shared machinery
    (encoder.gradient_checkpointing_enable() is HF-native; unfreeze_layers is
    this module's own): identical in SubwordEncoder and ByT5Classifier."""
    if cfg.gradient_checkpointing:
        encoder.gradient_checkpointing_enable()
    if cfg.unfreeze_encoder_layers is not None:
        unfreeze_layers(encoder, cfg.unfreeze_encoder_layers, freeze_embeddings=True)


class LinearHead(nn.Module):
    """
    Input  : pooled representation  (B, in_dim)
    Output : class logits           (B, num_classes)
    """

    def __init__(self, hidden_size: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Dropout then linear: (B, in_dim) float -> (B, num_classes) logits."""
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.linear(hidden_states)
        return hidden_states


class ClassificationHead(nn.Module):
    """
    Mirrors HuggingFace's T5ClassificationHead (transformers.models.t5.modeling_t5),
    the closest upstream precedent for T5-family encoder classification
    (google-research/byt5 defines no classification head): dropout, dense, tanh,
    dropout, out projection. Used for byt5 heads; subword heads use LinearHead.
    Input  : pooled representation  (B, in_dim)
    Output : class logits           (B, num_classes)
    """

    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, num_classes)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) float -> (B, num_classes) logits."""
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.dense(hidden_states)
        hidden_states = torch.tanh(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.out_proj(hidden_states)
        return hidden_states


def make_flat_head(hidden_size: int, num_classes: int, cfg: TransformerEncoderConfig) -> nn.Module:
    """One head's classifier: ClassificationHead for byt5, LinearHead for mBERT/XLM-R."""
    if cfg.is_byt5:
        return ClassificationHead(hidden_size, num_classes, cfg.dropout)
    return LinearHead(hidden_size, num_classes, cfg.dropout)


def build_cascade_signal(
    x: torch.Tensor,
    parent_logits: torch.Tensor,
    parent_labels: Optional[torch.Tensor],
    cascade_mode: str,
    parent_weight: float = 1.0,
) -> torch.Tensor:
    """
    Build a child level's head input from its parent level's logits.

    x: pooled representation (B, H); parent_logits: (B, K_parent); parent_labels: Long (B,)
    or None. Returns (B, H + K_parent), or x unchanged for cascade_mode "independent".

    Generalizes the parent→child conditioning signal to any edge in an
    arbitrary-length hierarchy chain, not just level-1→level-2, so the same
    function serves every level beyond the root, however many levels a given
    corpus declares (see CorpusSpec.levels/.cascade, src/config/etl.py).
    Shared by SubwordEncoder's and ByT5Classifier's hierarchical branch, and
    conceptually mirrors EnsembleHierarchicalHead's own cascade handling
    (kept separate there, see its docstring, since the combiner's `soft`
    mode deliberately does not detach the parent logits, unlike here).

    cascade_mode=independent: returns x unchanged (no signal, no parent
                               logits needed: caller may pass a dummy tensor).
    cascade_mode=soft:        detached softmax over the parent's logits.
    cascade_mode=hard:        one-hot of parent_labels (teacher-forcing) when
                               given, else one-hot of the parent's argmax.
    parent_weight:             scales the signal before concatenation: how much
                               weight this parent's (possibly uncertain)
                               prediction should carry in the child's input.
                               1.0 (default) reproduces the un-scaled behavior;
                               this is an architectural knob (affects forward()/
                               predictions, not just training loss), set per
                               edge, see HierarchicalHead/ByT5Classifier's
                               `parent_weight` list, one entry per non-root
                               level (the hierarchy generalised to N levels).
    """
    if cascade_mode == "independent":
        return x

    if cascade_mode == "soft":
        signal = torch.softmax(parent_logits.detach(), dim=-1)
    else:  # hard
        if parent_labels is not None:
            signal = torch.zeros_like(parent_logits).scatter_(1, parent_labels.unsqueeze(1), 1.0)
        else:
            signal = torch.zeros_like(parent_logits).scatter_(
                1, parent_logits.argmax(dim=-1).unsqueeze(1), 1.0
            )

    signal = signal * parent_weight

    return torch.cat([x, signal], dim=-1)


class HierarchicalHead(nn.Module):
    """
    N-level LCpL head, shared by SubwordEncoder and ByT5Classifier: the one
    remaining piece of cascade-handling duplication between the two families
    (dropout, per-head classifier choice, cascade math, and loss weighting
    were already unified via make_flat_head/build_cascade_signal/
    multilabel_loss/cfg.resolved_weights).

    Level order/edges come from CorpusSpec.levels/.cascade
    (src/config/etl.py), not hardcoded: a corpus can declare any number of
    levels. Each non-root level's classifier is built via make_flat_head
    (which already dispatches Linear vs. the T5-style MLP by cfg type), and
    its input via build_cascade_signal, scaled by cfg.resolved_weights's
    parent_weight. The parent signal is always concatenated raw (no learned
    bottleneck): the same behavior for both ByT5 and subword, so no
    ByT5-specific branch is needed in this class.

    Teacher-forcing (`parent_labels`) is a dict keyed by level name (each
    level's own true label), so every level in an arbitrary-depth chain is
    teacher-forced from its immediate parent's real label, not just a single
    hardcoded parent.

    Conditioning strategies (per-edge, not hardcoded to one l1→l2 edge)
    -----------------------
    independent  No signal between levels.  Clean upper-bound baseline.
    hard         Argmax one-hot of the parent's logits concatenated before
                 the child head.  Fastest; propagates parent errors forward.
    soft         Parent softmax probabilities concatenated before the child
                 head (detached).  Robust to parent uncertainty.  Thesis default.
    """

    def __init__(self, hidden_size: int, cfg: TransformerEncoderConfig) -> None:
        super().__init__()
        # cfg.levels/.cascade are populated in TransformerEncoderConfig.__post_init__
        # from CorpusSpec (src/config/etl.py), same precedent as num_*_classes,
        # no CORPUS_SPECS lookup needed here anymore.
        self.cascade_mode = cfg.cascade_mode
        self.levels = list(cfg.levels)
        self.cascade = dict(cfg.cascade)  # child -> parent
        # One entry per non-root level (len(levels)-1) - parent_weight[i-1]
        # scales the signal fed into self.levels[i]'s input.
        self.parent_weight, _ = cfg.resolved_weights

        # cfg.num_classes (populated in __post_init__, validated positive-int
        # per head) is the unified {head_name: num_classes} map covering every
        # head - flat and hierarchical alike - so a 3+-level corpus needs no
        # new named num_l3_classes-style field, just another entry there.
        num_classes = dict(cfg.num_classes)

        self.heads = nn.ModuleDict()
        for level in self.levels:
            parent = self.cascade.get(level)
            extra = 0
            if parent is not None and cfg.cascade_mode != "independent":
                extra = num_classes[parent]  # raw - direct concat
            self.heads[f"head_{level}"] = make_flat_head(
                hidden_size + extra, num_classes[level], cfg
            )

    def forward(
        self,
        x: torch.Tensor,
        parent_labels: Optional[dict[str, torch.Tensor]] = None,
    ) -> dict[str, torch.Tensor]:
        """x: pooled encoder output (B, hidden_size); parent_labels: {level: Long (B,)}
        true labels for hard-mode teacher forcing (None at inference). Returns
        {level: logits (B, num_classes[level])}, computed root first."""
        logits: dict[str, torch.Tensor] = {}
        for i, level in enumerate(self.levels):
            parent = self.cascade.get(level)
            if parent is None:
                level_input = x
            else:
                # Teacher-force this level from *its own* parent's true label,
                # parent_labels[parent], not a single fixed tensor - so every
                # level in the chain uses the right ancestor's ground truth.
                parent_label = parent_labels.get(parent) if parent_labels is not None else None
                level_input = build_cascade_signal(
                    x,
                    logits[parent],
                    parent_label,
                    self.cascade_mode,
                    parent_weight=self.parent_weight[i - 1],
                )
            # self.heads keys are "head_"-prefixed (see __init__); logits keys
            # stay the real, unprefixed level name - same output-dict contract
            # as MultiLabelHead.
            logits[level] = self.heads[f"head_{level}"](level_input)
        return logits


class PostClassifierHierarchicalHead(nn.Module):
    """
    DH-BERT-faithful post-classifier fusion sibling to HierarchicalHead. HierarchicalHead
    fuses the parent's signal into the child's *input* (pre-classifier); DH-BERT
    (Zangari et al. 2023) instead computes each level's logits independently off
    the shared pooled `x`, then blends the already-final logit vectors together
    via one more linear layer: this class reproduces that shape.

    Only meaningful with cascade_mode="independent" (build_head_dict/
    hpo_search_space enforce this: no pre-classifier signal at all, since this
    class never calls build_cascade_signal); this class itself doesn't
    re-validate it, matching HierarchicalHead's own precedent of trusting its
    caller. Requires cfg.num_classes["flattened"]: the blended target label
    (see src/config/etl.py's linux_bugs CorpusSpec): a KeyError here means
    fusion_point="post" was set for a corpus that hasn't wired up a flattened
    head, which needs fixing at the CorpusSpec level, not here.

    "flattened" is excluded from `blend_levels` (the blend's *sources*) even
    though it's a `cfg.levels` entry: cfg.levels also drives HierarchicalHead's
    fusion_point="pre" path, where "flattened" is a genuine cascade child of
    "l1" (the l1 -> flattened cascade wiring). Here, under
    fusion_point="post", "flattened" is only ever this class's own blend
    *output* (`logits["flattened"] = self.post_blend(...)`); treating it as an
    additional source too would build a redundant, ungraded head_flattened
    classifier and inflate blend_in by num_classes["flattened"].
    """

    def __init__(self, hidden_size: int, cfg: TransformerEncoderConfig) -> None:
        super().__init__()
        self.levels = list(cfg.levels)
        self.blend_levels = [level for level in self.levels if level != "flattened"]
        num_classes = dict(cfg.num_classes)
        self.heads = nn.ModuleDict(
            {
                f"head_{level}": make_flat_head(hidden_size, num_classes[level], cfg)
                for level in self.blend_levels
            }
        )
        blend_in = sum(num_classes[level] for level in self.blend_levels)
        self.post_blend = nn.Linear(blend_in, num_classes["flattened"])

    def forward(
        self,
        x: torch.Tensor,
        parent_labels: Optional[dict[str, torch.Tensor]] = None,  # pylint: disable=unused-argument
    ) -> dict[str, torch.Tensor]:
        """x (B, hidden_size) -> {level: logits (B, num_classes[level])} for every blend
        level plus "flattened", the blend of their logits."""
        # parent_labels accepted (unused) only to match HierarchicalHead's
        # signature - build_cascade_signal never runs here, so there is no
        # teacher-forcing to apply; every level reads the shared `x` directly.
        logits: dict[str, torch.Tensor] = {
            level: self.heads[f"head_{level}"](x) for level in self.blend_levels
        }
        blend_input = torch.cat([logits[level] for level in self.blend_levels], dim=-1)
        logits["flattened"] = self.post_blend(blend_input)
        return logits


# class_counts is always split-scoped, not whole-dataset: callers pass counts derived
# from the specific split's indices.
def class_weighted_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_counts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Cross-entropy with inverse-frequency class weights (thesis Eq. 1).
    w_c = N / (K * n_c)

    logits float (B, K); labels Long (B,), rows equal to ABSENT_LABEL ignored; class_counts
    (K,) per-class training counts of the current split (None: unweighted). Returns a scalar,
    0 when every row is ignored.
    """
    if class_counts is not None and class_counts.numel() > 0:
        n_total = class_counts.sum().float()
        n_classes = class_counts.numel()
        weights = n_total / (n_classes * class_counts.float().clamp(min=1))
        weights = weights.to(logits.device)
    else:
        weights = None
    # CE with reduction='mean' returns nan when every label is ignore_index; clamp to 0.
    result = nn.functional.cross_entropy(logits, labels, weight=weights, ignore_index=ABSENT_LABEL)
    return result.nan_to_num(nan=0.0)


def flat_head_loss(
    logits: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    levels: Union[list[str], tuple[str, ...]],
    class_counts: Optional[dict[str, torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """
    Independent per-head loss for every head NOT in `levels`: "type"/
    "priority"/"queue" for today's corpora, but driven entirely by `levels`
    (CorpusSpec.levels/cfg.levels) rather than those names being hardcoded:
    any head absent from the hierarchical chain is flat by definition.

    Gates on `labels`, not `logits`: logits is always the *full* dict now
    that loss lives inside forward(), computing every head regardless of
    active_heads, while `labels` may already be filtered down to just the
    active head(s) before reaching here (training_loop.py's
    train_epoch/evaluate). Gating on `logits` instead would KeyError the
    moment active_heads excludes a head this function still tried to score.
    Shapes as in multilabel_loss; returns {head: scalar loss}.
    """
    cc = class_counts or {}
    return {
        key: class_weighted_loss(logits[key], labels[key], cc.get(key))
        for key in logits
        if key in labels and key not in levels
    }


def hierarchical_head_loss(
    logits: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    levels: Union[list[str], tuple[str, ...]],
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Cascade loss over the declared level chain (CorpusSpec.levels,
    src/config/etl.py, not hardcoded to "l1"/"l2", any chain length),
    each non-root level's loss scaled by its own entry in `child_weight`,
    one weight per level-1..level-N edge (len(levels)-1 entries). A plain
    float broadcasts to every non-root level. child_weight expresses "how
    much the child prediction should be trusted over/superseding its
    parent": a training-time loss knob, distinct from `parent_weight`
    (model_helpers.build_cascade_signal), which instead scales the parent's
    *signal* fed into the child's forward-pass input, not its loss.

    Empty `levels` (flat corpus) returns {}: the caller's `child_weight`
    default is never even inspected in that case. Shapes as in multilabel_loss; returns
    {level: scalar loss}, non-root levels already multiplied by their weight.
    """
    cc = class_counts or {}
    n_edges = max(len(levels) - 1, 0)  # levels[0] is the root - no parent, no weight
    weights = [child_weight] * n_edges if isinstance(child_weight, (int, float)) else child_weight
    if weights is not None and len(weights) < n_edges:
        raise ValueError(
            f"child_weight has {len(weights)} entries, expected {n_edges} "
            f"(len(levels)-1) for levels {list(levels)!r}"
        )
    breakdown: dict[str, torch.Tensor] = {}
    for i, key in enumerate(levels):
        if key not in labels or key not in logits:
            continue
        loss = class_weighted_loss(logits[key], labels[key], cc.get(key))
        # levels[0] is the root (no parent edge, no weight); levels[i] for i>0
        # is the child of edge i-1, so its weight lives at weights[i-1].
        breakdown[key] = weights[i - 1] * loss if i > 0 else loss
    return breakdown


def multilabel_loss(
    logits: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    levels: Union[list[str], tuple[str, ...]] = (),
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
) -> Tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Combined loss for both corpora: flat_head_loss for every non-level head
    plus hierarchical_head_loss for the declared level chain (empty for a
    flat corpus). See each function's docstring for its half.

    logits {head: (B, K_head)}; labels {head: Long (B,)}, possibly only the active heads;
    class_counts {head: (K_head,)}. Returns (total_loss, per_head_loss_dict): the total is the
    plain sum of the dict's scalars, whose non-root level entries already carry their
    child_weight. Raises ValueError when no head has both.
    """
    breakdown = {
        **flat_head_loss(logits, labels, levels, class_counts),
        **hierarchical_head_loss(logits, labels, levels, class_counts, child_weight),
    }

    if not breakdown:
        # sum() of an empty dict.values() returns the bare int start value (0),
        # never touching Tensor.__radd__ - so an empty breakdown would otherwise
        # hand callers a python int where they expect a scalar tensor, surfacing
        # only much later as `'int' object has no attribute 'backward'` in
        # train_epoch. This always means labels shared no head with logits (a
        # build_label_batch/CorpusSpec.head_classes mismatch upstream) - fail
        # here, at the mismatch, instead of at .backward().
        raise ValueError(
            f"multilabel_loss: no head in labels {sorted(labels)!r} matches any "
            f"head in logits {sorted(logits)!r} — nothing to compute a loss over."
        )
    return sum(breakdown.values()), breakdown  # type: ignore[arg-type]


class MultiLabelHead(nn.Module):
    """
    The flat heads of a corpus: one independent classifier (make_flat_head) per
    cfg.num_classes entry that is not a hierarchy level and not in `exclude`. The level
    heads are built by HierarchicalHead / PostClassifierHierarchicalHead next to it
    (build_head_dict); both receive the same pooled embedding and their output dicts are
    merged. No outer dropout is applied here: each per-head classifier owns its own.

    multi_lang output keys: {"type", "priority", "queue"}
    linux_bugs output keys: {"priority"} (l1/l2/flattened come from the hierarchical head)
    """

    def __init__(
        self,
        hidden_size: int,
        cfg: TransformerEncoderConfig,
        exclude: frozenset = frozenset(),
    ) -> None:
        super().__init__()
        # .get(head, 0) > 0 is the one universal presence test for any head
        # name - 0/absent both mean "this head doesn't exist for this corpus",
        # same signal the original num_type_classes > 0 check used, just
        # generalized beyond "type" specifically. Makes the active head set
        # fully data-driven off cfg.num_classes, not hardcoded head names.
        # `exclude` lets build_head_dict skip a head that another head builder
        # (PostClassifierHierarchicalHead, fusion_point="post") already owns.
        self.heads = nn.ModuleDict()
        for key, num_class in cfg.num_classes.items():
            if num_class > 0 and key not in cfg.levels and key not in exclude:
                self.heads[f"head_{key}"] = make_flat_head(hidden_size, num_class, cfg)

    def forward(
        self,
        x: torch.Tensor,
        parent_labels: Optional[dict[str, torch.Tensor]] = None,  # pylint: disable=unused-argument
    ) -> dict[str, torch.Tensor]:
        """x (B, hidden_size) -> {head: logits (B, num_classes[head])}; parent_labels unused."""
        # self.heads keys are "head_"-prefixed (ModuleDict-collision dodge for
        # "type" vs. nn.Module.type()) - strip it back to the real head name
        # for the *output* dict, which labels/multilabel_loss/callers all key
        # by real name ("type", not "head_type").
        logits: dict[str, torch.Tensor] = {}
        for prefixed_name, head_module in self.heads.items():
            logits[prefixed_name.removeprefix("head_")] = head_module(x)
        return logits


def build_head_dict(hidden_size: int, cfg: TransformerEncoderConfig) -> nn.ModuleDict:
    """Shared head construction for SubwordEncoder/ByT5Classifier: a flat
    MultiLabelHead always, plus a HierarchicalHead (or, when
    cfg.fusion_point=="post", a PostClassifierHierarchicalHead, the DH-BERT-style
    post-classifier fusion) when the
    corpus declares a level chain (cfg.levels).

    "flattened" is excluded from MultiLabelHead in *both* branches now that it's
    a cfg.levels entry (see src/config/etl.py's linux_bugs CorpusSpec, which
    wires l1 -> flattened into the cascade); MultiLabelHead's own
    `key not in cfg.levels` check already does this generically, so the
    explicit `exclude=frozenset({"flattened"})` below is now redundant
    belt-and-suspenders, not the sole mechanism. Under fusion_point="post"
    (Option A, the resolution adopted for post-classifier fusion), PostClassifierHierarchicalHead's
    blend layer is the *sole* source of "flattened"'s logits: a second,
    independently-trained duplicate would otherwise get its prediction
    silently clobbered by run_multihead_forward's dict merge order (it never
    receives gradient either, since its logits get overwritten before loss).
    Under fusion_point="pre", HierarchicalHead now builds "flattened" itself
    as a genuine cascade child of "l1" instead."""
    heads = nn.ModuleDict()
    if cfg.levels and cfg.fusion_point == "post":
        heads["hierarchical"] = PostClassifierHierarchicalHead(hidden_size, cfg)
        heads["flat"] = MultiLabelHead(hidden_size, cfg, exclude=frozenset({"flattened"}))
    else:
        heads["flat"] = MultiLabelHead(hidden_size, cfg)
        if cfg.levels:
            heads["hierarchical"] = HierarchicalHead(hidden_size, cfg)
    return heads


@dataclass
class MultiHeadOutput(ModelOutput):
    """HF ModelOutput for the shared multi-head forward() contract. Dict-style
    access (output["loss"], output["logits"]) works unchanged for existing
    callers (src/model/training_loop.py) since ModelOutput supports it natively."""

    loss: Optional[torch.Tensor] = None
    logits: Optional[dict[str, torch.Tensor]] = None


def run_multihead_forward(
    heads: nn.ModuleDict,
    x: torch.Tensor,
    levels: Union[list[str], tuple[str, ...]],
    labels: Optional[dict[str, torch.Tensor]] = None,
    parent_labels: Optional[dict[str, torch.Tensor]] = None,
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
) -> MultiHeadOutput:
    """Shared forward() tail for SubwordEncoder/ByT5Classifier: run every head
    in `heads` over the pooled representation `x`, then compute loss (via
    multilabel_loss) when `labels` is given. `levels` is cfg.levels, threaded
    through to multilabel_loss so it never has to guess the hierarchical head
    set from hardcoded names. x is (B, H'); labels / parent_labels {head: Long (B,)};
    class_counts {head: (K_head,)}; child_weight one float or one per non-root level.
    Returns MultiHeadOutput(loss=scalar or None, logits={head: (B, K_head)})."""
    logits: dict[str, torch.Tensor] = {}
    for head_module in heads.values():
        logits.update(head_module(x, parent_labels=parent_labels))

    loss = None
    if labels is not None:
        loss, _ = multilabel_loss(
            logits, labels, levels=levels, class_counts=class_counts, child_weight=child_weight
        )
    return MultiHeadOutput(loss=loss, logits=logits)


# Shared forward() body for SubwordEncoder/ByT5Classifier - each arg is a
# distinct tensor input or loss-shaping knob both callers forward as-is.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def encoder_forward(
    encoder: nn.Module,
    pooling: Union[SubWordPoolingStrategy, ByT5PoolingStrategy],
    heads: nn.ModuleDict,
    cfg: TransformerEncoderConfig,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    token_type_ids: Optional[torch.Tensor] = None,
    pad_token_id: Optional[int] = None,
    labels: Optional[dict[str, torch.Tensor]] = None,
    parent_labels: Optional[dict[str, torch.Tensor]] = None,
    class_counts: Optional[dict[str, torch.Tensor]] = None,
    child_weight: Union[float, list[float]] = 1.0,
) -> MultiHeadOutput:
    """Shared forward() body for SubwordEncoder/ByT5Classifier: encode_pooled
    (encoder → pooled representation) followed by run_multihead_forward (heads
    → logits/loss). Both models call this identically: token_type_ids is
    always passed through since encode_pooled already no-ops when it's None,
    so ByT5Classifier (which has no such input) doesn't need its own copy of
    this two-call sequence just to omit an argument that's a no-op anyway.
    input_ids / attention_mask / token_type_ids are Long (B, T) batch tensors (the mask is
    derived from pad_token_id when None); the other arguments are run_multihead_forward's."""
    x = encode_pooled(
        encoder,
        pooling,
        input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        pad_token_id=pad_token_id,
        layer_aggregation=cfg.layer_aggregation,
        n_layers=cfg.n_layers,
    )
    return run_multihead_forward(
        heads,
        x,
        levels=cfg.levels,
        labels=labels,
        parent_labels=parent_labels,
        class_counts=class_counts,
        child_weight=child_weight,
    )


def encoder_encode(
    encoder: nn.Module,
    pooling: Union[SubWordPoolingStrategy, ByT5PoolingStrategy],
    cfg: TransformerEncoderConfig,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    token_type_ids: Optional[torch.Tensor] = None,
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Shared encode()-only body (no heads) for SubwordEncoder/ByT5Classifier: Long (B, T)
    inputs -> pooled float (B, H') embedding, H' from pooled_hidden_size. See
    encoder_forward's docstring for why token_type_ids is unconditional."""
    return encode_pooled(
        encoder,
        pooling,
        input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        pad_token_id=pad_token_id,
        layer_aggregation=cfg.layer_aggregation,
        n_layers=cfg.n_layers,
    )


class EnsembleEvalOutput(NamedTuple):
    """Per-head results of run_ensemble_eval_loop, each keyed by head; rows with an absent
    label are left out, so the lists of one head are aligned with each other."""

    preds: dict  # head -> list[int] predicted class ids
    labels: dict  # head -> list[int] gold class ids
    langs: dict  # head -> list[int] language ids (GLOBAL_LANG_VOCAB)
    row_ids: dict  # head -> list[int] absolute position in the loader's dataset
    probs: dict  # head -> (n, K) softmax matrix, np.float32


def run_ensemble_eval_loop(
    head: nn.Module,
    loader: DataLoader,
    heads: Union[list, tuple],
    device: torch.device,
) -> EnsembleEvalOutput:
    """Run an ensemble combiner over a DataLoader, collecting per-head
    predictions/labels/languages/row ids/probabilities. Shared by
    transformer_worker.run_ensemble_trial (train-time validation eval, per epoch)
    and eval_transformer.evaluate_ensemble_on_test (test-time eval). `head` is the combiner
    (called with {head: embedding (B, D)}), `loader` yields EnsembleEmbeddingDataset
    batches, `heads` names the heads to collect.

    row_ids are each surviving prediction's absolute position in `loader`'s
    dataset (loader is shuffle=False at both call sites, so this position is
    stable/reproducible): evaluate_ensemble_on_test persists them for
    src/evaluation/model_significance.py's row-alignment check and probs for soft voting;
    the train-time caller uses preds/labels/langs only."""
    all_preds: dict = {}
    all_labels_d: dict = {}
    all_langs: dict = {}
    all_row_ids: dict = {}
    all_probs: dict = {}
    offset = 0
    with torch.no_grad():
        for batch in loader:
            labels = {h: batch[f"label_{h}"] for h in heads}
            embs = {h: batch[f"emb_{h}"].to(device, non_blocking=True) for h in heads}
            logits = head(embs)
            lang_ids = batch.get("label_language_encoded")
            batch_n = next(iter(labels.values())).size(0)
            for key, lbl in labels.items():
                preds = logits[key].argmax(-1).cpu().tolist()
                lbls = lbl.tolist()
                langs = lang_ids.tolist() if lang_ids is not None else [0] * len(lbls)
                for i, (p, l, lg) in enumerate(zip(preds, lbls, langs)):
                    if l == ABSENT_LABEL:
                        continue
                    all_preds.setdefault(key, []).append(p)
                    all_labels_d.setdefault(key, []).append(l)
                    all_langs.setdefault(key, []).append(int(lg))
                    all_row_ids.setdefault(key, []).append(offset + i)
                keep = (lbl != ABSENT_LABEL).cpu().numpy()
                probs = torch.softmax(logits[key].float(), dim=-1).cpu().numpy()
                all_probs.setdefault(key, []).append(probs[keep])
            offset += batch_n
    return EnsembleEvalOutput(
        all_preds,
        all_labels_d,
        all_langs,
        all_row_ids,
        {k: np.concatenate(v).astype(np.float32) for k, v in all_probs.items() if k in all_preds},
    )
