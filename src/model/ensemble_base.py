"""
src/model/ensemble_base.py: shared base for frozen-specialist ensemble models ("ML-BERT" / UH
pattern).

EnsembleSubwordEncoder (src/model/subword_model.py) and EnsembleByT5Classifier
(src/model/byt5_model.py) both wrap N independently-trained, frozen single-task
specialist encoders (one per head in CORPUS_ENSEMBLE_HEADS[corpus]) feeding a
trainable EnsembleHierarchicalHead combiner: same freeze-every-specialist step,
same train()-mode override, same combiner construction and, since both encode()
methods share one signature, the same forward pass (FrozenEnsembleBase).

Where it is used: uh2/uh3/uh4 train and score the combiner alone on cached
specialist embeddings (EnsembleEmbeddingDataset, transformer_worker.run_ensemble_trial);
the full wrapper with live specialists serves end-to-end inference (serving, latency
benchmark). EnsembleHierarchicalHead lives here so both model files can depend on this
module without an import cycle.

The ensemble mirrors ML-LM of Zangari et al. (2023), checked against the paper,
with the two deviations recorded in EnsembleHierarchicalHead's docstring; the
"gated" combiner_arch is this project's own addition (see that docstring).
"""

from typing import Iterator, Mapping, Optional, Protocol, Union, cast

import torch
from torch import nn

from src.schema.training import EnsembleHeadConfig


def _module_key(head: str) -> str:
    """nn.ModuleDict keys go through add_module(), which rejects any name that
    collides with an existing attribute on the Module, including inherited
    nn.Module methods. "type" (a real head name: multi_lang's CORPUS_HEAD_MAP)
    collides with nn.Module.type() (dtype-casting method), raising
    KeyError("attribute 'type' already exists") at construction time. Prefix
    every ModuleDict key so no head name can ever collide with anything
    nn.Module defines, regardless of what future head names get added.
    External-facing dicts (forward()'s return value, `embeddings` input) still
    use the real head name, only ModuleDict indexing goes through this."""
    return f"head__{head}"


def _make_net(in_dim: int, out_dim: int, cfg: EnsembleHeadConfig) -> nn.Module:
    """One per-head classifier over the fused (or fused+parent-signal) vector.

    "gated" reuses a plain linear net here: its distinguishing behavior (a
    learned per-specialist relevance gate) lives in the fusion step
    (EnsembleHierarchicalHead.forward), not in the per-head classifier."""
    if cfg.combiner_arch in ("linear", "gated"):
        return nn.Linear(in_dim, out_dim)
    if cfg.combiner_arch == "mlp":
        return nn.Sequential(
            nn.Linear(in_dim, cfg.combiner_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.combiner_hidden_dim, out_dim),
        )
    raise ValueError(f"Unknown combiner_arch {cfg.combiner_arch!r}")


class EnsembleHierarchicalHead(nn.Module):
    """
    Combiner for N frozen, independently-trained specialist embeddings (one per head).
    Mirrors dsi-nlp-publib's EnsembleBERT ("ML-BERT"): fuses embeddings, not logits.

    Every head is predicted from the same fused vector (all specialist embeddings
    concatenated, dropout-applied): a deliberate deviation from the reference, which
    only predicts the flattened (l2) label. Keeping every head preserves comparability
    with the per-head metric schema (_compute_head_metrics in src/model/training_loop.py)
    and with sh*/tf*, which report the same head sets.

    cascade_mode (LCpL's "level-k prediction optionally fed to level k+1" clause) only
    changes how a *child* head reads its input: the fused entry point stays
    unconditional in every mode. This mirrors src/model/model_helpers.py's HierarchicalHead
    over `fused` instead of a single pooled `x`. `soft` detaches the parent logits, as
    HierarchicalHead does (model_helpers.build_cascade_signal): the child reads the
    parent's belief, and the child's loss does not train the parent head. Until
    2026-10-17 it did not detach, which turned `soft` into an extra trainable path
    between the two heads (parent accuracy traded against child loss) and made SQ3's
    soft-vs-independent comparison differ between the shared and specialist designs.
    Trials since then carry the param ens__soft_detach=true (mlflow_logging); earlier
    uh soft trials lack it.

    combiner_arch == "gated" is not from the reference paper (no architecture there fuses
    specialist embeddings via attention/gating, only flat concatenation); it's our own
    candidate, inspired by the same reference repo's (unrelated-architecture) DeepTriage
    soft-attention pooling. Each specialist's embedding is scaled by its own learned
    sigmoid gate (independent per head, not a softmax-across-heads attention: a specialist
    can simply be irrelevant for a given example rather than "less relevant than the
    others") before concatenation, so fused_dim is unchanged and every other mechanism
    below (cascade handling, per-head nets) needs no gated-specific branching.

    Shapes: `hidden_sizes` is one int (every specialist) or {head: hidden size}; input
    {head: float (B, hidden_sizes[head])}, fused vector (B, common_dim * n_heads), output
    {head: logits (B, cfg.head_sizes[head])}.
    """

    def __init__(
        self, hidden_sizes: Union[int, Mapping[str, int]], cfg: EnsembleHeadConfig
    ) -> None:
        super().__init__()
        self.heads = tuple(cfg.heads)
        self.cascade = dict(cfg.cascade)  # child_head -> parent_head
        self.cascade_mode = cfg.cascade_mode
        self.combiner_arch = cfg.combiner_arch
        self.head_sizes = dict(cfg.head_sizes)
        self.dropout = nn.Dropout(cfg.dropout)

        # hidden_sizes: a single int broadcasts to every head (today's
        # only-ever case, fully backward compatible); a per-head mapping lets
        # specialists with different backbones/hidden sizes feed one combiner
        # (e.g. a literal cross-architecture ensemble, after the ML-LM ensemble
        # of Zangari et al. (2023)). Each head whose size
        # differs from common_dim (default: the largest) gets its own learned
        # projection, applied in _fuse before concatenation - so this single
        # class serves both FrozenEnsembleBase's live forward() path and the
        # cached-embedding path (run_ensemble_trial/evaluate_ensemble_on_test),
        # which otherwise assume every head's embedding is already uniform-width.
        per_head_sizes = (
            dict(hidden_sizes)
            if isinstance(hidden_sizes, Mapping)
            else {h: hidden_sizes for h in self.heads}
        )
        common_dim = cfg.common_dim if cfg.common_dim is not None else max(per_head_sizes.values())
        self.common_dim = common_dim
        self.projections = nn.ModuleDict()
        for head in self.heads:
            if per_head_sizes[head] != common_dim:
                self.projections[_module_key(head)] = nn.Linear(per_head_sizes[head], common_dim)

        self.gates = nn.ModuleDict()
        if self.combiner_arch == "gated":
            for head in self.heads:
                self.gates[_module_key(head)] = nn.Linear(common_dim, 1)

        fused_dim = common_dim * len(self.heads)
        self.nets = nn.ModuleDict()
        for head in self.heads:
            in_dim = fused_dim
            if head in self.cascade and self.cascade_mode != "independent":
                in_dim = fused_dim + self.head_sizes[self.cascade[head]]
            self.nets[_module_key(head)] = _make_net(in_dim, self.head_sizes[head], cfg)

    def net(self, head: str) -> nn.Module:
        """Look up a head's per-head classifier by its real head name (not the
        internal ModuleDict key, see _module_key). Public accessor for
        introspection (e.g. tests checking a specific head's gradient/weights)."""
        return self.nets[_module_key(head)]

    def _project(self, head: str, embedding: torch.Tensor) -> torch.Tensor:
        """Project a head's raw embedding to common_dim, or pass it through
        unchanged when it's already at common_dim (the common, same-hidden-
        size case: no projection layer even exists then, see __init__)."""
        proj_key = _module_key(head)
        if proj_key in self.projections:
            return self.projections[proj_key](embedding)
        return embedding

    def _fuse(self, embeddings: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Project, dropout (and for "gated" scale by a sigmoid gate) each head's embedding,
        then concatenate in self.heads order: (B, common_dim * n_heads)."""
        if self.combiner_arch != "gated":
            return torch.cat(
                [self.dropout(self._project(h, embeddings[h])) for h in self.heads], dim=-1
            )
        parts = []
        for h in self.heads:
            projected = self._project(h, embeddings[h])
            gate = torch.sigmoid(self.gates[_module_key(h)](projected))
            parts.append(self.dropout(projected) * gate)
        return torch.cat(parts, dim=-1)

    def forward(self, embeddings: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """{head: embedding (B, D_head)} -> {head: logits (B, K_head)}; parents and flat heads
        read the fused vector, cascade children additionally their parent's signal."""
        fused = self._fuse(embeddings)

        out: dict[str, torch.Tensor] = {}
        # Parallel heads (flat heads + cascade parents) read straight off fused.
        for head in self.heads:
            if head not in self.cascade:
                out[head] = self.nets[_module_key(head)](fused)
        # Cascade children read their parent's logits (computed above).
        for head in self.heads:
            if head not in self.cascade:
                continue
            parent_logits = out[self.cascade[head]]
            if self.cascade_mode == "independent":
                child_in = fused
            elif self.cascade_mode == "hard":
                n_parent = self.head_sizes[self.cascade[head]]
                onehot = torch.zeros(fused.size(0), n_parent, device=fused.device)
                onehot.scatter_(1, parent_logits.argmax(dim=-1, keepdim=True), 1.0)
                child_in = torch.cat([fused, onehot], dim=-1)
            else:  # soft - detached: the child's loss must not train the parent head
                child_in = torch.cat([fused, torch.softmax(parent_logits.detach(), dim=-1)], dim=-1)
            out[head] = self.nets[_module_key(head)](child_in)
        return out


class _EncodeSpecialist(Protocol):
    """Structural shape a frozen specialist must satisfy: hidden_size, and
    the usual nn.Module eval()/parameters()/encode() surface. encode()'s
    signature is now identical across families (SubwordEncoder.encode() and
    ByT5Classifier.encode() both accept an optional token_type_ids that ByT5
    simply never receives, see model_helpers.encode_pooled), so
    FrozenEnsembleBase.forward() below can call it generically."""

    hidden_size: int

    def eval(self) -> "_EncodeSpecialist": ...
    def parameters(self) -> Iterator[nn.Parameter]: ...
    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor: ...


class FrozenEnsembleBase(nn.Module):
    """Wraps N frozen single-task specialist encoders (one per head) and a
    trainable EnsembleHierarchicalHead combiner.

    `specialists` maps head name -> frozen SubwordEncoder/ByT5Classifier (anything with
    hidden_size and encode()); `cfg` is the combiner's EnsembleHeadConfig. Every
    specialist is frozen (requires_grad False) and pinned to eval mode.

    Specialists may have mismatched hidden sizes (e.g. a literal
    cross-architecture ensemble mixing mBERT and ByT5 specialists),
    EnsembleHierarchicalHead handles the per-head projection to a shared
    width itself (see its own docstring), so this class just passes each
    specialist's real hidden_size through.
    """

    def __init__(
        self,
        specialists: Mapping[str, _EncodeSpecialist],
        cfg: EnsembleHeadConfig,
    ) -> None:
        super().__init__()
        hidden_sizes = {h: s.hidden_size for h, s in specialists.items()}
        # Order the ModuleDict by cfg.heads for a deterministic fused layout.
        # heads is kept alongside specialists (not just cfg.heads) so subclass
        # forward() methods can iterate in the same order and reconstruct
        # _module_key() without importing cfg - self.specialists.items() would
        # yield the internal prefixed keys, not real head names.
        self.heads = tuple(cfg.heads)
        self.specialists = nn.ModuleDict()
        for head in cfg.heads:
            spec = specialists[head]
            spec.eval()
            for p in spec.parameters():
                p.requires_grad = False
            self.specialists[_module_key(head)] = cast(nn.Module, spec)
        self.head = EnsembleHierarchicalHead(hidden_sizes, cfg)

    @property
    def common_dim(self) -> int:
        """Width every specialist embedding is projected to before fusion."""
        return self.head.common_dim

    @property
    def projections(self) -> nn.ModuleDict:
        """The combiner's per-head projection layers (only for heads not at common_dim)."""
        return self.head.projections

    def specialist(self, head: str) -> _EncodeSpecialist:
        """Look up a frozen specialist by its real head name (not the internal
        ModuleDict key, see _module_key). Typed as _EncodeSpecialist (not
        nn.Module) so callers get .encode() without a per-family cast."""
        return cast(_EncodeSpecialist, self.specialists[_module_key(head)])

    def train(self, mode: bool = True) -> "FrozenEnsembleBase":
        """Keep the frozen specialists pinned in eval mode regardless of the
        combiner's mode, otherwise nn.Module.train() would re-enable their
        dropout, making the "embeddings are static" property (relied on by the
        Phase-2 embedding cache) false during training."""
        super().train(mode)
        for spec in self.specialists.values():
            spec.eval()
        return self

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """End-to-end ensemble inference: Long (B, T) token batch -> each frozen specialist's
        pooled embedding (no grad) -> combiner logits {head: (B, K_head)}.

        Shared by EnsembleSubwordEncoder/EnsembleByT5Classifier, both
        specialists' encode() share one signature (token_type_ids is
        simply never populated for ByT5 specialists), so no subclass override
        is needed. Iterates self.heads (real head names), not
        self.specialists.items() (whose keys are the internal
        _module_key()-prefixed ModuleDict keys). Per-head projection to a
        shared width (when specialists' hidden sizes differ) happens inside
        self.head, not here, see EnsembleHierarchicalHead."""
        embs: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for head in self.heads:
                embs[head] = self.specialist(head).encode(input_ids, attention_mask, token_type_ids)
        return self.head(embs)
