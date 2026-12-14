"""src/schema/checkpoint_layout.py: the checkpoint tree under utils.paths.CHECKPOINTS_DIR,
defined once.

    {root}/{corpus}/{family}/best_mean.pt                shared encoder (sh3 winner)
    {root}/{corpus}/{family}/best_mean.manifest.json     its verification manifest
    {root}/{corpus}/{family}/specialist_{head}.pt        one uh1 specialist per head
    {root}/{corpus}/{ensemble_key}_ensemble/best_mean.pt uh3 combiner (+ manifest)
    {root}/{corpus}/{family}/replicate_{stage}__{idx}__seed{seed}.pt   sh4 copies
    {root}/{corpus}/replicate_{stage}__{idx}__seed{seed}/specialist_{head}.pt
                                                         uh4 copies (and their combiner)
    {dir}/best_{head}.pkl                                tf-idf winner per head (tf3 writes,
                                                         tf4 / raw test read; + manifest)
    {root}/variants/{variant}/{corpus}/{family}/best__*.pt   a variant arm's sh3 pool (e.g.
                                                         teacher_forcing); never promoted

`ensemble_key` is mc.ensemble_family_key(corpus, family): the plain family for a homogeneous
ensemble, the sorted "+"-join for a mixed one. The directory suffix is an underscore, never the
hyphen of the "{family}-ensemble" MLflow model_family tag; the two are different things, and a
writer using one while a reader used the other is what left uh4 unable to find uh3's combiner.

Every writer and reader of these paths goes through this module. `root` is passed in (callers
hand over utils.paths.CHECKPOINTS_DIR at call time) so tests can point it at a tmp dir. Pure
pathlib, hashlib and json, no torch.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Tuple

from utils.paths import VARIANTS_DIR

ENSEMBLE_SUFFIX = "_ensemble"
BEST_MEAN = "best_mean.pt"
_MANIFEST_SUFFIX = ".manifest.json"


def manifest_path(checkpoint: Path) -> Path:
    """`best_mean.pt` -> `best_mean.manifest.json`, beside it: a distinct suffix, not a
    same-stem `.json`, so it reads as what it is, a recorded claim to check the file against."""
    return checkpoint.with_name(checkpoint.stem + _MANIFEST_SUFFIX)


def sha256_file(path: Path) -> str:
    """Streamed sha256: checkpoints are 0.7-1.7 GB, so never read_bytes() them."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_checkpoint_manifest(checkpoint: Path) -> Optional[dict]:
    """The checkpoint's verification manifest ({"run_id", "stage", "sha256"}), only when it
    exists and its sha256 matches the file on disk; None otherwise: no manifest (a checkpoint
    promoted before manifests existed, or hand-copied in), or a file regenerated or replaced
    without a fresh promotion. Callers (sh4/uh4/tf4, raw-test scoring) treat None as "not
    traceable to the run that produced it" and refuse to evaluate unless overridden."""
    path = manifest_path(checkpoint)
    if not path.exists() or not checkpoint.exists():
        return None
    manifest = json.loads(path.read_text())
    if sha256_file(checkpoint) != manifest.get("sha256"):
        return None
    return manifest


def write_checkpoint_manifest(checkpoint: Path, run_id: str, stage: str) -> None:
    """Record {run_id, stage, sha256} beside the checkpoint, so a later stage (sh4 verifying
    sh3's best_mean.pt, uh4 verifying uh3's) can confirm which run produced the file on disk
    and detect a stale or hand-copied one. Written atomically (temp file + os.replace), so a
    crash mid-write never leaves a torn manifest next to a good checkpoint."""
    sha256 = sha256_file(checkpoint)
    path = manifest_path(checkpoint)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps({"run_id": run_id, "stage": stage, "sha256": sha256}))
    os.replace(tmp_path, path)


def corpus_dir(root: Path, corpus: str) -> Path:
    """`{root}/{corpus}`: every checkpoint of one corpus ("multi_lang" | "linux_bugs")."""
    return root / corpus


def family_dir(root: Path, corpus: str, family: str) -> Path:
    """Where a family's shared encoder and its specialists live."""
    return root / corpus / family


def variant_family_dir(root: Path, variant: str, corpus: str, family: str) -> Path:
    """`{root}/variants/{variant}/{corpus}/{family}`: the checkpoint pool of a variant arm's
    training stage (e.g. "teacher_forcing" sh3). Kept outside `{root}/{corpus}`, which the
    checkpoint readers (serving, latency_bench, sh4, raw-test scoring) treat as the promoted
    models of that corpus, and never promoted to a `best_mean.pt`."""
    return root / VARIANTS_DIR / variant / corpus / family


def shared_checkpoint(root: Path, corpus: str, family: str) -> Path:
    """The promoted shared-encoder checkpoint (sh3 writes it, sh4 and serving read it);
    `family` is "mbert" | "xlmr" | "byt5"."""
    return family_dir(root, corpus, family) / BEST_MEAN


def specialist_checkpoint(root: Path, corpus: str, family: str, head: str) -> Path:
    """The promoted uh1 specialist for one head (a CorpusSpec head name such as "priority"
    or "l2"); uh2/uh3 freeze it as an ensemble member."""
    return family_dir(root, corpus, family) / specialist_name(head)


def specialist_name(head: str) -> str:
    """File name of a specialist inside whatever directory holds it (the family dir, or a
    replicate dir)."""
    return f"specialist_{head}.pt"


def ensemble_dir_name(ensemble_key: str) -> str:
    """Directory name of a combiner, e.g. "xlmr" -> "xlmr_ensemble" (underscore, see the
    module docstring)."""
    return f"{ensemble_key}{ENSEMBLE_SUFFIX}"


def ensemble_dir(root: Path, corpus: str, ensemble_key: str) -> Path:
    """The combiner's directory (uh3 writes it, uh4/serving/latency_bench read it)."""
    return root / corpus / ensemble_dir_name(ensemble_key)


def combiner_checkpoint(root: Path, corpus: str, ensemble_key: str) -> Path:
    """The promoted uh3 combiner checkpoint inside the ensemble directory."""
    return ensemble_dir(root, corpus, ensemble_key) / BEST_MEAN


def split_family_dir_name(name: str) -> Tuple[str, bool]:
    """(family or ensemble key, is_ensemble) for a directory name under {root}/{corpus}/."""
    if name.endswith(ENSEMBLE_SUFFIX):
        return name.removesuffix(ENSEMBLE_SUFFIX), True
    return name, False


def tfidf_head_name(head: str) -> str:
    """Head name as it appears in tf-idf checkpoint filenames (`best_{head}.pkl`,
    `{head}__{ts}__{solver}__{fp}.pkl`)."""
    return head.replace("_encoded", "").replace("_", "-")


def tfidf_best_checkpoint(ckpt_dir: Path, head: str) -> Path:
    """A head's canonical tf-idf pipeline inside `ckpt_dir` ({root}/{corpus}/tfidf, or a
    shared-arm variant's directory)."""
    return ckpt_dir / f"best_{tfidf_head_name(head)}.pkl"


def replicate_tag(stage: str, idx: int, seed: int) -> str:
    """Name stem of one seed replicate, e.g. ("sh4", 2, 43) -> "replicate_sh4__2__seed43";
    `idx` is the replicate's 0-based index in a `--seed-replicates` run, `seed` its trial seed."""
    return f"replicate_{stage}__{idx}__seed{seed}"


def parse_replicate_tag(tag: str) -> Tuple[int, int]:
    """(idx, seed) of a `replicate_tag` name, e.g. "replicate_uh4__2__seed43" -> (2, 43)."""
    _, idx, seed = tag.split("__")
    return int(idx), int(seed.removeprefix("seed"))


def shared_replicate_checkpoint(
    root: Path, corpus: str, family: str, stage: str, idx: int, seed: int
) -> Path:
    """sh4 copy, beside the sh3 checkpoints under a name no pool prefix ("best", "specialist_")
    matches, so it can never be promoted or evicted."""
    return family_dir(root, corpus, family) / f"{replicate_tag(stage, idx, seed)}.pt"


def replicate_dir(root: Path, corpus: str, stage: str, idx: int, seed: int) -> Path:
    """uh4 copy: its own specialists and combiner (the corpus is read off the path)."""
    return root / corpus / replicate_tag(stage, idx, seed)
