"""docker/model_service/model_manifest.py: ModelManifest, the "populate with the best model,
once chosen" config surface for the model_service. Mounted at MODEL_MANIFEST_PATH (default
/artifacts/manifest.json).

Every architecture (tfidf/shared/independent) is resolved uniformly from
MLflow: the *4 (evaluation) stages: src/hpo/hpo_stage_tfidf.py's TF4Stage and
src/hpo/hpo_stage_transformer.py's SH4Stage/UH4Stage: are the single place,
across all three architectures, that promotes
a winning model to a loadable `final_model` MLflow artifact. Swapping the
deployed model is therefore just: point this manifest at a different run id(s)
and restart the container, with no image rebuild and no code change.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator

_ARCHES = ("tfidf", "shared", "independent")


class TfidfManifest(BaseModel):
    """tf heads are independent sklearn pipelines: one MLflow run per head,
    each holding its own `final_model` artifact (TF4Stage's nested promote runs)."""

    run_ids: dict[str, str] = Field(
        ..., description="abstract head name (type/priority/queue/l1/l2) -> MLflow run id"
    )


class SharedManifest(BaseModel):
    """sh is one joint encoder covering every head: a single MLflow run."""

    run_id: str = Field(..., description="MLflow run id holding the joint final_model artifact")


class IndependentManifest(BaseModel):
    """uh is one assembled specialists+combiner module: a single MLflow run
    (UH4Stage logs the whole thing via transformer_worker.assemble_ensemble_model,
    not the specialists and combiner separately)."""

    run_id: str = Field(
        ..., description="MLflow run id holding the assembled final_model artifact"
    )


class ModelManifest(BaseModel):
    """The deployed model: which architecture, corpus and backbone, where its promoted MLflow
    run(s) live, which label vocabulary decodes it (`vocab_dir`, a directory of
    `<column>_vocab.json` files), and the per-arch block named by `arch` (`tfidf` | `shared`
    | `independent`) with the run id(s). Validation fails when `arch` is unknown or its block
    is missing; other blocks are ignored."""

    arch: str = Field(..., description="'tfidf' | 'shared' | 'independent'")
    corpus: str = Field(..., description="'multi_lang' | 'linux_bugs'")
    family: str = Field(..., description="backbone: 'mbert' | 'xlmr' | 'byt5' | 'tfidf'")
    mlflow_tracking_uri: Optional[str] = Field(
        None,
        description=(
            "Where the *4-stage-promoted run(s) this manifest references live. "
            "Author this value via src.tracking.mlflow_db.resolve_tracking_uri() (falls "
            "back to build_pg_uri()'s direct postgres connection today; will "
            "prefer config.yaml's mlflow.tracking_uri automatically once MLflow "
            "moves to its own docker image). Left out for an offline bundle "
            "(scripts/build_demo_model_bundle.py): every run's final_model is then "
            "read from MODEL_CACHE_DIR/<run_id>/final_model and nothing contacts a "
            "tracking server."
        ),
    )
    vocab_dir: str
    language_tag: bool = Field(
        False,
        description=(
            "True only for a model trained on text that kept the leading '<xx> ' language "
            "tag (MLflow param data__language_tag='true', src/config/etl.py::read_cleaning_meta); the "
            "service then prefixes '<{request.language}> ' before tokenising. Every model "
            "trained before 2026-10-18 read text without the tag, so the default is False."
        ),
    )

    tfidf: Optional[TfidfManifest] = None
    shared: Optional[SharedManifest] = None
    independent: Optional[IndependentManifest] = None

    @model_validator(mode="after")
    def _check_arch_block(self) -> "ModelManifest":
        if self.arch not in _ARCHES:
            raise ValueError(f"Invalid arch {self.arch!r}. Must be one of: {_ARCHES}")
        if getattr(self, self.arch) is None:
            raise ValueError(f"manifest.{self.arch} block is required when arch={self.arch!r}")
        return self
