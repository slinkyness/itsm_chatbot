"""
src/schema/hpo_stage.py: HPOStage, the registry + ABC for HPO trial-execution stages across
both model families (TF-IDF and transformer/subword+ByT5), matching the
__init_subclass__ self-registration style already used by
src/model/tfidf_model.py's TFIDFModel registry.

Stage codes are <arch><phase> (see src/schema/mlflow_naming.py): the architecture
prefix (tf/sh/uh) says how a prediction is derived, the phase number is the HPO
funnel step (1 wide → 2 narrow → 3 final).

This module holds the shared registry base class, plus the one step both
concrete families share (_mlflow_client). The concrete stages live in two
sibling modules (each imports this module for HPOStage; importing them is what
triggers __init_subclass__ registration, so anything that calls
HPOStage.get(...) must import both). The CLI drivers src/hpo/tfidf_hpo.py and
src/hpo/transformer_hpo.py resolve (family, stage) to a class and call run():

- src/hpo/hpo_stage_tfidf.py: TF1Stage/TF2Stage/TF3Stage/TF4Stage (per-head
  independent classical pipelines).
- src/hpo/hpo_stage_transformer.py: SH1Stage/SH2Stage/SH3Stage/SH4Stage (one
  shared encoder feeds all heads) and UH1Stage/UH2Stage/UH3Stage/UH4Stage
  (per-head frozen specialists + trainable combiner).
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

import mlflow

from src.tracking import mlflow_db
from utils.logging_setup import model_logger

# The parent-run param key both families log the absolute training-sample size
# under (TransformerStageCore._make_parent_run's --sample-n, TfidfHPOStage's
# per-(head, model) parent), so a Reporter/trial-loader reader never has to
# special-case family. Older tfidf parents carry only sample_prc (a fraction).
PARENT_RUN_SAMPLE_ABS_PARAM = "sample_abs"


class HPOStage(ABC):
    """Base class for one (family_group, stage) HPO trial-execution unit.

    `family` is the family group ("tfidf" | "transformer"), `stage` a stage code
    ("tf1".."tf4", "sh1".."sh4", "uh1".."uh4"); a subclass declaring both registers itself.
    __init__ lives here (not per-subclass) so Type["HPOStage"]'s constructor
    signature is accurate for every subclass returned by get(): every concrete stage takes
    the driver's resolved launch bundle as **kwargs, kept on `self.kwargs` (e.g. family,
    corpus, device, experiment_id, args=<parsed Namespace>, runtime, base_config). Note that
    kwargs["family"] is the model family ("mbert"), not the class attribute `family`.
    """

    family: ClassVar[str]
    stage: ClassVar[str]

    _registry: ClassVar[Dict[Tuple[str, str], Type["HPOStage"]]] = {}

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.log = model_logger

    def _mlflow_client(self) -> mlflow.MlflowClient:
        """The tracking client every stage needs to create/open runs: same
        construction regardless of family, so it lives here once rather than
        as a per-family copy."""
        return mlflow.MlflowClient(tracking_uri=mlflow_db.build_pg_uri())

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls, "family", None) and getattr(cls, "stage", None):
            HPOStage._registry[(cls.family, cls.stage)] = cls

    @classmethod
    def get(cls, family: str, stage: str) -> Type["HPOStage"]:
        """Look up the registered HPOStage subclass for (family, stage), populated by
        __init_subclass__ when each concrete stage's module is imported."""
        key = (family, stage)
        if key not in cls._registry:
            raise KeyError(
                f"No HPOStage registered for family={family!r} stage={stage!r}. "
                f"Registered: {sorted(cls._registry)}"
            )
        return cls._registry[key]

    @abstractmethod
    def run(self) -> Optional[List[dict]]:
        """Run this stage's HPO trials end-to-end (sample hyperparameters, train,
        evaluate, log to MLflow) and return the trial-result dicts, if any, see
        each concrete override for what it samples/trains and what it returns."""
