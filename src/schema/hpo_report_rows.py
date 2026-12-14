"""src/schema/hpo_report_rows.py: the typed result records of the HPO Reporter.

One frozen dataclass per question `src/evaluation/hpo_report.py`'s `Reporter` answers (plus the
cross-model, solver and head-agreement rows), each built on `RowMixin` from
`src/schema/hpo_report.py`, so `records_frame(rows, Record)` there is the single way a frame is
built from them. Cell-key columns (stage/corpus/model_name/head) are stamped on every record so
a multi-cell caller can pl.concat and filter without re-deriving the grid.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.schema.hpo_report import RowMixin


@dataclass(frozen=True)
class CoverageRow(RowMixin):
    """Q1: did the sweep visit every reachable design point. `n_reachable` is the size of the
    constrained discrete grid (`src.hpo.hpo_search_space.constrained_points`); `n_visited` the distinct
    points actually observed; `unvisited_points` the "|"-joined point_ids nobody ran, so a
    caller can see WHICH cases are missing, not just how many."""

    stage: str
    corpus: str
    model_name: str
    head: str
    n_reachable: int
    n_visited: int
    coverage_frac: float
    n_unvisited: int
    unvisited_points: list[str]


@dataclass(frozen=True)
class PowerRow(RowMixin):
    """Q2: one row per discrete axis. `effect_size` is the axis's observed partial omega^2
    with its bootstrap CI; `effect_class` its Cohen band. `power_small/medium/large` are the
    noncentral-F power this sweep had to detect an effect of that size at `n_reps`; `mde_f1`
    the minimum detectable effect (as an F1 range between extreme levels) at `DEFAULT_POWER`;
    `n_additional_needed` how many more trials/point would reach it. `powered_medium` is the
    headline boolean Q2 asks for, derived from `power_medium >= DEFAULT_POWER`."""

    stage: str
    corpus: str
    model_name: str
    head: str
    axis: str
    effect_size: float
    effect_class: str
    effect_ci_lo: float
    effect_ci_hi: float
    power_small: float
    power_medium: float
    power_large: float
    mde_f1: float
    n_reps: int
    trials_per_point_needed: float
    n_additional_needed: int
    powered_medium: bool
    # Raw per-axis F-test p-value and its Holm-Bonferroni correction across every axis tested
    # in this cell (decision A1) - axis_verdict()/interactions() judge significance against
    # p_holm, not p_raw, so the cell's family-wise false-positive rate stays at alpha instead
    # of inflating with the number of axes swept.
    p_raw: float = float("nan")
    p_holm: float = float("nan")


@dataclass(frozen=True)
class ConfigWinnerRow(RowMixin):
    """Q4: the whole cell's best configuration and whether it is settled. `winner_set_size`
    is the count of configurations Tukey-HSD/Dunnett cannot separate from the argmax;
    `conformal_set_size` the distribution-free counterpart (should be >= the parametric one).
    `settle` is True only when the winner set is a singleton, the axis is adequately powered,
    and the conformal interval is inside the margin: a significant argmax alone is not
    enough.

    `tied` relaxes exactly one of those three conditions: adequately powered and inside
    the margin, but MORE than one member. That is a result, not a failure to decide,
    the evidence says these configurations are practically indistinguishable, and
    forcing a unique winner out of it would be inventing precision the data does not
    have. It is the whole-config counterpart of the FLAT verdict `LevelVerdict` already
    defines per axis, and `src/hpo/hpo_config_selection.py` treats both as settled.
    `winner_set` lists the tied members ranked by adjusted mean (the argmax first), so a
    caller can report the tie rather than only its size."""

    stage: str
    corpus: str
    model_name: str
    head: str
    best_point_id: str
    best_mean: float
    runner_up_point_id: str
    runner_up_mean: float
    winner_set_size: int
    winner_set: str
    conformal_set_size: int
    conformal_width: float
    settle: bool
    tied: bool
    reason: str
    # Replication of the design points, so an unbalanced sweep is visible: how many configs ran
    # only once (n_points_unreplicated - an "n=1 best" is a real, common failure mode), and the
    # spread of replicate counts across configs.
    n_points_unreplicated: int = 0
    reps_min: int = 0
    reps_median: float = 0.0
    reps_max: int = 0


@dataclass(frozen=True)
class AxisLevelRow(RowMixin):
    """Q5: one row per (axis, level), carrying the actual numbers behind the verdict, not
    just the verdict. `ls_mean` is the **equal-weight, model-based** level mean (averaged over the
    other axes' levels so an unbalanced sweep history can't bias it: the honest "on equal
    grounds" mean); `raw_mean` is the observed marginal mean alongside it (frequency-weighted, what
    the trials literally scored). `n_reps` the trials at that level; `diff_vs_winner` the gap to
    the axis's best level with the simultaneous Tukey CI on that gap and the Dunnett-vs-best p;
    `equivalent` True when that gap's CI lies inside the margin (the two levels are *indifferent*),
    False when `separated`. `axis_verdict` is DERIVED from these, so a plot can render the spread of
    levels and how different/indifferent they are directly."""

    stage: str
    corpus: str
    model_name: str
    head: str
    axis: str
    level: str
    is_winner: bool
    ls_mean: float
    raw_mean: float
    ci_lo: float
    ci_hi: float
    n_reps: int
    diff_vs_winner: float
    tukey_ci_lo: float
    tukey_ci_hi: float
    dunnett_p: float
    equivalent: bool
    omega2_partial: float
    axis_verdict: str
    # Whether the LS-means argmax (the displayed `winner`) also maximizes the partial-residual
    # response Tukey/Dunnett actually rank on (decision A4) - False flags a real, if rare,
    # estimator mismatch worth a second look rather than silently trusting the pinned winner.
    ls_pr_agree: bool = True


@dataclass(frozen=True)
class InteractionRow(RowMixin):
    """Q6: one row per unordered pair. `omega2_partial` is the interaction's partial
    omega^2 (bias-corrected, so it doesn't drift toward "significant" as n grows), `p` its
    F-test p-value. `interacts` gates on BOTH significance AND omega^2 clearing the practical
    margin, the same "detectable AND big enough" shape DECISIVE uses.

    `axis_b`'s kind varies with `partner_kind`, since a discrete axis (`axis_a`) can interact
    with three different things: another swept discrete axis ("axis"), a continuous covariate
    such as `learning_rate` or `sample_abs` ("covariate"), or an inherited base-config axis
    frozen from a prior stage ("base"). Callers deciding whether pooling is safe (e.g. whether
    to fall back to `build_partitioned`/`.view(sample_abs=...)`) branch on this field rather
    than guessing `axis_b`'s kind from its name."""

    stage: str
    corpus: str
    model_name: str
    head: str
    axis_a: str
    axis_b: str
    partner_kind: str
    f: float
    p: float
    omega2_partial: float
    interacts: bool
    # Holm-Bonferroni correction of `p` across every pair this cell's interactions() call
    # returns (one family - axis×axis + axis×covariate + axis×base together, decision A1).
    # `interacts` is gated on p_holm, not the raw `p`.
    p_holm: float = float("nan")


@dataclass(frozen=True)
class RegionRow(RowMixin):
    """Q3: one row per continuous axis. `range_action` is WIDEN/CLIP/HOLD/FREEZE;
    `proposed_lo/hi` the range the next sweep should use; `span_ratio` the fraction of the
    effective range the top region occupies (with its bootstrap CI); `hug_lo/hi` whether top
    trials press against a bound (→ WIDEN); `flat` whether the axis is equivalent across its
    range (→ FREEZE). `reason` carries the null explanation for a typed-empty row (e.g. tfidf,
    whose continuous ranges are not representable in the stage-space shape)."""

    stage: str
    corpus: str
    model_name: str
    head: str
    axis: str
    range_action: str
    proposed_lo: float
    proposed_hi: float
    effective_lo: float
    effective_hi: float
    span_ratio: float
    span_ci_lo: float
    span_ci_hi: float
    hug_lo: bool
    hug_hi: bool
    flat: bool
    reason: str


@dataclass(frozen=True)
class StableWinnerRow(RowMixin):
    """Q7: one row per (axis, partner, partner_level): the axis winner's mean CONDITIONED on
    an interacting partner sitting at `partner_level`, and whether the axis's global winner is
    still the local winner there. `winner_holds=False` on any partner level is what downgrades
    the axis to UNSTABLE: the additive ranking's winner is not portable across the rest of
    the configuration."""

    stage: str
    corpus: str
    model_name: str
    head: str
    axis: str
    partner: str
    partner_level: str
    global_winner: str
    local_winner: str
    winner_holds: bool
    local_best_mean: float
    global_winner_mean_here: float
    # unstable_rule="tested" only: Holm-corrected one-sided p that the local winner beats the
    # global winner at this partner level (pooled sd_within); NaN under the default "argmax".
    flip_p_holm: float = float("nan")


@dataclass(frozen=True)
class ModelComparisonRow(RowMixin):
    """Cross-model (decision 3): one row per (model_a, model_b) at this (stage, corpus, head).
    `method` is "mcnemar" at eval stages (paired per-instance predictions, via
    `src/evaluation/model_significance.py`) or "distribution" at sweep stages (best-achievable-score
    distributions compared with Tukey-HSD/Dunnett, since no paired predictions exist).
    `winner` is None (empty string) when the difference is not significant.

    `model_a`/`model_b` are display labels built from (arch, family, stage), e.g.
    "shared/mbert@sh4" vs "independent/mbert@uh4", not the bare `model_name` tag value,
    since sh4 and uh4 both tag `model_name=family` and a bare family label can't tell
    apart a same-family sh4-vs-uh4 comparison. `score_a`/`score_b` hold whichever metric
    decided the winner (`winner_metric`): macro-F1 by default for "mcnemar" rows (also see
    `accuracy_a`/`accuracy_b`, reported alongside), or the `metric` argument passed to
    `_compare_distribution` for "distribution" rows (`accuracy_a`/`accuracy_b` are NaN
    there: accuracy isn't computed by that path). `misaligned=True` marks a "mcnemar"
    pair whose predictions weren't row-aligned to the same test split (see
    significance.compare_all): every other numeric field is NaN/None for that row."""

    stage: str
    corpus: str
    head: str
    method: str
    model_a: str
    model_b: str
    score_a: float
    score_b: float
    statistic: float
    p_value: float
    significant: bool
    winner: str
    winner_metric: str = ""
    accuracy_a: float = float("nan")
    accuracy_b: float = float("nan")
    misaligned: bool = False


@dataclass(frozen=True)
class ConfoundRow(RowMixin):
    """The equal-grounds audit: one row per non-swept factor that could confound the comparison
    (each inherited base-config axis, `sample_abs`, `model__precision`, `model__tf32`). Answers
    "are these trials actually comparable, and what was done about each factor that varied?"
    `homogeneous` is `n_distinct <= 1` (constant across the cell); `values` the sampled distinct
    values; `kind` one of `base`/`sample_abs`/`runtime`; `handling` the `ConfoundAction` taken.
    Mirrors the retired hpo_stats engine's `ConfoundHomogeneity`, extended to the inherited base axes it
    never covered."""

    stage: str
    corpus: str
    model_name: str
    head: str
    column: str
    kind: str
    n_distinct: int
    values: list[str]
    homogeneous: bool
    handling: str


@dataclass(frozen=True)
class LackOfFitRow(RowMixin):
    """Whole-cell diagnostic (decision A3): compares the additive-only model's residual (the
    denominator `_axis_effect` used to use, which conflates true replicate noise with any
    unmodeled interaction) against the point-dummy pure-error term `_fit_noise` computes
    (the denominator `_axis_effect` uses now). `sigma_ratio` is `sqrt(ms_lack_of_fit /
    ms_pure_error)`: near 1 means the additive model already captures the structure; well
    above 1 means real, unmodeled lack-of-fit (likely an interaction) is present, so every
    DECISIVE verdict in this cell should be read with that in mind. Pure diagnostic: does
    not gate any verdict."""

    stage: str
    corpus: str
    model_name: str
    head: str
    ss_lack_of_fit: float
    df_lack_of_fit: int
    ms_lack_of_fit: float
    ss_pure_error: float
    df_pure_error: int
    ms_pure_error: float
    f_stat: float
    p_value: float
    lack_of_fit_detected: bool
    sigma_ratio: float


@dataclass(frozen=True)
class VarianceDriftRow(RowMixin):
    """Decision A6: does the noise floor itself change with `sample_abs`? Brown-Forsythe
    (`scipy.stats.levene(center="median")`) on within-point deviations computed SEPARATELY
    per `sample_abs` group (never on raw y, so a between-size mean shift is never mistaken
    for a variance change). `sd_within_by_size` lists each size's own noise floor for direct
    comparison alongside the test's verdict."""

    stage: str
    corpus: str
    model_name: str
    head: str
    n_sizes: int
    sizes: list[str]
    stat: float
    p_value: float
    variance_drift: bool
    sd_within_by_size: list[float]


@dataclass(frozen=True)
class SolverSelectionRow(RowMixin):
    """One row per tfidf solver at this (stage, corpus), aggregated ACROSS heads (tfidf has no
    global head, so solver comparison is per-head and then rolled up). `n_heads_won` counts
    heads where the solver is the argmax; `n_heads_in_winner_set` heads where it is not
    significantly below that head's winner (Tukey/Dunnett); `n_heads_dominated` heads where it
    is significantly below. `recommendation` is BEST/KEEP/DROP: DROP means dominated in every
    head, i.e. droppable for future runs."""

    stage: str
    corpus: str
    solver: str
    n_heads: int
    n_heads_won: int
    n_heads_in_winner_set: int
    n_heads_dominated: int
    mean_score: float
    recommendation: str


@dataclass(frozen=True)
class HeadConfigRow(RowMixin):
    """Transformer head-agreement: one row per head. Even with a real `global` target, the
    config that wins globally may not win every head; this reports, per head, the global
    winner's `point_id` next to that head's own best `point_id`, whether they `agree`, and the
    size of the gap (`head_best_mean` vs `global_best_mean_at_head`) so a disagreement's cost is
    visible, not just its existence. A head with no resolvable data in this cell gets
    `head_best_point_id=""` and `agree=False`."""

    stage: str
    corpus: str
    model_name: str
    head: str
    global_best_point_id: str
    head_best_point_id: str
    agree: bool
    head_best_mean: float
    global_best_mean_at_head: float
    delta: float
