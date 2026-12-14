"""src/evaluation/hpo_report_tables.py: the HPO Reporter's output frames and narrative.

`_ReportOutputMixin` is the top of the question chain: `bundle()`, `numerical()` and
`report()` read every question below it; `_f`, `_r` and `_pct` format their values.
"""

from __future__ import annotations

import math

import polars as pl

from src.evaluation.hpo_report_ranges import _RangesMixin
from src.schema.hpo_report import HpoReport, records_frame
from src.schema.hpo_report_rows import ConfigWinnerRow, CoverageRow, LackOfFitRow


def _f(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f


def _r(v, nd: int = 4) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "?"
    if f != f:
        return "nan"
    if math.isinf(f):
        return "inf"
    return f"{f:.{nd}g}"


def _pct(v) -> str:
    try:
        return f"{100 * float(v):.0f}%"
    except (TypeError, ValueError):
        return "?"


class _ReportOutputMixin(_RangesMixin):
    """The Reporter's outputs: `bundle()` (one frame per question), `numerical()` (one tidy long
    frame) and `report()` (the narrative)."""

    def bundle(self) -> HpoReport:
        """All evaluation frames, addressable by question. `power`/`interactions`/`stable` are
        each computed once here and threaded into the methods that would otherwise re-derive
        them internally (`config_winner` re-runs `power_sufficiency`; `axis_levels` re-runs
        `interactions` via `stable_winners`, and now also reads `power`'s Holm-corrected
        p/omega2, decision A1), same numbers, not recomputed."""
        power = self.power_sufficiency()
        interactions = self.interactions()
        stable = self.stable_winners(interactions)
        return HpoReport(
            coverage=records_frame([self.coverage()], CoverageRow),
            power=power,
            range_resolution=self.range_resolution(),
            config_winner=records_frame([self.config_winner(power)], ConfigWinnerRow),
            axis_levels=self.axis_levels(stable, power),
            interactions=interactions,
            stable_winners=stable,
            lack_of_fit=records_frame([self.lack_of_fit()], LackOfFitRow),
        )

    def numerical(self, sample_abs: float | None = None) -> pl.DataFrame:
        """One tidy long frame to visualize: (question, scope, axis, level, partner, stat,
        value, ci_lo, ci_hi, verdict) plus the four cell-key columns. Every evaluation melts
        into this same shape so a plot can facet by `question`/`stat` without knowing each
        record's own schema. `sample_abs` pins to one training size at read time (see `view`)."""
        if sample_abs is not None:
            return self.view(sample_abs).numerical()
        keys = self._keys()
        out: list[dict] = []

        def emit(
            question,
            scope,
            stat,
            value,
            *,
            axis="",
            level="",
            partner="",
            ci_lo=None,
            ci_hi=None,
            verdict="",
        ):
            out.append(
                {
                    **keys,
                    "question": question,
                    "scope": scope,
                    "axis": axis,
                    "level": level,
                    "partner": partner,
                    "stat": stat,
                    "value": _f(value),
                    "ci_lo": _f(ci_lo),
                    "ci_hi": _f(ci_hi),
                    "verdict": verdict,
                }
            )

        for r in self.confounds().iter_rows(named=True):
            if not r["homogeneous"]:
                emit("0_confounds", "cell", r["column"], r["n_distinct"], verdict=r["handling"])

        cov = self.coverage()
        emit("1_coverage", "cell", "coverage_frac", cov.coverage_frac)
        emit("1_coverage", "cell", "n_unvisited", cov.n_unvisited)

        # Computed once each and threaded below - config_winner()/axis_levels() would otherwise
        # re-derive power_sufficiency()/interactions() internally (see their docstrings/callers).
        power = self.power_sufficiency()
        interactions = self.interactions()
        stable = self.stable_winners(interactions)

        for r in power.iter_rows(named=True):
            emit(
                "2_power",
                "axis",
                "effect_size",
                r["effect_size"],
                axis=r["axis"],
                ci_lo=r["effect_ci_lo"],
                ci_hi=r["effect_ci_hi"],
                verdict=r["effect_class"],
            )
            emit("2_power", "axis", "power_medium", r["power_medium"], axis=r["axis"])
            emit("2_power", "axis", "mde_f1", r["mde_f1"], axis=r["axis"])
            emit("2_power", "axis", "p_holm", r["p_holm"], axis=r["axis"])

        lof = self.lack_of_fit()
        emit(
            "2b_lackoffit",
            "cell",
            "sigma_ratio",
            lof.sigma_ratio,
            verdict="LACK_OF_FIT" if lof.lack_of_fit_detected else "-",
        )

        for r in self.range_resolution().iter_rows(named=True):
            emit(
                "3_range",
                "axis",
                "span_ratio",
                r["span_ratio"],
                axis=r["axis"],
                ci_lo=r["span_ci_lo"],
                ci_hi=r["span_ci_hi"],
                verdict=r["range_action"],
            )

        cw = self.config_winner(power)
        emit(
            "4_config",
            "cell",
            "winner_set_size",
            cw.winner_set_size,
            verdict="SETTLED" if cw.settle else ("TIED" if cw.tied else "OPEN"),
        )
        emit("4_config", "cell", "conformal_width", cw.conformal_width)

        for r in self.axis_levels(stable, power).iter_rows(named=True):
            emit(
                "5_levels",
                "level",
                "ls_mean",
                r["ls_mean"],
                axis=r["axis"],
                level=r["level"],
                ci_lo=r["ci_lo"],
                ci_hi=r["ci_hi"],
                verdict=r["axis_verdict"],
            )
            emit(
                "5_levels",
                "level",
                "diff_vs_winner",
                r["diff_vs_winner"],
                axis=r["axis"],
                level=r["level"],
                ci_lo=r["tukey_ci_lo"],
                ci_hi=r["tukey_ci_hi"],
            )

        for r in interactions.iter_rows(named=True):
            emit(
                "6_interactions",
                "pair",
                "omega2_partial",
                r["omega2_partial"],
                axis=r["axis_a"],
                partner=r["axis_b"],
                verdict="INTERACTS" if r["interacts"] else "-",
            )

        for r in stable.iter_rows(named=True):
            emit(
                "7_stable",
                "level",
                "global_winner_mean_here",
                r["global_winner_mean_here"],
                axis=r["axis"],
                partner=r["partner"],
                level=r["partner_level"],
                verdict="HOLDS" if r["winner_holds"] else "FLIPS",
            )

        # decision A6 - cheap (one groupby + one levene call), gated so cost is zero for the
        # common non-varying cell; the more expensive sample_abs_stability() stays opt-in only.
        if self._prep.sample_abs_varies:
            vd = self.sample_abs_variance_drift()
            emit(
                "8_subset_c",
                "cell",
                "variance_drift_stat",
                vd.stat,
                verdict="VARIANCE_DRIFT" if vd.variance_drift else "-",
            )

        schema = {
            "stage": pl.Utf8,
            "corpus": pl.Utf8,
            "model_name": pl.Utf8,
            "head": pl.Utf8,
            "question": pl.Utf8,
            "scope": pl.Utf8,
            "axis": pl.Utf8,
            "level": pl.Utf8,
            "partner": pl.Utf8,
            "stat": pl.Utf8,
            "value": pl.Float64,
            "ci_lo": pl.Float64,
            "ci_hi": pl.Float64,
            "verdict": pl.Utf8,
        }
        return pl.DataFrame(out, schema=schema) if out else pl.DataFrame(schema=schema)

    def report(self, sample_abs: float | None = None) -> str:
        """Human-readable interpretation of the numbers, one section per question, consistent
        naming throughout. `sample_abs` pins to one training size at read time (see `view`)."""
        if sample_abs is not None:
            return self.view(sample_abs).report()
        p = self._prep
        L: list[str] = []
        pin = f" pinned@sample_abs={_r(self.pinned_sample_abs)}" if self.pinned_sample_abs else ""
        L.append(
            f"HPO report — stage={self.stage} corpus={self.corpus} model={self.model_name} "
            f"head={self.head} target={p.target}{pin}"
        )
        L.append(f"  n_trials={p.n}  sd_within={_r(p.sd_within)}  df_error={p.df_error}")
        if p.n == 0:
            L.append("  (no complete-case trials for this cell — nothing to report)")
            return "\n".join(L)

        conf = self.confounds()
        hot = conf.filter(~pl.col("homogeneous")) if not conf.is_empty() else conf
        if not hot.is_empty():
            L.append("\n\n[!] confounders — these vary across the cell (not on equal grounds):")
            for r in hot.iter_rows(named=True):
                note = (
                    "→ use build_partitioned"
                    if r["handling"] == "partition"
                    else f"→ {r['handling']}"
                )
                L.append(f"    {r['column']} ({r['kind']}): {r['n_distinct']} values {note}")

        cov = self.coverage()
        L.append(
            "\n\n[Q1 coverage] "
            + (
                "no discrete grid to cover"
                if cov.n_reachable == 0
                else f"{cov.n_visited}/{cov.n_reachable} reachable points visited "
                f"({_pct(cov.coverage_frac)}); {cov.n_unvisited} unvisited"
            )
        )

        # Computed once each and threaded below - config_winner()/axis_levels() would otherwise
        # re-derive power_sufficiency()/interactions() internally (see their docstrings/callers).
        pw = self.power_sufficiency()
        it = self.interactions()
        sw = self.stable_winners(it)
        if not pw.is_empty():
            L.append("\n\n[Q2 power] per-axis effect size / medium-effect power:")
            for r in pw.iter_rows(named=True):
                L.append(
                    f"    {r['axis']}: omega2={_r(r['effect_size'])} ({r['effect_class']}), "
                    f"power@medium={_r(r['power_medium'])}, MDE={_r(r['mde_f1'])} F1, "
                    f"p_holm={_r(r['p_holm'])}"
                    + (
                        ""
                        if r["powered_medium"]
                        else f" — UNDERPOWERED (need ~{r['n_additional_needed']} more trials)"
                    )
                )

        lof = self.lack_of_fit()
        if lof.sigma_ratio == lof.sigma_ratio:  # not NaN - a real diagnostic was computable
            L.append(
                f"\n\n[Q2b lack-of-fit] sigma_ratio={_r(lof.sigma_ratio)} "
                f"(p={_r(lof.p_value)})"
                + (
                    " — LACK OF FIT DETECTED: the additive model's own residual masks real "
                    "unmodeled structure, likely an interaction"
                    if lof.lack_of_fit_detected
                    else " — additive model residual matches pure error"
                )
            )

        rg = self.range_resolution()
        if not rg.is_empty():
            L.append("\n\n[Q3 range] continuous-axis actions:")
            for r in rg.iter_rows(named=True):
                L.append(
                    f"    {r['axis']}: {r['range_action']} "
                    f"(span_ratio={_r(r['span_ratio'])}, proposed=[{_r(r['proposed_lo'])}, "
                    f"{_r(r['proposed_hi'])}])"
                )
        elif not p.continuous_axes:
            L.append("\n\n[Q3 range] no continuous axes at this stage")

        cw = self.config_winner(pw)
        if cw.settle:
            _verdict = "SETTLED"
        elif cw.tied:
            # A tie is a finding, not a shortfall - render it as one, and list the
            # members so the indifference is legible rather than only counted. Same
            # spirit as the `~` marker on indifferent levels in [Q5] below.
            _verdict = "TIED (practically indistinguishable) — " + " ~ ".join(
                cw.winner_set.split("|")
            )
        else:
            _verdict = f"NOT settled — {cw.reason}"
        L.append(
            f"\n\n[Q4 config] best={cw.best_point_id} ({_r(cw.best_mean)}); "
            f"winner set size={cw.winner_set_size}, conformal set={cw.conformal_set_size}; "
            + _verdict
        )

        al = self.axis_levels(sw, pw)
        if not al.is_empty():
            L.append("\n\n[Q5 levels] per-axis winner and level spread:")
            for axis in p.discrete_axes:
                sub = al.filter(pl.col("axis") == axis)
                if sub.is_empty():
                    continue
                verdict = sub["axis_verdict"][0]
                win = sub.filter(pl.col("is_winner"))
                winner = win["level"][0] if not win.is_empty() else "?"
                spread = ", ".join(
                    f"{r['level']}={_r(r['ls_mean'])}"
                    + ("*" if r["is_winner"] else ("~" if r["equivalent"] else ""))
                    for r in sub.iter_rows(named=True)
                )
                L.append(f"    {axis}: {verdict}, winner={winner}  [{spread}]")
                if not bool(sub["ls_pr_agree"][0]):
                    L.append(
                        "      [!] LS-mean and partial-residual winners disagree for this "
                        "axis — Tukey/Dunnett's control may not match the displayed winner"
                    )
            L.append("      (* = winner, ~ = indifferent to winner within margin)")

        if not it.is_empty():
            hot = it.filter(pl.col("interacts"))
            if hot.is_empty():
                L.append(
                    "\n\n[Q6 interactions] none clear the practical margin — axes are separable"
                )
            else:
                L.append("\n\n[Q6 interactions] interacting axis pairs:")
                for r in hot.iter_rows(named=True):
                    L.append(
                        f"    {r['axis_a']} x {r['axis_b']}: omega2={_r(r['omega2_partial'])}, p={_r(r['p'])}"
                    )

        flips = sw.filter(~pl.col("winner_holds")) if not sw.is_empty() else sw
        if not sw.is_empty():
            if flips.is_empty():
                L.append(
                    "\n\n[Q7 stability] every axis winner holds across its interacting partners"
                )
            else:
                L.append("\n\n[Q7 stability] winner FLIPS (axis verdict → UNSTABLE) at:")
                for r in flips.iter_rows(named=True):
                    L.append(
                        f"    {r['axis']} winner {r['global_winner']} → {r['local_winner']} "
                        f"when {r['partner']}={r['partner_level']}"
                    )

        if p.sample_abs_varies:
            vd = self.sample_abs_variance_drift()
            L.append(
                f"\n\n[Q8 subset C] noise across sample_abs sizes {vd.sizes}: "
                f"sd_within={[_r(s) for s in vd.sd_within_by_size]}"
                + (" — VARIANCE DRIFT" if vd.variance_drift else " — homogeneous")
                + " (see sample_abs_stability() for per-axis winner-flip checks, not run by default)"
            )
        return "\n".join(L)
