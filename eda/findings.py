# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "altair==6.2.2",
#     "marimo>=0.24.0",
#     "numpy==2.5.3",
#     "polars==1.44.2",
#     "pyarrow",
#     "scipy==1.18.1",
# ]
# ///
#
# Dependency ledger (module-level import closure, AST-checked by
# tests/eda/test_wasm_import_closure.py against the torch/transformers/mlflow/psycopg/
# sqlalchemy/spacy/pymc blocklist): third-party altair, marimo, numpy, polars; first-party
# eda/_findings_claims.py, eda/_findings_charts.py, eda/_chart_forms.py, eda/_chart_helpers.py,
# eda/_data_source.py (read_text_any: the staged JSON files, also in the browser),
# src/evaluation/model_cells (target lists), src/evaluation/agent_thresholds (scoring a chosen
# threshold; json and math only), src/schema. No database and no statistics run here: the page
# draws the tables src/evaluation/findings_phase4.py stages (scripts/precompute_hpo_cache.py --only
# findings) and only scores the thresholds a reader picks on the staged development rows.
import marimo

__generated_with = "0.23.9"
app = marimo.App(width="full", app_title="ITSM Findings")


@app.cell
def _():
    import json

    import _chart_helpers as ch
    import _findings_charts as fx
    import _findings_claims as fc
    import marimo as mo
    import polars as pl
    from _data_source import read_text_any

    from src.evaluation import agent_thresholds as tt
    from src.evaluation.model_cells import CORPUS_HEADS
    from src.schema.display_names import CORPUS_NAMES

    FINDINGS = mo.notebook_location() / "public" / "precomputed" / "findings" / "production"
    return CORPUS_HEADS, CORPUS_NAMES, FINDINGS, ch, fc, fx, json, mo, pl, read_text_any, tt


@app.cell
def _(CORPUS_HEADS, FINDINGS, fc, json, pl, read_text_any):
    # The one load cell: every staged table, read once; no widget feeds it.
    def _read(name: str) -> pl.DataFrame:
        try:
            return pl.read_parquet(str(FINDINGS / f"{name}.parquet"))
        except Exception:  # noqa: BLE001 - a table not staged yet is reported where it is drawn
            return pl.DataFrame()

    def _read_json(name: str, empty):
        try:
            return json.loads(read_text_any(FINDINGS / name))
        except Exception:  # noqa: BLE001
            return empty

    T = {name: _read(name) for name in (
        "cells", "copies", "pairs", "noninferiority", "mcnemar", "shared_cells", "shared_copies", "shared_pairs",
        "design_probes", "design_trials", "raw", "raw_copies", "languages", "per_class", "per_class_language",
        "confusion", "confusion_language", "cost", "cost_ratios", "kpi_outcomes", "kpi_labels", "kpi_coverage",
        "kpi_turns", "kpi_backends", "threshold_curves", "context_pairs", "context_noninferiority")}
    source = _read_json("phase4_source.json", {})
    assistant_source = _read_json("assistant_source.json", {})
    threshold_rows = _read_json("threshold_rows.json", [])
    margin = float(source.get("margin", fc.MARGIN))
    claims = fc.all_claims(T["pairs"], T["noninferiority"], T["design_probes"], T["raw"], T["kpi_outcomes"], CORPUS_HEADS,
                           margin, cells=T["cells"], cost=T["cost"], languages=T["languages"], coverage=T["kpi_coverage"])
    return T, assistant_source, claims, margin, source, threshold_rows


@app.cell
def _(mo):
    # Prebuilt tabs: switching one only shows other content, no cell runs. (A tab nested in a
    # section's output is not a global, so its choice never reaches Python; switching the chart
    # theme rebuilds the section and opens each tab on its first page again.)
    def tabs(items: dict):
        items = {k: v for k, v in items.items() if v is not None}
        return mo.ui.tabs(items) if items else mo.callout(mo.md("_Not staged yet._"), kind="neutral")

    def pending(what: str):
        return mo.callout(mo.md(f"_{what} not staged yet._"), kind="neutral")

    return pending, tabs


@app.cell
def _(claims, fc, mo):
    def opening(section: str, heading: str, tag: str | None, source: dict, dark: bool, extra=(), answer: bool = True):
        """A section's heading, the thesis's question, its answer and the method line."""
        return [mo.md(f"## {heading}"), *([mo.md(fc.thesis_question(tag))] if tag else []),
                *([fc.answer_callout(mo, fc.claim_for(claims, section), dark=dark, extra=extra)] if answer else []),
                mo.md(fc.method_markdown(section, source))]

    return (opening,)


@app.cell(hide_code=True)
def _(ch, mo):
    dark_mode = ch.theme_switch(mo)
    mo.vstack([mo.md("""
    # What the thesis found

    This page answers the thesis's research questions with the results behind them and the uncertainty that
    comes with each one. Every number was computed once from the logged test predictions, by the same code
    that produced the thesis's tables; the page only draws it. The main takeaways come first, then every
    question with its answer; each section after that opens with the question as the thesis asks it, the
    answer and its verdict, and then the evidence. How each model arrived at its result, from the first
    search to the test score, is in [the phase summary](../worker_analysis/index.html).

    Every chart reads the same way: a dot is a mean and its bar the 95 % interval, thin ticks are single runs
    or seed copies, a hollow dot has no interval; blue with ▲ means the row scores higher, vermillion with ▼
    lower, and an outline only that no difference is shown.
    """), dark_mode])
    return (dark_mode,)


@app.cell(hide_code=True)
def _(T, claims, fc, mo, source):
    _items = fc.takeaway_items_html(claims)
    mo.vstack([
        mo.callout(mo.vstack([mo.md("## Main takeaways"), *[mo.Html(i).style({"font-size": "17px", "line-height": "1.55",
                                                                              "max-width": "1000px"}) for i in _items]],
                             gap=0.8), kind="info") if _items else mo.callout(mo.md("_No results staged yet._"), kind="neutral"),
        mo.md("""
        ## 0 · Questions and answers

        *What does the thesis answer, and how firmly?* A difference counts as shown only when the test the
        thesis fixed in advance shows it; "not shown" means the data cannot tell the two apart, not that they
        are equal.
        """),
        mo.md(fc.question_table(claims)),
        mo.callout(mo.md(
            f"**Data as of {source.get('staged_on', 'an unknown date')}.** Intervals are two-level bootstrap intervals "
            f"({source.get('n_boot', 0):,} rounds, seed {source.get('seed', 0)}) over a model's seed copies and the test "
            "tickets. Seed copies per design (fewer than planned means its verdicts are provisional):\n\n"
            + fc.copies_markdown(T["cells"])), kind="info") if not T["cells"].is_empty() else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(T, assistant_source, dark_mode, fc, fx, mo, opening, source, tabs):
    _dark = dark_mode.value
    _facts = fc.assistant_facts(T["kpi_outcomes"], T["kpi_labels"], T["kpi_coverage"], T["kpi_turns"])

    def _variant(v: str):
        turns = {fx.LEVEL_NAMES[lv]: fx.turns_chart(T["kpi_turns"], lv, v, dark=_dark) for lv in fx.KPI_LEVELS}
        return mo.vstack([
            mo.md("### How conversations ended (KPI 1)"), fx.outcomes_chart(T["kpi_outcomes"], v, dark=_dark),
            mo.md("### Why the queue is the bottleneck\n\nEach open target is asked about once, with the three most "
                  "probable labels as options; a customer who knows every answer can confirm only a label it is offered."),
            fx.coverage_chart(T["kpi_coverage"], v, dark=_dark), mo.md(fc.coverage_reading(T["kpi_coverage"], v)),
            mo.md("### How good the final labels are (KPI 3)"), fx.labels_chart(T["kpi_labels"], v, dark=_dark),
            mo.md("### How long a completed conversation takes (KPI 2)"), tabs(turns),
        ])

    mo.vstack([
        *opening("1", "1 · MQ1 · The assistant in conversation", "MQ1", source, _dark),
        mo.md("\n\n".join(f"- {line}" for line in fc.assistant_results(_facts))) if _facts else mo.md(""),
        mo.md("### Every classifier on the same scenarios (Appendix E)\n\n" + fc.backends_markdown(T["kpi_backends"]))
        if not T["kpi_backends"].is_empty() else mo.md(""),
        mo.md(fc.assistant_setup(assistant_source, T["kpi_backends"])),
        tabs({name: _variant(key) for key, name in fx.VARIANT_NAMES.items()})
        if not T["kpi_outcomes"].is_empty() else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(assistant_source, mo):
    _t = assistant_source.get("thresholds", {})
    _in_use = _t.get("thresholds_in_use", {})

    def _slider(head: str, name: str):
        return mo.ui.slider(start=0.30, stop=0.90, step=0.05, value=_in_use.get(head, 0.5), show_value=False, label=name)

    type_slider, priority_slider, queue_slider = (_slider(h, n) for h, n in (("type", "Type"), ("priority", "Priority"),
                                                                             ("queue", "Queue")))
    mo.vstack([
        mo.md(f"""
        ### Confidence thresholds: questions against wrong labels

        *How sure must the classifier be before the assistant accepts a label without asking?* A label is
        accepted when its top probability reaches the target's threshold and its distribution is not
        ambiguous (normalised entropy at most {_t.get('entropy_cutoff', 0):.2f}, lead over the second class
        at least {_t.get('margin_cutoff', 0):.2f}). Scored on the development half of the held-out training
        tickets used only for early stopping and model selection ({_t.get('n_rows', 0):,} tickets). Move the
        thresholds to see what would change; the thesis's choice and the KPIs above do not move.
        """),
        mo.hstack([type_slider, priority_slider, queue_slider], justify="start", gap=2) if _t else mo.md(""),
    ])
    return priority_slider, queue_slider, type_slider


@app.cell(hide_code=True)
def _(T, assistant_source, dark_mode, fc, fx, mo, priority_slider, queue_slider, threshold_rows, tt, type_slider):
    _t = assistant_source.get("thresholds")
    if not _t or T["threshold_curves"].is_empty():
        _out = mo.md("")
    else:
        _in_use = {h: round(float(v), 2) for h, v in _t["thresholds_in_use"].items()}
        _yours = {"type": round(type_slider.value, 2), "priority": round(priority_slider.value, 2),
                  "queue": round(queue_slider.value, 2)}

        def _change(a: float, b: float) -> str:
            return f"{a:.2f}" if f"{a:.2f}" == f"{b:.2f}" else f"{a:.2f} → {b:.2f}"

        def _line(head: str) -> str:
            classes = tt.target_classes(threshold_rows, head)
            a, b = (tt.tradeoff_point(threshold_rows, head, t[head], classes) for t in (_in_use, _yours))
            return (f"| {fx.HEAD_NAMES[head]} | {_change(_in_use[head], _yours[head])} | {_change(a.share_accepted, b.share_accepted)} "
                    f"| {_change(a.macro_precision, b.macro_precision)} | {_change(a.accuracy, b.accuracy)} |")

        _out = mo.vstack([
            fx.tradeoff_chart(T["threshold_curves"], _t, _yours, dark=dark_mode.value),
            mo.md("Per target, thesis → yours where they differ:\n\n| Target | Threshold | Accepted without a question | "
                  "Macro precision | Accuracy |\n|:---|:---:|:---:|:---:|:---:|\n" + "\n".join(_line(h) for h in tt.HEADS)),
            fx.ticket_outcome_chart([(f"In use: {fx.thresholds_text(_in_use)}", fx.ticket_outcomes(threshold_rows, _in_use, tt.is_accepted)),
                                     (f"Yours: {fx.thresholds_text(_yours)}", fx.ticket_outcomes(threshold_rows, _yours, tt.is_accepted))],
                                    dark=dark_mode.value),
            mo.callout(mo.md(fc.thresholds_decision(_t)), kind="info"),
        ])
    _out
    return


@app.cell(hide_code=True)
def _(dark_mode, mo, opening, source):
    mo.vstack([*opening("2", "2 · MQ2 · Does machine learning improve routing?", "MQ2", source, dark_mode.value),
               mo.md("The evidence per corpus is in [section 3](#3-sq1-helpdesk-tickets-type-priority-and-queue) and "
                     "[section 4](#4-sq2-bug-reports-two-routing-levels).")])
    return


@app.cell
def _(CORPUS_HEADS, T, fc, fx, mo, pl, tabs):
    def results(corpus: str, dark: bool):
        """Sections 3 and 4: the scores, who beats whom, and the shared-vectorizer variants."""
        heads = list(CORPUS_HEADS[corpus])
        cells = pl.concat([T["cells"], T["shared_cells"]], how="diagonal_relaxed")
        copies = pl.concat([T["copies"], T["shared_copies"]], how="diagonal_relaxed")
        shared = fc.shared_tfidf_table(T["shared_pairs"], corpus)
        return [
            mo.md("### Scores on the test split"),
            tabs({name: fx.scores_chart(cells, copies, corpus, key, heads, dark=dark)
                                      for key, name in fx.MEASURE_NAMES.items()}),
            mo.md("**The shared vectorizer against the pipeline per target** (Holm within each target over these "
                  "comparisons, a family of its own; bold: shown):\n\n" + shared) if shared else mo.md(""),
            mo.md("### Who beats whom\n\n*Which differences can the data support?* Each cell compares the row design "
                  "with the column design on the same test tickets."),
            tabs({"Macro F1 (paired bootstrap)": fx.pairs_matrix(T["pairs"], corpus, heads, dark=dark),
                                     "Accuracy (McNemar, per seed)": fx.mcnemar_matrix(T["mcnemar"], corpus, heads, dark=dark)}),
        ]

    return (results,)


@app.cell(hide_code=True)
def _(CORPUS_HEADS, T, claims, dark_mode, fc, fx, mo, opening, results, source, tabs):
    _dark = dark_mode.value
    _heads = list(CORPUS_HEADS["multi_lang"])
    _mix, _mix_names = fc.mix_description(T["languages"], "multi_lang")
    _extra = tuple(c for c in claims if c.section == "3")[1:]

    def _language(head: str):
        intervals = {fx.MEASURE_NAMES[m]: fx.language_interval_chart(T["languages"], "multi_lang", head, m, _mix_names, dark=_dark)
                     for m in fx.MEASURE_NAMES}
        return mo.vstack([
            tabs({"By the language label": fx.language_chart(T["languages"], "multi_lang", head, "label", dark=_dark),
                                  "By the detected language": fx.language_chart(T["languages"], "multi_lang", head, "detected", dark=_dark)}),
            mo.md(f"Groups under {fx.MIN_GROUP} tickets are dashed and greyed: shown, not interpreted. By detection, the "
                  "lower block splits the tickets labelled German again."),
            tabs(intervals),
            mo.md(f"**Reading.** {fc.language_f1_reading(T['languages'], 'multi_lang', head)}"),
        ])

    mo.vstack([
        *opening("3", "3 · SQ1 · Helpdesk tickets: type, priority and queue", "SQ1", source, _dark, extra=_extra),
        *results("multi_lang", _dark),
        mo.md("### Scores per language\n\n*Does any language fare worse?* Macro F1 per language, by the corpus's "
              "label and by the language detected from the text, then each design with its interval per detected language."
              + (f" {_mix}" if _mix else "")),
        tabs({fx.HEAD_NAMES[h]: _language(h) for h in _heads}) if not T["languages"].is_empty() else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(dark_mode, mo, opening, results, source):
    mo.vstack([*opening("4", "4 · SQ2 · Bug reports: two routing levels", "SQ2", source, dark_mode.value),
               mo.md("The product is the first routing level and the component the second; the pair is both at once."),
               *results("linux_bugs", dark_mode.value)])
    return


@app.cell(hide_code=True)
def _(T, dark_mode, fc, fx, mo, opening, pending, source):
    mo.vstack([
        *opening("5", "5 · SQ3 · Does linking the targets help?", "SQ3", source, dark_mode.value),
        mo.md("With **independent heads** (H1) the component head reads the document vector only; with **soft "
              "conditioning** (H2) also the predicted probabilities of every product; the third strategy (H3) blends "
              "the outputs of two intermediate classifiers, after Zangari et al. (2023)."),
        fx.conditioning_chart(T["design_probes"], T["design_trials"], dark=dark_mode.value) or pending("The conditioning comparisons are"),
        mo.md(f"**Reading.** {fc.conditioning_reading(fx.conditioning_frame(T['design_probes']))}"),
    ])
    return


@app.cell(hide_code=True)
def _(margin, mo):
    # A chart parameter, not a re-staging: the verdict at every margin is in the staged grid.
    margin_slider = mo.ui.slider(start=0.0, stop=0.05, step=0.005, value=margin, show_value=False,
                                 label="Margin (how much worse ByT5 may be and still count as good enough)")
    return (margin_slider,)


@app.cell(hide_code=True)
def _(CORPUS_NAMES, T, dark_mode, fc, fx, margin, margin_slider, mo, opening, source, tabs):
    def _corpus(corpus: str):
        here = T["noninferiority"].filter(T["noninferiority"]["corpus"] == corpus) if not T["noninferiority"].is_empty() else T["noninferiority"]
        if here.is_empty():
            return None
        table = fc.context_markdown(T["context_pairs"], T["context_noninferiority"], corpus)
        return mo.vstack([
            fx.noninferiority_chart(fx.noninferiority_frame(here, margin_slider.value), margin_slider.value, margin,
                                    dark=dark_mode.value),
            mo.md(f"### The same comparison at about equal context: ByT5 at {fc.FACTS['context_bytes']} bytes\n\n" + table)
            if table else mo.md(""),
        ])

    mo.vstack([
        *opening("6", "6 · MQ3 · Is ByT5 a viable alternative?", "MQ3", source, dark_mode.value),
        mo.md(f"The margin of {margin:.2f} was fixed before the test; move it to see how the verdict would change. "
              "Whether a viable ByT5 could be deployed is the cost question of section 7."),
        margin_slider,
        tabs({name: _corpus(c) for c, name in CORPUS_NAMES.items()}),
        mo.md(f"**Reading.** {fc.context_reading(T['context_noninferiority'])}") if not T["context_noninferiority"].is_empty() else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(CORPUS_NAMES, T, dark_mode, fc, mo, opening, source, tabs):
    mo.vstack([
        *opening("7", "7 · SQ4 · What the models cost", "SQ4", source, dark_mode.value),
        tabs({name: mo.md(fc.cost_markdown(T["cost"], c)) for c, name in CORPUS_NAMES.items()
                             if fc.cost_markdown(T["cost"], c)}),
        mo.md(fc.ratio_text(T["cost_ratios"])),
        mo.md("---\n\n**Supporting detail.** The sections below answer no question of their own: A shows whether the "
              "cleaning step drives the scores, B which classes pull macro F1 below accuracy, C how one carried setting "
              "was chosen."),
    ])
    return


@app.cell(hide_code=True)
def _(CORPUS_HEADS, CORPUS_NAMES, T, dark_mode, fx, mo, opening, source, tabs):
    mo.vstack([
        *opening("A", "A · Does cleaning the text matter?", None, source, dark_mode.value),
        tabs({name: fx.raw_chart(T["raw"], T["raw_copies"], c, list(CORPUS_HEADS[c]), dark=dark_mode.value)
                            for c, name in CORPUS_NAMES.items()}),
    ])
    return


@app.cell(hide_code=True)
def _(CORPUS_HEADS, CORPUS_NAMES, T, dark_mode, fc, fx, mo, opening, pl, source, tabs):
    _dark = dark_mode.value

    def _target(corpus: str, head: str, design: str):
        order = fx.with_design(T["per_class"].filter((T["per_class"]["corpus"] == corpus) & (T["per_class"]["head"] == head))).filter(
            pl.col("design") == design).sort("support", descending=True)["class"].to_list()
        by_language = {name: fx.class_language_chart(T["per_class"], T["per_class_language"], corpus, head, design, basis, dark=_dark)
                       for basis, name in (("detected", "Detected from the text"), ("label", "Corpus language label"))}
        reading = fc.class_language_reading(T["per_class_language"], corpus, head, design)
        return mo.vstack([
            fx.class_chart(T["per_class"], corpus, head, dark=_dark),
            fx.confusion_chart(T["confusion"], corpus, head, design, order, dark=_dark) or mo.md(""),
            tabs(by_language) if any(by_language.values()) else mo.md(""),
            mo.md(f"**Reading by language.** {reading}") if reading else mo.md(""),
        ])

    def _corpus(corpus: str):
        designs = fx.present_order(fx.with_design(T["per_class"].filter(T["per_class"]["corpus"] == corpus)))
        if not designs:
            return None
        design = fc.default_design(T["cells"], corpus, designs)
        return mo.vstack([
            mo.md(f"**Reading ({design}, the highest mean macro F1).** " + " ".join(
                fc.error_reading(T["per_class"], T["confusion"], corpus, list(CORPUS_HEADS[corpus]), design))),
            tabs({fx.HEAD_NAMES[h]: _target(corpus, h, design) for h in CORPUS_HEADS[corpus]}),
        ])

    mo.vstack([
        *opening("B", "B · Which classes are hard", None, source, _dark, answer=False),
        mo.md("*Why does macro F1 sit below accuracy, and why is the queue the assistant's bottleneck?* Macro F1 weights "
              "every class equally, so classes a model rarely gets right pull it below accuracy. Per target: every "
              "design's F1 per class, and for the design with the highest macro F1 where each class's tickets go."),
        tabs({name: _corpus(c) for c, name in CORPUS_NAMES.items()}) if not T["per_class"].is_empty() else mo.md(""),
    ])
    return


@app.cell(hide_code=True)
def _(T, dark_mode, fc, fx, mo, opening, pending, source):
    _, _means = fx.depth_frames(T["design_probes"], T["design_trials"])
    mo.vstack([
        *opening("C", "C · How the settings were chosen: trainable blocks", None, source, dark_mode.value),
        fx.depth_chart(T["design_probes"], T["design_trials"], dark=dark_mode.value) or pending("The depth comparisons are"),
        mo.md(f"**Reading.** {fc.depth_reading(_means)}") if not _means.is_empty() else mo.md(""),
    ])
    return


if __name__ == "__main__":
    app.run()
