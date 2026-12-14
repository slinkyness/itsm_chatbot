"""eda/findings.py's words: one claim per question and every reading, generated from the staged tables.

A claim carries the question, a one-line answer, a verdict badge, the sentences of the page's top
list and the small chart of the intervals that decide it. The same claims feed the takeaways, the
table of section 0 and the answer that opens each section, so none of them can disagree. The
verdict rules are those of the thesis: Holm-corrected paired bootstrap for the differences between
designs, the Holm-corrected non-inferiority test at the thesis margin for ByT5, the probe verdicts
for the validation contrasts, unadjusted paired intervals for uncleaned text, and the KPI shares of
the assistant (no interval: the thesis reports none).

No number is typed into the prose: every value comes from the staged tables, and the few run facts
no table holds (dates, batch sizes) sit in FACTS, which the private thesis check holds against the
draft (tests/eda/test_findings_claims.py rejects a digit anywhere else).

Dependency ledger (module level, AST-checked by tests/eda/test_wasm_import_closure.py):
third-party altair, polars; first-party eda/_chart_forms.py, eda/_chart_helpers.py,
eda/_findings_charts.py, src/schema/display_names.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

import polars as pl
import _chart_forms as cf
from _chart_helpers import BACKGROUND, palette
from _findings_charts import (
    EXPECTED_DESIGNS, HEAD_NAMES, LANGUAGE_NAMES, LANGUAGES, LEVEL_SHORT, MIN_GROUP, MIX_GROUP, design_of_key,
    with_design,
)

from src.schema.display_names import ALPHA, CORPUS_NAMES, FAMILY_LABELS, KPI_LEVELS, MARGIN, head_label

# Run facts no staged table holds, quoted by the prose below.
FACTS = {
    "planned_copies": 3,  # seed copies phase four trains per transformer design (--seed-replicates)
    "choice_date": "13 November",  # the rule that chose the assistant's classifier
    "agent_code_date": "27 November",  # the code of the assistant runs shown
    "context_bytes": "1,024",  # the equal-context ablation of ByT5
    "context_batch_bugs": "8",  # its selected bug-report run, halved from the recipe's batch size
    "context_batch_recipe": "16",
}
TFIDF_KEY = "tfidf/tfidf"
CORPUS_SHORT = {"multi_lang": "Helpdesk", "linux_bugs": "Bugs"}
SECTION_ANCHORS = {
    "0": "0-questions-and-answers", "1": "1-mq1-the-assistant-in-conversation",
    "2": "2-mq2-does-machine-learning-improve-routing", "3": "3-sq1-helpdesk-tickets-type-priority-and-queue",
    "4": "4-sq2-bug-reports-two-routing-levels", "5": "5-sq3-does-linking-the-targets-help",
    "6": "6-mq3-is-byt5-a-viable-alternative", "7": "7-sq4-what-the-models-cost",
    "A": "a-does-cleaning-the-text-matter", "B": "b-which-classes-are-hard",
    "C": "c-how-the-settings-were-chosen-trainable-blocks",
}
THESIS_QUESTIONS = {
    "MQ1": "To what extent does the assistant satisfy the functional requirements of ML-assisted "
           "self-service ticket creation?",
    "MQ2": "To what extent can ML improve support-ticket routing in multilingual and multi-level "
           "support structures?",
    "SQ1": "How does a fine-tuned ByT5 classifier perform on multilingual classification of ticket "
           "type, priority, and queue, compared with fine-tuned mBERT and XLM-R and with TF-IDF?",
    "SQ2": "How do the same classifiers perform on two-level hierarchical classification?",
    "SQ3": "To what extent does conditioning the second-level prediction on the first-level output "
           "improve hierarchical classification, compared with predicting both levels independently?",
    "MQ3": "To what extent do byte-level encoders represent a viable alternative to subword encoders "
           "for multilingual ITSM classification?",
    "SQ4": "What are the trade-offs between the models in training cost, inference latency, and "
           "deployment footprint?",
}
_PAIRED = ("paired bootstrap of the macro-F1 difference ({n_boot:,} rounds), Holm-corrected within corpus and "
           "target, shown at p below {alpha}; McNemar's exact test per replicate for accuracy (Section 5.6)")
# Per section: how it was done and evaluated, in one line, and what it does not show.
METHOD = {
    "1": ("Scripted conversations on helpdesk test tickets, three kinds of customer, reported per customer as "
          "Table 10 does, without tests; the thresholds were shaped on test predictions (Section 5.7).",
          "Real users, live tickets and Italian tickets; the read-out on the cleaned test tickets."),
    "2": ("The answers of SQ1 and SQ2 together: " + _PAIRED + ".",
          "The uninformed baseline, and any effect on routing in a live organisation."),
    "3": ("Every design selected on validation tickets and scored once on the test split, each transformer as "
          "{planned_copies} replicates; " + _PAIRED + ".",
          "The per-language readings are post hoc descriptions with intervals, not thesis tests (Section 7.2)."),
    "4": ("The same designs on the bug reports: product, component, the pair and priority; " + _PAIRED + ".",
          "A design with fewer than {planned_copies} replicates is named under the answer; its verdicts can move."),
    "5": ("Validation runs on the bug reports; Dunnett T3 interval against independent heads, adopted at a gain of "
          "{margin:.2f} with the interval above zero (Table 7).", "Any test-split comparison of the strategies."),
    "6": ("ByT5 minus the better subword encoder per design and target; it meets the margin when the one-sided "
          "lower bound lies above minus {margin:.2f} (Holm), and is viable when one design meets it on every target "
          "of both corpora.",
          "Two of the three bug-report runs at {context_bytes} bytes; the selected one ran at batch size "
          "{context_batch_bugs}, not {context_batch_recipe}, so its context and batch size are confounded (Section 7.5)."),
    "7": ("Single measurements without intervals; training hours compare search budgets, not encoders.",
          "Values marked pending."),
    "A": ("Every phase-four classifier rescored on the uncleaned test text; paired intervals, unadjusted "
          "(Tables F8 and F9).", "Designs not yet scored on uncleaned text."),
    "B": ("Per-class scores and confusion counts on the test split, described, not tested.",
          "Any test per class; classes with fewer than {min_group} tickets in a language are not interpreted."),
    "C": ("Validation runs of the XLM-R specialists at several depths against the kept depth; Dunnett T3, margin "
          "{margin:.2f} (Table A8).", "The other carried settings (Appendix A)."),
}


def _values(source: dict) -> dict:
    return {**FACTS, "n_boot": int(source.get("n_boot", 0)), "alpha": source.get("alpha", ALPHA),
            "margin": float(source.get("margin", MARGIN)), "min_group": MIN_GROUP}


def method_markdown(section: str, source: dict) -> str:
    """The section's one-line method and what it does not show."""
    if section not in METHOD:
        return ""
    how, missing = (text.format(**_values(source)) for text in METHOD[section])
    return f"**Method.** {how} **Not shown.** {missing}"


def copies_markdown(cells: pl.DataFrame) -> str:
    """The seed copies the page read per design and corpus (min over targets)."""
    if cells.is_empty():
        return ""
    n = {(c, f, s): k for c, f, s, k in cells.group_by("corpus", "family", "stage").agg(pl.col("n_copies").min()).iter_rows()}
    lines = ["| Design | " + " | ".join(CORPUS_NAMES.values()) + " |", "|:---|" + ":---:|" * len(CORPUS_NAMES)]
    for family, stage in EXPECTED_DESIGNS:
        name = "TF-IDF pipeline" if family == "tfidf" else _design_words(family, stage)
        lines.append(f"| {name} | " + " | ".join(str(n.get((c, family, stage), "not scored")) for c in CORPUS_NAMES) + " |")
    return "\n".join(lines)


@dataclass(frozen=True)
class Claim:
    """One answer. rows: label, diff, lo, hi, state ('better' / 'worse' / 'none'), optional lower
    (a one-sided bound). tone colours the badge the same way, or 'pending'."""

    tag: str
    question: str
    answer: str
    badge: str
    tone: str
    section: str
    rows: pl.DataFrame = field(default_factory=pl.DataFrame)
    axis_title: str = ""
    band: float | None = None
    line: float | None = None
    compact: bool = False
    note: str = ""
    shares: bool = False
    takeaways: tuple[tuple[str, str], ...] = ()


def _state(shown: bool, diff: float) -> str:
    return ("better" if diff > 0 else "worse") if shown else "none"


def listing(names: list[str]) -> str:
    """'Type', 'Type and Queue', 'Type, Priority and Queue'."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _short_design(key: str) -> str:
    family, stage = design_of_key(key)
    return f"{FAMILY_LABELS.get(family, family)} ({'spec.' if stage == 'uh4' else 'shared'})"


def _design_words(family: str, stage: str) -> str:
    """'XLM-R specialists', 'mBERT shared encoder'."""
    return f"{FAMILY_LABELS.get(family, family)} {'specialists' if stage == 'uh4' else 'shared encoder'}"


def _pct(share: float) -> str:
    """A share as a whole per cent, rounded as the tables round it (two decimals of the share)."""
    return f"{round(float(f'{share:.2f}') * 100)} %"


def _signed(value: float) -> str:
    return f"{value:+.2f}".replace("-", "−")


def coverage_note(cells: pl.DataFrame, corpus: str) -> str:
    """What the corpus's answer still waits on: designs short of their seed copies or not scored."""
    here = cells.filter(pl.col("corpus") == corpus) if not cells.is_empty() else cells
    copies = {} if here.is_empty() else {(f, s): k for f, s, k in here.group_by("family", "stage").agg(pl.col("n_copies").min()).iter_rows()}
    planned = FACTS["planned_copies"]
    short = [f"{_design_words(f, s)} {copies[(f, s)]} of {planned}" for f, s in EXPECTED_DESIGNS
             if f != "tfidf" and (f, s) in copies and copies[(f, s)] < planned]
    missing = [_design_words(f, s) for f, s in EXPECTED_DESIGNS if (f, s) not in copies]
    return " ".join([*([f"Provisional until every replicate is scored: {listing(short)}."] if short else []),
                     *([f"Not scored on the test split: {listing(missing)}."] if missing else [])])


# ----------------------------------------------------------------------------------------------
# The claims
# ----------------------------------------------------------------------------------------------


def baseline_claim(pairs: pl.DataFrame, corpus: str, heads: list[str], cells: pl.DataFrame | None = None) -> Claim | None:
    """Per target: the best-scoring transformer design minus the TF-IDF pipeline (macro F1, Holm)."""
    if pairs.is_empty():
        return None
    here = pairs.filter(pl.col("corpus") == corpus)
    rows = []
    for head in heads:
        best = None
        for r in here.filter(pl.col("head") == head).iter_rows(named=True):
            if TFIDF_KEY not in (r["design_a"], r["design_b"]):
                continue
            flip = r["design_a"] == TFIDF_KEY
            other, mean = (r["design_b"], r["mean_b"]) if flip else (r["design_a"], r["mean_a"])
            if best is None or mean > best[0]:
                d, lo, hi = (-r["diff"], -r["ci_high"], -r["ci_low"]) if flip else (r["diff"], r["ci_low"], r["ci_high"])
                best = (mean, other, d, lo, hi, r["p_holm"] is not None and r["p_holm"] < ALPHA)
        if best is not None:
            _, other, d, lo, hi, shown = best
            rows.append({"label": f"{head_label(head, corpus)} · {_short_design(other)}", "head": head_label(head, corpus),
                         "diff": d, "lo": lo, "hi": hi, "state": _state(shown, d)})
    if not rows:
        return None
    frame = pl.DataFrame(rows)
    by = {s: frame.filter(pl.col("state") == s)["head"].to_list() for s in ("better", "worse", "none")}
    n = frame.height
    if len(by["worse"]) == n:
        answer, badge, tone = f"TF-IDF scores higher than the best transformer on all {n} targets.", "TF-IDF scores higher", "worse"
    elif len(by["better"]) == n:
        answer, badge, tone = (f"The best transformer scores higher than TF-IDF on all {n} targets.",
                               "transformer scores higher", "better")
    elif len(by["none"]) == n:
        answer, badge, tone = "No difference from TF-IDF is shown on any target.", "no difference shown", "none"
    else:
        text = "; ".join(f"{what} on {listing(by[s])}" for s, what in
                         (("better", "a transformer scores higher than TF-IDF"), ("worse", "TF-IDF scores higher"),
                          ("none", "no difference is shown")) if by[s])
        answer, badge, tone = text[0].upper() + text[1:] + ".", "depends on the target", "none"
    note = coverage_note(cells, corpus) if cells is not None and not cells.is_empty() else ""
    corpus_name = CORPUS_NAMES.get(corpus, corpus).lower()
    return Claim(
        tag="SQ1" if corpus == "multi_lang" else "SQ2", question=f"On the {corpus_name}, does a transformer beat TF-IDF?",
        answer=answer, badge=badge, tone=tone, section="3" if corpus == "multi_lang" else "4", rows=frame,
        axis_title="Macro F1, best transformer minus TF-IDF", note=note,
        takeaways=((CORPUS_NAMES.get(corpus, corpus), _baseline_takeaway(frame, corpus_name)),),
    )


def _baseline_takeaway(frame: pl.DataFrame, corpus_name: str) -> str:
    def gaps(state: str) -> str:
        return listing([f"{r['head'].lower()} (by {abs(r['diff']):.2f})" for r in frame.filter(pl.col("state") == state).iter_rows(named=True)])

    worse, better = (frame.filter(pl.col("state") == s) for s in ("worse", "better"))
    none = [h.lower() for h in frame.filter(pl.col("state") == "none")["head"].to_list()]
    parts = []
    if not worse.is_empty():
        parts.append(f"the classical TF-IDF model scores higher than the best transformer on "
                     f"{'every field: ' if worse.height == frame.height else ''}{gaps('worse')}, measured in macro F1")
    if not better.is_empty():
        parts.append(f"a transformer scores higher than the classical TF-IDF model{' only' if none and frame.height > 1 else ''} "
                     f"on the {gaps('better')}, measured in macro F1")
    if none:
        parts.append(f"on {listing(none)} no difference is shown")
    return f"On the {corpus_name}, {'; '.join(parts)}."


def routing_claim(helpdesk: Claim | None, bugs: Claim | None) -> Claim | None:
    """MQ2: the synthesis of SQ1 and SQ2."""
    parts = [(c, name) for c, name in ((helpdesk, "Helpdesk"), (bugs, "Bugs")) if c is not None]
    if not parts:
        return None
    rows = pl.concat([c.rows.with_columns((pl.lit(f"{name} ") + pl.col("label")).alias("label")) for c, name in parts],
                     how="diagonal_relaxed")

    def lower_first(text: str) -> str:
        first = text.split(" ", 1)[0]
        return text[0].lower() + text[1:] if first[1:] == first[1:].lower() else text

    full = {"Helpdesk": CORPUS_NAMES["multi_lang"], "Bugs": CORPUS_NAMES["linux_bugs"]}
    answer = " ".join(f"{full[name]}: {lower_first(c.answer)}" for c, name in parts)
    return Claim(
        tag="MQ2", question="Does a transformer route tickets better than TF-IDF?",
        answer=answer + " The thesis's other comparator, an uninformed baseline, is not on this page. Whether either "
                        "classifier would improve routing in a given organisation needs its own reassignment rate, "
                        "which these corpora do not have.",
        badge="; ".join(f"{name.lower()}: {c.badge}" for c, name in parts), tone="none", section="2", rows=rows,
        axis_title="Macro F1, best transformer minus TF-IDF",
        note=" ".join(f"{full[name]}: {c.note}" for c, name in parts if c.note),
    )


def _mix_design(row: dict, short: bool = False) -> str:
    if row["family"] == "tfidf":
        return "TF-IDF"
    return FAMILY_LABELS.get(row["family"], row["family"]) if short else _design_words(row["family"], row["stage"])


def mix_claim(languages: pl.DataFrame, heads: list[str]) -> Claim | None:
    """The helpdesk designs re-weighted to the language mix supplied at staging time; None when no
    mix rows are staged."""
    if languages.is_empty() or "basis" not in languages.columns:
        return None
    mix = languages.filter((pl.col("basis") == "partner_mix") & (pl.col("group") == MIX_GROUP) & pl.col("accuracy").is_not_null())
    if mix.is_empty():
        return None
    leads, ties, plain = [], [], []
    for head in heads:
        here = mix.filter(pl.col("head") == head).sort("accuracy", descending=True)
        if here.height < 2:
            continue
        first, second = here.row(0, named=True), here.row(1, named=True)
        name = HEAD_NAMES.get(head, head)
        if first["acc_low"] > second["acc_high"]:
            leads.append(f"{_mix_design(first)} scores highest on {name} ({first['accuracy']:.2f} against "
                         f"{second['accuracy']:.2f} for {_mix_design(second)}; the two intervals do not overlap)")
            plain.append(f"{_mix_design(first, True)} scores highest on the {name.lower()} ({_pct(first['accuracy'])} of "
                         f"tickets right, against {_pct(second['accuracy'])} for {_mix_design(second, True)}; the two "
                         "intervals do not overlap)")
        else:
            ties.append(name)
    if not leads and not ties:
        return None
    text = "; ".join([*leads, *([f"on {listing(ties)} the intervals of the two highest designs overlap"] if ties else [])])
    return Claim(
        tag="SQ1", question="How do the designs score on the supplied language mix?",
        answer=f"Re-weighted to the supplied language mix (accuracy, post hoc), {text}.",
        badge="intervals apart on " + listing([lead.split(" on ")[1].split(" (")[0] for lead in leads]) if leads
        else "intervals overlap", tone="none", section="3",
        note="Post hoc illustration on open-corpus tickets, not a forecast and not one of the thesis's tests.",
        takeaways=(("Language mix", "Weighted to the supplied language mix (post hoc, open-corpus tickets), " + "; ".join(
            [*plain, *([f"on {listing([t.lower() for t in ties])} the two highest overlap"] if ties else [])]) + "."),),
    )


def byt5_claim(noninf: pl.DataFrame, margin: float, pairs: pl.DataFrame | None = None) -> Claim | None:
    """ByT5 against the better subword encoder per corpus, target and design at the thesis margin."""
    if noninf.is_empty():
        return None
    frame = pl.DataFrame([{
        "label": f"{CORPUS_SHORT.get(r['corpus'], r['corpus'])} {head_label(r['head'], r['corpus'])} · "
                 f"{'spec.' if r['arch'] == 'independent' else 'shared'}",
        "diff": r["diff"], "lo": r["ci_low"], "hi": r["ci_high"], "lower": r["lower_one_sided"],
        "state": "better" if r["noninferior_holm"] else "none",
    } for r in noninf.sort("corpus", descending=True).iter_rows(named=True)])
    k, n = frame.filter(pl.col("state") == "better").height, frame.height
    lower = _byt5_scores_lower(noninf, pairs)
    lower_text = f" It scores lower in {lower} of the {n} (Holm-corrected p below {ALPHA})." if lower is not None else ""
    viable = [arch for (arch,), g in noninf.group_by(["arch"]) if bool(g["noninferior_holm"].all())]
    if k == 0:
        answer, badge = (f"ByT5 misses the margin against the better subword encoder in all {n} comparisons, so it is "
                         "not viable in this set-up." + lower_text, "misses the margin")
    elif viable:
        names = listing([{"shared": "shared-encoder", "independent": "specialist"}.get(a, a) for a in viable])
        answer, badge = (f"ByT5 meets the margin in {k} of {n} comparisons, and on every target of both corpora in the "
                         f"{names} design, so it is viable." + lower_text, "viable")
    else:
        answer, badge = (f"ByT5 meets the margin in {k} of {n} comparisons, but in neither design on every target of "
                         "both corpora, so it is not viable." + lower_text, f"meets the margin in {k} of {n}")
    return Claim(
        tag="MQ3", question=f"Is ByT5 within {margin:.2f} macro F1 of the better subword encoder?",
        answer=answer, badge=badge, tone="better" if k == n else "none", section="6", rows=frame,
        axis_title="Macro F1, ByT5 minus the better subword encoder", line=-margin,
        note="Dashed line: minus the margin; bold tick: the one-sided 95 % lower bound, which must lie right of it.",
        takeaways=(("Byte-level model", f"ByT5, which reads raw bytes instead of subwords, misses the {margin:.2f} margin "
                    f"against the better subword encoder (mBERT or XLM-R) in {n - k} of {n} comparisons"
                    + (f" and scores lower in {lower} of them." if lower is not None else ".")),),
    )


def _byt5_scores_lower(noninf: pl.DataFrame, pairs: pl.DataFrame | None) -> int | None:
    """How many of the ByT5 comparisons the two-sided paired test shows lower."""
    if pairs is None or pairs.is_empty():
        return None
    count = 0
    for r in noninf.iter_rows(named=True):
        byt5, sub = f"{r['arch']}/byt5", f"{r['arch']}/{r['subword']}"
        here = pairs.filter((pl.col("corpus") == r["corpus"]) & (pl.col("head") == r["head"])
                            & pl.col("design_a").is_in([byt5, sub]) & pl.col("design_b").is_in([byt5, sub]))
        if not here.is_empty():
            p = here.row(0, named=True)
            minus = p["diff"] if p["design_a"] == byt5 else -p["diff"]
            count += int(p["p_holm"] is not None and p["p_holm"] < ALPHA and minus < 0)
    return count


def conditioning_claim(probes: pl.DataFrame, margin: float) -> Claim | None:
    """The conditioning strategies against independent heads (validation), thesis backbones only."""
    c = probes.filter((pl.col("section") == "conditioning") & pl.col("in_thesis")) if not probes.is_empty() else probes
    if c.is_empty():
        return None
    state = {"ADOPT": "better", "WORSE": "worse"}
    frame = pl.DataFrame([{
        "label": f"{FAMILY_LABELS.get(r['family'], r['family'])} · {r['arm'].split(' ')[0]}", "diff": r["diff"],
        "lo": r["ci_lo"], "hi": r["ci_hi"], "state": state.get(r["verdict"], "none"),
        "family": FAMILY_LABELS.get(r["family"], r["family"]), "adopted": r["verdict"] == "ADOPT",
    } for r in c.iter_rows(named=True)])
    adopted = frame.filter(pl.col("adopted"))["label"].to_list()
    if adopted:
        answer, badge, tone = f"Adopted: {listing(adopted)}.", "adopted", "better"
    else:
        answer = (f"On validation runs no strategy was adopted: none gains {margin:.2f} macro F1 with an interval above "
                  f"zero, so independent heads are kept for {listing(list(dict.fromkeys(frame['family'].to_list())))}.")
        badge, tone = "none adopted", "none"
    best = frame.sort("diff", descending=True).row(0, named=True)
    return Claim(
        tag="SQ3", question="Does conditioning the second level on the first help?", answer=answer, badge=badge,
        tone=tone, section="5", rows=frame, axis_title="Validation macro F1, strategy minus independent heads",
        band=margin, note="Validation runs on the bug reports, not the test split.",
        takeaways=(("Linking the levels",
                    f"Feeding the first routing level into the second was adopted for {listing(adopted)}." if adopted else
                    "Feeding the first routing level (product) into the second (component) was not adopted: on validation "
                    f"runs the largest gain over predicting them separately is {_signed(best['diff'])}, short of the "
                    f"{margin:.2f} required, so the simpler separate prediction is kept."),),
    )


def cleaning_claim(raw: pl.DataFrame) -> Claim | None:
    """Every design and target on uncleaned text: macro F1 raw minus cleaned."""
    f1 = raw.filter(pl.col("measure") == "f1") if not raw.is_empty() else raw
    if f1.is_empty():
        return None
    frame = f1.sort("corpus", "family", "stage", "head").with_row_index("label").select(
        pl.col("label").cast(pl.Utf8), pl.col("mean").alias("diff"), pl.col("ci_low").alias("lo"), pl.col("ci_high").alias("hi"),
    ).with_columns(pl.when(pl.col("lo") > 0).then(pl.lit("better")).when(pl.col("hi") < 0).then(pl.lit("worse"))
                   .otherwise(pl.lit("none")).alias("state"))
    n = frame.filter(pl.col("lo").is_not_null() & pl.col("hi").is_not_null()).height
    shifted, without = frame.filter(pl.col("state") != "none").height, frame.height - n
    largest = frame.sort(pl.col("diff").abs(), descending=True)["diff"][0]
    answer = (f"{'None' if shifted == 0 else shifted} of {n} paired intervals of uncleaned minus cleaned macro F1 exclude "
              f"zero (unadjusted); the largest difference is {f'{largest:+.3f}'.replace('-', '−')}."
              + (f" {without} further rows rest on one copy and have no interval." if without else ""))
    return Claim(
        tag="Robustness", question="Do the classifiers depend on the cleaning step?", answer=answer,
        badge="no interval excludes zero" if shifted == 0 else f"{shifted} of {n} exclude zero", tone="none", section="A",
        rows=frame, axis_title="Macro F1: uncleaned minus cleaned", compact=True,
        note="One line per design and target, both corpora; intervals unadjusted.",
    )


def _pooled(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(pl.col("variant") == "all") if not frame.is_empty() and "variant" in frame.columns else pl.DataFrame()


def _median_turns(turns: pl.DataFrame, level: str, asked: bool) -> int | None:
    rows = turns.filter((pl.col("level") == level) & (pl.col("asked") == asked)).sort("turns")
    if rows.is_empty():
        return None
    return int(rows["turns"][int((rows["n"].cum_sum() >= rows["n"].sum() / 2).arg_max())])


def assistant_facts(outcomes: pl.DataFrame, labels: pl.DataFrame | None = None, coverage: pl.DataFrame | None = None,
                    turns: pl.DataFrame | None = None) -> dict:
    """The assistant's numbers, pooled over the ways of releasing the text; empty when not staged."""
    o = _pooled(outcomes)
    if o.is_empty():
        return {}
    by = {r["level"]: r for r in o.iter_rows(named=True)}
    one_way = outcomes.filter(pl.col("variant") != "all")
    facts: dict = {
        "levels": [lv for lv in KPI_LEVELS if lv in by], "per_level": int(o["n"].max()),
        "scenarios": int(one_way["n"].max()) if not one_way.is_empty() else None,
        "ways": len(set(one_way["variant"].to_list())),
        "completion": {lv: (r["completed_unasked"] + r["completed_asked"]) / r["n"] for lv, r in by.items()},
        "unasked": {lv: r["completed_unasked"] for lv, r in by.items()},
        "every_ticket_filed": "manual" in o.columns and all(
            r["completed_unasked"] + r["completed_asked"] + r["manual"] == r["n"] for r in by.values()),
    }
    lab = _pooled(labels) if labels is not None else pl.DataFrame()
    if not lab.is_empty():
        facts["all_right"] = {r["level"]: r["accuracy"] for r in lab.filter(pl.col("head") == "all").iter_rows(named=True)}
        facts["precision"] = {(r["level"], r["head"]): r["macro_precision"] for r in lab.filter(pl.col("head") != "all").iter_rows(named=True)}
    cov = _pooled(coverage) if coverage is not None else pl.DataFrame()
    if not cov.is_empty():
        facts["missed"] = {r["head"]: (r["asked"] - r["confirmed"], r["asked"]) for r in cov.filter(pl.col("level") == KPI_LEVELS[0]).iter_rows(named=True)}
    t = _pooled(turns) if turns is not None else pl.DataFrame()
    if not t.is_empty():
        facts["median_turns"] = {asked: _median_turns(t, KPI_LEVELS[0], asked) for asked in (False, True)}
    return facts


def assistant_claim(outcomes: pl.DataFrame, coverage: pl.DataFrame | None = None) -> Claim | None:
    """Share of conversations the assistant completed per level of what the customer knows."""
    facts = assistant_facts(outcomes, coverage=coverage)
    if not facts:
        return None
    share = facts["completion"]
    frame = pl.DataFrame([{"label": LEVEL_SHORT[lv], "diff": share[lv], "lo": share[lv], "hi": share[lv], "state": "none"}
                          for lv in facts["levels"]])
    first, last = KPI_LEVELS[0], KPI_LEVELS[-1]
    answer = (f"It completed {_pct(share[first])} of the conversations when the customer knew every answer and "
              f"{_pct(share[last])} when the customer knew nothing.") if first in share and last in share else ""
    takeaways = []
    if first in share and last in share and "partial" in share:
        takeaways.append(("Assistant", f"The assistant finished the ticket on its own in {_pct(share[first])} of conversations "
                          f"when the customer knew every answer, {_pct(share['partial'])} when it knew only type and priority, "
                          f"and {_pct(share[last])} when it knew nothing" + ("; every other conversation still ended in a "
                          "ticket the customer submitted." if facts["every_ticket_filed"] else ".")))
    if "queue" in facts.get("missed", {}):
        missed, asked = facts["missed"]["queue"]
        takeaways.append(("Hard field", f"The queue is the field the assistant most often cannot settle: in {missed} of "
                          f"{asked} queue questions ({_pct(missed / asked)}) none of the three offered options was right, "
                          "so even a customer who knew the answer could not confirm it."))
    return Claim(tag="MQ1", question="How often does the assistant complete a ticket?", answer=answer,
                 badge="depends on the customer", tone="none", section="1", rows=frame,
                 axis_title="Share of conversations completed", shares=True,
                 note="Scripted customers on the helpdesk test scenarios.", takeaways=tuple(takeaways))


def depth_claim(probes: pl.DataFrame) -> Claim | None:
    """The XLM-R specialists' depth contrasts against the kept number of trainable blocks."""
    p = probes.filter(pl.col("section") == "depth") if not probes.is_empty() else probes
    if p.is_empty():
        return None
    kept = p["reference_value"][0]
    state = {"ADOPT": "better", "WORSE": "worse"}
    frame = pl.DataFrame([{"label": f"{HEAD_NAMES.get(r['head'], r['head'])} · {r['arm']}", "diff": r["diff"],
                           "lo": r["ci_lo"], "hi": r["ci_hi"], "state": state.get(r["verdict"], "none"),
                           "fewer": int(r["arm"]) < int(kept)} for r in p.iter_rows(named=True)])
    fewer = frame.filter(pl.col("fewer"))
    worse, better = fewer.filter(pl.col("state") == "worse").height, frame.filter(pl.col("state") == "better").height
    return Claim(
        tag="Settings", question=f"Why {kept} trainable blocks for the XLM-R specialists?",
        answer=(f"On validation runs, fewer than {kept} blocks scores lower in {worse} of {fewer.height} contrasts; "
                f"{'no depth scores' if better == 0 else f'{better} depths score'} higher than {kept}."),
        badge=f"{kept} blocks kept", tone="none", section="C", rows=frame,
        axis_title=f"Validation macro F1, depth minus {kept} blocks", band=MARGIN, note="Validation runs on the helpdesk tickets.",
    )


COST_MEASURES = {"training_a100_h": "Training (A100 h; TF-IDF: CPU h)", "memory_gb": "Memory (GB)",
                 "latency_1_p50_ms": "Latency 1 (ms)", "latency_1_p95_ms": None, "latency_32_p50_ms": "Latency 32 (ms)",
                 "latency_32_p95_ms": None, "params_m": "Param. (M)", "file_mb": "File (MB)"}
NOT_APPLICABLE = {("tfidf", "training_a100_h"), ("tfidf", "memory_gb")}
PENDING = "pending"


def cost_claim(cost: pl.DataFrame | None = None) -> Claim:
    """SQ4: the cost table's reading, or pending until it is staged."""
    if cost is None or cost.is_empty():
        return Claim(tag="SQ4", question="What do the models cost to train and to run?",
                     answer="Pending: the cost table is filled once both halves of the GPU benchmark have run.",
                     badge="pending", tone="pending", section="7")
    open_cells = sum(1 for r in cost.iter_rows(named=True) for c in COST_MEASURES
                     if r.get(c) is None and (r["family"], c) not in NOT_APPLICABLE)
    answer, takeaways = _cost_answer(cost, open_cells)
    return Claim(tag="SQ4", question="What do the models cost to train and to run?", answer=answer,
                 badge="measured" if open_cells == 0 else f"{open_cells} values pending",
                 tone="none" if open_cells == 0 else "pending", section="7", takeaways=takeaways)


def _duration(ms: float) -> str:
    return f"{ms:.0f} milliseconds" if ms < 1000 else f"{ms / 1000:.1f} seconds"


def _cost_answer(cost: pl.DataFrame, open_cells: int) -> tuple[str, tuple[tuple[str, str], ...]]:
    """The design cheapest to run, the shared encoders' tuning hours and what is pending."""
    corpus = "multi_lang" if "multi_lang" in set(cost["corpus"].to_list()) else cost["corpus"][0]
    here = cost.filter(pl.col("corpus") == corpus)
    corpus_name = {"multi_lang": "helpdesk", "linux_bugs": "bug-report"}.get(corpus, corpus)
    timed = here.filter(pl.col("latency_1_p50_ms").is_not_null()) if "latency_1_p50_ms" in here.columns else here.clear()
    devices = timed["latency_device"].drop_nulls() if "latency_device" in timed.columns else pl.Series([], dtype=pl.Utf8)
    on = " on a processor" if not devices.is_empty() and devices[0] == "cpu" else ""
    parts, takeaways = [], ()
    if timed.height >= 2:
        fastest = timed.sort("latency_1_p50_ms").row(0, named=True)
        others = timed.filter(~((pl.col("family") == fastest["family"]) & (pl.col("stage") == fastest["stage"])))
        lo, hi, base = float(others["latency_1_p50_ms"].min()), float(others["latency_1_p50_ms"].max()), fastest["latency_1_p50_ms"]
        parts.append(f"On the {corpus_name} tickets, {_mix_design(fastest)} is the cheapest to run: {_duration(base)} per "
                     f"ticket{on}, against {_duration(lo)} to {_duration(hi)} for the other designs ({lo / base:.0f} to "
                     f"{hi / base:,.0f} times as long).")
        shared = timed.filter(pl.col("stage") == "sh4")
        subword = shared.filter(pl.col("family").is_in(["mbert", "xlmr"])).sort("latency_1_p50_ms")
        byte = shared.filter(pl.col("family") == "byt5")
        if fastest["family"] == "tfidf" and not subword.is_empty() and not byte.is_empty():
            sub = subword.row(0, named=True)
            takeaways = (("Cost", f"{'On a processor, the' if on else 'The'} classical TF-IDF model classifies one "
                          f"{corpus_name} ticket in about {_duration(base)}, {FAMILY_LABELS.get(sub['family'], sub['family'])} in "
                          f"about {_duration(sub['latency_1_p50_ms'])} and the byte-level ByT5 in about "
                          f"{_duration(byte['latency_1_p50_ms'][0])}."),)
    tuned = (here.filter((pl.col("stage") == "sh4") & pl.col("training_a100_h").is_not_null()).sort("training_a100_h")
             if "training_a100_h" in here.columns else here.clear())
    if tuned.height >= 2:
        low, high = tuned.row(0, named=True), tuned.row(-1, named=True)
        parts.append(f"Of the shared transformer encoders, {FAMILY_LABELS.get(low['family'], low['family'])} took the fewest GPU "
                     f"hours to tune ({low['training_a100_h']:.0f} A100-equivalent hours) and "
                     f"{FAMILY_LABELS.get(high['family'], high['family'])} the most ({high['training_a100_h']:.0f}"
                     f"{' plus home-GPU hours' if high.get('training_home_h') else ''}); TF-IDF tunes on a processor, in "
                     "hours of another kind.")
    if open_cells:
        parts.append(f"{open_cells} values of the cost tables (both corpora) are still pending.")
    return " ".join(parts) or "Training time, peak memory, latency and footprint per design are in the table below.", takeaways


def all_claims(pairs, noninf, probes, raw, outcomes, heads_by_corpus: dict[str, tuple[str, ...]], margin: float,
               cells: pl.DataFrame | None = None, cost: pl.DataFrame | None = None,
               languages: pl.DataFrame | None = None, coverage: pl.DataFrame | None = None) -> list[Claim]:
    """The claims in the page's order of the questions; one whose table is not staged is left out."""
    helpdesk = baseline_claim(pairs, "multi_lang", list(heads_by_corpus["multi_lang"]), cells)
    bugs = baseline_claim(pairs, "linux_bugs", list(heads_by_corpus["linux_bugs"]), cells)
    claims = [assistant_claim(outcomes, coverage), routing_claim(helpdesk, bugs), helpdesk,
              mix_claim(languages, list(heads_by_corpus["multi_lang"])) if languages is not None else None, bugs,
              conditioning_claim(probes, margin), byt5_claim(noninf, margin, pairs), cost_claim(cost),
              cleaning_claim(raw), depth_claim(probes)]
    return [c for c in claims if c is not None]


def claim_for(claims: list[Claim], section: str) -> Claim | None:
    return next((c for c in claims if c.section == section), None)


# ----------------------------------------------------------------------------------------------
# Readings and tables
# ----------------------------------------------------------------------------------------------


def assistant_results(facts: dict) -> list[str]:
    """'What came out': one line per finding, each with its number."""
    if not facts:
        return []
    c, levels = facts["completion"], facts["levels"]
    names = {"knows": "knew every answer", "partial": "knew only type and priority", "none": "knew nothing"}
    lines = ["**Completion (KPI 1).** The assistant finished the ticket on its own in " + listing(
        [f"{_pct(c[lv])}{' of conversations when the customer' if i == 0 else ' when it'} {names[lv]}" for i, lv in enumerate(levels)])
        + "." + (" The rest ended with the customer submitting the ticket as it stood, so no ticket was lost."
                 if facts["every_ticket_filed"] else "")
        + (f" The same {facts['unasked'][levels[0]]} of {facts['per_level']} conversations needed no question at every level."
           if len(set(facts["unasked"].values())) == 1 else "")]
    if "all_right" in facts:
        p = facts["precision"]
        lines.append("**Label quality (KPI 3).** All three labels were right on "
                     + listing([_pct(facts["all_right"][lv]) for lv in levels if lv in facts["all_right"]])
                     + " of the tickets at those three levels. With a customer who knows every answer, macro precision is "
                     + listing([f"{p[(levels[0], h)]:.2f} for {'the queue' if h == 'queue' else HEAD_NAMES[h].lower()}"
                                for h in ("type", "priority", "queue") if (levels[0], h) in p]) + ".")
    if "median_turns" in facts and None not in facts["median_turns"].values():
        m = facts["median_turns"]
        lines.append(f"**Conversation length (KPI 2).** A completed conversation took a median of {m[False]} "
                     f"turn{'s' if m[False] != 1 else ''} without a question and {m[True]} turns with one (customer who "
                     "knows every answer).")
    if "queue" in facts.get("missed", {}):
        miss = facts["missed"]
        others = [f"{miss[h][0]} of {miss[h][1]} for {HEAD_NAMES[h].lower()}" for h in ("type", "priority") if h in miss]
        lines.append(f"**Why the queue is the bottleneck.** In {miss['queue'][0]} of {miss['queue'][1]} queue questions "
                     f"({_pct(miss['queue'][0] / miss['queue'][1])}) none of the three offered options was the right queue, "
                     "so even a customer who knew the answer could not confirm it" + (f"; against {listing(others)}." if others else "."))
    lines.append("**Read as an upper bound.** The customer who knows every answer is a best case, and the thresholds and "
                 "the question policy were developed on test-split predictions, so these figures are optimistic.")
    return lines


def assistant_setup(source: dict, backends: pl.DataFrame) -> str:
    """Which classifier the charts show and which other classifiers ran on the same scenarios."""
    run = str(source.get("kpi_run", "")).split("/")
    shown = FAMILY_LABELS.get(run[1], run[1]) if len(run) > 2 else "one classifier"
    present = list(dict.fromkeys(backends["backend"].to_list())) if not backends.is_empty() else []
    others = [FAMILY_LABELS.get(b, b) + ("" if b in BACKEND_CHOICE else " (descriptive)")
              for b in BACKEND_ORDER if b in present and b != (run[1] if len(run) > 2 else "")]
    return (f"The charts show the run with {shown} as the assistant's classifier (code of {FACTS['agent_code_date']}), "
            f"the one Table 10 reports" + (f"; {listing(others)} ran on the same scenarios (table above)" if others else "")
            + f". {shown} stayed by the rule of {FACTS['choice_date']}, decided on held-out training tickets (Appendix E).")


BACKEND_ORDER = ("xlmr", "mbert", "tfidf", "byt5")
# The classifiers the rule chose between; any other row (ByT5) is descriptive only.
BACKEND_CHOICE = ("xlmr", "mbert", "tfidf")


def backends_markdown(backends: pl.DataFrame) -> str:
    """Appendix E's outcomes per classifier and kind of customer on the same scenarios."""
    if backends.is_empty():
        return ""
    names = {"knows": "every answer", "partial": "type and priority", "none": "nothing"}
    triple = lambda r, k: " / ".join(f"{r[f'{k}_{h}']:.2f}" for h in ("type", "priority", "queue"))  # noqa: E731
    lines = ["| Classifier | Customer knows | Completed | Manual | Precision type / priority / queue | "
             "Accuracy type / priority / queue | All correct | Thresholds type / priority / queue, margin |",
             "|:---|:---|---:|---:|:---:|:---:|---:|:---:|"]
    present = list(dict.fromkeys(backends["backend"].to_list()))
    for backend in [b for b in BACKEND_ORDER if b in present] + [b for b in present if b not in BACKEND_ORDER]:
        for level in KPI_LEVELS:
            here = backends.filter((pl.col("backend") == backend) & (pl.col("level") == level))
            if here.is_empty():
                continue
            r = here.row(0, named=True)
            thresholds = f"{triple(r, 'threshold')}, {r['threshold_margin_threshold']:.2f}" if r.get("threshold_type") is not None else ""
            label = FAMILY_LABELS.get(backend, backend) + ("" if backend in BACKEND_CHOICE else " (descriptive)")
            lines.append(f"| {label} | {names.get(level, level)} | {r['completed']:.2f} | "
                         f"{r['manual']:.2f} | {triple(r, 'precision')} | {triple(r, 'accuracy')} | {r['all_correct']:.2f} | {thresholds} |")
    return "\n".join(lines)


def coverage_reading(coverage: pl.DataFrame, variant: str) -> str:
    """How many queue questions offered three options without the correct one."""
    q = coverage.filter((pl.col("level") == KPI_LEVELS[0]) & (pl.col("variant") == variant) & (pl.col("head") == "queue"))
    if q.is_empty():
        return ""
    r = q.row(0, named=True)
    return (f"For the queue, {r['asked'] - r['confirmed']} of {r['asked']} questions offered three options without the "
            "correct one (vermillion), so no answer could settle them. This is what Table 10 calls option coverage.")


def thresholds_decision(t: dict) -> str:
    """The thesis decision on the thresholds, from the staged re-derivation."""
    k, ka, c = t["knees"], t["knees_accuracy"], t["clear_shares"]
    acc = "".join(f"; on accuracy the {h} bends at {ka[h]:.2f}" for h in k if ka[h] != k[h])
    return ("**Thesis decision (fixed, not moved by the sliders).** Re-deriving the thresholds on these tickets found "
            "no lower threshold that kept the precision and accuracy of the ones in use, so they were kept. The precision "
            f"curves bend at higher thresholds (knees {listing([f'{k[h]:.2f} for {h}' for h in k])}{acc}): there only "
            f"{min(c['knees on macro precision'], c['knees on accuracy']):.2f} to "
            f"{max(c['knees on macro precision'], c['knees on accuracy']):.2f} of the tickets clear every check at the "
            f"first classification, against {c['in use']:.2f} at the thresholds in use.")


def conditioning_reading(frame: pl.DataFrame) -> str:
    """Per backbone, each strategy's verdict against independent heads."""
    if frame.is_empty():
        return ""
    words = {"ADOPT": "adopted", "WORSE": "worse", "EQUIVALENT": "equivalent within the margin",
             "NOT_SHOWN": "not shown (the interval reaches past zero)", "MIXED": "not comparable"}
    parts = [f"{FAMILY_LABELS.get(f, f)}: " + listing([f"{r['arm']} {words.get(r['code'], r['code'])}"
                                                      for r in g.iter_rows(named=True)])
             for (f,), g in frame.group_by(["family"], maintain_order=True)]
    adopted = frame.filter(pl.col("code") == "ADOPT").height
    return ("No strategy is adopted for any backbone, so independent heads are carried. " if not adopted else "") + "; ".join(parts) + "."


def depth_reading(means: pl.DataFrame) -> str:
    """Per target, the depths that score lower than the kept one and those not resolved."""
    if means.is_empty():
        return ""
    kept = means.filter(pl.col("kept"))["blocks"][0]
    parts = []
    for head in ("type", "priority", "queue"):
        m = means.filter((pl.col("head") == head) & ~pl.col("kept")).sort("blocks")
        lower = m.filter(pl.col("verdict") == "WORSE")["blocks"].to_list()
        open_ = m.filter(pl.col("verdict") == "NOT_SHOWN")
        text = f"{HEAD_NAMES[head]}: " + (f"{listing(lower)} blocks score lower" if lower else "no depth scores lower")
        if not open_.is_empty():
            widest = max(max(abs(r["ci_lo"]), abs(r["ci_hi"])) for r in open_.iter_rows(named=True))
            text += (f"; at {listing(open_['blocks'].to_list())} no difference is shown (intervals up to ±{widest:.2f}, about "
                     f"{int(open_['n_needed'].max())} runs per side would resolve {MARGIN:.2f})")
        parts.append(text)
    return "; ".join(parts) + f". {kept} blocks are kept as the cheapest depth no deeper one is shown to beat."


def context_reading(noninf: pl.DataFrame) -> str:
    """ByT5 at the longer context against the margin, per corpus, and whether that makes it viable."""
    if noninf.is_empty():
        return ""
    per = {c: (int(g["noninferior_holm"].sum()), g.height) for (c,), g in noninf.group_by(["corpus"])}
    viable = all(k == n for k, n in per.values()) and len(per) == len(CORPUS_NAMES)
    return (f"By the rule, ByT5 at {FACTS['context_bytes']} bytes is {'viable' if viable else 'not viable either'}: it "
            "meets the margin on " + listing([f"{k} of {n} targets of the {CORPUS_NAMES[c].lower()}" for c, (k, n) in sorted(per.items())]) + ".")


def _diff3(v: float) -> str:
    text = f"{v:+.3f}"
    return "0.000" if text in ("+0.000", "-0.000") else text.replace("-", "−")


def _p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def shared_tfidf_table(shared_pairs: pl.DataFrame, corpus: str) -> str:
    """The shared-vectorizer variants against the pipeline per target and each other."""
    rows = shared_pairs.filter(pl.col("corpus") == corpus) if not shared_pairs.is_empty() else shared_pairs
    if rows.is_empty():
        return ""
    names = {"tf4 (per target)": "pipeline per target"}
    lines = ["| Target | A | B | Macro F1, A − B [95 %] | p (Holm) | Accuracy, A − B | McNemar p (Holm) |",
             "|:---|:---|:---|:---:|:---:|:---:|:---:|"]
    for r in rows.iter_rows(named=True):
        bold = "**" if r["p_boot_holm"] < ALPHA else ""
        lines.append(f"| {head_label(r['head'], corpus)} | {names.get(r['design_a'], r['design_a'])} | "
                     f"{names.get(r['design_b'], r['design_b'])} | {bold}{_diff3(r['f1_diff'])}{bold} [{_diff3(r['ci_low'])}, "
                     f"{_diff3(r['ci_high'])}] | {_p_text(r['p_boot_holm'])} | {_diff3(r['acc_diff'])} | {_p_text(r['p_mcnemar_holm'])} |")
    return "\n".join(lines)


def context_markdown(pairs: pl.DataFrame, noninf: pl.DataFrame, corpus: str) -> str:
    """ByT5 at the longer context against ByT5 at its recipe length and against the better subword encoder."""
    p = pairs.filter(pl.col("corpus") == corpus) if not pairs.is_empty() else pairs
    if p.is_empty():
        return ""
    sub = {r["head"]: r for r in noninf.filter(pl.col("corpus") == corpus).iter_rows(named=True)} if not noninf.is_empty() else {}
    long = FACTS["context_bytes"]
    lines = [f"| Target | {long} bytes | Recipe length | {long} − recipe [95 %] | Better subword | {long} − subword [95 %] "
             "| One-sided lower bound | Meets the margin |", "|:---|---:|---:|:---:|:---|:---:|---:|:---:|"]
    sign = lambda v: f"{v:+.3f}".replace("-", "−")  # noqa: E731
    for r in p.iter_rows(named=True):
        s = sub.get(r["head"])
        tail = (f"| {FAMILY_LABELS.get(s['subword'], s['subword'])} | {sign(s['diff'])} [{sign(s['ci_low'])}, {sign(s['ci_high'])}] "
                f"| {sign(s['lower_one_sided'])} | {'yes' if s['noninferior_holm'] else 'no'} |") if s else "| | | | |"
        lines.append(f"| {head_label(r['head'], corpus)} | {r['mean_a']:.3f} | {r['mean_b']:.3f} "
                     f"| {sign(r['diff'])} [{sign(r['ci_low'])}, {sign(r['ci_high'])}] {tail}")
    return "\n".join(lines)


def _cost_value(v, digits: int) -> str:
    return PENDING if v is None else f"{v:,.{digits}f}"


def cost_markdown(cost: pl.DataFrame, corpus: str) -> str:
    """Section 7's table for one corpus in the thesis's layout and design order."""
    here = cost.filter(pl.col("corpus") == corpus) if not cost.is_empty() else cost
    if here.is_empty():
        return ""
    by_design = {(r["family"], r["stage"]): r for r in here.iter_rows(named=True)}
    heads = [label for label in COST_MEASURES.values() if label]
    lines = ["| Classifier | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(heads)]
    for family, stage in EXPECTED_DESIGNS:
        r = by_design.get((family, stage))
        if r is None:
            continue
        get = r.get
        name = "TF-IDF" if family == "tfidf" else f"{'Specialists' if stage == 'uh4' else 'Shared encoder'}, {FAMILY_LABELS.get(family, family)}"
        latency = [f"{_cost_value(get(f'latency_{n}_p50_ms'), 1)} / {_cost_value(get(f'latency_{n}_p95_ms'), 1)}"
                   if get(f"latency_{n}_p50_ms") is not None else PENDING for n in (1, 32)]
        gpu = ["CPU" if (family, key) in NOT_APPLICABLE else _cost_value(get(key), 1) for key in ("training_a100_h", "memory_gb")]
        if family != "tfidf" and get("training_a100_h") is not None and get("training_home_h"):
            gpu[0] = f"{get('training_a100_h'):,.1f} + {get('training_home_h'):,.1f} h home GPU"
        elif family != "tfidf" and get("training_a100_h") is None and (get("n_unconverted") or 0) > 0:
            gpu[0] = f"{PENDING} ({get('n_unconverted')} runs of unknown device)"
        if family == "tfidf" and get("training_cpu_h") is not None:
            gpu[0] = f"{get('training_cpu_h'):,.0f} CPU h (estimated)"
        elif family == "tfidf" and get("training_cpu_logged_h") is not None:
            gpu[0] = f"at least {get('training_cpu_logged_h'):,.0f} CPU h (total not resolvable)"
        if family == "tfidf" and get("training_source_date") and gpu[0] != "CPU":
            gpu[0] += f", records of {get('training_source_date')}"
        lines.append(f"| {name} | " + " | ".join([*gpu, *latency, _cost_value(get("params_m"), 0), _cost_value(get("file_mb"), 0)]) + " |")
    return "\n".join(lines)


def ratio_text(ratios: pl.DataFrame) -> str:
    """The measured speed gap between the two GPUs on the same training step."""
    if ratios.is_empty():
        return ""
    parts = [" and ".join(f"{r['ratio']:.1f}× at {r['home_precision']}" for r in
                          ratios.filter(pl.col("family") == f).sort("home_precision", descending=True).iter_rows(named=True))
             + f" for {FAMILY_LABELS.get(f, f)}" for f in dict.fromkeys(ratios["family"].to_list())]
    return f"Measured on the same training step, the home GPU needs {listing(parts)} the time the A100 needs."


def language_f1_reading(languages: pl.DataFrame, corpus: str, head: str) -> str:
    """Per detected language, the design with the highest macro F1 and whether its interval clears the next."""
    if languages.is_empty() or "f1_low" not in languages.columns:
        return ""
    rows = with_design(languages.filter((pl.col("corpus") == corpus) & (pl.col("head") == head) & (pl.col("basis") == "detected")
                                        & pl.col("f1").is_not_null() & pl.col("f1_low").is_not_null()))
    parts = []
    for group in ("de", "fr", "en", "es", "pt"):
        here = rows.filter(pl.col("group") == group).sort("f1", descending=True)
        if here.height < 2:
            continue
        a, b = here.row(0, named=True), here.row(1, named=True)
        parts.append(f"{LANGUAGE_NAMES[group]} ({int(a['n'])} tickets): {a['design']} {cf.num(a['f1'])} "
                     f"[{cf.num(a['f1_low'])}, {cf.num(a['f1_high'])}], next {b['design']} {cf.num(b['f1'])} "
                     f"({'intervals apart' if a['f1_low'] > b['f1_high'] else 'intervals overlap'})")
    return (f"Highest macro F1 per language for {HEAD_NAMES.get(head, head).lower()}: " + "; ".join(parts)
            + ". The thesis's per-language test is the paired comparison of Section 7.2.") if parts else ""


def error_reading(per_class: pl.DataFrame, confusion: pl.DataFrame, corpus: str, heads: list[str], design: str) -> list[str]:
    """Per target: the classes with F1 0, and the share of the other classes' tickets pulled into the largest."""
    lines = []
    for head in heads:
        pc = with_design(per_class.filter((pl.col("corpus") == corpus) & (pl.col("head") == head))).filter(pl.col("design") == design)
        if pc.is_empty():
            continue
        zero = pc.filter(pl.col("f1") == 0).sort("support", descending=True)
        line = f"**{head_label(head, corpus)}**: {zero.height} of {pc.height} classes score F1 0"
        if zero.height:
            shown = ", ".join(c.replace("[CONCAT]", " / ") for c in zero["class"].head(3).to_list())
            line += f" ({shown}{', ...' if zero.height > 3 else ''}), {int(zero['support'].sum()):,} test tickets in all"
        cm = with_design(confusion.filter((pl.col("corpus") == corpus) & (pl.col("head") == head))).filter(pl.col("design") == design) \
            if not confusion.is_empty() else confusion
        if not cm.is_empty():
            largest = pc.sort("support", descending=True)["class"][0]
            others = cm.filter(pl.col("true") != largest)
            into, total = others.filter(pl.col("pred") == largest)["count"].sum(), others["count"].sum()
            if total:
                worst = others.group_by("true").agg((pl.col("count").filter(pl.col("pred") == largest).sum()
                                                     / pl.col("count").sum()).alias("share")).sort("share", descending=True).head(2)
                named = ", ".join(f"{t} {s * 100:.0f} %" for t, s in worst.iter_rows())
                line += f"; {into / total * 100:.0f} % of the other classes' tickets are predicted as the largest class, {largest} (most: {named})"
        lines.append(line + ".")
    return lines


def class_language_reading(per_class_language: pl.DataFrame, corpus: str, head: str, design: str, basis: str = "detected") -> str:
    """English against German, over the classes with enough tickets in both: how many score lower in German."""
    if per_class_language.is_empty():
        return ""
    rows = with_design(per_class_language.filter((pl.col("corpus") == corpus) & (pl.col("head") == head)
                                                 & (pl.col("basis") == basis))).filter(pl.col("design") == design)
    wide = rows.filter(pl.col("language").is_in(["en", "de"]) & (pl.col("support") >= MIN_GROUP)).pivot(
        on="language", index="class", values="f1") if not rows.is_empty() else rows
    if "en" not in wide.columns or "de" not in wide.columns:
        return ""
    both = wide.drop_nulls(["en", "de"]).with_columns((pl.col("de") - pl.col("en")).alias("gap"))
    if both.is_empty():
        return ""
    widest = both.sort(pl.col("gap").abs(), descending=True).row(0, named=True)
    return (f"Of the {both.height} classes with at least {MIN_GROUP} test tickets in both English and German, "
            f"{both.filter(pl.col('gap') < 0).height} score lower in German. The largest gap is "
            f"{widest['class'].replace('[CONCAT]', ' / ')}: F1 {cf.num(widest['de'])} in German against "
            f"{cf.num(widest['en'])} in English. Described, not tested.")


def default_design(cells: pl.DataFrame, corpus: str, designs: list[str]) -> str | None:
    """Of `designs`, the one with the highest macro F1 averaged over the corpus's targets."""
    ranked = with_design(cells.filter((pl.col("corpus") == corpus) & (pl.col("measure") == "f1"))).filter(
        pl.col("design").is_in(designs)).group_by("design").agg(pl.col("mean").mean()).sort("mean", descending=True)
    return ranked["design"][0] if not ranked.is_empty() else (designs[0] if designs else None)


def mix_description(languages: pl.DataFrame, corpus: str) -> tuple[str, str]:
    """(the staged language mix in words, the covered languages joined for a title); empty without mix rows."""
    rows = languages.filter(pl.col("corpus") == corpus) if not languages.is_empty() and "partner_share" in languages.columns else pl.DataFrame()
    if rows.is_empty() or rows.filter(pl.col("group") == MIX_GROUP).is_empty():
        return "", ""
    covered = rows.filter((pl.col("basis") == "detected") & pl.col("partner_share").is_not_null() & pl.col("accuracy").is_not_null()
                          & pl.col("group").is_in(list(LANGUAGES))).group_by("group").agg(pl.col("partner_share").first()).sort(
        "partner_share", descending=True)
    shares = list(covered.iter_rows())
    missing = 1.0 - sum(s for _, s in shares)
    text = "The language mix supplied at staging time weights " + listing([f"{LANGUAGE_NAMES[g]} {s * 100:.0f} %" for g, s in shares])
    if missing > 0.005:
        text += f"; {missing * 100:.0f} % falls on languages the test split lacks, so the weights are renormalised"
    return text + ".", " / ".join(LANGUAGE_NAMES[g] for g, _ in shares)


# ----------------------------------------------------------------------------------------------
# The answer card, the takeaways and the table of section 0
# ----------------------------------------------------------------------------------------------


def _tone_colour(tone: str, dark: bool) -> str:
    return {"better": cf.BETTER_TEXT[dark], "worse": cf.WORSE, "pending": cf.DIM}.get(tone, palette(dark).axis_label)


def mini_chart(claim: Claim, dark: bool = False):
    """The card's chart: the deciding intervals (or shares as bars from zero); None without rows."""
    frame = claim.rows
    if frame.is_empty():
        return None
    order = frame["label"].to_list()
    colour = pl.col("state").replace_strict({"better": cf.BETTER_TEXT[dark], "worse": cf.WORSE,
                                             "none": palette(dark).axis_label}).alias("colour")
    if claim.shares:
        bars = frame.select(pl.col("label").alias("row"), pl.col("diff").alias("value"), colour,
                            pl.col("diff").map_elements(cf.num, return_dtype=pl.Utf8).alias("text"))
        panel = cf.bar_panel(bars, order=order, x_title=claim.axis_title, dark=dark, width=110, step=18)
    else:
        rows = frame.select(pl.col("label").alias("row"), pl.col("diff").alias("mean"), "lo", "hi", colour,
                            *(["lower"] if "lower" in frame.columns else []))
        bounds = [v for v in [*rows["lo"], *rows["hi"], *rows["mean"], 0.0, *([-claim.band, claim.band] if claim.band else []),
                              *([claim.line] if claim.line is not None else [])] if v is not None]
        pad = (max(bounds) - min(bounds)) * 0.08 or 0.005
        panel = cf.interval_panel(
            rows, order=order, domain=(min(bounds) - pad, max(bounds) + pad), x_title=claim.axis_title, dark=dark,
            bound="lower" if "lower" in rows.columns else None, signed=True, value_column=False, y_labels=not claim.compact,
            width=240 if claim.compact else 110, step=6 if claim.compact else 18,
            zone=(-claim.band, claim.band, palette(dark).axis_label) if claim.band else None,
            rules=[{"x": 0.0, "width": 1}, *([{"x": claim.line, "dash": [4, 3], "colour": palette(dark).ink}] if claim.line is not None else [])])
    return cf.grid([panel.properties(usermeta={"embedOptions": {"actions": False}})], dark)


def _badge(claim: Claim, dark: bool) -> str:
    tone = _tone_colour(claim.tone, dark)
    return (f"<span style='font-size:0.78rem;font-weight:600;color:{tone};border:1.5px solid {tone};"
            f"border-radius:999px;padding:1px 9px;white-space:nowrap'>{claim.badge}</span>")


def _section_link(section: str) -> str:
    return f"[section {section}](#{SECTION_ANCHORS[section]})" if section in SECTION_ANCHORS else ""


def thesis_question(tag: str) -> str:
    return f"> **{tag}.** *{THESIS_QUESTIONS[tag]}*" if tag in THESIS_QUESTIONS else ""


def answer_callout(mo, claim: Claim | None, dark: bool = False, extra: tuple[Claim, ...] = ()):
    """The answer that opens a section: badge, answer, the deciding intervals and the note."""
    if claim is None:
        return mo.callout(mo.md("_No answer yet: the tables behind it are not staged._"), kind="neutral")
    p = palette(dark)
    head = (f"<div style='display:flex;align-items:baseline;gap:10px;flex-wrap:wrap'><span style='font-weight:600;"
            f"color:{p.title_color}'>Answer</span>{_badge(claim, dark)}</div><div style='font-size:0.95rem;line-height:1.45;"
            f"margin-top:6px;color:{p.ink}'>{claim.answer}</div>")
    more = "".join(f"<div style='font-size:0.95rem;line-height:1.45;margin-top:8px;color:{p.ink}'>{_badge(c, dark)} {c.answer}"
                   f"<div style='font-size:0.8rem;color:{p.axis_label}'>{c.note}</div></div>" for c in extra)
    chart = mini_chart(claim, dark)
    note = f"<div style='font-size:0.8rem;line-height:1.3;color:{p.axis_label}'>{claim.note}</div>" if claim.note else ""
    return mo.vstack([mo.Html(head + more), *([chart] if chart is not None else []), *([mo.Html(note)] if note else [])],
                     gap=0.6).style({"padding": "12px 16px", "border": f"1px solid {p.axis_domain}",
                                     "border-left": f"4px solid {_tone_colour(claim.tone, dark)}", "border-radius": "8px",
                                     "background": BACKGROUND[dark], "max-width": "900px"})


def question_table(claims: list[Claim]) -> str:
    """Section 0: one row per claim with its verdict and a link to the evidence."""
    if not claims:
        return ""
    return "\n".join(["| | Question | Answer | Verdict | Evidence |", "|:---|:---|:---|:---|:---|",
                      *[f"| **{c.tag}** | {c.question} | {c.answer} | {c.badge} | {_section_link(c.section)} |" for c in claims]])


def takeaway_items_html(claims: list[Claim]) -> list[str]:
    """One HTML fragment per takeaway; 'macro F1' is explained the first time only."""
    items, explained = [], False
    for c in claims:
        for label, text in c.takeaways:
            if explained:
                text = text.replace(", measured in macro F1", "")
            elif "macro F1" in text:
                text, explained = text.replace("macro F1", "macro F1 (the score that weights every class equally)", 1), True
            link = f" (<a href='#{SECTION_ANCHORS[c.section]}'>section {c.section}</a>)" if c.section in SECTION_ANCHORS else ""
            items.append(f"<b>{escape(label)}.</b> {escape(text)}{link}")
    return items
