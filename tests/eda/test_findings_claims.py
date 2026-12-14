"""The answers of eda/findings.py: claims, takeaways, the question table (eda/_findings_claims.py)."""

import _findings_claims as fc
import polars as pl
import pytest

from tests.conftest import checked


def _pair(head: str, a: str, b: str, diff: float, mean_a: float, mean_b: float, p_holm: float) -> dict:
    return {"corpus": "multi_lang", "head": head, "design_a": a, "design_b": b, "diff": diff,
            "mean_a": mean_a, "mean_b": mean_b, "ci_low": diff - 0.01, "ci_high": diff + 0.01, "p_holm": p_holm}


def test_baseline_claim_reads_the_best_transformer_against_tfidf():
    violations: list[str] = []
    pairs = pl.DataFrame([
        # type: TF-IDF named first, so the sign flips; XLM-R is the best transformer.
        _pair("type", fc.TFIDF_KEY, "shared/xlmr", 0.03, 0.85, 0.82, 0.001),
        _pair("type", fc.TFIDF_KEY, "shared/mbert", 0.06, 0.85, 0.79, 0.001),
        _pair("type", "shared/mbert", "shared/xlmr", -0.03, 0.79, 0.82, 0.001),  # no TF-IDF: ignored
        # queue: transformer named first and ahead, but not shown.
        _pair("queue", "independent/xlmr", fc.TFIDF_KEY, 0.01, 0.50, 0.49, 0.30),
    ])
    claim = fc.baseline_claim(pairs, "multi_lang", ["type", "queue"])
    rows = {r["head"]: r for r in claim.rows.iter_rows(named=True)}

    with checked(violations, "sign_is_transformer_minus_tfidf"):
        got = (rows["Type"]["diff"], rows["Type"]["lo"], rows["Type"]["hi"])
        if got != pytest.approx((-0.03, -0.04, -0.02)):
            violations.append(f"sign_is_transformer_minus_tfidf: got {got}")

    with checked(violations, "closest_competitor_chosen"):
        if "XLM-R" not in rows["Type"]["label"]:
            violations.append(f"closest_competitor_chosen: got {rows['Type']['label']}")

    with checked(violations, "states_follow_holm"):
        got = (rows["Type"]["state"], rows["Queue"]["state"])
        if got != ("worse", "none"):
            violations.append(f"states_follow_holm: got {got}")

    with checked(violations, "mixed_answer_names_targets"):
        if claim.tone != "none" or "Type" not in claim.answer or "Queue" not in claim.answer:
            violations.append(f"mixed_answer_names_targets: got {claim.tone!r} {claim.answer!r}")

    assert not violations, "\n".join(violations)


def test_cards_from_staged_tables_and_without_them():
    violations: list[str] = []
    noninf = pl.DataFrame([
        {"corpus": "multi_lang", "head": h, "arch": "shared", "diff": -0.04, "ci_low": -0.05, "ci_high": -0.03,
         "lower_one_sided": -0.048, "noninferior_holm": ok} for h, ok in (("type", False), ("queue", True))
    ])
    outcomes = pl.DataFrame([
        {"level": lv, "variant": "all", "n": 10, "completed_unasked": a, "completed_asked": b}
        for lv, a, b in (("knows", 5, 4), ("partial", 3, 3), ("none", 2, 1))
    ])
    byt5 = fc.byt5_claim(noninf, 0.02)
    assistant = fc.assistant_claim(outcomes)

    with checked(violations, "byt5_counts_noninferior_rows"):
        if "1 of 2" not in byt5.answer or byt5.rows.filter(pl.col("state") == "better").height != 1:
            violations.append(f"byt5_counts_noninferior_rows: got {byt5.answer!r}")

    with checked(violations, "assistant_share_counts_both_completions"):
        got = dict(zip(assistant.rows["label"].to_list(), assistant.rows["diff"].to_list()))
        expected = {fc.LEVEL_SHORT["knows"]: 0.9, fc.LEVEL_SHORT["partial"]: 0.6, fc.LEVEL_SHORT["none"]: 0.3}
        if got != pytest.approx(expected):
            violations.append(f"assistant_share_counts_both_completions: got {got}")

    with checked(violations, "nothing_staged_leaves_only_the_pending_card"):
        empty = pl.DataFrame()
        claims = fc.all_claims(empty, empty, empty, empty, empty, {"multi_lang": ("type",), "linux_bugs": ("l1",)}, 0.02)
        if [c.tone for c in claims] != ["pending"]:
            violations.append(f"nothing_staged_leaves_only_the_pending_card: got {[c.tag for c in claims]}")

    assert not violations, "\n".join(violations)


def test_cleaning_claim_counts_only_rows_with_an_interval():
    violations: list[str] = []
    raw = pl.DataFrame([
        {"corpus": "linux_bugs", "family": "xlmr", "stage": "sh4", "head": "l1", "measure": "f1", "mean": 0.01, "ci_low": 0.002, "ci_high": 0.02},
        {"corpus": "linux_bugs", "family": "xlmr", "stage": "sh4", "head": "l2", "measure": "f1", "mean": 0.0, "ci_low": -0.01, "ci_high": 0.01},
        # one copy: no interval
        {"corpus": "linux_bugs", "family": "byt5", "stage": "uh4", "head": "l1", "measure": "f1", "mean": 0.004, "ci_low": None, "ci_high": None},
    ])
    claim = fc.cleaning_claim(raw)

    with checked(violations, "rows_without_interval_are_named_not_counted"):
        if not claim.answer.startswith("1 of 2") or "1 further rows rest on one copy" not in claim.answer:
            violations.append(f"rows_without_interval_are_named_not_counted: got {claim.answer!r}")

    with checked(violations, "mini_chart_draws_rows_without_interval"):
        if fc.mini_chart(claim) is None:
            violations.append("mini_chart_draws_rows_without_interval: no chart")

    assert not violations, "\n".join(violations)


def _outcomes(n: int, per_level: dict) -> pl.DataFrame:
    rows = [{"level": lv, "variant": "all", "n": 3 * n, "completed_unasked": a, "completed_asked": b, "manual": 3 * n - a - b}
            for lv, (a, b) in per_level.items()]
    rows += [{"level": lv, "variant": v, "n": n, "completed_unasked": 0, "completed_asked": 0, "manual": n}
             for lv in per_level for v in ("complete", "terse", "drip")]
    return pl.DataFrame(rows)


def test_takeaways_table_and_assistant_lines_come_from_the_claims():
    violations: list[str] = []
    outcomes = _outcomes(10, {"knows": (6, 18), "partial": (6, 12), "none": (6, 0)})
    coverage = pl.DataFrame([{"level": "knows", "variant": "all", "head": h, "asked": a, "confirmed": c}
                             for h, a, c in (("type", 4, 4), ("priority", 8, 8), ("queue", 10, 6))])
    turns = pl.DataFrame([{"level": "knows", "variant": "all", "asked": asked, "turns": t, "n": n}
                          for asked, t, n in ((False, 1, 5), (False, 2, 1), (True, 2, 3), (True, 3, 7))])
    languages = pl.DataFrame([
        {"corpus": "multi_lang", "head": h, "family": f, "stage": s, "basis": "partner_mix", "group": fc.MIX_GROUP,
         "accuracy": acc, "acc_low": acc - 0.02, "acc_high": acc + 0.02}
        for h, f, s, acc in (("queue", "tfidf", "tf4", 0.60), ("queue", "xlmr", "sh4", 0.50),
                             ("type", "tfidf", "tf4", 0.70), ("type", "xlmr", "sh4", 0.69))
    ])
    pairs = pl.DataFrame([_pair("type", fc.TFIDF_KEY, "shared/xlmr", 0.03, 0.85, 0.82, 0.001)])
    empty = pl.DataFrame()
    claims = fc.all_claims(pairs, empty, empty, empty, outcomes, {"multi_lang": ("type", "queue"), "linux_bugs": ("l1",)},
                           0.02, languages=languages, coverage=coverage)
    by_tag = {c.tag: c for c in claims}
    facts = fc.assistant_facts(outcomes, coverage=coverage, turns=turns)

    with checked(violations, "claims_in_question_order"):
        got = [c.tag for c in claims]
        if got[:4] != ["MQ1", "MQ2", "SQ1", "SQ1"] or "SQ4" not in got:
            violations.append(f"claims_in_question_order: got {got}")

    with checked(violations, "assistant_takeaways_carry_shares_and_queue_misses"):
        text = " ".join(sentence for _, sentence in by_tag["MQ1"].takeaways)
        if "80 %" not in text or "4 of 10" not in text or "ended in a ticket" not in text:
            violations.append(f"assistant_takeaways_carry_shares_and_queue_misses: got {text!r}")

    with checked(violations, "mix_lead_needs_separate_intervals"):
        mix = next(c for c in claims if "language mix" in c.question)
        if ("scores highest on Queue" not in mix.answer or "on Type the intervals" not in mix.answer
                or mix.badge != "intervals apart on Queue"):
            violations.append(f"mix_lead_needs_separate_intervals: got {mix.answer!r}")

    with checked(violations, "every_takeaway_links_its_section"):
        lines = fc.takeaway_items_html(claims)
        unlabelled = [line for line in lines if "href='#" not in line or not line.startswith("<b>")]
        if len(lines) < 4 or unlabelled:
            violations.append(f"every_takeaway_links_its_section: {len(lines)} lines, unlabelled or unlinked {unlabelled}")

    with checked(violations, "cost_answer_names_the_cheapest_design"):
        cost = pl.DataFrame([
            {"corpus": "multi_lang", "family": f, "stage": s, "latency_device": "cpu", "latency_1_p50_ms": ms, "training_a100_h": h}
            for f, s, ms, h in (("tfidf", "tf4", 10.0, None), ("xlmr", "sh4", 250.0, 40.0), ("mbert", "sh4", 260.0, 80.0),
                                ("byt5", "sh4", 1300.0, 280.0))
        ])
        claim = fc.cost_claim(cost)
        text = claim.answer + " " + " ".join(s for _, s in claim.takeaways)
        expected = ("TF-IDF is the cheapest to run", "25 to 130 times", "XLM-R took the fewest", "1.3 seconds")
        missing = [e for e in expected if e not in text]
        if missing or "section 7" in claim.answer:
            violations.append(f"cost_answer_names_the_cheapest_design: missing {missing} in {text!r}")

    with checked(violations, "table_has_a_row_per_claim"):
        rows = fc.question_table(claims).splitlines()[2:]
        if len(rows) != len(claims):
            violations.append(f"table_has_a_row_per_claim: {len(rows)} rows for {len(claims)} claims")

    with checked(violations, "median_turns_are_weighted"):
        if facts["median_turns"] != {False: 1, True: 3}:
            violations.append(f"median_turns_are_weighted: got {facts['median_turns']}")

    with checked(violations, "results_lines_name_the_numbers"):
        text = " ".join(fc.assistant_results(facts))
        if "The same 6 of 30 conversations needed no question" not in text or "4 of 10 queue" not in text:
            violations.append(f"results_lines_name_the_numbers: got {text!r}")

    assert not violations, "\n".join(violations)


def _cells(corpus: str, copies: dict) -> pl.DataFrame:
    return pl.DataFrame([{"corpus": corpus, "family": f, "stage": s, "head": "type", "n_copies": n}
                         for (f, s), n in copies.items()])


def test_coverage_note_names_short_and_missing_designs():
    violations: list[str] = []
    full = {d: (1 if d[0] == "tfidf" else fc.FACTS["planned_copies"]) for d in fc.EXPECTED_DESIGNS}
    short_design = next(d for d in fc.EXPECTED_DESIGNS if d[0] != "tfidf")
    missing_design = fc.EXPECTED_DESIGNS[-1]
    partial = {**full, short_design: 1}
    del partial[missing_design]
    note = fc.coverage_note(_cells("multi_lang", partial), "multi_lang")

    with checked(violations, "complete_corpus_has_no_note"):
        got = fc.coverage_note(_cells("multi_lang", full), "multi_lang")
        if got:
            violations.append(f"complete_corpus_has_no_note: got {got!r}")

    with checked(violations, "short_design_named_with_its_count"):
        want = f"{fc._design_words(*short_design)} 1 of {fc.FACTS["planned_copies"]}"
        if want not in note or not note.startswith("Provisional"):
            violations.append(f"short_design_named_with_its_count: want {want!r} in {note!r}")

    with checked(violations, "missing_design_named"):
        if fc._design_words(*missing_design) not in note.split("Not scored")[-1]:
            violations.append(f"missing_design_named: got {note!r}")

    with checked(violations, "other_corpus_ignored"):
        got = fc.coverage_note(_cells("linux_bugs", partial), "multi_lang")
        if "Not scored" not in got:
            violations.append(f"other_corpus_ignored: got {got!r}")

    assert not violations, "\n".join(violations)


def test_cost_section_reads_pending_until_staged():
    violations: list[str] = []
    design = fc.EXPECTED_DESIGNS[1]
    cost = pl.DataFrame([{"corpus": "multi_lang", "family": design[0], "stage": design[1], "training_a100_h": 2.5,
                          "memory_gb": None, "latency_1_p50_ms": 10.0, "latency_1_p95_ms": 14.0}])
    table = fc.cost_markdown(cost, "multi_lang")
    row = table.splitlines()[-1]

    with checked(violations, "unstaged_card_is_pending"):
        claim = fc.cost_claim(pl.DataFrame())
        if claim.tone != "pending" or claim.section != "7":
            violations.append(f"unstaged_card_is_pending: got {claim.tone!r} {claim.section!r}")

    with checked(violations, "partial_table_counts_open_values"):
        claim = fc.cost_claim(cost)
        open_values = len(fc.COST_MEASURES) - 3
        if claim.badge != f"{open_values} values pending":
            violations.append(f"partial_table_counts_open_values: got {claim.badge!r}, want {open_values}")

    with checked(violations, "staged_values_and_pending_cells_in_row"):
        if "2.5" not in row or "10.0 / 14.0" not in row or fc.PENDING not in row:
            violations.append(f"staged_values_and_pending_cells_in_row: got {row!r}")

    with checked(violations, "tfidf_training_in_processor_hours"):
        tfidf = pl.DataFrame([{"corpus": "multi_lang", "family": "tfidf", "stage": "tf4", "training_cpu_h": 560.4,
                               "training_cpu_logged_h": 187.0, "training_source_date": "2026-10-20"}])
        got = fc.cost_markdown(tfidf, "multi_lang").splitlines()[-1]
        if "560 CPU h (estimated)" not in got or "2026-10-20" not in got:
            violations.append(f"tfidf_training_in_processor_hours: got {got!r}")

    with checked(violations, "tfidf_lower_bound_when_not_resolvable"):
        bound = pl.DataFrame([{"corpus": "linux_bugs", "family": "tfidf", "stage": "tf4", "training_cpu_h": None,
                               "training_cpu_logged_h": 785.1}])
        got = fc.cost_markdown(bound, "linux_bugs").splitlines()[-1]
        if "at least 785 CPU h (total not resolvable)" not in got:
            violations.append(f"tfidf_lower_bound_when_not_resolvable: got {got!r}")

    with checked(violations, "home_hours_beside_a100_hours"):
        byt5 = pl.DataFrame([{"corpus": "multi_lang", "family": "byt5", "stage": "sh4", "training_a100_h": 50.0,
                              "training_home_h": 16.9, "n_unconverted": 21}])
        got = fc.cost_markdown(byt5, "multi_lang").splitlines()[-1]
        if "50.0 + 16.9 h home GPU" not in got:
            violations.append(f"home_hours_beside_a100_hours: got {got!r}")

    with checked(violations, "ratio_sentence_names_family_and_precision"):
        ratios = pl.DataFrame([{"family": "mbert", "home_precision": "fp16", "ratio": 35.5},
                               {"family": "mbert", "home_precision": "fp32", "ratio": 8.6}])
        got = fc.ratio_text(ratios)
        if "8.6× at fp32" not in got or "35.5× at fp16" not in got:
            violations.append(f"ratio_sentence_names_family_and_precision: got {got!r}")

    with checked(violations, "corpus_without_rows_is_empty"):
        if fc.cost_markdown(cost, "linux_bugs"):
            violations.append("corpus_without_rows_is_empty: got a table")

    assert not violations, "\n".join(violations)
