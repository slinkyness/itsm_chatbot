"""tests/src/tracking/test_pii.py
─────────────────────────────────
Cases for src/tracking/pii.py::redact: what it catches, what it must leave
alone, and the limit the design note documents (a name with no cue).

Also covers: local-model pass and gold-set scoring.
"""

import json

import httpx
import pytest

from scripts.pii_eval import _GOLD, evaluate_gold, load_cases
from src.tracking.pii import LLMRedactionResult, PIIScrubber, apply_spans, redact
from tests.conftest import checked


# ── pattern pass ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text, token, forbidden",
    [
        ("mail me at hans.muster@example.ch please", "[EMAIL]", "hans.muster"),
        ("call +41 79 123 45 67 tomorrow", "[PHONE]", "123 45 67"),
        ("call 044/123.45.67 tomorrow", "[PHONE]", "123.45.67"),
        ("mobile 079 123 45 67", "[PHONE]", "079 123"),
        ("my iban is CH93 0076 2011 6238 5295 7 thanks", "[IBAN]", "6238"),
        ("card 4111 1111 1111 1111 was charged", "[CARD]", "4111"),
        ("the host is 192.168.1.10 and down", "[IP]", "192.168"),
        ("AHV 756.1234.5678.97 on file", "[ID]", "5678"),
        ("Hallo Hans Muster, der Drucker geht nicht", "[PERSON]", "Muster"),
        ("Printer broken. Best regards,\nAnna Keller", "[PERSON]", "Keller"),
        ("My name is Peter Meier and I cannot log in", "[PERSON]", "Meier"),
        ("Bonjour, je m'appelle Sophie Martin, le VPN échoue", "[PERSON]", "Martin"),
        ("Von: Lukas Frei im Auftrag", "[PERSON]", "Frei"),
        ("Frau Schneider hat keinen Zugriff", "[PERSON]", "Schneider"),
    ],
)
def test_redacts_identifier(text, token, forbidden):
    violations: list[str] = []
    result = redact(text)
    with checked(violations, "token"):
        if not (token in result.text):
            violations.append(f"token: expected {token} in {result.text!r}")
    with checked(violations, "forbidden"):
        if not (forbidden not in result.text):
            violations.append(f"forbidden: {forbidden!r} survived in {result.text!r}")

    if violations:
        raise AssertionError(
            f"Validation def redacts_identifier failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "text",
    [
        "Thanks for your help with the VPN",
        "Hello Team, the VPN is down",
        "Meeting on 2026-10-18 about port 8443",
        "IBAN CH00 1234 5678 9012 3456 7 looks fake",  # fails mod-97
        "number 4111 1111 1111 1112",  # fails Luhn
        "ticket 12345 failed",
    ],
)
def test_leaves_non_pii_alone(text):
    result = redact(text)
    assert not result.redacted_any, f"{text!r} wrongly redacted: {result.counts}"


def test_counts_never_hold_values():
    violations: list[str] = []
    result = redact("Hallo Hans Muster, mail hans@example.ch")
    with checked(violations, "result_counts"):
        if not (result.counts == {"email": 1, "person": 1}):
            violations.append("result_counts: " + str(result.counts))
    with checked(violations, "redaction_counts_never_hold_redacted"):
        if not ("hans" not in str(result.counts).lower()):
            violations.append("redaction_counts_never_hold_redacted: the redaction counts must never hold the redacted values")

    if violations:
        raise AssertionError(
            f"Validation def counts_never_hold_values failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_idempotent():
    violations: list[str] = []
    once = redact("Hallo Hans Muster, mail hans@example.ch, +41 79 123 45 67")
    twice = redact(once.text)
    with checked(violations, "second_pass_not_change_redacted_text"):
        if not (twice.text == once.text):
            violations.append("second_pass_not_change_redacted_text: a second pass must not change redacted text")
    with checked(violations, "redacting_already_redacted_text_change"):
        if not (not twice.redacted_any):
            violations.append("redacting_already_redacted_text_change: redacting already-redacted text must change nothing")

    if violations:
        raise AssertionError(
            f"Validation def idempotent failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_names_switch_off_keeps_identifier_patterns():
    violations: list[str] = []
    result = redact("Hallo Hans Muster, mail hans@example.ch", names=False)
    with checked(violations, "names_false_skip_name_step"):
        if not ("Muster" in result.text):
            violations.append("names_false_skip_name_step: names=False must skip the name step")
    with checked(violations, "switching_names_off_keep_identifier"):
        if not ("[EMAIL]" in result.text):
            violations.append(f"switching_names_off_keep_identifier: switching names off must keep the identifier patterns, got {result.text!r}")

    if violations:
        raise AssertionError(
            f"Validation def names_switch_off_keeps_identifier_patterns failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_known_limit_name_without_cue_is_not_caught():
    """Documented limit: no dictionary, so a name with no cue survives."""
    result = redact("Hans Muster called yesterday about the printer")
    assert "Hans Muster" in result.text, (
        f"documented limit: a name without a cue word is not caught, got {result.text!r}"
    )


def test_cleaned_corpus_patterns_applied():
    violations: list[str] = []
    result = redact("see https://intranet.example.ch/x error ABC-12345")
    with checked(violations, "result_text_has_url"):
        if not ("[URL]" in result.text and "[ERRCODE]" in result.text):
            violations.append("result_text_has_url: " + str(result.text))
    with checked(violations, "cleaned_corpus_patterns_applied_reported"):
        if not (result.cleaned is True):
            violations.append("cleaned_corpus_patterns_applied_reported: the cleaned-corpus patterns must be applied and reported")

    if violations:
        raise AssertionError(
            f"Validation def cleaned_corpus_patterns_applied failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_addressee_and_department_words_are_not_names():
    """Greeting shapes from the multi_lang test tickets (2026-10-19 review):
    before PII_VERSION 2, 56 of 200 test tickets got a false [PERSON] here."""
    violations: list[str] = []
    not_names = [
        "Sehr geehrter Kundenservice, ich habe ein Problem",
        "Sehr geehrte Kundensupport, das Portal ist down",
        "Caro Suporte, o sistema falhou",
        "Caro Time, preciso de ajuda",
        "Dear Customer Support, the VPN fails",
        "Cher Support Client, le portail ne charge pas",
        "Estimado Servicio, la factura no llega",
        "Bonjour, Je ne peux pas me connecter",
        "Hola, Me gustaría saber",
        "Estimado , Espero que este mensaje",
        "Hola, Estoy experimentando fallos",
        "Atenciosamente, Soluções de TI",
    ]
    for text in not_names:
        with checked(violations, text[:24]):
            result = redact(text)
            if "[PERSON]" in result.text:
                violations.append(f"{text[:24]}: wrongly masked as a person, got {result.text!r}")
    with checked(violations, "real_name_after_greeting_still_masked"):
        result = redact("Sehr geehrte Frau Imhof, der Drucker ist offline")
        if "Imhof" in result.text:
            violations.append(f"real_name_after_greeting_still_masked: got {result.text!r}")

    if violations:
        raise AssertionError(
            f"Validation def redact failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── local-model pass and gold-set scoring ─────────────────────────────────────────────────────
#
# tests/src/tracking/test_pii.py
# ─────────────────────────────────────
# The local-model pass of src/tracking/pii.py (PIIScrubber.scrub_llm /
# scrub_both) against a mocked HTTP transport - no model is called - and the
# scoring of scripts/pii_eval.py `evaluate` on the synthetic gold set.


async def llm_redact(text, *, model, base_url="http://localhost:11434/v1", client=None):
    async with PIIScrubber(
        llm_model=model, llm_base_url=base_url, client=client, llm_retry_pause=0
    ) as scrubber:
        return await scrubber.scrub_llm(text)


def _client(spans=None, *, content=None, status=200, seen=None) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        body = content if content is not None else json.dumps({"spans": spans or []})
        return httpx.Response(status, json={"choices": [{"message": {"content": body}}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


@pytest.mark.parametrize(
    "url",
    ["http://localhost:11434/v1", "http://127.0.0.1:11434/v1", "http://[::1]:11434/v1",
     "http://host.docker.internal:11434/v1", "http://192.168.1.20:11434/v1"],
)
async def test_local_endpoints_allowed(url):
    result = await llm_redact("x", model="m", base_url=url, client=_client())
    assert result.status == "ok", (
        f"a local model endpoint must be allowed, got status {result.status!r}"
    )


@pytest.mark.parametrize(
    "url", ["https://ollama.com/v1", "https://api.openai.com/v1", "http://8.8.8.8:11434/v1"]
)
async def test_hosted_endpoints_refused(url):
    with pytest.raises(ValueError):
        await llm_redact("x", model="m", base_url=url, client=_client())


async def test_no_api_key_sent():
    seen: list = []
    await llm_redact("x", model="m", client=_client(seen=seen))
    assert "authorization" not in {k.lower() for k in seen[0].headers}, (
        "no API key may be sent to the local model"
    )


async def test_spans_masked_verbatim_only():
    violations: list[str] = []
    text = "Gestern hat Reto Zgraggen angerufen, Login m.keller"
    result = await llm_redact(
        text,
        model="m",
        client=_client(
            [
                {"text": "Reto Zgraggen", "type": "person"},
                {"text": "m.keller", "type": "username"},
                {"text": "Hans Muster", "type": "person"},  # not in the text
                {"text": "[EMAIL]", "type": "email"},  # placeholder
            ]
        ),
    )
    with checked(violations, "only_spans_found_verbatim_may_masked"):
        if not (result.text == "Gestern hat [PERSON] angerufen, Login [USER]"):
            violations.append(f"only_spans_found_verbatim_may_masked: only spans found verbatim may be masked, got {result.text!r}")
    with checked(violations, "each_masked_span_counted_by_type"):
        if not (result.counts == {"person": 1, "username": 1}):
            violations.append(f"each_masked_span_counted_by_type: each masked span must be counted by type, got {result.counts!r}")
    with checked(violations, "spans_not_found_verbatim_counted_as"):
        if not (result.ignored == 2):
            violations.append(f"spans_not_found_verbatim_counted_as: spans not found verbatim must be counted as ignored, got {result.ignored}")

    if violations:
        raise AssertionError(
            f"Validation def spans_masked_verbatim_only failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_longest_span_first_and_word_bounded():
    violations: list[str] = []
    text, counts, _ = apply_spans(
        "Ann Meier sent the Announcement; Ann agreed",
        [{"text": "Ann", "type": "person"}, {"text": "Ann Meier", "type": "person"}],
    )
    with checked(violations, "longest_span_masked_first_only_on_word"):
        if not (text == "[PERSON] sent the Announcement; [PERSON] agreed"):
            violations.append(f"longest_span_masked_first_only_on_word: the longest span must be masked first and only on word boundaries, got {text!r}")
    with checked(violations, "both_name_spans_counted"):
        if not (counts == {"person": 2}):
            violations.append(f"both_name_spans_counted: both name spans must be counted, got {counts!r}")

    if violations:
        raise AssertionError(
            f"Validation def longest_span_first_and_word_bounded failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_unknown_type_falls_back_to_generic_token():
    text, counts, _ = apply_spans(
        "badge 004417", [{"text": "004417", "type": "badge"}], guard=False
    )
    assert text == "badge [PII]" and counts == {"other": 1}, (
        f"an unknown span type must fall back to the generic [PII] token, got {text!r}, {counts!r}"
    )


@pytest.mark.parametrize(
    "client",
    [
        _client(content="Sure! Here are the names: Hans"),
        _client(content='{"nope": 1}'),
        _client(status=500),
    ],
)
async def test_failure_returns_no_text(client):
    result = await llm_redact("Hallo Hans Muster", model="m", client=client)
    assert result.status == "error" and result.text is None, "a failure must never return text"


async def test_gold_scoring_side_by_side():
    """Fake model that finds exactly the gold values: the llm variants reach
    recall 1, the pattern pass misses the no-cue names (its documented limit)."""
    violations: list[str] = []
    cases = load_cases(_GOLD)
    gold = {c["text"]: c["pii"] for c in cases}

    async def _perfect(text):
        spans = [{"text": p["value"], "type": p["type"]} for c in cases for p in c["pii"]]
        found = [s for s in spans if s["text"] in text]
        text_out, counts, _ = apply_spans(text, found, guard=False)
        return LLMRedactionResult(
            status="ok", text=text_out, counts=counts, latency_ms=1.0, spans=found
        )

    metrics = await evaluate_gold(cases, _perfect)
    with checked(violations, "every_redaction_variant_scored_side_by"):
        if not (set(metrics) == {"regex", "llm", "llm+guard", "regex+llm", "regex+llm+guard"}):
            violations.append(f"every_redaction_variant_scored_side_by: every redaction variant must be scored side by side, got {sorted(metrics)}")
    with checked(violations, "perfect_model_behind_patterns_leak"):
        if not (metrics["regex+llm"]["leaked"] == 0):
            violations.append("perfect_model_behind_patterns_leak: a perfect model behind the patterns must leak nothing")
    with checked(violations, "perfect_model_alone_leak_nothing"):
        if not (metrics["llm"]["leaked"] == 0):
            violations.append("perfect_model_alone_leak_nothing: a perfect model alone must leak nothing")
    with checked(violations, "set_has_no_lower_case_word_pii"):
        if not (metrics["regex+llm+guard"]["leaked"] == 0):
            violations.append("set_has_no_lower_case_word_pii: set A has no lower-case-word PII")
    with checked(violations, "patterns_alone_leak_no_cue_name_case"):
        if not ("de-no-cue-name" in metrics["regex"]["leaked_cases"]):
            violations.append("patterns_alone_leak_no_cue_name_case: patterns alone must leak the no-cue name case (documented limit)")
    # fixture is non-empty
    with checked(violations, "gold_case_fixture_non_empty"):
        if not (gold):
            violations.append("gold_case_fixture_non_empty: the gold case fixture must be non-empty")

    if violations:
        raise AssertionError(
            f"Validation def gold_scoring_side_by_side failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_gold_scoring_counts_errors_as_leaks():
    violations: list[str] = []
    cases = load_cases(_GOLD)[:3]

    async def _broken(text):
        return LLMRedactionResult(status="error", error="down")

    metrics = await evaluate_gold(cases, _broken)
    with checked(violations, "every_failed_model_call_counted_as_error"):
        if not (metrics["regex+llm"]["errors"] == 3):
            violations.append("every_failed_model_call_counted_as_error: every failed model call must be counted as an error")
    with checked(violations, "failed_model_call_count_every_pii_value"):
        if not (metrics["regex+llm"]["leaked"] == metrics["regex+llm"]["pii_values"]):
            violations.append("failed_model_call_count_every_pii_value: a failed model call must count every PII value as leaked")

    if violations:
        raise AssertionError(
            f"Validation def gold_scoring_counts_errors_as_leaks failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_scrub_both_feeds_pattern_output_to_model():
    violations: list[str] = []
    seen: list = []
    async with PIIScrubber(llm_model="m", client=_client(seen=seen)) as scrubber:
        pattern, llm = await scrubber.scrub_both("Hallo Hans Muster, mail hans@example.ch")
    sent = json.loads(seen[0].content)["messages"][1]["content"]
    with checked(violations, "model_only_see_scrubbed_text"):
        if not (sent == pattern.text and "Muster" not in sent):
            violations.append("model_only_see_scrubbed_text: the model must only see scrubbed text")
    with checked(violations, "model_pass_run_on_pattern_output"):
        if not (llm.status == "ok"):
            violations.append(f"model_pass_run_on_pattern_output: the model pass must run on the pattern output, got status {llm.status!r}")

    if violations:
        raise AssertionError(
            f"Validation def scrub_both_feeds_pattern_output_to_model failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


async def test_no_model_means_no_llm_pass():
    violations: list[str] = []
    scrubber = PIIScrubber()
    with checked(violations, "no_configured_model_mean_no_model_pass"):
        if not (not scrubber.llm_enabled):
            violations.append("no_configured_model_mean_no_model_pass: no configured model must mean no model pass")
    with checked(violations, "with_no_model_scrub_llm_return_none"):
        if not (await scrubber.scrub_llm("Hallo Hans Muster") is None):
            violations.append("with_no_model_scrub_llm_return_none: with no model, scrub_llm must return None")

    if violations:
        raise AssertionError(
            f"Validation def no_model_means_no_llm_pass failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_hosted_endpoint_refused_at_construction():
    with pytest.raises(ValueError):
        PIIScrubber(llm_model="m", llm_base_url="https://ollama.com/v1")


def test_disabled_scrubber_marks_text_raw():
    result = PIIScrubber(enabled=False).scrub("mail hans@example.ch")
    assert result.text == "mail hans@example.ch" and result.version == "off", (
        f"a disabled scrubber must pass text through and mark it raw, got {result.text!r} "
        f"v{result.version!r}"
    )


def test_from_config_reads_feedback_switches(monkeypatch):
    violations: list[str] = []
    from src.config.app import cfg

    monkeypatch.setattr(cfg.feedback, "pii_names", False)
    monkeypatch.setattr(cfg.feedback, "pii_llm_model", "")
    scrubber = PIIScrubber.from_config()
    with checked(violations, "from_config_read_feedback_names_model"):
        if not (scrubber.names is False and not scrubber.llm_enabled):
            violations.append("from_config_read_feedback_names_model: from_config must read the feedback names and model switches")
    with checked(violations, "with_names_switched_off_cued_name_stay"):
        if not ("Muster" in scrubber.scrub("Hallo Hans Muster").text):
            violations.append("with_names_switched_off_cued_name_stay: with names switched off a cued name must stay in the text")

    if violations:
        raise AssertionError(
            f"Validation def from_config_reads_feedback_switches failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


@pytest.mark.parametrize(
    "span",
    [
        {"text": "Excel", "type": "other"},
        {"text": "004417", "type": "badge"},  # unknown type counts as other
        {"text": "macros", "type": "person"},  # single lower-case word
    ],
)
def test_guard_drops_other_and_lowercase_words(span):
    violations: list[str] = []
    text = "Excel macros fail for badge 004417"
    out, counts, ignored = apply_spans(text, [span])
    with checked(violations, "guard_drop_other_spans_single_lower_case"):
        if not (out == text and ignored == 1):
            violations.append(f"guard_drop_other_spans_single_lower_case: the guard must drop 'other' spans and single lower-case words, got {out!r}, ignored "
                f"{ignored}")
    with checked(violations, "without_guard_masked"):
        if not (apply_spans(text, [span], guard=False)[0] != text):
            violations.append("without_guard_masked: without the guard it is masked")

    if violations:
        raise AssertionError(
            f"Validation def guard_drops_other_and_lowercase_words failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_guard_keeps_usernames_and_capitalised_names():
    out, _, _ = apply_spans(
        "jdoe42 and m.keller and Sandra",
        [{"text": t, "type": k} for t, k in (("jdoe42", "username"), ("m.keller", "username"),
                                             ("Sandra", "person"))],
    )
    assert out == "[USER] and [USER] and [PERSON]", (
        f"the guard must keep usernames and capitalised names, got {out!r}"
    )


async def test_result_keeps_unfiltered_spans():
    spans = [{"text": "Excel", "type": "other"}]
    result = await llm_redact("Excel fails", model="m", client=_client(spans))
    assert result.text == "Excel fails" and result.spans == spans, (
        "the result must keep the unfiltered spans while the guard leaves the text, got "
        f"{result.text!r}"
    )


def test_case_set_b_is_separate_and_well_formed():
    violations: list[str] = []
    a = load_cases(_GOLD)
    b = load_cases(_GOLD.with_name("pii_eval_cases_b.jsonl"))
    with checked(violations, "case_set_hold_at_least_20_cases"):
        if not (len(b) >= 20):
            violations.append(f"case_set_hold_at_least_20_cases: case set B must hold at least 20 cases, got {len(b)}")
    shared = {c["text"] for c in a} & {c["text"] for c in b}
    with checked(violations, "case_set_not_repeat_set_texts_shared"):
        if not (not shared):
            violations.append(f"case_set_not_repeat_set_texts_shared: case set B must not repeat set A's texts, shared {sorted(shared)[:3]!r}")
    for c in b:
        with checked(violations, c["id"]):
            for p in c["pii"]:
                if p["value"] not in c["text"]:
                    violations.append(f"{c['id']}: every gold PII value must occur in the text, missing {p['value']!r}")
            for k in c.get("keep", []):
                if k not in c["text"]:
                    violations.append(f"{c['id']}: every keep-word must occur in the text, missing {k!r}")

    if violations:
        raise AssertionError(
            f"Validation def pii_eval_cases_b.jsonl failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_case_set_c_matches_its_generator():
    """tests/fixtures/pii_eval_cases_c.jsonl is generated; a hand edit or a
    generator change without rebuilding would make the evaluation and the
    generator disagree."""
    violations: list[str] = []
    from scripts.pii_eval import build

    c = load_cases(_GOLD.with_name("pii_eval_cases_c.jsonl"))
    with checked(violations, "case_set_equal_generator_output_rebuild"):
        if not (c == build(per_template=2, seed=20261018)):
            violations.append("case_set_equal_generator_output_rebuild: case set C must equal its generator's output; rebuild it after a generator change")
    with checked(violations, "case_set_hold_150_cases_over_all_five"):
        if not (len(c) >= 150 and {x["lang"] for x in c} == {"de", "en", "fr", "es", "pt"}):
            violations.append(f"case_set_hold_150_cases_over_all_five: case set C must hold >= 150 cases over all five languages, got {len(c)}")
    for case in c:
        with checked(violations, f"all_p_value_in_case_text_for_p_in_case_p[{case!r}]"):
            if not (all(p["value"] in case["text"] for p in case["pii"])):
                violations.append(f"all_p_value_in_case_text_for_p_in_case_p[{case!r}]: " + str(case["id"]))
        with checked(violations, f"all_k_in_case_text_for_k_in_case_keep[{case!r}]"):
            if not (all(k in case["text"] for k in case["keep"])):
                violations.append(f"all_k_in_case_text_for_k_in_case_keep[{case!r}]: " + str(case["id"]))

    if violations:
        raise AssertionError(
            f"Validation def case_set_c_matches_its_generator failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_labelled_fields_and_spoken_introductions():
    """PII_VERSION 3 shapes, from the 2026-10-20 agent PII round, where each
    leaked through the pattern pass."""
    violations: list[str] = []
    cases = [
        # (text, token expected, value that must be gone)
        ("Guten Tag, hier ist Monika Zürcher. Der Drucker ist offline", "[PERSON]", "Zürcher"),
        ("Bonjour, ici Lucas Mercier. Urgent", "[PERSON]", "Mercier"),
        ("Olá, fala Sofia Fernandes. Esclarecimento", "[PERSON]", "Fernandes"),
        ("Saludos cordiales, Carmen Romero. Pueden contactarme", "[PERSON]", "Romero"),
        ("Mein Benutzername ist claudia.huber. Danke", "[USER]", "claudia.huber"),
        ("Mi usuario es luca.moreno.", "[USER]", "luca.moreno"),
        ("Mon identifiant est pitte5.", "[USER]", "pitte5"),
        ("Mein Benutzername ist mkeller, bitte", "[USER]", "mkeller"),
        ("Employee number 260148. Kind regards", "[ID]", "260148"),
        ("Número de empleado 104107. Saludos", "[ID]", "104107"),
        ("Lieferadresse: Bahnhofstrasse 82. Freundliche Grüsse", "[ADDRESS]", "Bahnhofstrasse 82"),
        ("Delivery address: High Street 4. Kind regards", "[ADDRESS]", "High Street 4"),
        ("Bitte an die Seestrasse 4 in Zug liefern", "[ADDRESS]", "Seestrasse 4"),
    ]
    for text, token, value in cases:
        with checked(violations, text[:28]):
            out = redact(text).text
            if token not in out or value in out:
                violations.append(f"{text[:28]}: expected {token} replacing {value!r}, got {out!r}")
    left_alone = [
        "Mein Benutzer ist gesperrt seit heute",
        "Mi usuario es bloqueado desde ayer",
        "The customer number field is empty",
        "Atentamente, Nombre de la empresa",
        "Atentamente, Posición Nombre de la empresa",
        "Die Adresse: siehe Anhang",
    ]
    for text in left_alone:
        with checked(violations, text[:28]):
            result = redact(text)
            if any(k in result.counts for k in ("person", "username", "id", "address")):
                violations.append(f"{text[:28]}: wrongly masked, got {result.text!r}")

    if violations:
        raise AssertionError(
            f"Validation def redact failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


async def test_model_pass_retries_once_on_a_transient_failure():
    violations: list[str] = []

    def _sequence(statuses):
        calls = []

        def _handler(request):
            status = statuses[min(len(calls), len(statuses) - 1)]
            calls.append(status)
            body = json.dumps({"spans": [{"text": "Reto Zgraggen", "type": "person"}]})
            return httpx.Response(status, json={"choices": [{"message": {"content": body}}]})

        return httpx.AsyncClient(transport=httpx.MockTransport(_handler)), calls

    for label, statuses, status, attempts, n_calls in (
        ("ok_after_one_500", [500, 200], "ok", 2, 2),
        ("two_500_give_up", [500, 500, 200], "error", 2, 2),
        ("404_not_retried", [404, 200], "error", 1, 1),
    ):
        with checked(violations, label):
            client, calls = _sequence(statuses)
            result = await llm_redact("Reto Zgraggen called", model="m", client=client)
            if (result.status, result.attempts, len(calls)) != (status, attempts, n_calls):
                violations.append(
                    f"{label}: got status={result.status} attempts={result.attempts} calls={len(calls)}"
                )

    if violations:
        raise AssertionError(
            f"Validation def scrub_llm failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_guard_drops_spans_over_placeholders_and_sentence_spans():
    """PII_LLM_VERSION 3: from the 2026-10-20 agent PII round, where the model
    returned spans like "Please refund to [IBAN]" and masked the words around
    an existing placeholder."""
    violations: list[str] = []
    text = "Please refund to [IBAN] today. Mein Rechner hat die Adresse [IP] und Reto Zgraggen weiss das."
    cases = {
        "span_over_iban_placeholder": {"text": "Please refund to [IBAN]", "type": "iban"},
        "span_over_ip_placeholder": {"text": "Mein Rechner hat die Adresse [IP]", "type": "address"},
        "sentence_as_person": {"text": "Mein Rechner hat die Adresse", "type": "person"},
    }
    for label, span in cases.items():
        with checked(violations, label):
            out, _, ignored = apply_spans(text, [span])
            if out != text or ignored != 1:
                violations.append(f"{label}: expected the span ignored, got {out!r}")
            if apply_spans(text, [span], guard=False)[0] == text:
                violations.append(f"{label}: without the guard the span must still apply")
    with checked(violations, "real_values_still_masked"):
        out, counts, _ = apply_spans(
            "Lieferung an rue du Lac 12, 1003 Lausanne für Reto Zgraggen",
            [{"text": "rue du Lac 12, 1003 Lausanne", "type": "address"},
             {"text": "Reto Zgraggen", "type": "person"}],
        )
        if out != "Lieferung an [ADDRESS] für [PERSON]":
            violations.append(f"real_values_still_masked: got {out!r} {counts}")

    if violations:
        raise AssertionError(
            f"Validation def apply_spans failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )
