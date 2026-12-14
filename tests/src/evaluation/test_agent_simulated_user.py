"""
tests/src/evaluation/test_simulated_user.py
────────────────────────────────────────────
src/evaluation/agent_simulated_user.py's determinism/chunking contract -- the KPI
harness scenario set's acceptance criterion "simulated-user determinism (same scenario + same variant ->
identical chunk sequence)".
"""

from src.evaluation.agent_simulated_user import (
    NOTHING_LEFT_RESPONSE,
    SimulatedUser,
    build_turn_chunks,
)
from src.schema.agent_eval import AgentScenario, InstructionVariant
from tests.conftest import checked

_TEXT = (
    "My VPN client will not connect from home. "
    "I have tried restarting my laptop twice. "
    "This started right after the last Windows update."
)


def _scenario(text: str = _TEXT) -> AgentScenario:
    return AgentScenario(
        scenario_id="multi_lang-0",
        corpus="multi_lang",
        language="en",
        text=text,
        gold={"type": "Incident", "priority": "high", "queue": "Technical Support"},
    )


def test_same_scenario_and_variant_produce_identical_chunks():
    violations: list[str] = []
    scenario = _scenario()
    for variant in InstructionVariant:
        with checked(violations, variant.value):
            first = SimulatedUser(scenario, variant).chunks
            second = SimulatedUser(scenario, variant).chunks
            if first != second:
                violations.append(
                    f"{variant.value}: one scenario and variant must produce identical chunks across runs, "
                    f"got {first} vs {second}"
                )

    if violations:
        raise AssertionError(
            f"Validation def SimulatedUser chunking failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


def test_complete_variant_sends_everything_in_one_turn():
    violations: list[str] = []
    scenario = _scenario()
    user = SimulatedUser(scenario, InstructionVariant.COMPLETE)
    with checked(violations, "complete_variant_send_whole_text_as_one"):
        if not (user.chunks == [scenario.text]):
            violations.append(f"complete_variant_send_whole_text_as_one: the complete variant must send the whole text as one chunk, got {user.chunks!r}")
    with checked(violations, "turn_0_carry_whole_text"):
        if not (user.message_for_turn(0) == scenario.text):
            violations.append("turn_0_carry_whole_text: turn 0 must carry the whole text")
    with checked(violations, "after_chunks_customer_has_nothing_left"):
        if not (user.message_for_turn(1) == NOTHING_LEFT_RESPONSE):
            violations.append("after_chunks_customer_has_nothing_left: after its chunks the customer has nothing left to add")

    if violations:
        raise AssertionError(
            f"Validation def complete_variant_sends_everything_in_one_turn failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_terse_variant_releases_first_sentence_then_the_rest():
    violations: list[str] = []
    scenario = _scenario()
    user = SimulatedUser(scenario, InstructionVariant.TERSE)
    with checked(violations, "expected_first_sentence_rest"):
        if not (len(user.chunks) == 2):
            violations.append(f"expected_first_sentence_rest: expected [first sentence, rest], got {user.chunks}")
    with checked(violations, "terse_variant_first_chunk_first_sentence"):
        if not (user.chunks[0] == "My VPN client will not connect from home."):
            violations.append(f"terse_variant_first_chunk_first_sentence: the terse variant's first chunk is the first sentence, got {user.chunks[0]!r}")
    with checked(violations, "turn_0_send_first_chunk"):
        if not (user.message_for_turn(0) == user.chunks[0]):
            violations.append("turn_0_send_first_chunk: turn 0 must send the first chunk")
    with checked(violations, "turn_1_send_rest"):
        if not (user.message_for_turn(1) == user.chunks[1]):
            violations.append("turn_1_send_rest: turn 1 must send the rest")
    with checked(violations, "after_chunks_customer_has_nothing_left"):
        if not (user.message_for_turn(2) == NOTHING_LEFT_RESPONSE):
            violations.append("after_chunks_customer_has_nothing_left: after its chunks the customer has nothing left to add")

    if violations:
        raise AssertionError(
            f"Validation def terse_variant_releases_first_sentence_then_the_rest failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_drip_variant_splits_into_up_to_three_contiguous_chunks():
    violations: list[str] = []
    scenario = _scenario()
    user = SimulatedUser(scenario, InstructionVariant.DRIP)
    with checked(violations, "expected_3_chunks_for_3_sentence_ticket"):
        if not (len(user.chunks) == 3):
            violations.append(f"expected_3_chunks_for_3_sentence_ticket: expected 3 chunks for a 3-sentence ticket, got {user.chunks}")
    # concatenating the chunks in order must reconstruct the original sentences,
    # not scramble them (a round-robin split would fail this).
    with checked(violations, "chunks_order_rebuild_original_sentences"):
        if not (" ".join(user.chunks) == scenario.text):
            violations.append(f"chunks_order_rebuild_original_sentences: the chunks in order must rebuild the original sentences, got {user.chunks!r}")
    for i, chunk in enumerate(user.chunks):
        with checked(violations, f"turn[{(i, chunk)!r}]"):
            if not (user.message_for_turn(i) == chunk):
                violations.append(f"turn[{(i, chunk)!r}]: turn {i} must send chunk {i}")
    with checked(violations, "after_chunks_customer_has_nothing_left"):
        if not (user.message_for_turn(3) == NOTHING_LEFT_RESPONSE):
            violations.append("after_chunks_customer_has_nothing_left: after its chunks the customer has nothing left to add")

    if violations:
        raise AssertionError(
            f"Validation def drip_variant_splits_into_up_to_three_contiguous_chunks failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_drip_variant_with_fewer_sentences_than_chunks_does_not_pad():
    one_sentence = "Single sentence ticket with no punctuation issues here."
    chunks = build_turn_chunks(one_sentence, InstructionVariant.DRIP)
    assert chunks == [one_sentence], "a 1-sentence ticket must not be padded to 3 empty-joined chunks"


def test_no_sentence_boundary_falls_back_to_sending_text_whole():
    violations: list[str] = []
    no_punctuation = "vpn broken please help asap"
    for variant in (InstructionVariant.TERSE, InstructionVariant.DRIP):
        with checked(violations, variant.value):
            chunks = build_turn_chunks(no_punctuation, variant)
            if chunks != [no_punctuation]:
                violations.append(
                    f"{variant.value}: with no sentence boundary the whole text must be sent, got {chunks!r}"
                )

    if violations:
        raise AssertionError(
            f"Validation def build_turn_chunks failed with {len(violations)} error(s):\n" + "\n".join(violations)
        )


# ── replies in the scenario's language (since 2026-10-17) ────────────────────

_ASKED = ["type", "priority", "queue"]
_OFFERED = {
    "type": ["Incident", "Request", "Problem"],
    "priority": ["high", "medium", "low"],
    "queue": ["IT Support", "Billing and Payments", "Product Support"],
}


def _scenario_in(language: str) -> AgentScenario:
    return AgentScenario(
        scenario_id=f"multi_lang-{language}",
        corpus="multi_lang",
        language=language,
        text=_TEXT,
        gold={"type": "Incident", "priority": "high", "queue": "Technical Support"},
    )


def _replies(user: SimulatedUser) -> list[str]:
    """Every scripted sentence that is not an option's own label: a natural answer for
    type and priority, "none of these" for the queue (gold not offered), the
    "not sure" of a partial customer, and the reply of a customer who knows nothing."""
    natural = SimulatedUser(user.scenario, InstructionVariant.COMPLETE, "knows", "natural", user.lang)
    partial = SimulatedUser(user.scenario, InstructionVariant.COMPLETE, "partial", "label", user.lang)
    none = SimulatedUser(user.scenario, InstructionVariant.COMPLETE, "none", "label", user.lang)
    return [
        natural.reply_to_questions(_ASKED, _OFFERED),
        partial.reply_to_questions(["queue"], _OFFERED),
        none.reply_to_questions(_ASKED, _OFFERED),
        none.message_for_turn(99),
    ]


def test_replies_follow_the_scenario_language():
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    violations: list[str] = []
    english = _replies(SimulatedUser(_scenario_in("en"), InstructionVariant.COMPLETE))
    for language in ("de", "es", "fr", "pt"):
        with checked(violations, language):
            user = SimulatedUser(_scenario_in(language), InstructionVariant.COMPLETE)
            if user.lang != language:
                violations.append(f"{language}: the customer must reply in the scenario's language, got {user.lang!r}")
            natural = _replies(user)[0]
            # The natural reply is long enough for a language detector; the short refusals
            # are checked against the English wording instead.
            if detect(natural) != language:
                violations.append(f"{language}: natural reply detected as {detect(natural)!r}: {natural!r}")
            for got, en in zip(_replies(user)[1:], english[1:]):
                if got == en:
                    violations.append(f"{language}: {got!r} is still the English wording")

    if violations:
        raise AssertionError(
            f"Validation def SimulatedUser reply language failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_english_replies_are_unchanged():
    violations: list[str] = []
    user = SimulatedUser(_scenario_in("en"), InstructionVariant.COMPLETE)
    natural, partial, none_reply, exhausted = _replies(user)
    with checked(violations, "english_refusal_unchanged_nothing_left"):
        if not (none_reply == NOTHING_LEFT_RESPONSE == exhausted):
            violations.append(f"english_refusal_unchanged_nothing_left: the English refusal must be the unchanged NOTHING_LEFT_RESPONSE, got {none_reply!r}")
    with checked(violations, "english_not_sure_wording_unchanged"):
        if not (partial == "queue: I am not sure."):
            violations.append(f"english_not_sure_wording_unchanged: the English 'not sure' wording must be unchanged, got {partial!r}")
    with checked(violations, "english_natural_reply_keep_wording"):
        if not (natural.startswith("Something that used to work has stopped working.")):
            violations.append(f"english_natural_reply_keep_wording: the English natural reply must keep its wording, got {natural!r}")
    with checked(violations, "english_natural_reply_end_with_queue"):
        if not (natural.endswith("queue: none of these.")):
            violations.append(f"english_natural_reply_end_with_queue: the English natural reply must end with the queue refusal, got {natural!r}")

    if violations:
        raise AssertionError(
            f"Validation def english_replies_are_unchanged failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )


def test_answer_language_forces_one_language():
    user = SimulatedUser(_scenario_in("de"), InstructionVariant.COMPLETE, "none", "label", "en")
    assert user.reply_to_questions(_ASKED, _OFFERED) == NOTHING_LEFT_RESPONSE, (
        "answer_language 'en' must force English replies for a German scenario"
    )
    try:
        SimulatedUser(_scenario_in("de"), InstructionVariant.COMPLETE, "none", "label", "it")
    except ValueError:
        pass
    else:
        raise AssertionError("an answer_language outside ANSWER_LANGUAGES must raise")


def test_scenario_language_outside_the_set_falls_back_to_english():
    user = SimulatedUser(_scenario_in("it"), InstructionVariant.COMPLETE, "none")
    assert user.lang == "en" and user.reply_to_questions(_ASKED, _OFFERED) == NOTHING_LEFT_RESPONSE, (
        "a scenario language outside the supported set must fall back to English, got "
        f"{user.lang!r}"
    )

def test_routing_dialogue_answers_follow_the_scenarios_pair():
    violations: list[str] = []
    scenario = AgentScenario(
        scenario_id="linux_bugs-0", corpus="linux_bugs", language="en", text=_TEXT,
        gold={"l1": "ACPI", "l2": "EC", "priority": "P3"},
    )
    user = SimulatedUser(scenario, InstructionVariant.COMPLETE)
    cases = (
        ("routing_product", ["Drivers", "ACPI", "None of these"], "ACPI"),
        ("routing_component", ["ACPI > EC", "ACPI > Power-Sleep-Wake", "Another product"], "ACPI > EC"),
        ("routing_component", ["Drivers > USB", "Drivers > Input Devices", "Another product"], "Another product"),
    )
    for head, offered, expected in cases:
        with checked(violations, f"{head}_{expected}"):
            reply = user.reply_to_questions([head], {head: offered})
            if expected not in reply:
                violations.append(f"{head}: with {offered!r} the knowing customer must answer {expected!r}, got {reply!r}")
    with checked(violations, "partial_customer_does_not_know_routing"):
        partial = SimulatedUser(scenario, InstructionVariant.COMPLETE, answers="partial")
        reply = partial.reply_to_questions(["routing_product"], {"routing_product": ["Drivers", "ACPI", "None of these"]})
        if "ACPI" in reply:
            violations.append(f"partial_customer_does_not_know_routing: got {reply!r}")
    assert not violations, "\n".join(violations)


def test_bug_report_customers_know_what_their_answer_level_says():
    """On the bug reports "partial" knows the priority only (there is no type), and
    "knows" answers the product and component when they are asked as plain targets."""
    violations: list[str] = []
    gold = {"l1": "ACPI", "l2": "EC", "priority": "P3"}
    scenario = AgentScenario(
        scenario_id="linux_bugs-0", corpus="linux_bugs", language="en", text=_TEXT, gold=gold,
    )
    asked = ["priority", "l1", "l2", "routing_component"]
    offered = {
        "priority": ["P3", "P2", "P1"],
        "l1": ["ACPI", "Drivers"],
        "l2": ["EC", "USB"],
        "routing_component": ["ACPI > EC", "ACPI > Power-Sleep-Wake", "Another product"],
    }
    replies = {
        answers: SimulatedUser(scenario, InstructionVariant.COMPLETE, answers).reply_to_questions(asked, offered)
        for answers in ("knows", "partial", "none")
    }
    with checked(violations, "knows"):
        missing = [f"{h}: {gold[h]}." for h in ("priority", "l1", "l2") if f"{h}: {gold[h]}." not in replies["knows"]]
        if missing:
            violations.append(f"knows: the knowing customer must answer {missing}, got {replies['knows']!r}")
    with checked(violations, "partial"):
        named = [h for h in ("l1", "l2") if f"{h}: {gold[h]}." in replies["partial"]]
        if f"priority: {gold['priority']}." not in replies["partial"] or named or "ACPI > EC" in replies["partial"]:
            violations.append(f"partial: must answer the priority only, got {replies['partial']!r}")
    with checked(violations, "none"):
        if replies["none"] != NOTHING_LEFT_RESPONSE:
            violations.append(f"none: must know nothing, got {replies['none']!r}")

    if violations:
        raise AssertionError(
            f"Validation def bug_report_customers_know_what_their_answer_level_says failed with {len(violations)} error(s):\n"
            + "\n".join(violations)
        )
