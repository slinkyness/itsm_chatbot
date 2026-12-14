"""
src/evaluation/agent_simulated_user.py
───────────────────────────────────
Deterministic scripted-user turns for src/evaluation/agent_kpi.py, over the
KPI harness's scenario set. See
src/schema/agent_eval.py::InstructionVariant's docstring for why this
chunks an AgentScenario's already-joined `text` by sentence boundary
instead of a true subject/body split.

No LLM, no randomness: SimulatedUser.message_for_turn(n) is a pure function
of (scenario.text, variant, n), so re-running the same scenario+variant
produces byte-identical turns: required for the harness's runs to be
reproducible.
"""

from __future__ import annotations

import re

from src.schema.agent_eval import AgentScenario, InstructionVariant
from src.schema.chat import COMPONENT_TARGET, DIFFERENT_PRODUCT, PAIR_SEPARATOR, PRODUCT_TARGET, ROUTING_TARGETS
from src.schema.display_names import KPI_LEVELS

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Returned once a scenario's variant has no more held-back text to release. The
# English wording matches the KPI harness's scenario-set specification.
# Since 2026-10-17 every scripted reply is written in the scenario's language
# (ANSWER_LANGUAGES): the assistant's readers had otherwise only ever been tested
# on English replies, although three quarters of the scenarios are not English.
# answer_language="en" reproduces the earlier, English-only runs.
NOTHING_LEFT_RESPONSE = "I don't know"
ANSWER_LANGUAGES = ("en", "de", "es", "fr", "pt")
# answer_language for the ticket's own language (the default).
SCENARIO_LANGUAGE = "scenario"
_NOTHING_LEFT: dict[str, str] = {
    "en": NOTHING_LEFT_RESPONSE,
    "de": "Das weiß ich nicht",
    "es": "No lo sé",
    "fr": "Je ne sais pas",
    "pt": "Não sei",
}
# "{head}: ..." keeps the name of the target the assistant asked about, so a reply
# to several targets stays readable per target in every language.
_NOT_SURE: dict[str, str] = {
    "en": "{head}: I am not sure.",
    "de": "{head}: Da bin ich mir nicht sicher.",
    "es": "{head}: No estoy seguro.",
    "fr": "{head}: Je ne suis pas sûr.",
    "pt": "{head}: Não tenho a certeza.",
}
_NONE_OF_THESE: dict[str, str] = {
    "en": "{head}: none of these.",
    "de": "{head}: keine davon.",
    "es": "{head}: ninguna de estas.",
    "fr": "{head}: aucune de ces options.",
    "pt": "{head}: nenhuma destas.",
}

# How much the scripted customer knows when the assistant asks a closed
# question about a prediction target (agent/questions.py::closed_questions):
#   "knows"    answers every target with the scenario's correct label
#   "partial"  answers priority and type, which a customer can judge, and does
#              not know the queue, which is the support organisation's own split
#   "none"     answers NOTHING_LEFT_RESPONSE to everything
# These are src.schema.display_names.KPI_LEVELS, most to least; the default is the first.
DEFAULT_ANSWERS = KPI_LEVELS[0]
# The (l1, l2) routing pair (src/schema/chat.py::ROUTING_TARGET) is the support
# organisation's split too.
_UNKNOWN_TO_CUSTOMER = {"partial": ("queue", "l1", "l2", *ROUTING_TARGETS)}


def _routing_gold(head: str, gold: dict[str, str], offered: list[str]) -> str | None:
    """The correct answer to a routing-dialogue question, from the scenario's l1 and l2:
    the product for the product question; for the component question the correct pair
    when it is offered, else "Another product" when that is offered and the question's
    product is not the correct one."""
    l1, l2 = gold.get("l1"), gold.get("l2")
    if not l1:
        return None
    if head == PRODUCT_TARGET:
        return l1
    pair = f"{l1}{PAIR_SEPARATOR}{l2}"
    named = {o.split(PAIR_SEPARATOR)[0] for o in offered if PAIR_SEPARATOR in o}
    if pair in offered or not (DIFFERENT_PRODUCT in offered and l1 not in named):
        return pair
    return DIFFERENT_PRODUCT

# How a known answer is worded:
#   "label"    the option's own text ("priority: high") - readable without a model
#   "natural"  a sentence that describes the option without naming it, where one
#              is scripted below; the option's text otherwise
ANSWER_STYLES = ("label", "natural")
DEFAULT_ANSWER_STYLE = ANSWER_STYLES[0]
_NATURAL_ANSWERS: dict[str, dict[str, dict[str, str]]] = {
    "en": {
        "priority": {
            "high": "It is urgent, it is blocking our work right now.",
            "medium": "It should be fixed soon, but we can keep working for now.",
            "low": "There is no rush, it can wait.",
        },
        "type": {
            "Incident": "Something that used to work has stopped working.",
            "Request": "Nothing is broken, I am asking for something new.",
            "Problem": "It keeps happening again and again, the cause needs to be found.",
            "Change": "I want an existing setup to be changed.",
        },
    },
    "de": {
        "priority": {
            "high": "Es ist dringend, es blockiert gerade unsere Arbeit.",
            "medium": "Es sollte bald behoben werden, aber wir können vorerst weiterarbeiten.",
            "low": "Es eilt nicht, das kann warten.",
        },
        "type": {
            "Incident": "Etwas, das bisher funktioniert hat, funktioniert nicht mehr.",
            "Request": "Es ist nichts kaputt, ich möchte etwas Neues anfragen.",
            "Problem": "Es passiert immer wieder, die Ursache muss gefunden werden.",
            "Change": "Ich möchte, dass eine bestehende Einrichtung geändert wird.",
        },
    },
    "es": {
        "priority": {
            "high": "Es urgente, ahora mismo está bloqueando nuestro trabajo.",
            "medium": "Debería resolverse pronto, pero por ahora podemos seguir trabajando.",
            "low": "No hay prisa, puede esperar.",
        },
        "type": {
            "Incident": "Algo que antes funcionaba ha dejado de funcionar.",
            "Request": "No hay nada roto, estoy pidiendo algo nuevo.",
            "Problem": "Sucede una y otra vez, hay que encontrar la causa.",
            "Change": "Quiero que se cambie una configuración existente.",
        },
    },
    "fr": {
        "priority": {
            "high": "C'est urgent, cela bloque notre travail en ce moment.",
            "medium": "Cela devrait être corrigé bientôt, mais nous pouvons continuer à travailler pour l'instant.",
            "low": "Rien ne presse, cela peut attendre.",
        },
        "type": {
            "Incident": "Quelque chose qui fonctionnait a cessé de fonctionner.",
            "Request": "Rien n'est cassé, je demande quelque chose de nouveau.",
            "Problem": "Cela se reproduit sans cesse, il faut en trouver la cause.",
            "Change": "Je souhaite qu'une configuration existante soit modifiée.",
        },
    },
    "pt": {
        "priority": {
            "high": "É urgente, está a bloquear o nosso trabalho neste momento.",
            "medium": "Deve ser resolvido em breve, mas por enquanto podemos continuar a trabalhar.",
            "low": "Não há pressa, pode esperar.",
        },
        "type": {
            "Incident": "Algo que funcionava deixou de funcionar.",
            "Request": "Nada está avariado, estou a pedir algo novo.",
            "Problem": "Acontece repetidamente, é preciso encontrar a causa.",
            "Change": "Quero que uma configuração existente seja alterada.",
        },
    },
}


def _sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p for p in parts if p]


def _contiguous_chunks(items: list[str], n: int) -> list[str]:
    """Split items into up to n contiguous, roughly-equal groups (preserving
    order), joined back into one string per group. Fewer than n groups if
    there aren't enough items to fill every group."""
    if not items:
        return []
    n = min(n, len(items))
    base, extra = divmod(len(items), n)
    chunks: list[str] = []
    idx = 0
    for i in range(n):
        size = base + (1 if i < extra else 0)
        group = items[idx : idx + size]
        idx += size
        if group:
            chunks.append(" ".join(group))
    return chunks


def build_turn_chunks(text: str, variant: InstructionVariant) -> list[str]:
    """The deterministic, ordered sequence of user-message chunks for one
    (text, variant) pair. Concatenating the chunks in order reconstructs the
    original text (modulo whitespace from sentence-joining)."""
    if variant is InstructionVariant.COMPLETE:
        return [text]

    sentences = _sentences(text)
    if not sentences:
        # No sentence-ending punctuation found (e.g. a one-line ticket) --
        # fall back to sending it whole rather than producing zero chunks.
        return [text]

    if variant is InstructionVariant.TERSE:
        head, rest = sentences[0], sentences[1:]
        return [head] + ([" ".join(rest)] if rest else [])

    if variant is InstructionVariant.DRIP:
        return _contiguous_chunks(sentences, n=3)

    raise ValueError(f"Unknown InstructionVariant: {variant!r}")


class SimulatedUser:
    """Deterministic scripted user for one AgentScenario run. Call
    message_for_turn(0) for the first (unprompted) user message, then
    message_for_turn(1), message_for_turn(2), ... each time the agent asks a
    clarifying question -- turns beyond the scenario's held-back text return
    NOTHING_LEFT_RESPONSE indefinitely, so a caller can keep calling without
    special-casing exhaustion."""

    def __init__(
        self,
        scenario: AgentScenario,
        variant: InstructionVariant,
        answers: str = DEFAULT_ANSWERS,
        answer_style: str = DEFAULT_ANSWER_STYLE,
        answer_language: str = SCENARIO_LANGUAGE,
    ):
        if answers not in KPI_LEVELS:
            raise ValueError(f"answers must be one of {KPI_LEVELS}, got {answers!r}")
        if answer_style not in ANSWER_STYLES:
            raise ValueError(f"answer_style must be one of {ANSWER_STYLES}, got {answer_style!r}")
        self.scenario = scenario
        self.variant = variant
        self.answers = answers
        self.answer_style = answer_style
        # "scenario" = the ticket's own language; a code from ANSWER_LANGUAGES forces that
        # language ("en" reproduces the runs before 2026-10-17). A scenario language
        # outside ANSWER_LANGUAGES falls back to English.
        if answer_language != SCENARIO_LANGUAGE and answer_language not in ANSWER_LANGUAGES:
            raise ValueError(
                f"answer_language must be {SCENARIO_LANGUAGE!r} or one of {ANSWER_LANGUAGES}, got {answer_language!r}"
            )
        lang = scenario.language if answer_language == SCENARIO_LANGUAGE else answer_language
        self.lang = lang if lang in ANSWER_LANGUAGES else "en"
        self.chunks: list[str] = build_turn_chunks(scenario.text, variant)

    def message_for_turn(self, turn_index: int) -> str:
        """The customer's message for turn `turn_index` (0-based): the next text chunk while chunks
        remain, then "I don't know" in self.lang (the scenario's language unless answer_language
        sets one; English outside ANSWER_LANGUAGES)."""
        if turn_index < len(self.chunks):
            return self.chunks[turn_index]
        return _NOTHING_LEFT[self.lang]

    def reply_to_questions(self, heads: list[str], options: dict[str, list[str]]) -> str:
        """The reply to one message of closed questions: one sentence per asked
        target, deterministic like every other turn. A target is answered with
        the scenario's correct label when the customer knows it (self.answers)
        AND the label is among the options offered; a correct label that was
        not offered is answered with "none of these", since a customer cannot
        choose what is not there."""
        if self.answers == "none":
            return _NOTHING_LEFT[self.lang]
        unknown = _UNKNOWN_TO_CUSTOMER.get(self.answers, ())
        natural = _NATURAL_ANSWERS[self.lang]
        sentences = []
        for head in heads:
            offered = options.get(head) or []
            gold = (
                _routing_gold(head, self.scenario.gold, offered)
                if head in (PRODUCT_TARGET, COMPONENT_TARGET)
                else self.scenario.gold.get(head)
            )
            if head in unknown or gold is None:
                sentences.append(_NOT_SURE[self.lang].format(head=head))
            elif offered and gold not in offered:
                sentences.append(_NONE_OF_THESE[self.lang].format(head=head))
            elif self.answer_style == "natural" and gold in natural.get(head, {}):
                sentences.append(natural[head][gold])
            else:
                sentences.append(f"{head}: {gold}.")
        return " ".join(sentences)
