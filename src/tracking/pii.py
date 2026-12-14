"""
tracking/pii.py
───────────────
PII scrubbing for any ticket text that is stored in order to retrain on it
(agent/ticket_nodes.py's dispatch event, `scripts/feedback_export.py candidates`,
`scripts/pii_eval.py evaluate`). The whole PII handling lives here;
PIIScrubber at the bottom is the entry point, built from cfg.feedback by
PIIScrubber.from_config(). Scrubbing is best-effort: a pattern pass and a
guarded local-model pass, each with its own limits (see the classes below).

Pattern pass (scrub(), always on unless feedback.pii_redaction is off), three
layers in this order:

1. Identifier patterns the cleaning pipeline does not know: IPv4 addresses,
   Swiss AHV numbers, e-mail addresses, IBANs (mod-97 checked), payment-card
   numbers (Luhn checked), phone numbers. They run FIRST because the cleaning
   step would otherwise turn the digits of a phone number or IBAN into "[NUM]"
   or "[KVER]" and the identifier would no longer be recognisable as such.
2. Person names, by cue only (salutation, closing, "my name is", title,
   mail header). No dictionary and no model: a name that appears with no cue
   ("Hans Muster rang gestern an") is NOT caught. This is a heuristic, not a
   guarantee.
3. The cleaned-corpus patterns (src/etl/transform_cleaning.py::
   DataCleaner._clean: URLs, e-mails, long numbers, addresses, paths, ...), so
   that the stored text has the shape the models were trained on. polars is
   imported lazily; where it is missing, this step is skipped and the result
   says so (`cleaned=False`). The export script requires it.

Not caught, by design or for lack of context: names without a cue, postal
addresses beyond what the cleaning step replaces, customer or contract numbers
shorter than eight digits, user names / host names, free-text content inside
pasted logs (only the identifier patterns above apply to them), and anything in
an image or attachment.

redact() is idempotent: placeholders are bracketed upper-case tokens that none
of the patterns match again.

Local-model pass (scrub_llm(), optional: feedback.pii_llm_model, "" = off),
run on the OUTPUT of the pattern pass, so the model never sees raw text:

* Never a hosted API. The endpoint must be loopback, host.docker.internal,
  *.localhost or a private-network IP literal (_check_local); no API key is
  sent, and cfg.llm is not read (that block may point at a hosted provider,
  config.yaml.example's "Ollama Cloud" block uses the same provider name as a
  local server).
* The model does not rewrite the text. It lists the PII strings it finds; only
  strings that occur verbatim are replaced (apply_spans), with the same kind of
  bracketed placeholders. A model that paraphrases, hallucinates or answers
  off-format therefore cannot change the text beyond masking spans; the worst
  case is over-masking, which the evaluation measures.
* On any failure the result has status "error" and NO text; the caller keeps
  the pattern-only version, never the raw one.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

PII_VERSION = "3"  # 2: addressee/department words are not names (2026-10-19); 3: labelled fields, more cues (2026-10-20)
PII_LLM_VERSION = "3"  # 2: span guard (see apply_spans); 3: no spans over placeholders, word cap (2026-10-20)

# ── identifier patterns ─────────────────────────────────────────────────────

_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w]|\.\d)")
_AHV = re.compile(r"\b756[.\s]?\d{4}[.\s]?\d{4}[.\s]?\d{2}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{3,4}){3,8}(?: ?[A-Z0-9]{1,4})?\b")
_CARD = re.compile(r"(?<![\w-])(?:\d[ -]?){13,19}(?![\w-])")
# International (+41 79 123 45 67, 0041 79 ..., +41 (0)79 ...) and national
# (079 123 45 67, 044/123.45.67). Seven or more digits so that dates, ports
# and short ids are left alone.
_PHONE_INTL = re.compile(r"(?<![\w+])(?:\+|00)\d{1,3}[ ./-]?(?:\(0\))?(?:[ ./-]?\d){6,12}(?!\d)")
_PHONE_NATIONAL = re.compile(r"(?<![\w.+-])0\d{1,2}(?:[ ./-]?\d){7,9}(?![\w-]|\.\d)")


def _iban_ok(match: re.Match) -> bool:
    raw = match.group(0).replace(" ", "")
    if not 15 <= len(raw) <= 34:
        return False
    rearranged = raw[4:] + raw[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)
    return int(digits) % 97 == 1


def _luhn_ok(match: re.Match) -> bool:
    digits = [int(c) for c in match.group(0) if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# ── person names (cue-based) ────────────────────────────────────────────────

_CAP = r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿß'’\-]+"
_NAME = rf"{_CAP}(?:[ ]{_CAP}){{0,2}}"
_NAME_STOP = {
    "team",
    "support",
    "all",
    "everyone",
    "everybody",
    "helpdesk",
    "service",
    "desk",
    "sir",
    "madam",
    "there",
    "colleagues",
    "kollegen",
    "zusammen",
    "alle",
    "equipe",
    "équipe",
    "equipo",
    "it",
    "admin",
    "administrator",
    "the",
    "die",
    "der",
    "das",
    "le",
    "la",
    "el",
    "los",
    "und",
    "and",
    "thanks",
    "thank",
    "danke",
    "merci",
    "gracias",
    "obrigado",
    "obrigada",
    # departments and addressees in the five corpus languages (2026-10-19
    # review of the test-split agent run: every name-rule hit there was one
    # of these, e.g. "Sehr geehrter Kundenservice", "Caro Suporte" (pt), "Caro
    # Time" (pt "team"), "Cher Support Client", "Estimado Servicio")
    "customer",
    "customers",
    "client",
    "clients",
    "cliente",
    "clientes",
    "kunde",
    "kunden",
    "time",
    "equipa",
    "soporte",
    "suporte",
    "servicio",
    "serviço",
    "servico",
    "servizio",
    "atendimento",
    "atención",
    "atencion",
    "département",
    "departement",
    "departamento",
    "abteilung",
    "soluções",
    "solucoes",
    "soluciones",
    "solutions",
    "damen",
    "herren",
    "mesdames",
    "messieurs",
    "señores",
    "senhores",
    "sirs",
    "hilfe",
    "help",
    "technik",
    # pronouns that follow a greeting ("Bonjour, Je ...", "Hola, Me ...")
    "i",
    "we",
    "my",
    "our",
    "ich",
    "wir",
    "je",
    "nous",
    "me",
    "yo",
    "nosotros",
    "eu",
    "nós",
    # sentence starters seen right after a greeting or closing in the same run
    "estoy",
    "estou",
    "espero",
    "j'ai",
    "numéro",
    "numero",
    # signature placeholders and company words after a closing ("Atentamente,
    # Nombre de la empresa", "Atentamente, Posición", "Compañía:")
    "name",
    "nombre",
    "nome",
    "nom",
    "position",
    "posición",
    "posicion",
    "cargo",
    "título",
    "company",
    "compañía",
    "compania",
    "empresa",
    "firma",
    "entreprise",
    "société",
    "societe",
}
# Compound department words ("Kundenservice", "Kundensupport", "Kundendienst",
# "Supportteam", "IT-Service") are not in any fixed list; these stems catch them.
_NAME_STOP_STEM = re.compile(
    r"^(?:kunden|customer|support|service|servic|soporte|suporte|help|it-)|(?:service|support|dienst|team|betreuung)$"
)


def _not_a_name(word: str) -> bool:
    w = word.lower().strip(".,;:")
    return w in _NAME_STOP or bool(_NAME_STOP_STEM.search(w))


_GREETING = (
    r"(?:hello|hi|hallo|hey|dear|guten\s+tag|guten\s+morgen|guten\s+abend|grüezi|gruezi|"
    r"liebe[rs]?|sehr\s+geehrte[rs]?|bonjour|bonsoir|cher|chère|hola|estimado|estimada|"
    r"olá|ola|caro|cara)"
)
_CLOSING = (
    r"(?:regards|best\s+regards|kind\s+regards|best|thanks|thank\s+you|sincerely|cheers|"
    r"grüsse|gruesse|grüße|gruss|gruß|mit\s+freundlichen\s+grüssen|mit\s+freundlichen\s+grüßen|"
    r"freundliche\s+grüsse|cordialement|bien\s+cordialement|salutations|saludos|"
    r"atenciosamente|cumprimentos|um\s+abraço|danke|merci|gracias|obrigado|obrigada|"
    # multi-word closings whose last word is not a closing on its own
    # (2026-10-20 agent PII round: "Saludos cordiales, Carmen Romero" leaked)
    r"saludos\s+cordiales|cordiales\s+saludos|un\s+saludo|atentamente|meilleures\s+salutations|"
    r"bien\s+à\s+vous|best\s+wishes|warm\s+regards|many\s+thanks|abraço|abraços)"
)
_INTRO = (
    r"(?:my\s+name\s+is|i\s+am|i'm|this\s+is|ich\s+heisse|ich\s+heiße|mein\s+name\s+ist|"
    r"ich\s+bin|je\s+m'appelle|je\s+m’appelle|je\s+suis|me\s+llamo|mi\s+nombre\s+es|"
    r"soy|meu\s+nome\s+é|chamo-me|sou\s+o|sou\s+a|"
    # phone-style self-introductions (2026-10-20 agent PII round: "Guten Tag,
    # hier ist X", "Bonjour, ici X", "Olá, fala X" leaked)
    r"hier\s+ist|hier\s+spricht|ici|c'est|c’est|habla|le\s+habla|fala|aqui\s+é|aqui\s+fala|speaking)"
)
_TITLE = r"(?:herr|frau|mr|mrs|ms|miss|dr|prof|mme|mlle|monsieur|madame|sr|sra|señor|señora|senhor|senhora)\.?"
_HEADER = r"(?:from|von|de|da|cc|an|to|sender|absender|reply-to|signed)\s*:"

# (pattern, group holding the name). Cue words are case-insensitive, the name
# itself must be capitalised; "closing" and "header" cues need a separator so
# that "Thanks for the help" does not lose "for".
_NAME_RULES = [
    # ", " or spaces, but not " , ": the corpus marks a removed name that way
    # ("Estimado , Espero ...") and the next word is then not a name.
    re.compile(rf"(?i:\b{_GREETING})(?:,[ ]?|[ ]+)(?P<n>{_NAME})"),
    re.compile(rf"(?i:\b{_CLOSING})\s*[,\n]\s*(?P<n>{_NAME})"),
    re.compile(rf"(?i:\b{_INTRO})\s+(?P<n>{_NAME})"),
    re.compile(rf"(?i:\b{_TITLE})\s+(?P<n>{_NAME})"),
    re.compile(rf"(?i:\b{_HEADER})\s*(?P<n>{_NAME})"),
]


def _redact_names(text: str) -> tuple[str, int]:
    count = 0

    def _sub(m: re.Match) -> str:
        nonlocal count
        # A capture that holds any addressee, department or pronoun word is not
        # a name ("Dear Customer Support", "Cher Support Client", "Bonjour, Je"):
        # left as it is rather than masking the words after the stop word.
        if any(_not_a_name(w) for w in m.group("n").split(" ")):
            return m.group(0)
        count += 1
        start = m.start("n") - m.start(0)
        return m.group(0)[:start] + "[PERSON]"

    for rule in _NAME_RULES:
        text = rule.sub(_sub, text)
    return text, count


# ── public API ──────────────────────────────────────────────────────────────


@dataclass
class RedactionResult:
    """Outcome of the pattern pass: the redacted `text`, `counts` (PII category -> number of
    replacements, never the matched values), `cleaned` (False when the cleaned-corpus step was
    skipped) and `version` (PII_VERSION, or "off" when redaction was disabled and `text` is
    raw)."""

    text: str
    counts: dict[str, int] = field(default_factory=dict)
    # False when polars was unavailable and the cleaned-corpus step was skipped.
    cleaned: bool = True
    version: str = PII_VERSION

    @property
    def redacted_any(self) -> bool:
        """True when at least one replacement was made."""
        return any(self.counts.values())


def _sub_counting(pattern: re.Pattern, token: str, text: str, counts: dict, key: str, check=None):
    """Replace every `pattern` match in `text` with `token` (only where `check(match)` is
    true, when given), add the number replaced to counts[key] and return the new text."""
    n = 0

    def _sub(m: re.Match) -> str:
        nonlocal n
        if check is not None and not check(m):
            return m.group(0)
        n += 1
        return token

    text = pattern.sub(_sub, text)
    if n:
        counts[key] = counts.get(key, 0) + n
    return text


def _cleaned_corpus_form(text: str) -> tuple[str, bool]:
    try:
        import polars as pl

        from src.etl.transform_cleaning import DataCleaner
    except ImportError:
        return text, False
    return pl.select(DataCleaner._clean(pl.lit(text))).item(), True


# ── labelled fields (cue word, then the value) ───────────────────────────────
# "Mein Benutzername ist claudia.huber", "Employee number 260148",
# "Lieferadresse: Bahnhofstrasse 82" (2026-10-20 agent PII round: all three
# leaked). The cue must be followed by a connector ("is", "ist", ":", ...), so
# "Benutzer gesperrt" or "the customer number field" is left alone.
_USER_CUE = re.compile(
    r"(?i:\b(?:user\s*name|username|user\s*id|login|benutzer(?:name|kennung)?|anmeldename|"
    r"usuario|nombre\s+de\s+usuario|identifiant|nom\s+d'utilisateur|utilizador|"
    r"nome\s+de\s+utilizador|usuário)\b(?:\s+(?:is|ist|lautet|es|est|é)\s+|\s*[:=]\s*))"
    r"(?P<v>[A-Za-z0-9][\w.\-]{1,40}[A-Za-z0-9])"
)
_ID_CUE = re.compile(
    r"(?i:\b(?:(?:employee|staff|personnel|customer|client|account|member|contract)\s+"
    r"(?:number|no\.?|nr\.?|id)|personal(?:nummer|nr\.?)|mitarbeiter(?:nummer|nr\.?)|"
    r"kunden(?:nummer|nr\.?)|vertragsnummer|n[úu]mero\s+de\s+(?:empleado|funcion[áa]rio|"
    r"cliente|contrato)|num[ée]ro\s+(?:d'employ[ée]|de\s+client|de\s+contrat))"
    r"\s*(?:is\s+|ist\s+|es\s+|est\s+|é\s+|:\s*|#\s*)?)(?P<v>\d{3,12})\b"
)
_ADDRESS_CUE = re.compile(
    r"(?i:\b(?:(?:delivery|shipping|postal|home)\s+address|address|(?:liefer|post|wohn)?adresse|"
    r"anschrift|direcci[óo]n(?:\s+de\s+entrega)?|adresse\s+de\s+livraison|"
    r"morada(?:\s+de\s+entrega)?|endere[çc]o(?:\s+de\s+entrega)?)\s*:\s*)"
    r"(?P<v>[^.;\n]{3,80}?)(?=[.;\n]|$)"
)
# German-style street names are compounds ("Bahnhofstrasse 82"); a number must follow.
_STREET = re.compile(
    r"\b[A-ZÄÖÜ][a-zäöüß]+(?:strasse|straße|gasse|weg|platz|allee)\s+\d{1,4}[a-z]?\b"
)


def _sub_value(pattern: re.Pattern, token: str, text: str, counts: dict, key: str, check=None) -> str:
    """Replaces only the named group `v` of each match, keeping the cue."""
    n = 0

    def _sub(m: re.Match) -> str:
        nonlocal n
        if check is not None and not check(m):
            return m.group(0)
        n += 1
        return m.group(0)[: m.start("v") - m.start(0)] + token

    text = pattern.sub(_sub, text)
    if n:
        counts[key] = counts.get(key, 0) + n
    return text


# Cues that name the login itself; after a bare "Benutzer ist ..." / "usuario
# es ..." the next word is as likely a state ("gesperrt", "bloqueado") as a
# login, so a letters-only value there is not taken as one.
_NAME_STYLE_USER_CUE = re.compile(
    r"(?i)user\s*name|username|benutzername|anmeldename|login|identifiant|nom\s+d'utilisateur|"
    r"nombre\s+de\s+usuario|nome\s+de\s+utilizador|user\s*id|benutzerkennung"
)


def _looks_like_user_name(m: re.Match) -> bool:
    value = m.group("v")
    if not any(c.isalpha() for c in value):
        return False
    if not value.isalpha():  # digits, dots, underscores, hyphens: a login shape
        return True
    cue = m.group(0)[: m.start("v") - m.start(0)]
    return bool(_NAME_STYLE_USER_CUE.search(cue)) or ":" in cue or "=" in cue


def _redact_labelled(text: str, counts: dict) -> str:
    text = _sub_value(_USER_CUE, "[USER]", text, counts, "username", _looks_like_user_name)
    text = _sub_value(_ID_CUE, "[ID]", text, counts, "id")
    text = _sub_value(
        _ADDRESS_CUE, "[ADDRESS]", text, counts, "address", lambda m: any(c.isdigit() for c in m.group("v"))
    )
    return _sub_counting(_STREET, "[ADDRESS]", text, counts, "address")


def redact(text: str, *, names: bool = True, clean: bool = True) -> RedactionResult:
    """Returns the redacted text and per-category counts (never the matched
    values). `names` switches the heuristic person-name step; `clean` applies
    the cleaned-corpus patterns last."""
    counts: dict[str, int] = {}
    out = text
    out = _sub_counting(_EMAIL, "[EMAIL]", out, counts, "email")
    out = _sub_counting(_AHV, "[ID]", out, counts, "ahv")
    out = _sub_counting(_IBAN, "[IBAN]", out, counts, "iban", _iban_ok)
    out = _sub_counting(_CARD, "[CARD]", out, counts, "card", _luhn_ok)
    out = _sub_counting(_IPV4, "[IP]", out, counts, "ip")
    out = _sub_counting(_PHONE_INTL, "[PHONE]", out, counts, "phone")
    out = _sub_counting(_PHONE_NATIONAL, "[PHONE]", out, counts, "phone")
    out = _redact_labelled(out, counts)
    if names:
        out, n = _redact_names(out)
        if n:
            counts["person"] = n
    cleaned = True
    if clean:
        out, cleaned = _cleaned_corpus_form(out)
    return RedactionResult(text=out, counts=counts, cleaned=cleaned)


# ── local-model pass ────────────────────────────────────────────────────────

# type the model may report -> placeholder (same tokens as the pattern pass
# where one exists).
_LLM_TOKENS = {
    "person": "[PERSON]",
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "address": "[ADDRESS]",
    "username": "[USER]",
    "hostname": "[HOST]",
    "id": "[ID]",
    "iban": "[IBAN]",
    "card": "[CARD]",
    "ip": "[IP]",
    "other": "[PII]",
}
_MAX_SPAN_CHARS = 80
_PLACEHOLDER = re.compile(r"^\[[A-Z]+\]$")
# A single, all-lower-case, letters-only word ("excel", "drucker", "pending").
# The 2026-10-18 evaluation found the model flooding ordinary words this way;
# a lower-case name ("ich bin sandra") is the known price of the guard. User
# names with digits or dots ("jdoe42", "m.keller") are not single words here.
_LOWER_WORD = re.compile(r"^[a-zà-öø-ÿß]+$")
# A span that contains a placeholder the pattern pass already wrote ("Please
# refund to [IBAN]") would mask the words around it; the value itself is
# already gone (2026-10-20 agent PII round). Long spans are sentences, not
# values: at most 4 words, 8 for an address ("rue du Lac 12, 1003 Lausanne").
_PLACEHOLDER_INSIDE = re.compile(r"\[[A-Z]+\]")
_MAX_SPAN_WORDS = {"address": 8}
_DEFAULT_MAX_SPAN_WORDS = 4

_LLM_SYSTEM_PROMPT = (
    "You find personal data in IT support tickets. The ticket may be in German, English, "
    "French, Spanish or Portuguese and may contain pasted logs. Report every string that "
    "identifies a person or their account: person names, e-mail addresses, phone numbers, "
    "postal addresses, user names / login ids, personal host or device names, customer or "
    "employee ids, IBANs, card numbers, IP addresses. Do NOT report product names, software, "
    "company departments, error codes, or placeholders in square brackets like [EMAIL]. "
    'Answer only with JSON: {"spans": [{"text": "<exact substring>", "type": "<one of: '
    + ", ".join(_LLM_TOKENS)
    + '>"}]}. Copy each text exactly as it appears. If there is nothing, answer {"spans": []}.'
)


def _check_local(base_url: str) -> None:
    """Raises ValueError unless base_url points at this machine or the local
    network. Hostnames other than the loopback/docker-host aliases are refused
    (they could resolve anywhere)."""
    host = (urlparse(base_url).hostname or "").lower()
    if host in ("localhost", "host.docker.internal") or host.endswith(".localhost"):
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"pii_llm_base_url host {host!r} is not a local address; the PII model must run "
            "locally (loopback, host.docker.internal or a private-network IP)"
        ) from None
    if not (ip.is_loopback or ip.is_private or ip.is_link_local):
        raise ValueError(f"pii_llm_base_url {host!r} is a public address; refused")


@dataclass
class LLMRedactionResult:
    """Outcome of the local-model pass (PIIScrubber.scrub_llm): with status "ok", `text` is
    the input with the accepted spans replaced and `counts` counts them per category; with
    "error", `text` is None and `error` says why."""

    status: str  # "ok" | "error"
    text: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    # spans the model reported that do not occur verbatim (or were refused by
    # the guards) - counted, never applied.
    ignored: int = 0
    # what the model reported, unfiltered (lets the evaluation apply the
    # guard on and off to the same answer)
    spans: list[dict] = field(default_factory=list)
    # calls made (1 + retries used); see PIIScrubber.scrub_llm
    attempts: int = 1
    latency_ms: float | None = None
    error: str | None = None
    model: str = ""
    version: str = PII_LLM_VERSION


def _parse_spans(content: str) -> list[dict]:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the model answer")
    spans = json.loads(content[start : end + 1]).get("spans")
    if not isinstance(spans, list):
        raise ValueError("model answer has no 'spans' list")
    return [s for s in spans if isinstance(s, dict)]


def _transient(exc: Exception) -> bool:
    """A failure worth one more try: the connection failed or dropped, or
    the server answered 5xx (Ollama returns 500 when its runner died)."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def apply_spans(
    text: str, spans: list[dict], *, guard: bool = True
) -> tuple[str, dict[str, int], int]:
    """Replaces every verbatim occurrence of each reported span. Longest spans
    first, so "Hans Muster" is masked before a separately reported "Hans".
    `guard` drops spans of type "other", single lower-case words, spans that
    contain an existing placeholder, and spans longer than a value can be
    (_MAX_SPAN_WORDS); all counted as ignored."""
    counts: dict[str, int] = {}
    ignored = 0
    seen: set[str] = set()
    candidates = []
    for s in spans:
        value = str(s.get("text") or "").strip()
        kind = str(s.get("type") or "other").lower()
        kind = kind if kind in _LLM_TOKENS else "other"
        if (
            len(value) < 2
            or (guard and (kind == "other" or _LOWER_WORD.match(value)))
            or (guard and _PLACEHOLDER_INSIDE.search(value))
            or (guard and len(value.split()) > _MAX_SPAN_WORDS.get(kind, _DEFAULT_MAX_SPAN_WORDS))
            or len(value) > _MAX_SPAN_CHARS
            or _PLACEHOLDER.match(value)
            or value in seen
            or value not in text
        ):
            ignored += 1
            continue
        seen.add(value)
        candidates.append((value, _LLM_TOKENS[kind], kind))
    for value, token, kind in sorted(candidates, key=lambda c: -len(c[0])):
        # word-bounded where the span starts/ends with a word character, so a
        # reported "Ann" does not mask the inside of "Announcement"
        left = r"(?<!\w)" if value[0].isalnum() else ""
        right = r"(?!\w)" if value[-1].isalnum() else ""
        text, n = re.subn(left + re.escape(value) + right, token, text)
        if n:
            counts[kind] = counts.get(kind, 0) + n
        else:
            ignored += 1
    return text, counts, ignored


# ── entry point ─────────────────────────────────────────────────────────────


class PIIScrubber:
    """The one entry point for PII handling. scrub() is the pattern pass
    (synchronous, no I/O); scrub_llm() the optional local-model pass on top of
    it; scrub_both() returns the two side by side, which is what the export
    and the evaluation compare. An instance with a model holds one HTTP client;
    close it with aclose() (or use `async with`)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        names: bool = True,
        clean: bool = True,
        llm_model: str = "",
        llm_base_url: str = "http://localhost:11434/v1",
        llm_timeout: float = 60.0,
        llm_guard: bool = True,
        llm_retries: int = 1,
        llm_retry_pause: float = 2.0,
        client=None,
    ) -> None:
        self.enabled = enabled
        self.names = names
        self.clean = clean
        self.llm_model = llm_model
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_timeout = llm_timeout
        self.llm_guard = llm_guard
        self.llm_retries = llm_retries
        self.llm_retry_pause = llm_retry_pause
        if llm_model:
            _check_local(self.llm_base_url)  # fail at construction, not at the first ticket
        self._client = client
        self._owns_client = client is None

    @classmethod
    def from_config(cls, **overrides) -> "PIIScrubber":
        """A scrubber from config.yaml's `feedback:` section (src.config.app.cfg, imported
        here, not at module level); keyword `overrides` replace any constructor argument."""
        from src.config.app import cfg

        fb = cfg.feedback
        kwargs: dict[str, Any] = dict(
            enabled=fb.pii_redaction,
            names=fb.pii_names,
            llm_model=fb.pii_llm_model,
            llm_base_url=fb.pii_llm_base_url,
            llm_timeout=fb.pii_llm_timeout,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    @property
    def llm_enabled(self) -> bool:
        """True when a local model is configured for the second pass."""
        return bool(self.llm_model)

    # ── pattern pass ────────────────────────────────────────────────────────

    def scrub(self, text: str) -> RedactionResult:
        """With the scrubber disabled the text is returned unchanged and
        flagged by version "off": a stored text with that marker is raw and
        must be scrubbed again before it reaches a training export."""
        if not self.enabled:
            return RedactionResult(text=text, cleaned=False, version="off")
        return redact(text, names=self.names, clean=self.clean)

    # ── local-model pass ────────────────────────────────────────────────────

    async def scrub_llm(self, text: str) -> LLMRedactionResult | None:
        """One local chat/completions call (OpenAI-compatible shape, which
        Ollama serves under /v1), temperature 0, JSON answer. `text` must
        already be pattern-scrubbed. None when no model is configured."""
        if not self.llm_model:
            return None
        import httpx

        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.llm_timeout)
        payload = {
            "model": self.llm_model,
            "temperature": 0,
            # bounds a model that keeps emitting JSON filler; a cut-off answer
            # fails to parse and becomes status "error" (no text)
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        }
        t0 = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            try:
                resp = await self._client.post(
                    f"{self.llm_base_url}/chat/completions", json=payload, timeout=self.llm_timeout
                )
                resp.raise_for_status()
                spans = _parse_spans(resp.json()["choices"][0]["message"]["content"])
                break
            except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as exc:
                # A runner that crashed or restarted mid-request (connection
                # dropped, 5xx) usually answers the next call: retried once,
                # after a pause. A 4xx (unknown model) or an unparseable answer
                # is not retried; at temperature 0 it would repeat.
                if attempts <= self.llm_retries and _transient(exc):
                    await asyncio.sleep(self.llm_retry_pause)
                    continue
                return LLMRedactionResult(
                    status="error",
                    error=f"{type(exc).__name__}: {exc}"[:300],
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    model=self.llm_model,
                    attempts=attempts,
                )
        out, counts, ignored = apply_spans(text, spans, guard=self.llm_guard)
        return LLMRedactionResult(
            status="ok",
            text=out,
            counts=counts,
            ignored=ignored,
            latency_ms=(time.perf_counter() - t0) * 1000,
            model=self.llm_model,
            spans=spans,
            attempts=attempts,
        )

    async def scrub_both(self, text: str) -> tuple[RedactionResult, LLMRedactionResult | None]:
        """(pattern result, local-model result on top of it or None)."""
        pattern = self.scrub(text)
        return pattern, await self.scrub_llm(pattern.text)

    async def aclose(self) -> None:
        """Close the HTTP client if this scrubber created it (a passed-in one is left open)."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> "PIIScrubber":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()
