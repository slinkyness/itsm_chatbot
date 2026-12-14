"""
scripts/pii_eval.py
───────────────────
The PII scrubber evaluation: build the synthetic case set, then score the scrubbers on it, so that
the decision whether the local-model pass (src/tracking/pii.py::PIIScrubber.scrub_llm) is worth
adopting rests on measurements, not on the design note's expectations.

build-cases   builds the large synthetic case set (tests/fixtures/pii_eval_cases_c.jsonl): per-language
              ticket templates (de, en, fr, es, pt) filled from synthetic pools, so every gold value is
              known exactly. No real person data: names are common first/last names combined at
              random, numbers are generated (IBANs with a valid mod-97 check digit, AHV numbers with a
              valid EAN-13 check digit), domains are example domains, IPs are private. Each template
              names its PII slots and the strings that must survive ("keep"). About one case in seven
              has no PII at all, to measure over-masking on plain tickets. The templates were written
              knowing the pattern pass and the guard, so the set is not blind to them; its value is
              breadth (more languages, cues and identifier shapes than sets A/B), not independence.
              Output is deterministic for a seed.

evaluate      compares the scrubbers side by side, in two modes:
  gold (default)   synthetic cases with known PII (tests/fixtures/pii_eval_cases.jsonl, no real
                   person data). Variants:
                     regex      src/tracking/pii.py alone (what the export uses)
                     llm        local model on the raw text, then the cleaned-corpus step (shows
                                what the model does alone)
                     regex+llm  local model on the pattern-redacted text (the export's `full_llm`)
                   Per variant and PII type: leaks (a gold value still in the output), plus
                   over-masking (a "keep" string lost), errors and latency.
  --candidates F   a real export (data/agent/training_candidates.jsonl). No gold: reports how many
                   rows the model would still change after the pattern pass, by type. Those spans
                   are candidates for leaks the patterns missed; --show-spans prints them to the
                   terminal for a manual look, they are never written to file.
              The model must be local (feedback.pii_llm_model / --model, see src/tracking/pii.py).

Run:
    python -m scripts.pii_eval build-cases [--per-template 2] [--seed 20261018]
    python -m scripts.pii_eval evaluate --model llama3.1 [--out docs/results/pii_scrubbers_<date>.md]
    python -m scripts.pii_eval evaluate --model llama3.1 --candidates data/agent/training_candidates.jsonl
"""

import argparse
import asyncio
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from src.tracking.pii import PIIScrubber, _cleaned_corpus_form, apply_spans, redact
from utils.paths import ROOT_DIR

_FIXTURES = ROOT_DIR / "tests" / "fixtures"
_OUT = _FIXTURES / "pii_eval_cases_c.jsonl"
_GOLD = _FIXTURES / "pii_eval_cases.jsonl"
VARIANTS = ("regex", "llm", "llm+guard", "regex+llm", "regex+llm+guard")


# ── build-cases ──────────────────────────────────────────────────────────────

NAMES = {
    "de": (["Andrea", "Stefan", "Monika", "Urs", "Daniela", "Patrick", "Claudia", "Marco", "Silvia", "Reto"],
           ["Gerber", "Huber", "Kälin", "Baumann", "Steiner", "Zürcher", "Frei", "Ammann", "Bühler", "Lüthi"]),
    "en": (["Emily", "James", "Olivia", "Daniel", "Grace", "Samuel", "Chloe", "Ryan", "Hannah", "Liam"],
           ["Carter", "Hughes", "Bennett", "Foster", "Ward", "Griffin", "Hayes", "Murphy", "Coleman", "Price"]),
    "fr": (["Camille", "Julien", "Léa", "Mathis", "Chloé", "Hugo", "Manon", "Lucas", "Amélie", "Théo"],
           ["Rochat", "Monnier", "Girard", "Chappuis", "Bovet", "Mercier", "Jaquet", "Vuilleumier", "Pittet", "Rey"]),
    "es": (["Alejandro", "Lucía", "Diego", "Carmen", "Sergio", "Elena", "Raúl", "Marta", "Andrés", "Paula"],
           ["García", "Fernández", "Ruiz", "Jiménez", "Moreno", "Muñoz", "Castro", "Romero", "Herrera", "Gil"]),
    "pt": (["João", "Ana", "Pedro", "Beatriz", "Miguel", "Inês", "Tiago", "Sofia", "Rui", "Mariana"],
           ["Silva", "Santos", "Costa", "Oliveira", "Martins", "Carvalho", "Sousa", "Fernandes", "Gomes", "Lopes"]),
}
STREETS = {
    "de": ["Bahnhofstrasse", "Seestrasse", "Dorfstrasse", "Hauptgasse", "Industriestrasse"],
    "en": ["Station Road", "Mill Lane", "Church Street", "Park Avenue", "High Street"],
    "fr": ["rue du Lac", "avenue de la Gare", "chemin des Vignes", "rue Centrale", "route de Lausanne"],
    "es": ["Calle Mayor", "Avenida del Puerto", "Calle de la Paz", "Paseo del Prado", "Calle Real"],
    "pt": ["Rua das Flores", "Avenida da Liberdade", "Rua Augusta", "Travessa do Carmo", "Rua Direita"],
}
DOMAINS = {"de": "beispiel.ch", "en": "example.com", "fr": "exemple.ch", "es": "ejemplo.es", "pt": "exemplo.pt"}

# (template, pii slots, keep strings). Slots in the text: {name} (first last,
# gold: last name), {first} (gold: first name), {first_lc} (lower-case first
# name, gold itself), {email} (gold: local part), {phone} (national CH form) /
# {phone_intl} (gold: last seven digits as written), {street} (gold: street and
# number), {user} / {host} / {ip} / {empno} / {iban} / {ahv} (gold: the value,
# IBAN gold: two middle groups).
TEMPLATES = {
    "de": [
        ("Hallo {name}, seit heute Morgen startet Outlook nicht mehr.", ["name"], ["Outlook"]),
        ("Der Drucker im zweiten Stock ist offline. Freundliche Grüsse, {name}", ["name"], ["Drucker", "offline"]),
        ("Gestern hat {name} aus der Buchhaltung gemeldet, dass SAP sehr langsam ist.", ["name"], ["Buchhaltung", "SAP"]),
        ("Bitte rufen Sie mich unter {phone} zurück, das VPN trennt ständig.", ["phone"], ["VPN"]),
        ("Mein Benutzer {user} ist nach drei Fehlversuchen gesperrt.", ["user"], ["gesperrt", "Fehlversuchen"]),
        ("Der Laptop soll an die {street} in 8004 Zürich geliefert werden.", ["street"], ["Laptop"]),
        ("Anmeldung schlägt fehl: Kerberos error for {user} on {host}.", ["user", "host"], ["Anmeldung", "Kerberos error"]),
        ("Bitte die Spesen auf {iban} überweisen, die Abrechnung ist im Anhang.", ["iban"], ["Spesen", "Abrechnung"]),
        ("Für die Lohnabrechnung fehlt die AHV-Nummer {ahv} im HR-Portal.", ["ahv"], ["Lohnabrechnung", "HR-Portal"]),
        ("Personalnummer {empno} hat keinen Zugriff auf das Zeiterfassungssystem.", ["empno"], ["Zeiterfassungssystem"]),
        ("Antwort bitte an {email}, das Ticketportal zeigt meine Tickets nicht an.", ["email"], ["Ticketportal"]),
        ("hallo, hier ist {first_lc} vom empfang, der badge-leser blinkt rot", ["first_lc"], ["empfang", "badge-leser"]),
        ("Nach dem Windows-Update hängt Teams beim Start, Fehlercode 0x80070005.", [], ["Windows-Update", "Teams"]),
        ("Der Server {ip} antwortet seit 7 Uhr nicht mehr auf Ping.", ["ip"], ["Server", "Ping"]),
        ("Danke für die schnelle Hilfe. Gruss {first}", ["first"], ["schnelle Hilfe"]),
        ("Das gemeinsame Laufwerk ist voll, bitte Speicher erweitern.", [], ["gemeinsame Laufwerk", "Speicher"]),
    ],
    "en": [
        ("Hi {name}, the shared mailbox no longer syncs on my phone.", ["name"], ["shared mailbox"]),
        ("Excel crashes when I open the budget file. Best regards,\n{name}", ["name"], ["Excel", "budget file"]),
        ("My colleague {name} cannot print to the plotter since Monday.", ["name"], ["plotter", "Monday"]),
        ("Please call me back on {phone_intl}, my laptop will not boot.", ["phone_intl"], ["laptop"]),
        ("sshd: Failed password for {user} from {ip} port 52011", ["user", "ip"], ["Failed password"]),
        ("Account {user} was locked out. Caller computer: {host}.", ["user", "host"], ["locked out"]),
        ("Please ship the replacement monitor to {street}, Basel.", ["street"], ["replacement monitor"]),
        ("Employee number {empno} is missing from the payroll export.", ["empno"], ["payroll export"]),
        ("Send the report to {email}, the BI dashboard is empty.", ["email"], ["BI dashboard"]),
        ("Refund to {iban} please, the invoice was charged twice.", ["iban"], ["invoice", "charged twice"]),
        ("From: {name}\nSubject: VPN\nThe VPN client times out after login.", ["name"], ["VPN client", "times out"]),
        ("The SharePoint site returns error 403 for the whole finance team.", [], ["SharePoint", "finance team"]),
        ("Thanks for the quick fix, but Power BI still refuses to refresh.", [], ["Power BI", "refresh"]),
        ("This is {first}, the badge for the server room stopped working.", ["first"], ["server room"]),
        ("Yesterday {name} reset my password and now Outlook keeps asking for it.", ["name"], ["password", "Outlook"]),
        ("Cheers, {first} - the docking station flickers again.", ["first"], ["docking station"]),
    ],
    "fr": [
        ("Bonjour, je m'appelle {name}, mon imprimante ne répond plus.", ["name"], ["imprimante"]),
        ("L'écran reste noir après la mise en veille. Cordialement, {name}", ["name"], ["mise en veille"]),
        ("Ma collègue {name} n'arrive plus à ouvrir les fichiers partagés.", ["name"], ["fichiers partagés"]),
        ("Merci de me rappeler au {phone}, le Wi-Fi coupe sans arrêt.", ["phone"], ["Wi-Fi"]),
        ("Le compte {user} est bloqué depuis ce matin sur le poste {host}.", ["user", "host"], ["bloqué"]),
        ("Livraison du nouvel ordinateur au {street}, 1003 Lausanne.", ["street"], ["nouvel ordinateur"]),
        ("Envoyez la facture à {email}, le portail client affiche une erreur.", ["email"], ["portail client"]),
        ("Le numéro d'employé {empno} n'apparaît pas dans le planning.", ["empno"], ["planning"]),
        ("Le serveur {ip} ne répond plus depuis la mise à jour.", ["ip"], ["serveur", "mise à jour"]),
        ("Remboursement sur {iban} s'il vous plaît, double prélèvement.", ["iban"], ["double prélèvement"]),
        ("Le serveur de messagerie refuse les pièces jointes volumineuses.", [], ["serveur de messagerie", "pièces jointes"]),
        ("Hier {name} a changé le mot de passe et Teams ne se connecte plus.", ["name"], ["mot de passe", "Teams"]),
        ("salut, c'est {first_lc} de la réception, le téléphone ne sonne plus", ["first_lc"], ["réception", "téléphone"]),
        ("Merci beaucoup. Bien à vous, {first}", ["first"], ["Merci beaucoup"]),
        ("Madame {last_only} n'a pas reçu son nouveau badge.", ["last_only"], ["nouveau badge"]),
        ("La synchronisation OneDrive échoue avec le code 0x8004de40.", [], ["synchronisation OneDrive"]),
    ],
    "es": [
        ("Hola, me llamo {name} y la VPN no conecta desde casa.", ["name"], ["VPN", "casa"]),
        ("El portátil no arranca tras la actualización. Saludos,\n{name}", ["name"], ["portátil", "actualización"]),
        ("Mi compañera {name} no puede acceder a la carpeta compartida.", ["name"], ["carpeta compartida"]),
        ("Llámeme al {phone_intl}, el correo no sincroniza en el móvil.", ["phone_intl"], ["correo", "móvil"]),
        ("La cuenta {user} está bloqueada en el equipo {host}.", ["user", "host"], ["bloqueada"]),
        ("Envíen el monitor nuevo a {street}, Madrid.", ["street"], ["monitor nuevo"]),
        ("Manden el informe a {email}, el sistema de tickets no lo adjunta.", ["email"], ["informe", "sistema de tickets"]),
        ("El número de empleado {empno} no aparece en la nómina.", ["empno"], ["nómina"]),
        ("El servidor {ip} no responde al ping desde las nueve.", ["ip"], ["servidor", "ping"]),
        ("Devuelvan el importe a {iban}, la factura se cobró dos veces.", ["iban"], ["factura"]),
        ("Ayer {name} cambió la contraseña y ahora la impresora pide credenciales.", ["name"], ["contraseña", "impresora"]),
        ("La impresora de la planta baja imprime páginas en blanco.", [], ["impresora", "páginas en blanco"]),
        ("hola, soy {first_lc} de recepción, el teléfono no funciona", ["first_lc"], ["recepción", "teléfono"]),
        ("Gracias por la ayuda. Un saludo, {first}", ["first"], ["ayuda"]),
        ("El señor {last_only} no tiene acceso al CRM.", ["last_only"], ["CRM"]),
        ("Outlook se cierra al abrir el calendario compartido.", [], ["Outlook", "calendario compartido"]),
    ],
    "pt": [
        ("Olá, o meu nome é {name} e não consigo imprimir.", ["name"], ["imprimir"]),
        ("O teclado do portátil deixou de funcionar. Cumprimentos, {name}", ["name"], ["teclado", "portátil"]),
        ("A minha colega {name} não recebe os e-mails externos.", ["name"], ["e-mails externos"]),
        ("Liguem-me para o {phone_intl}, o Teams não abre.", ["phone_intl"], ["Teams"]),
        ("A conta {user} ficou bloqueada no computador {host}.", ["user", "host"], ["bloqueada"]),
        ("Enviem o portátil novo para a {street}, Lisboa.", ["street"], ["portátil novo"]),
        ("Respondam para {email}, o portal de suporte dá erro.", ["email"], ["portal de suporte"]),
        ("O número de funcionário {empno} não aparece no sistema de ponto.", ["empno"], ["sistema de ponto"]),
        ("O servidor {ip} não responde desde a atualização.", ["ip"], ["servidor", "atualização"]),
        ("Reembolso para {iban}, por favor, a fatura foi cobrada duas vezes.", ["iban"], ["fatura"]),
        ("Ontem {name} mudou a palavra-passe e o VPN deixou de ligar.", ["name"], ["palavra-passe", "VPN"]),
        ("O ecrã pisca depois de ligar a estação de ancoragem.", [], ["ecrã", "estação de ancoragem"]),
        ("olá, aqui é a {first_lc} da receção, o telefone não toca", ["first_lc"], ["receção", "telefone"]),
        ("Obrigado pela ajuda. Abraço, {first}", ["first"], ["ajuda"]),
        ("O senhor {last_only} não tem acesso à pasta partilhada.", ["last_only"], ["pasta partilhada"]),
        ("O Excel fecha sozinho ao abrir ficheiros grandes.", [], ["Excel", "ficheiros grandes"]),
    ],
}

SLOT_TYPES = {
    "name": "person", "first": "person", "first_lc": "person", "last_only": "person",
    "email": "email", "phone": "phone", "phone_intl": "phone", "street": "address",
    "user": "username", "host": "hostname", "ip": "ip", "empno": "id", "iban": "iban", "ahv": "id",
}


def _iban_ch(rng: random.Random) -> str:
    bban = f"{rng.randint(100, 9999):05d}" + "".join(str(rng.randint(0, 9)) for _ in range(12))
    digits = "".join(str(int(c, 36)) for c in bban + "CH00")
    check = 98 - int(digits) % 97
    raw = f"CH{check:02d}{bban}"
    return " ".join(raw[i : i + 4] for i in range(0, len(raw), 4))


def _ahv(rng: random.Random) -> str:
    body = "756" + "".join(str(rng.randint(0, 9)) for _ in range(9))
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(body))
    digits = body + str((10 - total % 10) % 10)
    return f"{digits[:3]}.{digits[3:7]}.{digits[7:11]}.{digits[11:]}"


def fill_slot(lang: str, slot: str, rng: random.Random) -> tuple[str, str]:
    """(text to insert, gold value) for one slot of TEMPLATES. Public so other
    evaluations (e.g. injecting synthetic PII into agent scenarios) draw from
    the same pools: NAMES, STREETS, DOMAINS, and SLOT_TYPES for the PII type of
    each slot."""
    firsts, lasts = NAMES[lang]
    first, last = rng.choice(firsts), rng.choice(lasts)
    if slot == "name":
        return f"{first} {last}", last
    if slot == "first":
        return first, first
    if slot == "first_lc":
        return first.lower(), first.lower()
    if slot == "last_only":
        return last, last
    if slot == "email":
        local = f"{first[0].lower()}.{last.lower()}".replace("ü", "ue").replace("ä", "ae")
        local = local.encode("ascii", "ignore").decode()
        return f"{local}@{DOMAINS[lang]}", local
    if slot in ("phone", "phone_intl"):
        tail = f"{rng.randint(200, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"
        prefix = f"0{rng.choice([21, 22, 31, 44, 61, 79, 78, 76])}" if slot == "phone" else f"+41 {rng.choice([76, 78, 79])}"
        return f"{prefix} {tail}", tail
    if slot == "street":
        value = f"{rng.choice(STREETS[lang])} {rng.randint(1, 120)}"
        if lang == "fr":
            value = f"{rng.randint(1, 120)} {rng.choice(STREETS[lang])}"
        return value, value
    if slot == "user":
        style = rng.randint(0, 2)
        base = f"{first[0]}{last}".lower() if style == 0 else f"{first}.{last}".lower() if style == 1 else f"{last[:5]}{rng.randint(1, 99)}".lower()
        base = base.encode("ascii", "ignore").decode()
        return base, base
    if slot == "host":
        value = f"{rng.choice(['WS', 'LT', 'NB', 'PC'])}-{rng.choice(['ZH', 'BE', 'GE', 'BS', 'LU'])}-{rng.randint(1000, 9999)}"
        return value, value
    if slot == "ip":
        value = rng.choice(["10.{}.{}.{}", "172.16.{}.{}", "192.168.{}.{}"])
        value = value.format(*(rng.randint(1, 254) for _ in range(value.count("{}"))))
        return value, value
    if slot == "empno":
        value = str(rng.randint(10000, 999999))
        return value, value
    if slot == "iban":
        value = _iban_ch(rng)
        groups = value.split(" ")
        return value, f"{groups[2]} {groups[3]}"
    if slot == "ahv":
        value = _ahv(rng)
        return value, value[4:8]
    raise KeyError(slot)


def build(per_template: int, seed: int) -> list[dict]:
    """The synthetic case set: for every language and template in TEMPLATES, `per_template` cases
    whose slots are filled from a random stream seeded with `seed` (fill_slot), so the same seed
    gives the same cases. Each case is {"id": "c-<lang>-<template index>-<k>", "lang", "text",
    "pii": [{"value", "type"}] (the gold PII values), "keep": [strings that must survive]}."""
    rng = random.Random(seed)
    cases: list[dict] = []
    for lang, templates in TEMPLATES.items():
        for t_idx, (template, slots, keep) in enumerate(templates):
            for k in range(per_template):
                values, pii = {}, []
                for slot in slots:
                    text, gold = fill_slot(lang, slot, rng)
                    values[slot] = text
                    pii.append({"value": gold, "type": SLOT_TYPES[slot]})
                text = template.format(**values)
                cases.append(
                    {"id": f"c-{lang}-{t_idx:02d}-{k}", "lang": lang, "text": text, "pii": pii, "keep": keep}
                )
    return cases


# ── evaluate ─────────────────────────────────────────────────────────────────


def load_cases(path: Path) -> list[dict]:
    """Read a JSON-lines file (gold cases or an export) into a list of dicts, skipping blank lines.
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def run_variants(case: dict, llm, variants=VARIANTS) -> dict[str, dict]:
    """variant -> {"text": output or None, "status", "latency_ms"}. `llm` is
    an async callable text -> LLMRedactionResult (PIIScrubber.scrub_llm)."""
    out: dict[str, dict] = {}
    regex_text = redact(case["text"]).text
    if "regex" in variants:
        out["regex"] = {"text": regex_text, "status": "ok", "latency_ms": None}
    # One model call per input; the guarded and unguarded variants are both
    # derived from the same answer (r.spans), so they differ only by the guard.
    for base, source in (("llm", case["text"]), ("regex+llm", regex_text)):
        if base not in variants and f"{base}+guard" not in variants:
            continue
        r = await llm(source)
        for name, guard in ((base, False), (f"{base}+guard", True)):
            if name not in variants:
                continue
            text = apply_spans(source, r.spans, guard=guard)[0] if r.status == "ok" else None
            if text is not None and base == "llm":
                text = _cleaned_corpus_form(text)[0]
            out[name] = {
                "text": text,
                "status": r.status,
                "latency_ms": r.latency_ms,
                # the model's unfiltered answer and the text it was given, so a
                # later guard change can be re-scored on the same answers
                "spans": r.spans,
                "source": source,
            }
    return out


def score(cases: list[dict], outputs: list[dict[str, dict]]) -> dict[str, dict]:
    """variant -> metrics. A case whose call failed counts as an error, and
    its gold values as leaks (the export would fall back to the pattern-only
    text, but the variant itself delivered nothing)."""
    result: dict[str, dict] = {}
    for v in outputs[0]:
        by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # type -> [n, leaked]
        keep_n = keep_lost = errors = 0
        latencies = []
        leaked_cases = []
        for case, out in zip(cases, outputs):
            o = out[v]
            if o["latency_ms"] is not None:
                latencies.append(o["latency_ms"])
            text = o["text"]
            if o["status"] != "ok" or text is None:
                errors += 1
                text = case["text"]
            for g in case["pii"]:
                by_type[g["type"]][0] += 1
                if g["value"].lower() in text.lower():
                    by_type[g["type"]][1] += 1
                    leaked_cases.append(case["id"])
            for k in case.get("keep", []):
                keep_n += 1
                keep_lost += int(k not in text)
        n = sum(t[0] for t in by_type.values())
        leaked = sum(t[1] for t in by_type.values())
        result[v] = {
            "pii_values": n,
            "leaked": leaked,
            "recall": round(1 - leaked / n, 3) if n else None,
            "by_type": {t: {"n": c[0], "leaked": c[1]} for t, c in sorted(by_type.items())},
            "keep_strings": keep_n,
            "over_masked": keep_lost,
            "errors": errors,
            "latency_ms_median": round(statistics.median(latencies), 1) if latencies else None,
            "latency_ms_max": round(max(latencies), 1) if latencies else None,
            "leaked_cases": sorted(set(leaked_cases)),
        }
    return result


def to_markdown(metrics: dict[str, dict], model: str, n_cases: int, case_set: str = "") -> str:
    """The gold-mode report: one row per variant (recall, leaks, over-masking, errors, latency), the
    leaks per PII type, and the leaked case ids. `metrics` is score()'s output, `case_set` the case
    file's name for the title."""
    lines = [
        f"# PII scrubber comparison (model: {model}, {n_cases} synthetic cases {case_set})".rstrip(),
        "",
        "| variant | recall | leaked / PII values | over-masked / keep | errors | median ms | max ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for v, m in metrics.items():
        lines.append(
            f"| {v} | {m['recall']} | {m['leaked']} / {m['pii_values']} | "
            f"{m['over_masked']} / {m['keep_strings']} | {m['errors']} | "
            f"{m['latency_ms_median']} | {m['latency_ms_max']} |"
        )
    types = sorted({t for m in metrics.values() for t in m["by_type"]})
    lines += ["", "Leaks by type (leaked / n):", "", "| type | " + " | ".join(metrics) + " |",
              "|---|" + "---|" * len(metrics)]
    for t in types:
        cells = [
            f"{m['by_type'].get(t, {}).get('leaked', 0)} / {m['by_type'].get(t, {}).get('n', 0)}"
            for m in metrics.values()
        ]
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines += ["", "Leaked cases per variant:", ""]
    lines += [f"- {v}: {', '.join(m['leaked_cases']) or 'none'}" for v, m in metrics.items()]
    return "\n".join(lines) + "\n"


async def evaluate_gold(cases: list[dict], llm, dump: Path | None = None) -> dict[str, dict]:
    """Run every variant over the gold `cases` (run_variants; `llm` is PIIScrubber.scrub_llm) and
    score them (score()). With `dump`, each case's input and outputs, plus the model's spans and
    the text it was given, are written there as JSON lines: allowed because the cases are
    synthetic."""
    outputs = [await run_variants(c, llm) for c in cases]
    if dump:  # synthetic cases only, so the outputs may be written
        dump.parent.mkdir(parents=True, exist_ok=True)
        with dump.open("w", encoding="utf-8") as f:
            for c, o in zip(cases, outputs):
                row = {"id": c["id"], "input": c["text"], **{v: o[v]["text"] for v in o}}
                for base in ("llm", "regex+llm"):
                    if base in o:
                        row[f"{base}__spans"] = o[base]["spans"]
                        row[f"{base}__source"] = o[base]["source"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return score(cases, outputs)


async def evaluate_candidates(rows: list[dict], llm, show_spans: bool) -> dict:
    """Candidates mode: run `llm` (PIIScrubber.scrub_llm) on each export row's `full` text, which
    the
    export has already pattern-redacted, and count the rows the model would still change, its spans
    by PII type, and the failed calls. With `show_spans` the before/after texts go to the terminal
    only. Returns {"rows", "changed_by_llm", "errors", "spans_by_type"}."""
    changed = errors = 0
    by_type: dict[str, int] = defaultdict(int)
    for row in rows:
        r = await llm(row["full"])
        if r.status != "ok":
            errors += 1
            continue
        if r.text != row["full"]:
            changed += 1
            for t, n in r.counts.items():
                by_type[t] += n
            if show_spans:
                print(f"--- {row.get('session_id')}\n  regex: {row['full']}\n  +llm:  {r.text}")
    return {"rows": len(rows), "changed_by_llm": changed, "errors": errors, "spans_by_type": dict(by_type)}


async def _evaluate(args) -> None:
    from src.config.app import cfg

    model = args.model or cfg.feedback.pii_llm_model
    if not model:
        raise SystemExit("no local PII model: pass --model or set feedback.pii_llm_model")
    async with PIIScrubber.from_config(
        enabled=True,
        llm_model=model,
        llm_base_url=args.base_url or cfg.feedback.pii_llm_base_url,
        llm_timeout=args.timeout or cfg.feedback.pii_llm_timeout,
    ) as scrubber:
        if args.candidates:
            rows = load_cases(args.candidates)
            print(json.dumps(await evaluate_candidates(rows, scrubber.scrub_llm, args.show_spans), indent=2))
            return
        cases = load_cases(args.cases)
        md = to_markdown(
            await evaluate_gold(cases, scrubber.scrub_llm, args.dump), model, len(cases), args.cases.name
        )
        print(md)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(md, encoding="utf-8")


# ── CLI ──────────────────────────────────────────────────────────────────────


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    build_p = steps.add_parser("build-cases", help="write the synthetic case set")
    build_p.add_argument("--per-template", type=int, default=2)
    build_p.add_argument("--seed", type=int, default=20261018)
    build_p.add_argument("--out", type=Path, default=_OUT)
    eval_p = steps.add_parser("evaluate", help="score the scrubbers (gold cases or an export)")
    eval_p.add_argument("--model", default="")
    eval_p.add_argument("--base-url", default="")
    eval_p.add_argument("--cases", type=Path, default=_GOLD)
    eval_p.add_argument("--candidates", type=Path, default=None)
    eval_p.add_argument("--show-spans", action="store_true")
    eval_p.add_argument("--out", type=Path, default=None)
    eval_p.add_argument("--dump", type=Path, default=None, help="per-case outputs (gold mode only)")
    eval_p.add_argument("--timeout", type=float, default=0.0, help="seconds per call (CPU models are slow)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Runs one step: build-cases writes the case set, evaluate prints (and optionally writes) the report."""
    args = _parse_args(argv)
    if args.step == "build-cases":
        built = build(args.per_template, args.seed)
        args.out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in built), encoding="utf-8")
        print(f"{len(built)} cases -> {args.out}")
        return
    asyncio.run(_evaluate(args))


if __name__ == "__main__":
    main()
