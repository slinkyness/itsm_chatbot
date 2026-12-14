"""
tests/scripts/demo/test_record_demo.py
──────────────────────────────────────
scripts/demo/record_demo.py: the terminal state read from a response and trace, the closed
questions waiting for an answer, the rehearsal check against a story's `expect`, and that every
shipped story is playable by the scripted customer. No gateway: responses and traces are dicts.
"""

import yaml

from scripts.demo.record_demo import (
    STORIES,
    asked_heads,
    check_story,
    corrected_draft,
    outcome_of,
    preflight_problems,
    scripted_customer,
)
from src.config.model import CORPUS_HEAD_MAP
from tests.conftest import checked
from utils.logging_setup import load_all_vocabs
from utils.paths import CLEANED_DATA


def test_outcome_of_uses_the_harness_terminal_states():
    violations: list[str] = []
    cases = [
        ("self_help", {"resolved_without_ticket": True}, {}, "resolved_without_ticket"),
        ("dispatched", {"dispatched": True}, {"submission_mode": "agent"}, "dispatched"),
        ("manual_after_escalation", {"dispatched": True}, {"escalated": True, "dispatched": True}, "dispatched_manual"),
        ("escalated_not_submitted", {"escalated": True}, {"escalated": True}, "escalated"),
        ("still_talking", {"agent_message": "Which queue?"}, {}, "incomplete"),
    ]
    for label, response, trace, want in cases:
        with checked(violations, label):
            got = outcome_of(response, trace)
            if got != want:
                violations.append(f"{label}: expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(f"Validation def outcome_of failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_preflight_problems_name_each_unready_backend():
    violations: list[str] = []
    head = [{"head": "type", "label": "Incident", "threshold": 0.6}]
    service = {"mode": "directory", "backends": [{"name": "tfidf"}, {"name": "xlmr"}], "invalid": []}
    cases = [
        ("ready", ["tfidf", "xlmr"], service, {"results": {"tfidf": head, "xlmr": head}, "errors": {}}, []),
        ("not_bundled", ["tfidf", "byt5"], service, {"results": {"tfidf": head}, "errors": {"byt5": "422"}},
         ["byt5: no manifest in the bundle", "byt5: 422"]),
        ("single_manifest_mode", ["tfidf"], {"mode": "single", "backends": [], "invalid": []},
         {"results": {"tfidf": head}, "errors": {}},
         ["model service in 'single' mode, not the bundle's directory mode", "tfidf: no manifest in the bundle"]),
        ("service_down", ["tfidf"], None, None, ["the model service did not answer GET /backends (is the demo override up?)"]),
        ("wrong_config", [], service, None, ["config model.backends is empty: the gateway does not run with config.demo.yaml"]),
        ("empty_prediction", ["xlmr"], service, {"results": {"xlmr": []}, "errors": {}}, ["xlmr: no prediction returned"]),
    ]
    for label, configured, listing, compare, want in cases:
        with checked(violations, label):
            got = preflight_problems(configured, listing, compare)
            if got != want:
                violations.append(f"{label}: expected {want!r}, got {got!r}")

    if violations:
        raise AssertionError(f"Validation def preflight_problems failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_asked_heads_and_check_story():
    violations: list[str] = []
    trace = {
        "language": "en",
        "turn_count": 2,
        "heads": [
            {"head": "queue", "status": "asked", "options": ["Billing and Payments", "Customer Service", "Returns and Exchanges"]},
            {"head": "type", "status": "accepted", "options": []},
        ],
    }
    with checked(violations, "asked_heads_only_waiting_ones"):
        heads, options = asked_heads(trace)
        if heads != ["queue"] or len(options["queue"]) != 3:
            violations.append(f"asked_heads_only_waiting_ones: expected queue with three options, got {heads} {options}")
    cases = [
        ("matching_story", {"outcome": "dispatched", "asked": True, "language": "en", "min_turns": 2}, "dispatched", 0),
        ("wrong_outcome", {"outcome": "dispatched"}, "escalated", 1),
        ("asked_expected_false", {"asked": False}, "dispatched", 1),
        ("wrong_language", {"language": "de"}, "dispatched", 1),
        ("too_few_turns", {"min_turns": 3}, "dispatched", 1),
    ]
    for label, expect, outcome, n_problems in cases:
        with checked(violations, label):
            problems = check_story(expect, outcome, [trace])
            if len(problems) != n_problems:
                violations.append(f"{label}: expected {n_problems} problem(s), got {problems}")
    with checked(violations, "described_question_counts_as_asked"):
        described = {"heads": [{"head": "type", "status": "asked", "options": []}]}
        problems = check_story({"asked": True}, "dispatched", [described])
        if problems:
            violations.append(f"described_question_counts_as_asked: a head asked without options is still asked, got {problems}")

    if violations:
        raise AssertionError(f"Validation def check_story failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_corrected_draft_changes_only_the_found_text():
    violations: list[str] = []
    edit = {"find": "204", "replace": "240"}
    cases = [
        ("title_and_description", "Display at room 204 wrong", "Room 204 is shown as free.",
         {"title": "Display at room 240 wrong", "description": "Room 240 is shown as free."}),
        ("title_as_drafted_is_not_sent", "Display wrong", "Room 204 is shown as free.",
         {"title": None, "description": "Room 240 is shown as free."}),
    ]
    for label, title, description, want in cases:
        with checked(violations, label):
            got = corrected_draft({"draft_title": title, "draft_description": description}, edit)
            if got != want:
                violations.append(f"{label}: expected {want!r}, got {got!r}")
    with checked(violations, "missing_text_is_an_error"):
        try:
            corrected_draft({"draft_title": "Room 204", "draft_description": "No number here."}, edit)
            violations.append("missing_text_is_an_error: a correction that finds nothing must raise ValueError")
        except ValueError:
            pass
    for label, filed, n_problems in [("corrected_text_filed", "Room 240 is free", 0), ("old_text_filed", "Room 204 is free", 1), ("no_ticket", None, 1)]:
        with checked(violations, label):
            trace = {"ticket": None if filed is None else {"description": filed}}
            problems = check_story({"ticket_contains": "Room 240"}, "dispatched", [trace])
            if len(problems) != n_problems:
                violations.append(f"{label}: expected {n_problems} problem(s), got {problems}")

    if violations:
        raise AssertionError(f"Validation def corrected_draft failed with {len(violations)} error(s):\n" + "\n".join(violations))


def test_every_shipped_story_is_playable():
    """Each story builds a scripted customer whose gold labels are in the corpus vocabulary
    the classifier answers with, so the customer can recognise its label among the options."""
    violations: list[str] = []
    vocab_dir = CLEANED_DATA / "multi_lang"
    # The cleaned corpus is not part of a clean clone; without it only the vocabulary check is left out.
    vocabs = load_all_vocabs(vocab_dir) if vocab_dir.is_dir() else None
    stories = yaml.safe_load(STORIES.read_text(encoding="utf-8"))["stories"]
    for story in stories:
        with checked(violations, f"{story['id']}_customer"):
            if not scripted_customer(story).message_for_turn(0):
                violations.append(f"{story['id']}_customer: the first message must not be empty")
        if vocabs is not None:
            with checked(violations, f"{story['id']}_gold_in_vocab"):
                outside = {
                    head: label
                    for head, label in story["gold"].items()
                    if label not in vocabs.get(CORPUS_HEAD_MAP.get(head, head), {}).values()
                }
                if outside:
                    violations.append(f"{story['id']}_gold_in_vocab: labels outside the multi_lang vocabulary: {outside}")
        with checked(violations, f"{story['id']}_correction_in_text"):
            if story.get("edit") and story["edit"]["find"] not in story["text"]:
                violations.append(f"{story['id']}_correction_in_text: the text to correct is not in the ticket")
        with checked(violations, f"{story['id']}_has_expectation"):
            if not story.get("expect", {}).get("outcome"):
                violations.append(f"{story['id']}_has_expectation: every story must say how it should end")
    with checked(violations, "ids_unique"):
        ids = [s["id"] for s in stories]
        if len(ids) != len(set(ids)):
            violations.append(f"ids_unique: story ids repeat: {ids}")

    if violations:
        raise AssertionError(f"Validation def demo stories failed with {len(violations)} error(s):\n" + "\n".join(violations))
