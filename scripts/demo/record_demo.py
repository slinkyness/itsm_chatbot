"""
record_demo.py: play the demo stories against a running gateway and record them.

Each story in scripts/demo/stories.yaml is one conversation over the gateway's HTTP chat API,
with the KPI harness's scripted customer (src/evaluation/agent_simulated_user.py) writing the
messages and answering the assistant's closed questions. After every turn the recorder reads
GET /chat/{id}/trace, so the recording holds what the demo page's trace panel shows; a story
with `compare: true` also stores POST /chat/compare for its first message.

The harness's own driver (src/evaluation/agent_kpi.py::_drive_scenario) runs the graph in
process; this one goes through HTTP on purpose, so a recording is exactly what the page saw.
The turn logic and the terminal-state names are the harness's.

The recording plays back with no backend: app/static/demo.html?replay=<recording.json>.
`--check` is the rehearsal: it exits non-zero when a story does not end the way its `expect`
says, so a changed model, prompt or service shows up before the audience does.

Usage (gateway started with ITSM_CONFIG=config.demo.yaml):
  python -m scripts.demo.record_demo --preflight    # every backend answers, before any story
  python -m scripts.demo.record_demo --check
  python -m scripts.demo.record_demo --stories S2 S7 --backend xlmr
  python -m scripts.demo.record_demo --out docs/demo/recordings/2026-11-10.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx
import yaml

from src.evaluation.agent_simulated_user import SimulatedUser
from src.schema.agent_eval import AgentScenario, InstructionVariant
from utils.paths import ROOT_DIR

STORIES = Path(__file__).with_name("stories.yaml")
DEFAULT_OUT_DIR = ROOT_DIR / "docs" / "demo" / "recordings"
# Same bound as the harness: a conversation that has not ended by then is "incomplete".
MAX_TURNS = 12
# A CPU-only LLM turn plus a cold transformer load can take minutes.
REQUEST_TIMEOUT_SECONDS = 600.0
# The gateway answers GET /chat/backends within its own 3 s model-service timeout.
PREFLIGHT_LISTING_TIMEOUT_SECONDS = 15.0

# Head statuses (agent/trace.py::head_status) that mean a closed question was put.
_ASKED_STATUSES = ("asked", "confirmed", "unconfirmed")

# What the recording shows as the customer's action for a button press.
_BUTTON_TEXT = {
    ("self-help", True): "Yes, that solved it",
    ("self-help", False): "No, create a ticket",
    ("review", True): "Approve draft",
    ("review", False): "Reject draft",
    ("manual", True): "Submit as it is",
    ("manual", False): "Do not submit",
}


def outcome_of(response: dict, trace: Optional[dict]) -> str:
    """The harness's terminal state (agent_kpi._drive_scenario) from the last response and
    trace: dispatched, dispatched_manual, escalated, resolved_without_ticket or incomplete."""
    trace = trace or {}
    if response.get("resolved_without_ticket"):
        return "resolved_without_ticket"
    if trace.get("escalated") or response.get("escalated"):
        return "dispatched_manual" if response.get("dispatched") or trace.get("dispatched") else "escalated"
    if response.get("dispatched") or trace.get("dispatched"):
        return "dispatched_manual" if trace.get("submission_mode") == "manual" else "dispatched"
    return "incomplete"


def asked_heads(trace: Optional[dict]) -> tuple[list[str], dict[str, list[str]]]:
    """Heads whose closed question waits for an answer, and the options each offered."""
    heads = [h for h in (trace or {}).get("heads", []) if h.get("status") == "asked"]
    return [h["head"] for h in heads], {h["head"]: list(h.get("options") or []) for h in heads}


def check_story(expect: dict, outcome: str, traces: Sequence[dict]) -> list[str]:
    """Where a played story departs from its `expect` block (empty when it matches)."""
    problems = []
    last = traces[-1] if traces else {}
    if expect.get("outcome") and outcome != expect["outcome"]:
        problems.append(f"outcome {outcome}, expected {expect['outcome']}")
    if expect.get("asked") is not None:
        # A described question (type without listed options) leaves options empty; the status
        # still shows that the head was asked.
        asked = any(
            h.get("options") or h.get("status") in _ASKED_STATUSES for t in traces for h in t.get("heads", [])
        )
        if asked != expect["asked"]:
            problems.append(f"closed question asked={asked}, expected {expect['asked']}")
    if expect.get("language") and last.get("language") != expect["language"]:
        problems.append(f"language {last.get('language')}, expected {expect['language']}")
    if expect.get("min_turns") and int(last.get("turn_count") or 0) < expect["min_turns"]:
        problems.append(f"{last.get('turn_count')} turn(s), expected at least {expect['min_turns']}")
    if expect.get("ticket_contains"):
        filed = (last.get("ticket") or {}).get("description") or ""
        if expect["ticket_contains"] not in filed:
            problems.append(f"the filed description does not contain {expect['ticket_contains']!r}")
    return problems


def corrected_draft(response: dict, edit: dict) -> dict[str, Optional[str]]:
    """The customer's correction of the drafted ticket: `edit`'s `find` text replaced by `replace`
    in the title and the description of a review response. A title that stays as drafted is None,
    as the demo page sends it. Raises ValueError when the drafted description lacks the text."""
    title, description = response.get("draft_title") or "", response.get("draft_description") or ""
    if edit["find"] not in description:
        raise ValueError(f"the drafted description does not contain {edit['find']!r}")
    corrected = title.replace(edit["find"], edit["replace"])
    return {
        "title": corrected if corrected != title else None,
        "description": description.replace(edit["find"], edit["replace"]),
    }


def preflight_problems(configured: Sequence[str], service: Optional[dict], compare: Optional[dict]) -> list[str]:
    """Why the stack is not ready for the stories (empty when it is): the model service must answer
    in directory mode (the offline bundle), list every backend config model.backends offers, and
    classify the compare text with each of them. `service` is GET /chat/backends' "service" part,
    `compare` the POST /chat/compare body (None when a call failed)."""
    if not configured:
        return ["config model.backends is empty: the gateway does not run with config.demo.yaml"]
    if service is None:
        return ["the model service did not answer GET /backends (is the demo override up?)"]
    problems = []
    if service.get("mode") != "directory":
        problems.append(f"model service in {service.get('mode')!r} mode, not the bundle's directory mode")
    listed = {row["name"] for row in service.get("backends", [])}
    problems += [f"{name}: no manifest in the bundle" for name in configured if name not in listed]
    problems += [f"bundle manifest unreadable: {bad}" for bad in service.get("invalid") or []]
    if compare is None:
        return problems + ["POST /chat/compare failed"]
    for name in configured:
        if name in compare.get("errors", {}):
            problems.append(f"{name}: {compare['errors'][name]}")
        elif not compare.get("results", {}).get(name):
            problems.append(f"{name}: no prediction returned")
    return problems


def run_preflight(client: httpx.Client, text: str) -> int:
    """Check the running stack with one ticket through every backend, print each backend's top label
    per head and the problems found; 1 when any were found."""
    try:
        # A short timeout here: an unanswered port can stall instead of refusing.
        listing = client.get("/chat/backends", timeout=PREFLIGHT_LISTING_TIMEOUT_SECONDS).json()
    except httpx.HTTPError as exc:
        print(f"  NOT READY the gateway at {client.base_url} did not answer ({type(exc).__name__})")
        return 1
    start = time.perf_counter()
    response = client.post("/chat/compare", json={"text": text})
    seconds = time.perf_counter() - start
    compare = response.json() if response.status_code == 200 else None
    for name, heads in ((compare or {}).get("results") or {}).items():
        labels = ", ".join(f"{h['head']}={h['label']} ({h.get('confidence') or 0:.2f})" for h in heads)
        print(f"  {name:7s} {labels}")
    print(f"  compare over {len(listing.get('backends', []))} backend(s): {seconds:.1f} s (cold loads included)")
    problems = preflight_problems(listing.get("backends", []), listing.get("service"), compare)
    for problem in problems:
        print(f"  NOT READY {problem}")
    print("Preflight ok" if not problems else f"Preflight found {len(problems)} problem(s)")
    return 1 if problems else 0


def scripted_customer(story: dict) -> SimulatedUser:
    """The SimulatedUser that plays one story of stories.yaml: the story's id, language, text and
    gold as a multi_lang AgentScenario, with its `variant` (default "complete") and `answers`
    setting (default "knows")."""
    scenario = AgentScenario(
        scenario_id=story["id"], corpus="multi_lang", language=story["language"], text=story["text"], gold=story["gold"]
    )
    return SimulatedUser(scenario, InstructionVariant(story.get("variant", "complete")), story.get("answers", "knows"))


class GatewaySession:
    """One conversation over the gateway's chat API, recording every step."""

    def __init__(self, client: httpx.Client, story_id: str) -> None:
        self.client = client
        self.session_id = f"demo-{story_id}-{uuid.uuid4().hex[:8]}"
        self.steps: list[dict] = []

    def _post(self, path: str, body: dict, shown_as: str) -> tuple[dict, Optional[dict]]:
        start = time.perf_counter()
        response = self.client.post(f"/chat/{self.session_id}/{path}", json=body)
        response.raise_for_status()
        elapsed_ms = round((time.perf_counter() - start) * 1000)
        trace_resp = self.client.get(f"/chat/{self.session_id}/trace")
        trace = trace_resp.json() if trace_resp.status_code == 200 else None
        data = response.json()
        self.steps.append({"user": shown_as, "response": data, "trace": trace, "elapsed_ms": elapsed_ms})
        return data, trace

    def message(self, text: str, backend: Optional[str]) -> tuple[dict, Optional[dict]]:
        """Send a customer message (POST /chat/<session>/message) and record the step; `backend`
        picks
        the classifier and is sent with the first message only. Returns (response JSON, trace JSON
        or
        None)."""
        body: dict[str, Any] = {"message": text}
        if backend and not self.steps:
            body["backend"] = backend
        return self._post("message", body, text)

    def button(self, kind: str, yes: bool) -> tuple[dict, Optional[dict]]:
        """Press a button: kind "self-help" sends {"resolved": yes} to /self-help, any other kind
        {"approved": yes} to /review; the step is recorded under the button's label. Returns
        (response JSON, trace JSON or None)."""
        path, body = ("self-help", {"resolved": yes}) if kind == "self-help" else ("review", {"approved": yes})
        return self._post(path, body, _BUTTON_TEXT[(kind, yes)])

    def submit_correction(self, fields: dict[str, Optional[str]]) -> tuple[dict, Optional[dict]]:
        """Approve the draft with the customer's corrected text (the page's "Submit edited ticket").
        The step also records the fields under "edit". Returns (response JSON, trace JSON or None)."""
        ticket = "\n\n".join(part for part in (fields["title"], fields["description"]) if part)
        result = self._post("review", {"approved": True, **fields}, f"Submitted the edited ticket:\n{ticket}")
        self.steps[-1]["edit"] = fields
        return result


def play_story(client: httpx.Client, story: dict, backend: Optional[str]) -> dict:
    """One story to its end, the harness's turn logic over HTTP."""
    customer = scripted_customer(story)
    session = GatewaySession(client, story["id"])
    turn_index = 0
    data, trace = session.message(customer.message_for_turn(0), backend)
    for _ in range(MAX_TURNS):
        if data.get("awaiting_self_help"):
            data, trace = session.button("self-help", story.get("self_help") == "accept")
            continue
        if data.get("awaiting_review"):
            kind = "manual" if data.get("manual_submission") else "review"
            if kind == "review" and story.get("edit"):
                data, trace = session.submit_correction(corrected_draft(data, story["edit"]))
                continue
            yes = story.get("manual", "submit") == "submit" if kind == "manual" else True
            data, trace = session.button(kind, yes)
            continue
        if data.get("dispatched") or data.get("escalated") or data.get("resolved_without_ticket"):
            break
        heads, options = asked_heads(trace)
        if heads:
            data, trace = session.message(customer.reply_to_questions(heads, options), None)
            continue
        turn_index += 1
        data, trace = session.message(customer.message_for_turn(turn_index), None)
    outcome = outcome_of(data, trace)
    traces = [s["trace"] for s in session.steps if s["trace"]]
    return {
        "id": story["id"],
        "title": story["title"],
        "backend": backend,
        "session_id": session.session_id,
        "outcome": outcome,
        "expected": story.get("expect", {}),
        "problems": check_story(story.get("expect", {}), outcome, traces),
        "steps": session.steps,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Play the stories (all, or those named by --stories) against --gateway, add a /chat/compare
    result for each story marked compare, and write the recording (default
    docs/demo/recordings/<UTC time>.json). Returns 1 only with --check when a story departed from
    its expect block."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--stories", nargs="+", metavar="ID", help="only these story ids")
    parser.add_argument("--backend", help="classifier for every story, instead of each story's own")
    parser.add_argument("--out", type=Path, help="recording path (default docs/demo/recordings/<UTC time>.json)")
    parser.add_argument("--check", action="store_true", help="exit 1 when a story departs from its expect block")
    parser.add_argument(
        "--preflight", action="store_true",
        help="only check the stack: the first story's ticket through every backend; writes no recording",
    )
    args = parser.parse_args(argv)

    stories = yaml.safe_load(STORIES.read_text(encoding="utf-8"))["stories"]
    if args.preflight:
        with httpx.Client(base_url=args.gateway, timeout=REQUEST_TIMEOUT_SECONDS) as client:
            return run_preflight(client, scripted_customer(stories[0]).message_for_turn(0))
    if args.stories:
        stories = [s for s in stories if s["id"] in set(args.stories)]
    recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    played = []
    with httpx.Client(base_url=args.gateway, timeout=REQUEST_TIMEOUT_SECONDS) as client:
        for story in stories:
            backend = args.backend or story.get("backend")
            result = play_story(client, story, backend)
            if story.get("compare"):
                compare = client.post("/chat/compare", json={"text": scripted_customer(story).message_for_turn(0)})
                result["compare"] = compare.json() if compare.status_code == 200 else None
            played.append(result)
            seconds = sum(s["elapsed_ms"] for s in result["steps"]) / 1000
            verdict = "ok" if not result["problems"] else "; ".join(result["problems"])
            print(f"  {result['id']:4s} {backend or 'default':7s} {result['outcome']:24s} {len(result['steps']):2d} steps {seconds:7.1f} s  {verdict}")

    out = args.out or DEFAULT_OUT_DIR / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H%M')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"recorded_at": recorded_at, "gateway": args.gateway, "stories": played}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Recording: {out}")
    failed = [r["id"] for r in played if r["problems"]]
    if failed:
        print(f"Departed from expect: {', '.join(failed)}")
    return 1 if (args.check and failed) else 0


if __name__ == "__main__":
    sys.exit(main())
