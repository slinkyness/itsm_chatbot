# End-to-end sequence: chat message → clarification → review → ticket (flows 1 + 4)

Drives `agent/chat.py`'s HTTP front door through a real conversation to a
dispatched ticket, then verifies the ticket landed in mock-tickets with the
ML-prediction note in its description (`agent/ticket_nodes.py::dispatch_node`,
~L744-768).

Run this folder alone with `bru run tests/bruno/itsm-gateway/e2e-incident-flow
--env mock` (or as part of the full collection) — requests must run **in
order**, which `bru run` does by default within a folder.

## Why this uses `bru.setNextRequest` branching

The LangGraph orchestrator's path from "first message" to "awaiting review"
is not fixed: whether it asks a clarifying question first depends on
mock-model's per-keyword confidence (`docker/seed/data_model.py`) against
the cost-rule gate (`agent/state.py::confidence_threshold`), and whether it offers self-help
first depends on whether `enrichment_node` found KB articles. Rather than
assume a fixed number of turns (fragile — the plan document itself flags this
as a real risk), each request's `script:post-response` inspects the actual
`awaiting_review`/`awaiting_self_help` flags and calls
`bru.setNextRequest(...)` to jump to whichever step actually applies, with a
turn counter (`e2e_turns`) capping the clarification loop at 4 extra turns so
a misconfigured mock fails fast instead of looping forever.

## What "success" means here

- `03-approve-review.bru` asserts `dispatched === true` and captures
  `itsm_ticket_id` (the ticketing system's internal `incidentId` — NOT `partner_incident_id`;
  `ChatMessageResponse` never exposes the latter, so verification must go
  through mock-tickets directly, not through the gateway's own
  `GET /incidents/{partner_incident_id}` route, which is keyed differently).
- `04-verify-ticket-in-mock-tickets.bru` hits `{{tickets_url}}/incident`
  directly (bypassing the gateway) and asserts the returned `description`
  contains `[ML-predicted classification — informational only, not enforced
  by the ticketing system]` plus the predicted category/assignment group lines — confirming
  the note is only ever in the **ticket payload sent to mock-tickets**, never
  written back into chat/conversation state (`base.model_copy(...)`,
  `dispatch_node`).
- If the graph instead escalates (turn-limit / no confident classification)
  or resolves via self-help, `03`/`04` will legitimately fail with a message
  saying so — that's a real, documented outcome of this being a real
  conversational flow, not a scripted transcript. Re-run with a different
  seed keyword (edit `01-send-message.bru`'s body) if your local
  `db_model.routing_rules` seed differs from `docker/seed/data_model.py`.

## Explicit correction vs. the original proposal

`type`, `priority`, and `assignment_group` are **not** real
`CreateIncidentRequest` fields — the ticketing system's contract
(its Incident REST API specification) has no such fields on `POST /incident`. This
collection only asserts on what the code actually sends: the ML-prediction
note folded into `description` as free text. See
`tests/bruno/itsm-gateway/README.md` for the full comparison against the
original plan's claims.
