# itsm-gateway Bruno collection

Contract-validation collection for `app/main.py`'s FastAPI gateway, run against
the `docker compose` mocks (`env: mock`) or a real downstream stack
(`env: live`, placeholders only — see that file). Fulfils the project's "ITSM Integration and Endpoint Validation" commitment and
replaces the never-finished Postman plan referenced in
`tests/README_TESTS.md` (see "Retiring the Postman plan" below).

## Layout

```
tests/bruno/itsm-gateway/
  bruno.json
  environments/
    mock.bru     - localhost mock ports (docker compose defaults)
    live.bru     - placeholders only; secrets via {{process.env.*}}
  health/                 - GET /, GET /health (both unauthenticated)
  incidents/              - all 10 ticketing-system Incident REST API routes (create,
                             get, get-status, update, worknotes, comments,
                             attachments, resolve, reopen, get-worknotes)
    errors/                - 401 (both api-key states), 422 (gateway-side
                              Pydantic), 400 (mock-tickets' own validation)
  prediction/             - POST /prediction/predict
  knowledge/              - POST /knowledge/external (sn_km_api)
  support-structures/     - GET /support/groups, GET /squid/routing-check
                             (the two routers that don't map onto the four
                             named flows)
  chat/                   - POST /chat/{id}/message, GET /chat/backends, and the
                             demo routes POST /chat/compare and
                             GET /chat/{id}/trace (200 with gateway.demo_trace
                             on, 404 with it off; both accepted)
    errors/                - 409 on .../review and .../self-help for a
                              never-messaged session (deterministic); see
                              that folder's own README.md for what's NOT
                              covered and why
  e2e-incident-flow/      - chained flow 1+4: message -> clarification/
                             self-help -> review -> ticket verification
                             against mock-tickets directly (see that
                             folder's own README.md)
```

Every route in `app.main.app.openapi()` (plus the schema-excluded `GET /`)
has at least one covering request, enforced by
`tests/integration/test_bruno_contracts.py::test_bruno_collection_covers_every_gateway_route`.

## Running it

```bash
npm i -g @usebruno/cli          # once - see "Bruno CLI" below for the Node version gotcha
docker compose -f docker/docker-compose.yml up -d mongo tickets prediction knowledge squid external-rag
python docker/seed/seed.py      # MONGO_URL=mongodb://root:example@localhost:27020/ if run from the host, not compose
uvicorn app.main:app --port 8000
cd tests/bruno/itsm-gateway && bru run --env mock -r
```

Or use `scripts/run_bruno.sh`, which does all of the above end to end.

### Bruno CLI needs Node >= 20

`@usebruno/cli` 4.x calls `crypto.subtle` off the Node global at import time.
Node 18 (the Ubuntu 24.04 `apt` default at the time this was written) exposes
a `globalThis.crypto` object but the bundled dependency chain
(`@usebruno/common`) still throws `TypeError: Cannot read properties of
undefined (reading 'subtle')` under it - confirmed by direct reproduction,
not assumption. Installing Node 20 via `nvm` (`nvm install 20 && nvm use 20`)
before `npm i -g @usebruno/cli` fixes it; the globally-installed CLI then
needs to be invoked with Node 20 active (`nvm use 20` first) every time, or
reinstalled once a system Node 20 is the default.

### Config needed beyond `config.yaml.example`'s blanks

Two `config.yaml.example` fields ship as `""` (deliberately - "set in
config.yaml, not here") but several requests in this collection need real
values to exercise anything past a 400/404, confirmed by direct
reproduction while building this collection:

- `tickets.partner_id` - every non-create incident route
  (get/get-status/update/worknotes/comments/attachments/resolve/reopen)
  reads `cfg.tickets.partner_id` on the SERVER side, not from the original
  create call's request body. Leave it `""` and every one of those routes
  400s with `"'partnerId' not specified"` even though the incident really
  exists. Worse: `agent/ticket_nodes.py::dispatch_node` also builds its
  `CreateIncidentRequest` from `cfg.tickets.partner_id` directly, so an
  empty value makes every chat-driven ticket dispatch fail too (confirmed:
  the `e2e-incident-flow/` chain 400'd at ticket creation until this was
  set). This collection's `partner_id` environment variable (`SystemX`,
  matching the ticketing system's API specification example) must match whatever
  `config.yaml` has, or the two diverge silently.
- `squid.group_config_name` / `squid.routing_config_name` - `docker/seed/
  seed.py` seeds `db_squid.groups` and `db_squid.routing_table`; if these
  config values are left `""` (the example default), `GET /support/groups`
  and `GET /squid/routing-check` 404 with `CONFIG_NOT_FOUND` against a
  perfectly healthy mock. Set them to `"groups"` / `"routing_table"` to
  match the seed data, or leave them unset and treat the 404 as expected -
  `support-structures/list-groups.bru` and `routing-check.bru` accept either
  outcome for exactly this reason.

None of this is a bug in the gateway or the mocks - it's config that's
genuinely per-deployment (the ITSM-integration contract migration flags
`routing_config_name` as "TBD, not specified anywhere yet"). It's called out here because a naive `cp config.yaml.example
config.yaml` plus `bru run` will look like 10+ failing requests that are
actually a one-line config gap.

### Auth modes

`app/auth.py::require_api_key` is a no-op when `cfg.gateway.api_key == ""`
(the shipped default). With auth disabled, every "401" request in
`incidents/errors/` legitimately returns 201/200 instead - both files accept
`[401, 201]` and document why, rather than hard-failing on a mode this
collection doesn't control. To actually exercise the 401 path, set
`gateway.api_key` in `config.yaml` to some value and set the matching
`api_key` Bruno variable (`ITSM_API_KEY` env var, `vars:secret`-marked) to
that same value for the happy-path requests, or to something else entirely
for the two error requests.

## Findings: our schema vs. the ticketing system's real contract

**Corrects a claim in the original plan for this collection.** The plan
(and the approved implementation plan built from it) treated `CreateIncidentRequest` having no
`type`/`priority`/`assignment_group` fields as worth flagging as a possible
gap. Having read the incident-creation part of the ITSM-integration contract
migration and diffed `src/schema/app.py::CreateIncidentRequest` against the
ticketing system's Incident REST API specification directly (field-by-field,
not by inference):

- **This is not a gap - it's a correct, intentional mapping.** The ticketing system's
  real `POST /incident` schema (its API specification's
  `paths./incident.post.requestBody`) has exactly these properties:
  `partnerId`, `partnerIncidentId`, `channel`, `description`,
  `short_description`, `location`, `cmdb_ci`, `causing_ci`, `attachments[]`.
  There is no `type`, `priority`, or `assignment_group` field anywhere in the
  contract. `CreateIncidentRequest` matches this exactly (snake_case
  attribute names, camelCase on the wire via `to_create_payload()`).
  `agent/ticket_nodes.py::dispatch_node` (around L744-768) already documents why:
  the ticketing system determines queue/type/priority server-side, and the ML prediction is
  folded into `description` as an informational text note, never sent as a
  structured field, because the contract has nowhere else to put it. This
  was confirmed end to end against a live run, not just by reading the
  schema: `e2e-incident-flow/04-verify-ticket-in-mock-tickets.bru` asserts
  the note lands in `description` and that `category`/`assignment_group`
  stay `null` on the created record.
- **`required` on the real contract**: `partnerId`, `partnerIncidentId`,
  `channel`, `description`, `short_description` - matches
  `CreateIncidentRequest`'s own required fields exactly (all `Field(...)`
  except `partner_incident_id`, which auto-generates via
  `default_factory=uuid.uuid4().hex` - the contract allows this too:
  "Auto-generated if omitted" per that field's own docstring, consistent
  with the contract's freed-on-close `partnerIncidentId` semantics).
- **One real (minor) divergence, in the mock, not the schema**: the real
  contract's `GET /incident` and every `PATCH /incident/*` sub-route lists
  `partnerId` + `incidentId` + `partnerIncidentId` as jointly required in
  its own JSON Schema `required` array (all three, together) - but
  `docker/mock-tickets/app.py::_find_incident` only requires `partnerId` AND
  (`incidentId` OR `partnerIncidentId`), matching the contract's own PROSE
  description ("keyed by partnerId + (incidentId OR partnerIncidentId)")
  rather than its stricter machine-readable `required` list. This repo's
  routers/schemas (`UpdateIncidentFieldsRequest`, `ResolveOrReopenRequest`,
  etc.) also follow the prose reading - every request in this collection
  identifies incidents by `partner_incident_id` alone, which is what
  actually works against both the mock and (per the prose) the real
  contract. Flagged here as a mock-fidelity nuance, not something this
  collection works around - the contract migration settled that full
  behavioral fidelity isn't worth building while this stays a permanent mock.
- **A real wart found while writing these tests, unrelated to the contract
  comparison**: `agent/http_utils.py::http_error()` re-wraps every
  `httpx.HTTPStatusError` as `HTTPException(status_code=..., detail=str(e))`
  - a plain string like `"Client error '400 Bad Request' for url '...'"`,
  NOT the mock's original structured body (`{"name": "TicketsRestException",
  "message": "...", "status": ...}`). Every 4xx/5xx this collection gets
  back from an incidents route has lost that structure by the time it
  reaches the caller. See
  `incidents/errors/create-incident-400-from-mock.bru` for the request that
  demonstrates this - confirmed against a live run, not assumed. Not fixed
  here (out of scope for a test collection), but worth a follow-up.

## Retiring the Postman plan

`tests/README_TESTS.md` previously documented `tests/postman/` as if it
existed in the main tree - it doesn't. `tests/README_TESTS.md` has been
updated to point at `tests/bruno/` instead.

## Live-verification status

This collection was run for real (not just statically validated) against
`docker compose up` mocks (mongo, tickets, prediction, knowledge, squid,
external-rag - seeded via `docker/seed/seed.py`) and a locally running
gateway (`uvicorn app.main:app --port 8000`), using the Bruno CLI installed
under Node 20 (see above). Final result: **28/28 requests passed, 52/52
assertions passed**, across every folder including `chat/` and
`e2e-incident-flow/` - the chained flow actually created a ticket via a real
LangGraph run (offering self-help first, declining it, reaching
`awaiting_review`, approving, and dispatching), then confirmed it in
mock-tickets with the ML-prediction note present. The route-coverage check
also passed (all 20 real gateway routes covered).
