# Chat error cases — what's covered here vs. not

- **409 on `.../review` or `.../self-help` for a session with no pending
  draft/offer** — covered deterministically by the two `.bru` files in this
  folder. A never-messaged `session_id` is guaranteed to have
  `state.next != ("human_review",)` / `!= ("self_help_review",)`.
- **409 on `.../message` while the session IS paused at `human_review` or
  `self_help_review`** (`agent/chat.py` lines ~92-99) — NOT included as a
  standalone deterministic request here. Reaching that paused state at all
  depends on mock-model's confidence for whatever text is sent (see
  `docker/seed/data_model.py`) and on the cost-rule gate (`agent/state.py::confidence_threshold`),
  so it can't be triggered with a single fixed request the way the two cases
  above can. It IS exercised as part of
  `tests/bruno/itsm-gateway/e2e-incident-flow/` (send a message that reaches
  `awaiting_review`, then send a plain follow-up message instead of calling
  `.../review` — see that folder's own notes) and is already covered
  deterministically in `tests/agent/test_chat_endpoint.py` at the unit-test
  level, which controls the graph's state directly instead of going through
  real HTTP + a real mock-model keyword match.
