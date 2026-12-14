"""
scripts/chat_repl.py
─────────────────────
Local dev REPL driving agent.graph.graph directly: no HTTP, no deployment.
LangGraph's compiled graph is just a Python object once imported; it doesn't
need a server to run a conversation end-to-end.

Async throughout: enrichment_node/dispatch_node are async (the concurrent
enrichment fan-out), and this installed langgraph version requires ainvoke()/
aget_state()/aupdate_state() once any node in the graph lacks a sync
implementation: the sync invoke()/get_state()/update_state() raise TypeError
even as the single outermost caller.

Requires the mock stack running (docker compose up -d --build from docker/)
and docker/seed/seed.py already run.

Run:
    python scripts/chat_repl.py
"""

import asyncio
import uuid
from datetime import datetime, timezone

from agent.graph import graph
from src.schema.app import ConversationTurn


async def main() -> None:
    """Terminal chat with the agent graph in one new thread: each line typed is one customer turn.
    While the graph waits in human_review, the draft is approved or rejected at the prompt (a
    rejection asks for the reason; the assistant then waits for the next line). Ends once the
    ticket is dispatched or escalated."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    print(f"New conversation: thread_id={thread_id}")

    while True:
        user_text = input("You: ").strip()
        if not user_text:
            continue

        turn = ConversationTurn(
            timestamp=datetime.now(timezone.utc).isoformat(),
            speaker="user",
            message=user_text,
        )
        result = await graph.ainvoke({"chat_log": [turn], "session_id": thread_id}, config)

        message = result.get("agent_message") or result.get("draft_solution") or "..."
        print("Bot:", message)

        # An approval dispatches; a rejection ends the turn with the assistant's
        # question, and the next line typed is the customer's answer to it.
        state = await graph.aget_state(config)
        if state.next == ("human_review",):
            approve = input("Approve draft? [y/n]: ").strip().lower() == "y"
            feedback = None if approve else input("What's wrong with it? ")
            await graph.aupdate_state(
                config, {"user_approved": approve, "user_feedback": feedback}
            )
            result = await graph.ainvoke(None, config)

            if result.get("dispatched"):
                print(f"Bot: Ticket created — {result.get('itsm_ticket_id')}")
            elif result.get("dispatch_error"):
                print(f"Bot: Dispatch failed — {result['dispatch_error']}")
            elif result.get("agent_message"):
                print("Bot:", result["agent_message"])

        if result.get("dispatched") or result.get("escalated"):
            print("--- conversation ended ---")
            break


if __name__ == "__main__":
    asyncio.run(main())
