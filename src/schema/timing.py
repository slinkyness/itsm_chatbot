"""
src/schema/timing.py
───────────────────
Per-node latency event contract, for latency and inference-time benchmarking.
Populated by agent/timing.py's time_node wrapper, read back by
tests/agent/bench_graph_latency.py and any offline latency report.

node_path/llm_call_count/system_one_call_count are populated only on the one
TimingEvent per HTTP request agent/chat.py logs with node="__turn__"
(end-to-end latency at the HTTP layer); every other
TimingEvent (one per graph node, from time_node) leaves all three None. Kept
on this one shared model rather than a second event type so
read_timing_events()/the harness's own log reading stays a single
homogeneous JSONL shape.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class TimingEvent(BaseModel):
    """One latency record, one JSON line in the timing log (agent/timing_log.py).

    Attributes:
        node: Graph node name, or "__turn__" for the per-request end-to-end row.
        duration_ms: Wall-clock duration in milliseconds (time.perf_counter delta).
        timestamp: UTC time the event was recorded (after the node returned).
        session_id: The conversation's session id, when the state carries one.
    """

    node: str
    duration_ms: float
    timestamp: datetime
    session_id: Optional[str] = None
    node_path: Optional[list[str]] = (
        None  # __turn__ rows only - ordered list of graph nodes this request ran
    )
    llm_call_count: Optional[int] = (
        None  # __turn__ rows only - real LLM calls made during this request
    )
    system_one_call_count: Optional[int] = (
        None  # __turn__ rows only - System One calls made during this request
    )
