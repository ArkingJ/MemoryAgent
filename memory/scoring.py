"""
scoring.py
Two separate scoring functions, on purpose:

1. retrieval_score  -> "which memories are most worth putting in the prompt right now"
   combines semantic similarity + importance + recency + reinforcement (access_count)

2. decay_value       -> "how alive is this memory over time, independent of any query"
   used by the forgetting pass to archive/delete stale memories.

Keeping them separate matters: a memory can be highly important (decay_value high)
but irrelevant to the current query (retrieval_score low), and vice versa.
"""
import math
import time

# --- retrieval weighting ---
W_SIMILARITY = 0.55
W_IMPORTANCE = 0.25
W_RECENCY = 0.10
W_REINFORCEMENT = 0.10

RECENCY_HALF_LIFE_DAYS = 14.0      # recency term halves every 2 weeks
DECAY_HALF_LIFE_DAYS = 30.0        # base forgetting half-life for an "average" memory
REINFORCEMENT_CAP = 10             # accesses beyond this stop adding extra weight


def _days_since(ts: float, now: float | None = None) -> float:
    now = now or time.time()
    return max(0.0, (now - ts) / 86400.0)


def recency_term(last_accessed_at: float, now: float | None = None) -> float:
    days = _days_since(last_accessed_at, now)
    return math.exp(-math.log(2) * days / RECENCY_HALF_LIFE_DAYS)


def reinforcement_term(access_count: int) -> float:
    return min(access_count, REINFORCEMENT_CAP) / REINFORCEMENT_CAP


def retrieval_score(similarity: float, importance: float, last_accessed_at: float,
                     access_count: int, now: float | None = None) -> float:
    return (
        W_SIMILARITY * similarity
        + W_IMPORTANCE * importance
        + W_RECENCY * recency_term(last_accessed_at, now)
        + W_REINFORCEMENT * reinforcement_term(access_count)
    )


def decay_value(importance: float, last_accessed_at: float, access_count: int,
                 now: float | None = None) -> float:
    """
    Ebbinghaus-style exponential decay, but importance and reinforcement
    stretch the half-life: important / frequently-recalled memories decay slower.
    A pinned memory (importance >= 0.95) effectively never decays.
    """
    if importance >= 0.95:
        return 1.0
    days = _days_since(last_accessed_at, now)
    half_life = DECAY_HALF_LIFE_DAYS * (0.5 + importance) * (1 + 0.15 * min(access_count, REINFORCEMENT_CAP))
    return math.exp(-math.log(2) * days / half_life)
