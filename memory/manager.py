"""
manager.py
The brain of the memory system. Matches the track's three asks, plus two
"advanced" behaviors layered on top:

  1. retrieve()            -> efficient storage/retrieval within a context budget
  2. process_turn()        -> writes new memories AND detects when the user
                               corrects something the agent previously believed
  3. run_forgetting_pass() -> timely forgetting: consolidates related memories
                               into a summary before they'd otherwise be lost,
                               then archives/deletes what's left
"""
import time
from collections import defaultdict
from .store import MemoryStore
from .scoring import retrieval_score, decay_value

# Rough token estimate: ~1 token per 3.3 English/mixed characters. Good enough
# for budgeting; swap for a real tokenizer if you need exact counts.
def _approx_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.3))


PROCESS_TURN_PROMPT = """You are the memory module of a personal agent, running after each turn.

Memories that were recalled and shown to the agent for this turn (numbered):
__RETRIEVED_MEMORIES__

Exchange:
User: __USER_MSG__
Agent: __AGENT_MSG__

Do two jobs:
1. EXTRACT any NEW facts worth remembering long-term: user preferences, stable
   facts, notable events, or corrections. Skip small talk and anything already
   obvious/generic. importance is 0.0-1.0 (0.9+ only for explicit strong
   preferences/corrections, 0.3-0.5 for minor/likely-to-change facts).
   type is one of: preference, fact, episodic, procedural.
2. FLAG CONTRADICTIONS: of the numbered memories above, list the numbers of
   any that this exchange directly contradicts or corrects (e.g. the user now
   says the opposite of what's remembered, or explicitly says to forget it).

Return ONLY this JSON object, no prose, no markdown fences:
{"new_memories": [{"content": "...", "type": "preference", "importance": 0.8, "tags": ["diet"]}], "corrected_indices": [1]}

Use empty arrays if nothing qualifies for either job.
"""

CONSOLIDATION_PROMPT = """Merge these related memories about the same user into ONE
concise sentence that preserves the important gist. Return ONLY the merged
sentence — no prose, no quotes, no explanation.

Memories:
__MEMORIES__
"""


class MemoryManager:
    def __init__(self, persist_dir: str, qwen_client, user_id: str):
        self.qwen = qwen_client
        self.store = MemoryStore(persist_dir, qwen_client, user_id)

    # ---------- 1. RETRIEVAL under a context budget ----------
    def retrieve(self, query: str, token_budget: int = 600, k_candidates: int = 15,
                 min_score: float = 0.15) -> list[dict]:
        candidates = self.store.query(query, n=k_candidates)
        now = time.time()
        for c in candidates:
            c["score"] = retrieval_score(
                similarity=c["similarity"],
                importance=c["importance"],
                last_accessed_at=c["last_accessed_at"],
                access_count=c["access_count"],
                now=now,
            )
        candidates.sort(key=lambda c: c["score"], reverse=True)

        selected, used_tokens = [], 0
        for c in candidates:
            if c["score"] < min_score:
                break
            cost = _approx_tokens(c["content"])
            if used_tokens + cost > token_budget:
                continue  # skip this one, keep checking smaller/higher-value ones
            selected.append(c)
            used_tokens += cost

        for c in selected:
            self.store.touch(c["id"])  # reinforcement: recalled memories decay slower
        return selected

    def format_for_prompt(self, memories: list[dict]) -> str:
        if not memories:
            return "(no relevant memories yet)"
        lines = []
        for m in memories:
            lines.append(f"- [{m['mem_type']}, importance={m['importance']:.2f}] {m['content']}")
        return "\n".join(lines)

    # ---------- 2. WRITE + advanced feature: automatic correction detection ----------
    def process_turn(self, user_msg: str, agent_msg: str, retrieved: list[dict],
                      session_id: str, dedup_threshold: float = 0.92) -> dict:
        """
        Single LLM call that both extracts new memories from this turn AND
        checks whether the user just contradicted one of the memories that
        was recalled and shown to the agent. This is the "increasingly
        accurate decisions" mechanism: a memory the user corrects gets
        fast-tracked toward forgetting instead of continuing to be recalled
        as if it were still true.
        """
        numbered = "\n".join(f"{i+1}. {m['content']}" for i, m in enumerate(retrieved)) or "(none)"
        prompt = (
            PROCESS_TURN_PROMPT
            .replace("__RETRIEVED_MEMORIES__", numbered)
            .replace("__USER_MSG__", user_msg)
            .replace("__AGENT_MSG__", agent_msg)
        )
        result = self.qwen.chat_json([{"role": "user", "content": prompt}])
        if not isinstance(result, dict):
            result = {}

        new_ids = self._store_new_memories(result.get("new_memories", []), session_id, dedup_threshold)

        corrected_ids = []
        for idx in result.get("corrected_indices", []):
            if isinstance(idx, int) and 1 <= idx <= len(retrieved):
                mem = retrieved[idx - 1]
                self.record_correction(mem["id"])
                corrected_ids.append(mem["id"])

        return {"new_ids": new_ids, "corrected_ids": corrected_ids}

    def _store_new_memories(self, items, session_id: str, dedup_threshold: float) -> list[str]:
        if not isinstance(items, list):
            return []
        stored_ids = []
        for item in items:
            content = (item.get("content") or "").strip()
            if not content:
                continue
            mem_type = item.get("type", "fact")
            importance = float(item.get("importance", 0.5))
            tags = item.get("tags", [])

            # Dedup / consolidate against existing near-identical memories
            existing = self.store.query(content, n=3)
            duplicate = next((e for e in existing if e["similarity"] >= dedup_threshold), None)
            if duplicate:
                self.store.touch(duplicate["id"])
                self.store.adjust_importance(duplicate["id"], delta=0.05)
                continue

            mem_id = self.store.add(content, mem_type, importance, tags, session_id)
            stored_ids.append(mem_id)
        return stored_ids

    def pin(self, content: str, session_id: str, mem_type: str = "fact") -> str:
        """Explicit user-requested memory ('/remember ...'): importance 1.0
        means decay_value() treats it as effectively permanent."""
        return self.store.add(content, mem_type, importance=1.0, tags=["pinned"], session_id=session_id)

    def record_correction(self, memory_id: str):
        """Call this when the user says a recalled memory is wrong/outdated."""
        self.store.adjust_importance(memory_id, delta=-0.6)  # fast-tracks it to forgetting

    def record_confirmation(self, memory_id: str):
        """Call this when a recalled memory was used and turned out right/useful."""
        self.store.adjust_importance(memory_id, delta=0.1)

    # ---------- 3. FORGETTING + advanced feature: consolidation ----------
    def run_forgetting_pass(self, archive_below: float = 0.15, delete_below: float = 0.03):
        """
        Three-stage forgetting:
          - memories about to be hard-deleted are first grouped by shared tags;
            groups of 2+ get MERGED by the LLM into one consolidated memory
            before the originals are deleted, so the gist survives even
            though the specific instances don't (mirrors memory consolidation
            in humans rather than just wiping data).
          - fades below archive_below -> soft-archived (excluded from
            retrieval, kept on disk for audit/undo)
          - fades below delete_below  -> hard deleted (after consolidation)
        Run this periodically (e.g. every N turns, or on session end).
        """
        now = time.time()
        report = {"archived": 0, "deleted": 0, "kept": 0, "consolidated_into": 0}

        to_delete, to_archive, kept = [], [], 0
        for m in self.store.all_active():
            d = decay_value(m["importance"], m["last_accessed_at"], m["access_count"], now)
            if d < delete_below:
                to_delete.append(m)
            elif d < archive_below:
                to_archive.append(m)
            else:
                kept += 1
        report["kept"] = kept

        # --- consolidate groups within to_delete that share a tag ---
        groups = defaultdict(list)
        untagged = []
        for m in to_delete:
            tags = [t for t in (m.get("tags") or "").split(",") if t]
            if tags:
                groups[tags[0]].append(m)
            else:
                untagged.append(m)

        consolidated_ids = set()
        for tag, group in groups.items():
            if len(group) < 2:
                continue
            merged_text = self._consolidate_group(group)
            if merged_text:
                all_tags = sorted({t for m in group for t in (m.get("tags") or "").split(",") if t})
                self.store.add(merged_text, "fact", importance=0.4, tags=all_tags, session_id="")
                report["consolidated_into"] += 1
                for m in group:
                    consolidated_ids.add(m["id"])

        for m in to_delete:
            self.store.delete(m["id"])
            report["deleted"] += 1

        for m in to_archive:
            self.store.archive(m["id"])
            report["archived"] += 1

        return report

    def _consolidate_group(self, group: list[dict]) -> str | None:
        text = "\n".join(f"- {m['content']}" for m in group)
        prompt = CONSOLIDATION_PROMPT.replace("__MEMORIES__", text)
        try:
            merged = self.qwen.chat([{"role": "user", "content": prompt}], temperature=0.2).strip()
        except Exception:
            return None
        return merged or None

    # ---------- helpers for CLI /memories and /forget ----------
    def list_active(self) -> list[dict]:
        return sorted(self.store.all_active(), key=lambda m: m["importance"], reverse=True)

    def forget_by_id_prefix(self, prefix: str) -> bool:
        for m in self.store.all_active():
            if m["id"].startswith(prefix):
                self.store.archive(m["id"])
                return True
        return False

    def stats(self) -> dict:
        return self.store.stats()