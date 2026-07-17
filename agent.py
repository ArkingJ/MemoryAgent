"""
agent.py
Ties together: short-term conversation buffer (this session) +
long-term memory (across sessions, via MemoryManager) + Qwen Cloud reasoning.
"""
import uuid
import time
from qwen_client import QwenClient
from memory.manager import MemoryManager

SYSTEM_TEMPLATE = """You are a helpful personal assistant with persistent memory
of this specific user across all past conversations.

Relevant memories retrieved for this turn (most useful first):
{memories}

Guidelines:
- Use these memories naturally, don't recite them robotically.
- If a memory seems outdated or contradicts what the user just said, trust the
  user's latest statement and mention you're updating what you remember.
- If you don't have relevant memory, just say so briefly and answer normally.
"""

FORGET_EVERY_N_TURNS = 6
SHORT_TERM_TURNS = 6  # how many raw turns stay in the live context window


class MemoryAgent:
    def __init__(self, user_id: str, memory_dir: str = "./memory_db"):
        self.user_id = user_id
        self.session_id = str(uuid.uuid4())[:8]
        self.qwen = QwenClient()
        self.memory = MemoryManager(memory_dir, self.qwen, user_id)
        self.short_term: list[dict] = []  # this session's raw turns
        self.turn_count = 0

    def chat(self, user_message: str) -> dict:
        self.turn_count += 1

        # 1. Retrieve relevant long-term memories, budgeted so they can't
        #    blow out the context window regardless of how much history exists.
        retrieved = self.memory.retrieve(user_message, token_budget=500)
        memory_block = self.memory.format_for_prompt(retrieved)

        # 2. Build the prompt: system (memories) + recent raw turns + new message
        messages = [{"role": "system", "content": SYSTEM_TEMPLATE.format(memories=memory_block)}]
        messages.extend(self.short_term[-SHORT_TERM_TURNS * 2 :])
        messages.append({"role": "user", "content": user_message})

        # 3. Reason with Qwen
        reply = self.qwen.chat(messages)

        # 4. Update short-term buffer
        self.short_term.append({"role": "user", "content": user_message})
        self.short_term.append({"role": "assistant", "content": reply})

        # 5. Write + advanced feature: extract new memories AND detect if this
        #    turn corrects/contradicts any memory that was just recalled.
        result = self.memory.process_turn(user_message, reply, retrieved, self.session_id)

        # 6. Periodic forgetting pass (timely forgetting, with consolidation)
        forget_report = None
        if self.turn_count % FORGET_EVERY_N_TURNS == 0:
            forget_report = self.memory.run_forgetting_pass()

        return {
            "reply": reply,
            "used_memories": [m["content"] for m in retrieved],
            "new_memories_written": len(result["new_ids"]),
            "corrected_memories": len(result["corrected_ids"]),
            "forgetting_report": forget_report,
        }

    def stats(self) -> dict:
        return self.memory.stats()
