# MemoryAgent — persistent-memory agent on Qwen Cloud

An agent that remembers a specific user across sessions: it stores what it
learns, retrieves only what's relevant within a limited context budget, and
forgets stale information on a schedule — rather than either remembering
everything forever or nothing at all.

Built for the **MemoryAgent** track. Reasoning + embeddings run on **Qwen
Cloud (DashScope)**; this repo has no Anthropic dependency at runtime (Claude
was just used as the pair-programmer to design/write it — see "How this was
built" below).

## Architecture

```
main.py          CLI loop
agent.py         MemoryAgent: short-term buffer + long-term memory + Qwen calls
qwen_client.py   DashScope wrapper (chat + embeddings)
memory/
  store.py       Chroma-backed persistent vector store (on-disk = cross-session)
  manager.py     retrieval scoring, extraction ("write"), forgetting pass
  scoring.py     the actual math for recall ranking and decay
```

### 1. Efficient storage & retrieval
Every memory is stored with: content, embedding, `mem_type`
(preference/fact/episodic/procedural), `importance`, `created_at`,
`last_accessed_at`, `access_count`.

At retrieval time, candidates come back from a vector similarity search, then
get **re-ranked** by:

```
score = 0.55·similarity + 0.25·importance + 0.10·recency + 0.10·reinforcement
```

Memories are then packed into a **hard token budget** (default 500 tokens),
highest score first, so the prompt never balloons no matter how much history
exists — this is the "recall critical memories within limited context
windows" requirement. Anything not worth the budget just gets left out rather
than truncated mid-sentence.

### 2. Timely forgetting
A separate `decay_value()` function (Ebbinghaus-style exponential decay,
half-life stretched by importance and reinforcement) runs independently of
any query, every 6 turns and on exit:

- decay < 0.15 → **soft-archived** (excluded from retrieval, kept on disk for
  audit/undo)
- decay < 0.03 → **hard deleted**
- Explicit user corrections (`record_correction`) fast-track a memory toward
  deletion instead of waiting on natural decay — if the user says "actually
  I'm not vegetarian anymore," that memory shouldn't linger for weeks.
- Near-duplicate new memories are **consolidated** into the existing one
  (reinforced + importance bumped) instead of stored again, so repeated
  preferences don't spam the store.

### 3. Increasingly accurate decisions
Every retrieved memory that gets used is "touched" (`access_count++`,
`last_accessed_at` refreshed), which both slows its decay and raises its
future retrieval rank — memories the agent actually relies on become
stickier over time, mimicking reinforcement. `record_confirmation` /
`record_correction` let you wire in explicit feedback (e.g. a thumbs up/down
in a real UI) to directly adjust confidence.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env, add your Qwen Cloud key from https://home.qwencloud.com/api-keys
```

Qwen Cloud exposes an OpenAI-compatible API (`openai` package + a DashScope
base URL), not the old `dashscope` SDK — `qwen_client.py` is built around
`openai.OpenAI(base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1")`.
Model names on Qwen Cloud look like `qwen3.7-plus` / `qwen3.7-max` /
`qwen3.6-flash` for chat and `text-embedding-v4` for embeddings — these are
the `.env` defaults.

## Run

```bash
python main.py
```

Try this to see all three mechanisms:
1. Tell it a preference ("I'm vegetarian, never suggest meat recipes").
2. Ask something unrelated a few times (burns turns, watch `/stats`).
3. Ask it something where the preference matters — it should recall it.
4. Exit (`/exit`), **restart** `python main.py` with the same user id — the
   preference is still there. That's cross-session persistence.
5. Correct it ("actually I eat meat now") — the old memory's importance drops
   sharply and it'll be archived/deleted on the next forgetting pass.

## How this was built

I sketched the initial architecture and wrote the early boilerplate with a bit of help from Claude (free plan—mostly for bouncing ideas around and catching blind spots). From there, I did all the heavy lifting inside Cursor: dialing in the forgetting curve, stress-testing the multi-signal retrieval weights, wiring up the FastAPI endpoints, and hammering out the edge cases that popped up. If I circle back to this, I want to throw together a clean web UI, swap Chroma for DashScope's own native vector store to cut the dependency bloat, and build a memory_graph.py module to track relationships between people, topics, and facts across sessions.

## Suggested extensions if you have more time
- Swap the CLI for a small FastAPI/Streamlit UI with thumbs up/down per
  memory → wires directly into `record_confirmation`/`record_correction`.
- Add a **consolidation** job that periodically asks Qwen to merge multiple
  related episodic memories into one summarized semantic memory (classic
  "sleep consolidation" pattern) instead of just decaying them.
- Multi-user support is already there via `user_id` — each gets an isolated
  Chroma collection.
