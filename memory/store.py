"""
store.py
Persistent (on-disk) vector store for memories, backed by ChromaDB.
This is what gives us cross-session recall: the collection lives on disk
under MEMORY_DB_DIR and is reopened next time the process starts.
"""
import os
import time
import uuid
import chromadb

MEM_TYPES = ("preference", "fact", "episodic", "procedural")


class QwenEmbeddingFunction:
    """Adapts our QwenClient to Chroma's embedding_function interface."""

    def __init__(self, qwen_client):
        self.qwen_client = qwen_client

    @staticmethod
    def _as_list(input) -> list[str]:
        # Different chromadb versions pass either a bare string or a list here.
        # Normalize once so we never accidentally double-wrap it.
        return [input] if isinstance(input, str) else list(input)

    def __call__(self, input) -> list[list[float]]:
        return self.qwen_client.embed(self._as_list(input))

    # Newer chromadb versions call these explicitly instead of __call__
    def embed_documents(self, input) -> list[list[float]]:
        return self.qwen_client.embed(self._as_list(input))

    def embed_query(self, input) -> list[list[float]]:
        return self.qwen_client.embed(self._as_list(input))

    # Chroma >=0.5 checks for a name() method on custom embedding fns
    def name(self):
        return "qwen-text-embedding"


class MemoryStore:
    def __init__(self, persist_dir: str, qwen_client, user_id: str):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.user_id = user_id
        self.collection = self.client.get_or_create_collection(
            name=f"memories_{user_id}",
            embedding_function=QwenEmbeddingFunction(qwen_client),
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, content: str, mem_type: str, importance: float,
            tags: list[str] | None = None, session_id: str = "") -> str:
        mem_id = str(uuid.uuid4())
        now = time.time()
        self.collection.add(
            ids=[mem_id],
            documents=[content],
            metadatas=[{
                "mem_type": mem_type if mem_type in MEM_TYPES else "fact",
                "importance": float(importance),
                "created_at": now,
                "last_accessed_at": now,
                "access_count": 0,
                "tags": ",".join(tags or []),
                "session_id": session_id,
                "archived": False,
            }],
        )
        return mem_id

    def query(self, text: str, n: int = 15) -> list[dict]:
        """Raw similarity search, no scoring/filtering applied yet."""
        n = min(n, max(self.collection.count(), 1))
        if n == 0:
            return []
        res = self.collection.query(query_texts=[text], n_results=n)
        out = []
        for i in range(len(res["ids"][0])):
            meta = res["metadatas"][0][i]
            if meta.get("archived"):
                continue
            distance = res["distances"][0][i]  # cosine distance -> similarity
            out.append({
                "id": res["ids"][0][i],
                "content": res["documents"][0][i],
                "similarity": 1 - distance,
                **meta,
            })
        return out

    def touch(self, mem_id: str):
        """Called when a memory is actually used in a prompt: reinforces it."""
        rec = self.collection.get(ids=[mem_id])
        if not rec["ids"]:
            return
        meta = rec["metadatas"][0]
        meta["last_accessed_at"] = time.time()
        meta["access_count"] = int(meta.get("access_count", 0)) + 1
        self.collection.update(ids=[mem_id], metadatas=[meta])

    def adjust_importance(self, mem_id: str, delta: float):
        rec = self.collection.get(ids=[mem_id])
        if not rec["ids"]:
            return
        meta = rec["metadatas"][0]
        meta["importance"] = max(0.0, min(1.0, float(meta.get("importance", 0.5)) + delta))
        self.collection.update(ids=[mem_id], metadatas=[meta])

    def all_active(self) -> list[dict]:
        res = self.collection.get()
        out = []
        for i, mem_id in enumerate(res["ids"]):
            meta = res["metadatas"][i]
            if meta.get("archived"):
                continue
            out.append({"id": mem_id, "content": res["documents"][i], **meta})
        return out

    def archive(self, mem_id: str):
        """Soft delete: kept for audit/undo, excluded from retrieval."""
        rec = self.collection.get(ids=[mem_id])
        if not rec["ids"]:
            return
        meta = rec["metadatas"][0]
        meta["archived"] = True
        self.collection.update(ids=[mem_id], metadatas=[meta])

    def delete(self, mem_id: str):
        self.collection.delete(ids=[mem_id])

    def stats(self) -> dict:
        active = self.all_active()
        by_type = {}
        for m in active:
            by_type[m["mem_type"]] = by_type.get(m["mem_type"], 0) + 1
        return {"total_active": len(active), "by_type": by_type}
