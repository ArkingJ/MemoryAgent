"""
qwen_client.py
Thin wrapper around Qwen Cloud so the rest of the app never touches the SDK
directly. Qwen Cloud (docs.qwencloud.com) exposes an OpenAI-compatible API,
so we use the standard `openai` package pointed at Qwen Cloud's base URL.
"""
import os
import json
from openai import OpenAI

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
# dashscope-intl.aliyuncs.com is Alibaba Cloud's Model Studio / DashScope
# endpoint — this is the Alibaba Cloud infrastructure Qwen Cloud runs on.
BASE_URL = os.getenv("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "qwen3.7-plus")
EMBED_MODEL = os.getenv("QWEN_EMBED_MODEL", "text-embedding-v3")


class QwenClient:
    def __init__(self, chat_model: str = CHAT_MODEL, embed_model: str = EMBED_MODEL):
        if not DASHSCOPE_API_KEY:
            raise RuntimeError(
                "DASHSCOPE_API_KEY not set. Add your Qwen Cloud key from "
                "https://home.qwencloud.com/api-keys to .env"
            )
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.client = OpenAI(api_key=DASHSCOPE_API_KEY, base_url=BASE_URL)

    def chat(self, messages: list[dict], temperature: float = 0.4) -> str:
        resp = self.client.chat.completions.create(
            model=self.chat_model, messages=messages, temperature=temperature,
        )
        return resp.choices[0].message.content

    def chat_json(self, messages: list[dict], temperature: float = 0.0) -> dict | list:
        raw = self.chat(messages, temperature=temperature).strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.lower().startswith("json"):
                raw = raw[4:]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("[") if "[" in raw else raw.find("{")
            end = raw.rfind("]") if "]" in raw else raw.rfind("}")
            if start != -1 and end != -1:
                try:
                    return json.loads(raw[start : end + 1])
                except json.JSONDecodeError:
                    pass
            return []

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Confirmed via raw HTTP test: DashScope wants just {model, input} —
        # extra params like dimensions/encoding_format break request parsing
        # on this endpoint. Plain string for single input, list for batches.
        payload = texts[0] if len(texts) == 1 else texts
        resp = self.client.embeddings.create(model=self.embed_model, input=payload)
        vectors = [item.embedding for item in resp.data]
        return vectors