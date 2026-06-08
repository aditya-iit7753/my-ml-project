"""Answer generation with optional OpenAI-compatible chat completions."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from assistant_rag.vector_store import SearchResult


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = ""


class AnswerGenerator:
    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return bool(self.settings.api_key and self.settings.model)

    def generate(
        self,
        question: str,
        contexts: list[SearchResult],
        history: list[dict[str, Any]],
    ) -> str:
        if self.enabled:
            try:
                return self._generate_with_llm(question, contexts, history)
            except RuntimeError:
                return self._generate_extractive(question, contexts)
        return self._generate_extractive(question, contexts)

    def _generate_with_llm(
        self,
        question: str,
        contexts: list[SearchResult],
        history: list[dict[str, Any]],
    ) -> str:
        context_text = "\n\n".join(
            f"[{index + 1}] {result.title}: {result.content}"
            for index, result in enumerate(contexts)
        )
        recent_history = [
            {"role": item["role"], "content": item["content"]}
            for item in history[-8:]
            if item["role"] in {"user", "assistant"}
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an enterprise AI assistant. Answer only from the supplied context. "
                    "If the context is insufficient, say what is missing. Include concise citations "
                    "using bracket numbers like [1]."
                ),
            },
            *recent_history,
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            },
        ]
        payload = json.dumps({"model": self.settings.model, "messages": messages, "temperature": 0.2}).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.settings.base_url.rstrip('/')}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.settings.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("LLM provider request failed") from exc

        try:
            return body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM provider returned an unexpected response") from exc

    def _generate_extractive(self, question: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return "I do not have enough indexed context to answer that yet. Ingest a document first."

        best = contexts[0]
        citations = ", ".join(f"[{index + 1}]" for index, _ in enumerate(contexts[:3]))
        answer = (
            f"Based on the retrieved knowledge base, the strongest match says: {best.content} "
            f"Relevant sources: {citations}."
        )
        if len(answer) > 900:
            answer = answer[:897].rstrip() + "..."
        return answer

