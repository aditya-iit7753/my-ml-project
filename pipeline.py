"""High-level RAG assistant orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from assistant_rag.chunking import chunk_text
from assistant_rag.config import Settings, load_settings
from assistant_rag.document_intelligence import DocumentAnalyzer, extract_text_from_bytes, profile_to_metadata
from assistant_rag.embeddings import HashingEmbeddingProvider
from assistant_rag.llm import AnswerGenerator, LLMSettings
from assistant_rag.memory import ConversationMemory
from assistant_rag.vector_store import SQLiteVectorStore


class RAGAssistant:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.embeddings = HashingEmbeddingProvider(self.settings.embedding_dimensions)
        self.vector_store = SQLiteVectorStore(self.settings.vector_store_path)
        self.memory = ConversationMemory(self.settings.memory_store_path)
        self.analyzer = DocumentAnalyzer()
        self.answer_generator = AnswerGenerator(
            LLMSettings(
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url,
                model=self.settings.llm_model,
            )
        )

    def ingest_text(
        self,
        title: str,
        content: str,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        chunks = chunk_text(content, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError("Cannot ingest empty content")

        profile = self.analyzer.profile(content)
        combined_metadata = {**(metadata or {}), **profile_to_metadata(profile)}
        vectors = self.embeddings.embed(chunk.content for chunk in chunks)
        document_id = self.vector_store.add_document(
            title=title,
            chunks=[chunk.content for chunk in chunks],
            embeddings=vectors,
            source=source,
            metadata=combined_metadata,
        )
        return {
            "document_id": document_id,
            "title": title,
            "chunks": len(chunks),
            "profile": combined_metadata,
        }

    def ingest_file(
        self,
        filename: str,
        data: bytes,
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        content = extract_text_from_bytes(filename, data)
        title = Path(filename).stem or filename
        return self.ingest_text(title=title, content=content, source=source or filename, metadata=metadata)

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        query_vector = self.embeddings.embed_one(query)
        results = self.vector_store.search(query_vector, top_k or self.settings.default_top_k)
        return [
            {
                "document_id": result.document_id,
                "chunk_id": result.chunk_id,
                "title": result.title,
                "source": result.source,
                "content": result.content,
                "score": round(result.score, 4),
                "metadata": result.metadata,
            }
            for result in results
        ]

    def chat(self, session_id: str, message: str, top_k: int | None = None) -> dict[str, Any]:
        self.memory.append(session_id, "user", message)
        query_vector = self.embeddings.embed_one(message)
        raw_results = self.vector_store.search(query_vector, top_k or self.settings.default_top_k)
        history = self.memory.history(session_id)
        answer = self.answer_generator.generate(message, raw_results, history)
        sources = [
            {
                "rank": index + 1,
                "document_id": result.document_id,
                "chunk_id": result.chunk_id,
                "title": result.title,
                "source": result.source,
                "score": round(result.score, 4),
            }
            for index, result in enumerate(raw_results)
        ]
        self.memory.append(session_id, "assistant", answer, {"sources": sources})
        return {
            "session_id": session_id,
            "answer": answer,
            "sources": sources,
            "llm_enabled": self.answer_generator.enabled,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()

    def get_memory(self, session_id: str, limit: int = 12) -> list[dict[str, Any]]:
        return self.memory.history(session_id, limit)

    def reset(self) -> None:
        self.vector_store.reset()
        self.memory.reset()

