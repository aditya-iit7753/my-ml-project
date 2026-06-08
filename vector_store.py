"""SQLite-backed vector store."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assistant_rag.embeddings import cosine_similarity


@dataclass(frozen=True)
class SearchResult:
    document_id: str
    chunk_id: str
    title: str
    source: str | None
    content: str
    score: float
    metadata: dict[str, Any]


class SQLiteVectorStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def add_document(
        self,
        title: str,
        chunks: list[str],
        embeddings: list[list[float]],
        source: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        document_id = str(uuid.uuid4())
        metadata = metadata or {}
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (id, title, source, metadata_json)
                VALUES (?, ?, ?, ?)
                """,
                (document_id, title, source, json.dumps(metadata, ensure_ascii=True, sort_keys=True)),
            )
            connection.executemany(
                """
                INSERT INTO chunks (id, document_id, chunk_index, content, embedding_json, token_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(uuid.uuid4()),
                        document_id,
                        index,
                        content,
                        json.dumps(embedding),
                        len(content.split()),
                    )
                    for index, (content, embedding) in enumerate(zip(chunks, embeddings))
                ],
            )
        return document_id

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        rows = self._fetch_search_rows()
        scored: list[SearchResult] = []
        for row in rows:
            embedding = json.loads(row["embedding_json"])
            score = cosine_similarity(query_embedding, embedding)
            scored.append(
                SearchResult(
                    document_id=row["document_id"],
                    chunk_id=row["chunk_id"],
                    title=row["title"],
                    source=row["source"],
                    content=row["content"],
                    score=score,
                    metadata=json.loads(row["metadata_json"] or "{}"),
                )
            )
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT d.id, d.title, d.source, d.metadata_json, d.created_at, COUNT(c.id) AS chunks
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                """
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "source": row["source"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "created_at": row["created_at"],
                "chunks": row["chunks"],
            }
            for row in rows
        ]

    def reset(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM documents")

    def _fetch_search_rows(self) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return connection.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    c.content,
                    c.embedding_json,
                    d.title,
                    d.source,
                    d.metadata_json
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                """
            ).fetchall()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode = MEMORY")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection
