from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Iterable
import os
import re

from .logger import logger
from .config import Settings
from .models import Document
from .loaders import load_directory
from .chunking import chunk_documents
from .embeddings import EmbeddingModel
from .vector_store import VectorStore
from .llm import build_llm, LLMError
from .rag_agent import AgenticRAG, AgentResult, AgentStep, build_citations


@dataclass
class RetrievalState:
    retrieved: List[Document] = field(default_factory=list)
    last_query: str | None = None


class RAGPipeline:
    """High-level orchestrator for ingestion and question answering."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = EmbeddingModel()
        collection_name = settings.milvus_collection or settings.collection_name
        self.vector_store = VectorStore(
            settings.persist_dir,
            collection_name,
            settings.vector_backend,
            settings.milvus_host,
            settings.milvus_port,
        )
        self.llm = build_llm(settings.openai_api_key, settings.llm_model)
        self.agent = AgenticRAG(self.llm)

    def ingest(self, data_dir: str | None = None) -> int:
        directory = data_dir or self.settings.data_dir
        logger.debug("Starting document ingestion process from directory: %s - scanning for supported file types", directory)

        docs = self._load_documents(directory)
        logger.debug("Successfully loaded %d documents from directory - ready to proceed with chunking process", len(docs))

        chunks = self._chunk_documents(docs)
        logger.debug("Document chunking completed - created %d text chunks with size %d and overlap %d", len(chunks), self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            return 0

        embeddings = self._embed_chunks(chunks)
        logger.debug("Persisting %d embedded chunks to vector store backend: %s - finalizing ingestion process", len(chunks), self.vector_store.backend)
        return self.vector_store.add(chunks, embeddings)

    def answer(self, question: str, max_steps: int = 3) -> AgentResult:
        state = RetrievalState()
        steps: List[AgentStep] = []

        for _ in range(max_steps):
            plan = self.agent.plan(question, {"retrieved": state.retrieved, "last_query": state.last_query})
            action, query, reason = self._normalize_plan(plan, question, state)
            steps.append(AgentStep(action=action, detail=reason))

            if action == "clarify":
                return AgentResult(
                    answer="I need clarification to proceed. Could you rephrase or narrow the question?",
                    steps=steps,
                )

            if action in {"retrieve", "refine"}:
                state.retrieved = self._retrieve_documents(query, question)
                state.last_query = query
                if action == "refine":
                    continue

            if action == "answer":
                break

        if not state.retrieved:
            return AgentResult(
                answer="No relevant documents were found. Try ingesting data or refining the question.",
                steps=steps,
            )

        try:
            answer = self.agent.answer(question, state.retrieved)
        except LLMError as exc:
            answer = self._fallback_answer(state.retrieved, exc)

        return AgentResult(answer=answer, citations=build_citations(state.retrieved), steps=steps)

    def _load_documents(self, directory: str) -> List[Document]:
        return load_directory(Path(directory))

    def _chunk_documents(self, docs: List[Document]) -> List[Document]:
        return chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)

    def _embed_chunks(self, chunks: List[Document]) -> List[List[float]]:
        logger.debug("Generating vector embeddings for %d text chunks using embedding model - this may take a moment", len(chunks))
        return self.embedder.embed_documents([c.text for c in chunks])

    def _retrieve_documents(self, query: str, question: str) -> List[Document]:
        logger.debug("Retrieving documents for query: '%s' - searching vector store with top_k=%d", query, self.settings.top_k)
        embedding = self.embedder.embed_query(query)
        docs = self.vector_store.search(embedding, self.settings.top_k)
        logger.debug("Vector search returned %d documents - sources: %s", len(docs), [d.metadata.get('source', 'unknown') for d in docs])
        if not self.settings.enable_lexical:
            return docs
        lexical_docs = self._lexical_search(question, self.settings.lexical_top_k)
        logger.debug("Lexical search returned %d additional documents - merging with vector results", len(lexical_docs))
        return self._merge_docs(docs, lexical_docs)

    def _normalize_plan(self, plan: Dict[str, Any], question: str, state: RetrievalState) -> tuple[str, str, str]:
        action = plan.get("action", "retrieve")
        query = plan.get("query") or question
        reason = plan.get("reason") or ""
        if action not in {"retrieve", "refine", "answer", "clarify"}:
            action = "retrieve"
        if action == "answer" and not state.retrieved:
            action = "retrieve"
        return action, query, reason

    def _fallback_answer(self, docs: List[Document], exc: Exception) -> str:
        snippets = "\n\n".join([f"[{i + 1}] {d.text[:400]}" for i, d in enumerate(docs)])
        return (
            f"LLM provider error: {exc}\n\n"
            "Here are the most relevant excerpts:\n\n"
            + snippets
        )

    def _lexical_search(self, question: str, k: int) -> List[Document]:
        docs = self.vector_store.all_documents()
        if not docs:
            return []
        terms = self._tokenize(question)
        if not terms:
            return []
        scored = []
        for doc in docs:
            score = self._score_terms(terms, doc.text)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:k]]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return [t for t in tokens if len(t) > 2]

    @staticmethod
    def _score_terms(terms: List[str], text: str) -> int:
        text_lower = text.lower()
        score = 0
        for term in terms:
            score += text_lower.count(term)
        return score

    @staticmethod
    def _merge_docs(primary: Iterable[Document], secondary: Iterable[Document]) -> List[Document]:
        merged: List[Document] = []
        seen = set()
        for doc in list(primary) + list(secondary):
            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.metadata.get("chunk"),
                doc.text[:120],
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
        return merged


def build_pipeline(settings: Settings | None = None) -> RAGPipeline:
    return RAGPipeline(settings or Settings())
