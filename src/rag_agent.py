from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Dict, Any

from .models import Document
from .llm import BaseLLM, LLMError
from .logger import logger


PLAN_SYSTEM = """You are a planning agent for an Agentic RAG system.
Decide the next action based on the user question and current state.
Always return a single JSON object with keys: action, query, reason.
Valid actions: retrieve, refine, answer, clarify.
""".strip()

ANSWER_SYSTEM = """You are a helpful assistant for an Agentic RAG system.
Answer the question using the provided context only.
If the context is insufficient, say so and ask a clarification question.
""".strip()

MAX_CONTEXT_CHARS = 1200


@dataclass
class AgentStep:
    action: str
    detail: str


@dataclass
class AgentResult:
    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    steps: List[AgentStep] = field(default_factory=list)


def _safe_json_loads(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return {}
    return {}


def build_context(docs: List[Document]) -> str:
    lines = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page") or doc.metadata.get("slide") or doc.metadata.get("sheet")
        chunk = doc.metadata.get("chunk")
        location = []
        if page:
            location.append(f"page/slide/sheet: {page}")
        if chunk:
            location.append(f"chunk: {chunk}")
        meta = ", ".join(location) if location else ""
        header = f"[{idx}] {source}"
        if meta:
            header += f" ({meta})"
        lines.append(header)
        text = doc.text.strip()
        original_len = len(text)
        if len(text) > MAX_CONTEXT_CHARS:
            text = text[:MAX_CONTEXT_CHARS].rstrip() + "..."
            logger.debug("Document %d truncated from %d to %d chars - source: %s", idx, original_len, len(text), source)
        lines.append(text)
    return "\n\n".join(lines)


def build_citations(docs: List[Document]) -> List[Dict[str, Any]]:
    citations = []
    for idx, doc in enumerate(docs, start=1):
        citations.append({"id": idx, **doc.metadata})
    return citations


class AgenticRAG:
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def plan(self, question: str, state: Dict[str, Any]) -> Dict[str, Any]:
        summary = {
            "retrieved": len(state.get("retrieved", [])),
            "last_query": state.get("last_query"),
        }
        prompt = (
            f"User question: {question}\n"
            f"State summary: {json.dumps(summary)}\n"
            "Return JSON now."
        )
        logger.debug(
            "Planner input: question=%r retrieved=%d last_query=%r",
            question,
            summary["retrieved"],
            summary["last_query"],
        )
        try:
            response = self.llm.generate(PLAN_SYSTEM, prompt, temperature=0.1, max_tokens=200)
        except LLMError:
            return {"action": "retrieve", "query": question, "reason": "LLM unavailable"}
        data = _safe_json_loads(response)
        action = data.get("action") or "retrieve"
        query = data.get("query") or question
        reason = data.get("reason") or ""
        logger.info("Planner decision: action=%s query=%r reason=%r", action, query, reason)
        return {"action": action, "query": query, "reason": reason}

    def answer(self, question: str, context_docs: List[Document]) -> str:
        context = build_context(context_docs)
        logger.debug(
            "Answer prompt prepared: question_len=%d context_len=%d docs=%d - first doc preview: %.100s...",
            len(question),
            len(context),
            len(context_docs),
            context_docs[0].text if context_docs else "(no docs)"
        )
        prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
        )
        response = self.llm.generate(ANSWER_SYSTEM, prompt, temperature=0.2, max_tokens=700)
        logger.info("Answer produced: chars=%d", len(response))
        logger.debug("Answer raw response: %s", response)
        return response
