# Agentic RAG System Design

## Overview

This system ingests heterogeneous documents (PDF, DOCX, PPTX, Excel, TXT), chunks and embeds them, stores vectors in a persistent database, and answers questions using an agentic workflow that plans retrieval steps before generating a grounded answer with citations.

## Architecture Diagram

```mermaid
flowchart LR
  U[User] --> UI[Streamlit UI / CLI]
  UI --> ING[Ingestion Pipeline]
  ING --> LDR[Document Loaders]
  LDR --> CHK[Chunking]
  CHK --> EMB[Embedding Model]
  EMB --> VDB[(Milvus Vector DB)]
  UI --> AG[Agentic Orchestrator]
  AG --> VDB
  AG --> LLM[LLM Provider]
  VDB --> AG
  AG --> UI
```

## Agentic Workflow Design

1. **Plan**: A planning agent decides the next action (`retrieve`, `refine`, `answer`, `clarify`) based on current state.
2. **Retrieve**: The system embeds the selected query and retrieves top-k chunks.
3. **Refine**: If needed, the planner can adjust the query and re-run retrieval.
4. **Answer**: The LLM composes a response grounded in the retrieved context and outputs citations.

The agent loop is bounded to keep latency predictable while still showing agentic behavior.

## Context Construction Strategy

- Each chunk includes metadata (source file, page/slide/sheet, chunk index).
- Retrieved chunks are assembled into a structured context with numbered references.

## Technology Choices and Rationale

- **Vector DB**: Milvus (production-grade scalability) with a simple JSON fallback for local demos.
- **Embeddings**: Lightweight hash-based embeddings for fast, low-memory local indexing.
- **LLM**: OpenAI (configured via environment variables).
- **UI**: Streamlit for a lightweight, clean demo interface.

## Key Design Decisions

- Keep loaders modular to support multiple file types with clear metadata.
- Use an explicit planning step to demonstrate agentic control.
- Provide both CLI and UI to simplify testing and demos.
- Make the vector store persistent for repeat queries without re-ingestion.

## Limitations

- Hash embeddings trade quality for speed and simplicity.
- The agent planner is single-step and could be extended with tool-usage memory.
- No multi-tenant isolation or access controls.
- Offline embeddings may underperform on domain-specific jargon compared to paid APIs.

## Future Enhancements

- Add advanced indexing strategies and sharding in Milvus for larger corpora.
- Add reranking and hybrid (BM25 + vector) retrieval.
- Integrate MCP servers as external tools for real-time data access.
