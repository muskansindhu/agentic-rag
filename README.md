# Agentic RAG System

A lightweight Agentic RAG system that ingests PDFs, DOCX, PPTX, Excel, and TXT files, stores embeddings in a vector database, and answers questions using a planning agent + LLM with citations.

## Features

- Multi-format ingestion: PDF, DOCX, PPT/PPTX, Excel, TXT
- Vector store backend: Milvus (with simple JSON fallback)
- Agentic workflow: plan → retrieve/refine → answer
- LLM via OpenAI
- Streamlit UI

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (or export variables):

```bash
export OPENAI_API_KEY=YOUR_KEY
export LLM_MODEL=gpt-4o-mini
```

## Milvus

Run Milvus locally with Docker:

```bash
docker compose -f docker-compose.yml up -d
```

## Backend

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Then use:

```bash
export VECTOR_BACKEND=milvus
export MILVUS_HOST=127.0.0.1
export MILVUS_PORT=19530
```

## Run UI (Streamlit)

```bash
streamlit run src/app.py
```
