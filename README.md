# RAG Debugger Tool

A transparency and evaluation tool for Retrieval-Augmented Generation (RAG) pipelines. Unlike a standard RAG chatbot, this project focuses on **explainability and debugging** — exposing exactly what was retrieved, why, and how confident the system is in its answer.

---

## Features

- **Semantic retrieval** via ChromaDB with cosine similarity (OpenAI `text-embedding-3-small`)
- **Answer generation** via GPT-4o-mini using only retrieved context
- **Context relevance scoring** — TF-IDF cosine similarity between query and retrieved chunks
- **Hallucination estimation** — measures how much the answer diverges from retrieved context
- **Confidence scoring** — weighted combination of retrieval similarity and hallucination score
- **Automatic text chunking** — documents split into 500-char chunks with 50-char overlap for precise retrieval

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API | FastAPI + Uvicorn |
| Vector Store | ChromaDB (persistent, cosine distance) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI `gpt-4o-mini` |
| Evaluation | scikit-learn (TF-IDF, cosine similarity) |
| Config | python-dotenv |

---

## Project Structure

```
jozu-labs-rag-debugger-tool/
├── app/
│   ├── rag/
│   │   ├── embedder.py       # OpenAI embedding generation
│   │   ├── evaluator.py      # Relevance, hallucination, confidence scoring
│   │   ├── generator.py      # GPT-4o-mini answer generation
│   │   ├── loader.py         # .txt document loading with chunking
│   │   ├── pipeline.py       # RAG flow orchestration
│   │   └── vector_store.py   # ChromaDB indexing and search
│   ├── config.py             # Environment config and validation
│   ├── schemas.py            # Pydantic request models
│   └── main.py               # FastAPI app and endpoints
├── data/
│   └── docs/                 # Place your .txt documents here
├── chroma_db/                # ChromaDB persistent storage (auto-created)
├── requirements.txt
└── .env
```

---

## Getting Started

### 1. Clone and install

```bash
git clone <repo-url>
cd jozu-labs-rag-debugger-tool
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
```

### 3. Add documents

Place `.txt` files in the `data/docs/` directory. Each file will be automatically chunked (500 chars, 50-char overlap) before indexing.

### 4. Run the server

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

---

## API Reference

### `GET /`
Health check.

**Response:**
```json
{ "message": "RAG Debugger API is running" }
```

---

### `POST /index`
Loads and indexes all `.txt` documents from `data/docs/`.

**Response:**
```json
{
  "message": "Documents indexed successfully",
  "total_documents": 12
}
```

> Re-indexing is safe — documents are upserted, not duplicated.

---

### `POST /debug`
Runs a query through the full RAG pipeline and returns a debug report.

**Request body:**
```json
{
  "query": "What is retrieval-augmented generation?",
  "top_k": 3
}
```

| Field | Type | Default | Constraints |
|-------|------|---------|-------------|
| `query` | string | required | Non-empty |
| `top_k` | integer | `3` | 1–20 |

**Response:**
```json
{
  "query": "What is retrieval-augmented generation?",
  "answer": "RAG is a technique that...",
  "retrieved_documents": [
    {
      "id": "intro_chunk_0",
      "text": "...",
      "source": "data/docs/intro.txt",
      "distance": 0.1423,
      "similarity_score": 0.8577
    }
  ],
  "context_relevance": [
    { "source": "data/docs/intro.txt", "tfidf_relevance": 0.612 }
  ],
  "hallucination_score": 0.2341,
  "confidence_score": 0.7812,
  "explanation": {
    "retrieval": "Documents are ranked by cosine similarity to the query embedding.",
    "hallucination": "Lower score means the answer is more supported by retrieved context.",
    "confidence": "Calculated from retrieval similarity and answer-context alignment."
  }
}
```

**Score interpretation:**

| Metric | Range | Ideal |
|--------|-------|-------|
| `similarity_score` | 0–1 | Higher is better |
| `tfidf_relevance` | 0–1 | Higher is better |
| `hallucination_score` | 0–1 | **Lower** is better |
| `confidence_score` | 0–1 | Higher is better |

---

## How Scores Are Calculated

**Context Relevance** — TF-IDF cosine similarity between the query and each retrieved chunk. Measures lexical overlap.

**Hallucination Score** — `1 - cosine_similarity(answer, joined_context)` using TF-IDF. A score near 0 means the answer closely mirrors the retrieved context; near 1 means the answer introduces terms not present in the context.

**Confidence Score** — `(avg_similarity × 0.6) + ((1 - hallucination) × 0.4)`. Rewards both high retrieval quality and low hallucination risk.

---

## Roadmap

- [ ] Streamlit or React dashboard for visual debugging
- [ ] Model comparison: GPT vs Claude vs local LLM
- [ ] Citation-level answer grounding
- [ ] PDF and Markdown document support
- [ ] LangGraph agent workflow
- [ ] Evaluation dataset with expected answers and automated scoring


## Testing the Project

### 1. Start the server

```bash
uvicorn app.main:app --reload
```

### 2. Index the documents

```bash
curl -X POST http://localhost:8000/index
```

### 3. Run debug queries

> **Windows users:** use the `cmd` or `PowerShell` commands below — single-quoted JSON does not work on Windows.

**Command Prompt (cmd):**
```cmd
curl -X POST http://localhost:8000/debug -H "Content-Type: application/json" -d "{\"query\": \"What is retrieval-augmented generation?\", \"top_k\": 3}"
```

**PowerShell:**
```powershell
curl -X POST http://localhost:8000/debug -H "Content-Type: application/json" -d '{\"query\": \"What is hallucination in RAG systems?\", \"top_k\": 3}'
```

**Mac / Linux:**
```bash
curl -X POST http://localhost:8000/debug -H "Content-Type: application/json" -d '{"query": "What is hallucination in RAG systems?", "top_k": 3}'
```

### Sample queries to try

| Query | Expected behaviour |
|-------|--------------------|
| `What is retrieval-augmented generation?` | High relevance from `rag_overview.txt` |
| `How does cosine distance work in vector databases?` | Cross-doc retrieval across multiple files |
| `What chunk size should I use for OpenAI embeddings?` | Specific hit in `chunking_strategies.txt` |
| `Who invented the internet?` | Off-topic — expect high hallucination score |
