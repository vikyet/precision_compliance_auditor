# Precision Compliance Auditor

RAG pipeline over PDFs: index documents with LlamaIndex, store vectors in Qdrant (hybrid search), optional Cohere rerank, Streamlit Q&A app, and RAGAS evaluation.

---

## Architecture

The system ingests PDFs, chunks and embeds them (dense + sparse), stores them in Qdrant, and serves queries via hybrid retrieval, optional reranking, and an LLM.

```mermaid
flowchart TB
    subgraph Ingest["Ingest pipeline"]
        PDF[PDFs in pdfs/]
        Reader[SimpleDirectoryReader]
        Split[SentenceSplitter chunk_size=512]
        Embed[Dense embeddings: OpenAI or HuggingFace]
        Sparse[Sparse vectors: FastEmbed]
        PDF --> Reader --> Split --> Embed
        Split --> Sparse
        Embed --> Qdrant
        Sparse --> Qdrant
    end

    subgraph Store["Vector store"]
        Qdrant[(Qdrant qdrant_data/)]
    end

    subgraph Query["Query pipeline"]
        Q[User question]
        Hybrid[Hybrid search: dense + sparse]
        Rerank[Cohere Rerank top 3]
        LLM[LLM response]
        Q --> Hybrid --> Rerank --> LLM
        Qdrant --> Hybrid
    end

    subgraph Apps["Applications"]
        CLI[index_pdfs_qdrant_hybrid.py]
        UI[Streamlit app.py]
        Eval[evaluate_rag_ragas.py]
    end

    CLI --> Ingest
    CLI --> Query
    UI --> Query
    Eval --> Query
```

---

## System design

| Layer | Role |
|-------|------|
| **Documents** | PDFs in `pdfs/` (or `PDF_DIR`). |
| **Chunking** | `SentenceSplitter` (512 tokens, 50 overlap) to keep sentences intact. |
| **Embeddings** | Dense: OpenAI (if `OPENAI_API_KEY`) or HuggingFace `BAAI/bge-small-en-v1.5`. Sparse: FastEmbed for hybrid search. |
| **Vector store** | Qdrant (local path `./qdrant_data`). One collection; dense + sparse vectors for hybrid search. |
| **Retrieval** | Hybrid: dense similarity + sparse (keyword-style), then optional Cohere Rerank to top 3. |
| **Apps** | CLI for indexing/one-off queries; Streamlit for interactive Q&A; RAGAS script for faithfulness/answer relevancy. |

---

## Main components

- **`index_pdfs_qdrant_hybrid.py`** – Build index from PDFs, load index from Qdrant, run hybrid (+ optional rerank) queries.
- **`app.py`** – Streamlit UI: load index once, text input, show answer and source chunks.
- **`evaluate_rag_ragas.py`** – RAGAS evaluation: faithfulness and answer relevancy over a question set (e.g. `eval_questions.json`).
- **`.env`** – `OPENAI_API_KEY`, `COHERE_API_KEY`; optional `PDF_DIR`, `QDRANT_PATH`, `COLLECTION_NAME`.

---

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Add API keys to `.env`. Put PDFs in `pdfs/`, then:

```bash
# Index PDFs (creates/updates Qdrant)
python index_pdfs_qdrant_hybrid.py

# Optional: one-off query
python index_pdfs_qdrant_hybrid.py --query "Your question?"

# Streamlit Q&A app
streamlit run app.py

# RAGAS evaluation
python evaluate_rag_ragas.py --questions-file eval_questions.json
```

---

## Design notes

- **Hybrid search** improves recall for both semantic and keyword-style questions.
- **Cohere Rerank** improves precision of the top few results when `COHERE_API_KEY` is set.
- **SentenceSplitter** (512) balances context length and retrieval granularity; overlap reduces boundary effects.
