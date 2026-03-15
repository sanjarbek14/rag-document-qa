# RAG Document Q&A

A self-contained Retrieval-Augmented Generation (RAG) web app for document question-answering. Runs entirely locally — no API keys required.

## Stack

| Component | Library |
|-----------|---------|
| Web UI | Streamlit |
| PDF parsing | PyPDF2 |
| DOCX parsing | python-docx |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector search | FAISS (faiss-cpu) |
| LLM | Ollama — mistral:latest (local) |

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install and start Ollama

Make sure [Ollama](https://ollama.ai) is installed, then:

```bash
ollama pull mistral
ollama serve
```

Ollama must be running at `http://localhost:11434` before you start the app.

### 3. Run the app

```bash
streamlit run app.py
```

The app opens automatically in your browser at `http://localhost:8501`.

## Usage

1. Open the app in your browser.
2. In the **sidebar**, click "Browse files" and upload a PDF, TXT, or DOCX document.
3. Wait for the document to be processed (chunked and embedded — a few seconds).
4. Type a question in the input box at the bottom and press **Ask**.
5. The answer is displayed along with the source chunks that were used.

### Quick demo

A sample document is included at `sample_data/sample.txt` (topic: AI in Education).
Upload it and try questions like:

- "What are intelligent tutoring systems?"
- "What challenges does AI face in education?"
- "How does personalized learning work?"

## Architecture

```
User Question
      │
      ▼
  Embed question (all-MiniLM-L6-v2)
      │
      ▼
  FAISS similarity search → top-3 chunks
      │
      ▼
  Build prompt (context + question)
      │
      ▼
  Ollama /api/generate (mistral)
      │
      ▼
  Display answer + source citations
```

## File Overview

```
mini_project/
├── app.py              # Streamlit UI
├── rag_engine.py       # RAG pipeline (loading, chunking, embedding, retrieval, generation)
├── requirements.txt    # Python dependencies
├── sample_data/
│   └── sample.txt      # Demo document (AI in Education)
└── README.md
```

## Chunking Parameters

| Parameter | Value |
|-----------|-------|
| Chunk size | 500 characters |
| Overlap | 50 characters |
| Top-K retrieval | 3 chunks |
