# RegQueryBot: Q&A over regulatory PDFs

![CI](https://github.com/me-ar/RAG-Pipepline-Project/actions/workflows/ci.yml/badge.svg)

A small retrieval-augmented generation (RAG) API. It stores PDFs in a vector database and answers questions
from them, returning the file and page behind each answer. Built with LangChain, ChromaDB and FastAPI.

For the measured side of RAG (BM25, dense, hybrid and re-ranking on a public benchmark), see
[rag-retrieval-evaluation](https://github.com/me-ar/rag-retrieval-evaluation).

## How it works

```
PDF -> pages -> 500-character chunks -> MiniLM embeddings -> ChromaDB
question -> 4 nearest chunks, each labelled [file, page] -> LLM -> answer + sources
```

- Embeddings run locally. The LLM is Groq (hosted) or Ollama (local), chosen in `.env`.
- Ingesting a file again replaces its old chunks instead of duplicating them.
- If nothing is retrieved, the API says so and does not call the LLM.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env                        # add GROQ_API_KEY, or set LLM_BACKEND=ollama
python -m app.ingest docs/your_file.pdf
uvicorn app.main:app                        # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What is the notice period?"}'
```

The response has the form `{"answer": "...", "sources": [{"source": "rules.pdf", "page": 2}]}`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests run offline. They use a real PDF and a real Chroma store with a fake embedder and a scripted LLM, so they
check the plumbing, not answer quality.

## Limits

- Scanned PDFs need OCR first.
- Answer quality has not been evaluated on this repo.
- `sources` lists every page retrieved, which may include pages the answer did not use.
