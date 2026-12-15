from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.llm import get_llm
from app.retriever import RagChain, get_chain

app = FastAPI(title="RegQueryBot", description="Regulatory document Q&A API")


@lru_cache(maxsize=1)
def load_chain() -> RagChain:
    """Built on first use, so the API can start before any documents are ingested."""
    return get_chain(get_llm())


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    source: str
    page: int | None = None


class Answer(BaseModel):
    answer: str
    sources: list[Source]


@app.post("/query", response_model=Answer)
def query_docs(q: Query) -> Answer:
    try:
        chain = load_chain()
    except RuntimeError as e:  # missing API key or wrong backend name
        raise HTTPException(status_code=503, detail=str(e)) from e
    result = chain.invoke(q.question)
    found = {(d.metadata.get("source", "unknown"), d.metadata.get("page")) for d in result["documents"]}
    sources = [Source(source=s, page=p) for s, p in sorted(found, key=lambda x: (x[0], x[1] or 0))]
    return Answer(answer=result["answer"], sources=sources)


@app.get("/health")
def health():
    return {"status": "ok"}
