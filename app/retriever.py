"""Retrieval and answer generation over the ChromaDB store."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from app.ingest import PERSIST_DIR, get_store

NOT_FOUND = "I cannot find this in the provided documents."

PROMPT = PromptTemplate.from_template(
    """You are a regulatory compliance assistant.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I cannot find this in the provided documents."
Each passage starts with its source in square brackets. Cite that source after each claim.

Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs) -> str:
    """Label every passage with its file and page, so the model has something real to cite."""
    return "\n\n".join(
        f"[{d.metadata.get('source', 'unknown')}, p. {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


class RagChain:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.generate = PROMPT | llm | StrOutputParser()

    def invoke(self, question: str) -> dict:
        docs = self.retriever.invoke(question)
        if not docs:  # nothing retrieved: do not let the model answer from memory
            return {"answer": NOT_FOUND, "documents": []}
        answer = self.generate.invoke({"context": format_docs(docs), "question": question})
        return {"answer": answer, "documents": docs}


def get_chain(llm, persist_dir: str = PERSIST_DIR, k: int = 4, embeddings=None) -> RagChain:
    store = get_store(persist_dir, embeddings)
    return RagChain(store.as_retriever(search_kwargs={"k": k}), llm)
