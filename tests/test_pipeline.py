import pytest
from conftest import write_pdf

from app.ingest import get_store, ingest_docs
from app.retriever import format_docs


def test_chunks_keep_file_and_one_based_page(tmp_path, pdf, embeddings):
    db = str(tmp_path / "db")
    assert ingest_docs(str(pdf), db, embeddings) == 2
    meta = get_store(db, embeddings).get()["metadatas"]
    assert sorted((m["source"], m["page"]) for m in meta) == [("rules.pdf", 1), ("rules.pdf", 2)]


def test_ingesting_twice_does_not_duplicate(tmp_path, pdf, embeddings):
    db = str(tmp_path / "db")
    ingest_docs(str(pdf), db, embeddings)
    ingest_docs(str(pdf), db, embeddings)
    assert len(get_store(db, embeddings).get()["ids"]) == 2


def test_changed_file_replaces_old_chunks(tmp_path, pdf, embeddings):
    db = str(tmp_path / "db")
    ingest_docs(str(pdf), db, embeddings)
    write_pdf(pdf, ["The notice period is sixty days."])
    ingest_docs(str(pdf), db, embeddings)
    assert get_store(db, embeddings).get()["documents"] == ["The notice period is sixty days."]


def test_context_shows_the_page_to_the_model(chain):
    context = format_docs(chain.retriever.invoke("notice period"))
    assert "[rules.pdf, p. 2]\nThe notice period is thirty days." in context


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_docs(str(tmp_path / "nope.pdf"))
