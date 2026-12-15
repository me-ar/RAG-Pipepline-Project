"""Offline fixtures: a real PDF and a real Chroma store, with a fake embedder and a scripted LLM."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

from app.ingest import ingest_docs
from app.retriever import get_chain


def write_pdf(path, pages):
    """Smallest valid PDF with one line of text per page."""
    n = len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Count {n} /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    path.write_bytes(out.encode("latin-1"))


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "rules.pdf"
    write_pdf(path, ["Firms must keep records for five years.", "The notice period is thirty days."])
    return path


@pytest.fixture
def chain(tmp_path, pdf, embeddings):
    db = str(tmp_path / "db")
    ingest_docs(str(pdf), db, embeddings)
    return get_chain(FakeListChatModel(responses=["Thirty days [rules.pdf, p. 2]."]), db, embeddings=embeddings)


@pytest.fixture
def empty_chain(tmp_path, embeddings):
    llm = FakeListChatModel(responses=["should not be used"])
    return get_chain(llm, str(tmp_path / "empty"), embeddings=embeddings)
