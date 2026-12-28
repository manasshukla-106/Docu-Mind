"""Headless pipeline test for DocuMind (no API key, no browser needed).

Runs every stage except the live LLM call:

    python test_pipeline.py

Exits 0 when all assertions pass.
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rag import DocuMindRAG, load_embeddings  # noqa: E402
from tools.make_sample_pdf import build_pdf  # noqa: E402


def main() -> None:
    sample = ROOT / "samples" / "sample-document.pdf"
    if not sample.exists():
        build_pdf()
    assert sample.exists(), f"could not create {sample}"

    rag = DocuMindRAG(embeddings=load_embeddings(), groq_api_key="")

    # 1. Extraction --------------------------------------------------------- #
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(sample.read_bytes())
        tmp_path = tmp.name
    docs = rag.extract_text_from_pdf(tmp_path, "sample-document.pdf")
    pages = [d["metadata"]["page"] for d in docs]
    print(f"extracted {len(docs)} text pages: {pages}")
    assert len(docs) >= 4, "expected the sample document to have 4+ text pages"
    assert all(d["content"].strip() for d in docs)

    # 2. Chunking + FAISS index -------------------------------------------- #
    store, n_chunks = rag.create_vector_store(docs)
    print(f"built FAISS index with {n_chunks} chunks")
    assert n_chunks > len(docs), "expected more chunks than pages (splitting works)"

    # 3. Retrieval ---------------------------------------------------------- #
    hits = rag.retrieve_chunks(store, "How does the retrieval step score relevance?", k=4)
    top = hits[0]
    print("top hit: page", top["metadata"]["page"], "similarity", round(top["similarity"], 3))
    print(top["content"][:120].replace("\n", " "), "...")
    assert any(h["metadata"]["page"] == 3 for h in hits), (
        "the relevance-scoring section (page 3) should appear among the top-4 hits"
    )
    assert 0.0 <= top["similarity"] <= 1.0

    # 4. Message building (no key needed) ----------------------------------- #
    messages = rag.build_messages("Explain FAISS", hits, history=[])
    assert "Retrieval-Augmented" in messages[0].content or "system" in str(type(messages[0]))
    assert messages[-1].content == "Explain FAISS"
    print("prompt built:", sum(len(m.content) for m in messages), "chars of context")

    # 5. LLM stage raises a clean error without a key ----------------------- #
    try:
        list(rag.answer_stream("hi", hits))
        raise AssertionError("expected ValueError with an empty API key")
    except ValueError as exc:
        print("no-key guard OK:", exc)

    print("\nAll pipeline checks passed")


if __name__ == "__main__":
    main()
