"""DocuMind RAG pipeline.

Stages:
1. Extract text from a PDF page by page (preserving source + page metadata).
2. Split the text into overlapping chunks.
3. Embed chunks with a local sentence-transformers model (runs on CPU, no API).
4. Store the embeddings in a local FAISS vector index.
5. Retrieve the most relevant chunks for a question.
6. Generate a grounded, citation-rich answer through the Groq LLM API.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Tuple

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Keep the demo console clean: silence expected, non-fatal notices from
# sunset-but-supported library packages and the optional HF token warning.
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"langchain_community.*")
warnings.filterwarnings("ignore", category=UserWarning, message=r".*unauthenticated requests to the HF Hub.*")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # ~80 MB, runs fully locally on CPU
# Models are tried in order until one works, so the app keeps running even
# when Groq retires a model name. The first one can be overridden with the
# GROQ_MODEL environment variable.
GROQ_MODELS = [os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")] + [
    "openai/gpt-oss-120b",
    "allam-2-7b",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]


class DocuMindRAG:
    """Retrieval-Augmented-Generation pipeline for uploaded PDFs."""

    def __init__(self, embeddings: HuggingFaceEmbeddings, groq_api_key: Optional[str] = None) -> None:
        self.embeddings = embeddings
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY", "").strip()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )

    # ------------------------------------------------------------------ #
    # Ingestion: PDF -> pages -> chunks -> FAISS index
    # ------------------------------------------------------------------ #
    def extract_text_from_pdf(self, file_path: str, filename: str) -> List[Dict[str, Any]]:
        """Return one record per text-bearing page, with source metadata."""
        reader = PdfReader(file_path)
        documents: List[Dict[str, Any]] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(
                    {"content": text, "metadata": {"source": filename, "page": page_number}}
                )
        return documents

    def create_vector_store(
        self, documents: List[Dict[str, Any]]
    ) -> Tuple[FAISS, int]:
        """Embed and index all chunks. Returns (vector_store, chunk_count)."""
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        chunk_index = 0
        for doc in documents:
            for chunk in self.text_splitter.split_text(doc["content"]):
                meta = dict(doc["metadata"])
                meta["chunk_index"] = chunk_index
                chunk_index += 1
                texts.append(chunk)
                metadatas.append(meta)
        return FAISS.from_texts(texts, self.embeddings, metadatas=metadatas), chunk_index

    # ------------------------------------------------------------------ #
    # Retrieval: question -> top-k relevant chunks
    # ------------------------------------------------------------------ #
    def retrieve_chunks(
        self, vector_store: FAISS, query: str, k: int = 4
    ) -> List[Dict[str, Any]]:
        """Search the index and return chunks with a 0-1 similarity score.

        FAISS scores here are L2 distances (0 = identical, 2 = opposite)
        over normalized embeddings, so similarity = max(0, 1 - dist / 2).
        """
        docs_and_scores = vector_store.similarity_search_with_score(query, k=k)
        results: List[Dict[str, Any]] = []
        for doc, score in docs_and_scores:
            results.append(
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity": float(max(0.0, 1.0 - score / 2.0)),
                }
            )
        return results

    # ------------------------------------------------------------------ #
    # Answering: context + question -> streamed LLM response
    # ------------------------------------------------------------------ #
    def build_messages(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
    ) -> List:
        context = ""
        for i, chunk in enumerate(chunks, start=1):
            source = chunk["metadata"].get("source", "Unknown")
            page = chunk["metadata"].get("page", "?")
            context += (
                f"--- Context {i} (from {source}, page {page}) ---\n"
                f"{chunk['content']}\n\n"
            )

        system_prompt = (
            "You are DocuMind, a helpful AI assistant with access to an uploaded PDF "
            "document as a reference. You may use BOTH the document context below AND "
            "your own general knowledge to answer the user's question.\n\n"
            "Rules:\n"
            "1. If the answer is found in the context, base your answer on it and "
            "cite the source inline, like (source.pdf, p. 3).\n"
            "2. If the context does NOT contain the answer, say briefly that the "
            "uploaded document doesn't cover it, then answer fully and accurately "
            "from your own general knowledge. Do not invent document citations.\n"
            "3. NEVER repeat or continue answers to previous questions. Answer ONLY "
            "the user's latest question.\n"
            "4. Prefer clear, complete answers. Use bulleted or numbered lists with "
            "one point per line (blank line between items) when listing multiple "
            "points; never cram several points into one long paragraph.\n"
            "5. Use clean Markdown ONLY. Never output raw HTML tags (no <br>, "
            "<div>, <p>) or code fences unless the user is asking about code.\n\n"
            "Context from the uploaded document:\n\n" + context
        )

        messages = [SystemMessage(content=system_prompt)]
        for turn in (history or [])[-6:]:  # keep prompt small: last 6 messages
            if turn["role"] == "user":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        messages.append(HumanMessage(content=query))
        return messages

    def answer_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        history: Optional[List[Dict[str, str]]] = None,
        groq_key: Optional[str] = None,
    ):
        """Yield the streamed answer text, token by token, trying available models."""
        api_key = (groq_key or self.groq_api_key or "").strip()
        if not api_key or "your_free_groq_key" in api_key or len(api_key) < 20:
            raise ValueError(
                "No valid Groq API key configured. Add your free key in the sidebar "
                "to receive answers."
            )
        messages = self.build_messages(query, chunks, history)
        last_exc = None
        for model_name in GROQ_MODELS:
            try:
                llm = ChatGroq(
                    groq_api_key=api_key,
                    model_name=model_name,
                    temperature=0.3,
                    max_tokens=2048,
                )
                for piece in llm.stream(messages):
                    text = piece.content or ""
                    # Sanitize any accidental HTML break tags into real newlines
                    text = text.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
                    yield text
                return
            except Exception as exc:
                last_exc = exc
                continue
        raise RuntimeError(f"All Groq models failed. Last error: {last_exc}")


def load_embeddings() -> HuggingFaceEmbeddings:
    """Create the local embedding model (downloads once, then runs offline)."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
