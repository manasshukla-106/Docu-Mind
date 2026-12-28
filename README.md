<div align="center">

# 🧠 DocuMind

### AI PDF Question Answering Assistant

**Upload a PDF and ask natural-language questions about its contents — get cited, source-referenced answers in real time.**

<br>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-F4352B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.1-8A2BE2?style=for-the-badge&logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-1.16-5C4CDB?style=for-the-badge&logo=meta&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLM-FF6B35?style=for-the-badge&logo=openai&logoColor=white)
![PyPDF](https://img.shields.io/badge/PyPDF-4.x-003B57?style=for-the-badge&logo=adobe&logoColor=white)

</div>

---

## 📌 Overview

**DocuMind** is a Retrieval-Augmented Generation (RAG) web application that lets you upload a PDF document and *chat* with it. It extracts the document's text, embeds it into a local vector index, and uses a fast LLM to answer your questions — with page-level citations so every answer can be verified against the source document.

Built entirely with **Streamlit**, **LangChain**, **FAISS**, and the **Groq LLM API**, DocuMind is both a learning project and a fully functional document Q&A assistant. It runs locally, is free to use, and needs no cloud database or backend.

---

## ✨ Features

| Feature | Description |
|---|---|
| **📥 PDF Upload** | Upload any text-based PDF. DocuMind extracts its text page-by-page with PyPDF, keeping page numbers for citation. |
| **✂️ Intelligent Chunking** | Document text is split into semantic chunks (~1000 chars, 200 overlap) so retrieval is precise without losing context. |
| **🧩 Local Embeddings** | Every chunk is converted into a 384-dim vector by the `all-MiniLM-L6-v2` sentence-transformer — running 100% on your machine, no API key needed. |
| **🔍 FAISS Vector Search** | A local FAISS index provides sub-millisecond similarity search to find the most relevant sections for any question. |
| **💬 AI Chat Assistant** | Chat with your document using Groq's fast Llama 3.1 8B model. Answers stream token-by-token and are grounded in the retrieved passages. |
| **🌐 Hybrid Knowledge** | If a question goes beyond the PDF's scope, DocuMind tells you the document doesn't cover it, then answers fully from the model's own general knowledge — no artificial boundaries. |
| **📑 Source References** | Every answer shows which pages and passages it came from, with a similarity match score. |
| **🎨 Modern UI** | A sleek, dark-mode Streamlit interface with live document statistics, a configurable API key sidebar, and a built-in demo document. |

---

## 🛠️ Tech Stack

```
Frontend         Streamlit 1.69 (Python)
RAG Engine       LangChain 0.1 (text splitters, vector store abstractions, chat integrations)
Vector Database  FAISS 1.16 (local in-memory index)
Embeddings       all-MiniLM-L6-v2 (sentence-transformers, runs locally)
LLM              Groq API — Llama 3.1 8B (fast, free inference)
Document I/O     PyPDF 4
Tooling          pip · Python 3.12 · dotenv
```

---

## 📂 Project Structure

```
DocuMind/
├── app.py                  # Streamlit UI — upload, chat, sidebar & document stats
├── rag.py                  # RAG pipeline — extraction, embeddings, FAISS index, LLM call
├── requirements.txt        # Python dependencies
├── .env                    # GROQ_API_KEY (create from .env.example)
├── .gitignore
├── README.md
├── test_pipeline.py        # Headless end-to-end test of the whole RAG pipeline
│
├── samples/
│   └── sample-document.pdf # Built-in demo document for one-click testing
│
└── tools/
    └── make_sample_pdf.py  # Regenerates the bundled sample PDF
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.12 or later**
- **pip** (included with Python)
- A free **Groq API key** from [console.groq.com](https://console.groq.com/) (only needed for the LLM answer step; embeddings and retrieval are 100% local)

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/DocuMind.git
cd DocuMind
```

### 2. Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Your API Key

```bash
# Windows
copy .env.example .env
# Edit .env and set your key:
# GROQ_API_KEY=gsk_your_key_here
```

### 5. Run the Application

```bash
streamlit run app.py
```

> The app starts on **`http://localhost:8501`**. Open it in your browser, click **"Load demo document"**, and start asking questions!

---

## 📄 How It Works

### Architecture

DocuMind is a two-phase RAG system — **Ingestion** happens once per document, **Retrieval & Answering** happens per question:

```
                       INGESTION (once per PDF)
  ┌──────────┐   ┌───────────┐   ┌────────────┐   ┌─────────┐   ┌──────────┐
  │  PDF     │──►│  PyPDF    │──►│ Text       │──►│ Hugging │──►│  FAISS   │
  │  Upload  │   │  Extract  │   │  Splitter  │   │ Face    │   │  Index   │
  └──────────┘   └───────────┘   └────────────┘   │ Embed   │   └──────────┘
                                                    └────────────┘

                    RETRIEVAL + ANSWER (per question)
  ┌──────────┐   ┌─────────┐   ┌──────────┐   ┌─────────┐   ┌──────────┐
  │ Question │──►│  Embed  │──►│  FAISS   │──►│ Top-K   │──►│  Groq   │
  │          │   │  Query  │   │  Search  │   │ Chunks  │   │  LLM    │
  └──────────┘   └─────────┘   └──────────┘   └─────────┘   └──────────┘
                                                                       │
                                              Cited Answer ◄───────────┘
```

### The RAG Pipeline in Detail

**1. Extraction (`rag.py` → `extract_text_from_pdf`)**
- PyPDF reads the document page by page.
- Each page's text is stored with `source` and `page` metadata for later citation.

**2. Chunking (`rag.py` → `create_vector_store`)**
- The `RecursiveCharacterTextSplitter` breaks each page into overlapping chunks of ~1000 characters.
- Overlap preserves context across chunk boundaries.

**3. Embedding (`rag.py` → `load_embeddings`)**
- The `all-MiniLM-L6-v2` sentence-transformer (384-dim, runs on CPU) converts every chunk into a dense vector.
- No network call, no API key — fully local and private.

**4. Vector Indexing (`FAISS`)**
- All chunk vectors are indexed in a local FAISS object, which supports fast nearest-neighbor search.

**5. Retrieval (`rag.py` → `retrieve_chunks`)**
- When you ask a question, the question is embedded with the same model.
- FAISS returns the top-4 most similar chunks.
- Each result carries its source file, page number, and a 0–1 similarity score.

**6. Answer Generation (`rag.py` → `answer_stream`)**
- The retrieved chunks are formatted into a strict system prompt with citation rules.
- Groq's Llama 3.1 8B streams the answer back token-by-token.
- The app renders the citations inline in the UI.
- **Hybrid knowledge:** If the document does not cover the topic, the prompt instructs the model to say so briefly, then answer fully from its own general knowledge — so you can ask both document-specific *and* general questions in the same chat.

---

## 🧪 Testing

A headless test script is included. It runs the entire pipeline end-to-end (PDF → chunks → FAISS → retrieval → prompt) without needing an API key or a browser:

```bash
python test_pipeline.py
```

It will print the page count, chunk count, top retrieval hit, and confirm that the no-key guard works.

---

## 🔒 Security & Best Practices

- Your API key lives in `.env` (git-ignored) — never hard-coded.
- Document text and embeddings are processed locally; only the final answer prompt goes to the Groq API.
- PDF uploads are validated (`.pdf` extension) and processed in a secure temp directory that is deleted after ingestion.
- All LLM errors are caught and surfaced in the UI as friendly messages, not raw stack traces.

---

## 🖼️ Screenshots

<img width="1917" height="852" alt="Screenshot 2026-12-28 134357" src="https://github.com/user-attachments/assets/1e57ad05-edf6-4e57-b621-db4b14c30171" />
<img width="1906" height="855" alt="Screenshot 2026-12-28 134445" src="https://github.com/user-attachments/assets/77701587-6ef3-41c1-bac7-9ca57562ff85" />

---

## 📁 License

MIT © 2026 — Free to use, modify, and learn from.

---

<div align="center">

**Built with ❤️ using Python · Streamlit · LangChain · FAISS · Groq**

*For questions or suggestions, open an issue on GitHub.*

</div>
