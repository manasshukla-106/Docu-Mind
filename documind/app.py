"""DocuMind - AI PDF Question Answering Assistant.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag import DocuMindRAG, load_embeddings

load_dotenv()

# --------------------------------------------------------------------------- #
# Page & session setup
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="DocuMind – AI PDF Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Glassmorphism and Aesthetic UI
st.markdown("""
    <style>
    /* Main Background with subtle gradient */
    .stApp {
        background: radial-gradient(circle at top right, #1e293b, #0f172a);
    }
    
    /* Title Styling */
    .main-title {
        font-size: 4rem;
        font-weight: 900;
        background: linear-gradient(135deg, #60a5fa 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        letter-spacing: -2px;
    }
    
    /* Glassmorphism Containers */
    div[data-testid="stVerticalBlock"] > div > div > div[data-testid="stVerticalBlock"] {
        # background: rgba(255, 255, 255, 0.03);
        # backdrop-filter: blur(10px);
        # border-radius: 20px;
        # border: 1px solid rgba(255, 255, 255, 0.05);
        # padding: 20px;
    }
    
    /* Custom Card Class */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 25px;
        transition: all 0.3s ease;
        height: 100%;
        margin-bottom: 10px;
    }
    .glass-card:hover {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.2);
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(0,0,0,0.4);
    }
    
    /* Chat Message Bubbles */
    div[data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(8px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 15px;
        margin-bottom: 15px;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Buttons */
    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    /* Remove link icons from headers */
    button.step-down-icon { display: none; }
    header a { display: none !important; }
    .st-emotion-cache-15z7884 { display: none !important; }
    
    /* Metric styling */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.02);
        padding: 15px;
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    </style>
""", unsafe_allow_html=True)


# Session state: one clear place ------------------------------------------ #
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # [{id, role, content, sources}]
if "active_doc" not in st.session_state:
    st.session_state.active_doc = None  # {name, pages, chunks, time, vector_store}
if "ingest_requested" not in st.session_state:
    st.session_state.ingest_requested = None  # demo-document trigger from sidebar
if "ingest_notice" not in st.session_state:
    st.session_state.ingest_notice = None  # one-shot success banner text

DEMO_DOC = Path(__file__).with_name("samples") / "sample-document.pdf"


# --------------------------------------------------------------------------- #
# Heavy resources: loaded ONCE per process, never re-downloaded on reruns
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_rag() -> DocuMindRAG:
    """Shared RAG pipeline (local embedding model + text splitter)."""
    return DocuMindRAG(embeddings=load_embeddings())


def run_ingestion(file_bytes: bytes, filename: str) -> None:
    """Parse the PDF, build the FAISS index, store it in session state."""
    rag = get_rag()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        start = time.time()
        documents = rag.extract_text_from_pdf(tmp_path, filename)
        if not documents:
            raise RuntimeError(
                "No extractable text found. The PDF looks image-based (scanned) "
                "or empty — DocuMind currently supports text-based PDFs."
            )
        vector_store, chunk_count = rag.create_vector_store(documents)
        st.session_state.active_doc = {
            "name": filename,
            "pages": len(documents),
            "chunks": chunk_count,
            "time": time.time() - start,
            "vector_store": vector_store,
        }
        st.session_state.ingest_notice = (
            f"✅ `{filename}` is ready — {chunk_count} chunks indexed in "
            f"{time.time() - start:.1f}s. Ask a question below!"
        )
    finally:
        os.remove(tmp_path)


# --------------------------------------------------------------------------- #
# Ingestion: demo-document trigger
# --------------------------------------------------------------------------- #
if not DEMO_DOC.exists():  # regenerate the bundled demo document if missing
    try:
        from tools.make_sample_pdf import build_pdf
        build_pdf()
    except Exception:
        pass

if st.session_state.ingest_requested == DEMO_DOC.name:
    st.session_state.ingest_requested = None
    with st.spinner("Extracting text, embedding chunks, building vector index…"):
        try:
            run_ingestion(DEMO_DOC.read_bytes(), DEMO_DOC.name)
        except Exception as exc:
            st.error(f"Could not process the demo document: {exc}")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🧠 DocuMind")

    st.markdown("### 🛠️ Configuration")

    groq_api_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        placeholder="gsk_...",
        help=(
            "Free at https://console.groq.com/keys — paste your key here, or in "
            "a .env file next to app.py."
        ),
    )
    key_ok = (
        groq_api_key.strip().startswith("gsk_")
        and "your_free_groq_key" not in groq_api_key
        and len(groq_api_key.strip()) > 20
    )
    if key_ok:
        st.badge("LLM API ready", icon=":material/check_circle:", color="green")
    else:
        st.badge("LLM API key missing", icon=":material/error:", color="red")

    st.divider()
    st.markdown("### 📊 Document")

    def clear_workspace() -> None:
        st.session_state.active_doc = None
        st.session_state.chat_history = []
        st.session_state.ingest_requested = None
        st.session_state.ingest_notice = None

    if st.session_state.active_doc:
        doc = st.session_state.active_doc
        st.success(f"**{doc['name']}**\n\n📄 {doc['pages']} pages loaded", icon=":material/description:")
        st.button(
            "Clear document & chat",
            icon=":material/delete_sweep:",
            on_click=clear_workspace,
            width="stretch",
            key="btn_clear",
        )
    else:
        st.caption("No document loaded yet.")

        def load_demo_doc() -> None:
            st.session_state.ingest_requested = DEMO_DOC.name
            st.session_state.active_doc = None
            st.session_state.chat_history = []

        st.button(
            "Load demo document",
            icon=":material/auto_stories:",
            on_click=load_demo_doc,
            width="stretch",
            key="btn_demo_doc",
            disabled=not DEMO_DOC.exists(),
        )

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown("<h1 class='main-title'>DocuMind</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#94a3b8; font-size:1.2rem; margin-top:-10px;'>Advanced Knowledge Retrieval System</p>", unsafe_allow_html=True)

# The RAG pipeline is initialized lazily (via get_rag()) only when a document
# is actually ingested, so the home page loads instantly without any spinner.

if st.session_state.active_doc is None:
    # ----------------------------------------------------------------------- #
    # Hero / Upload Section
    # ----------------------------------------------------------------------- #
    st.markdown("<br>", unsafe_allow_html=True)
    
    hero_col1, hero_col2 = st.columns([1, 1], gap="large")
    
    with hero_col1:
        st.markdown("""
            <div style='padding-top: 40px;'>
                <h2 style='font-size: 2.5rem; font-weight: 700; line-height:1.2;'>Chat with your documents like never before.</h2>
                <p style='font-size: 1.1rem; color: #94a3b8; margin: 20px 0;'>
                    Upload any PDF and get instant answers powered by Llama 3.1 & FAISS. 
                    DocuMind uses RAG technology to ensure every response is accurate and cited.
                </p>
            </div>
        """, unsafe_allow_html=True)
        
        with st.container(border=True):
            uploaded = st.file_uploader(
                "Choose a text-based PDF to start",
                type=["pdf"],
                label_visibility="collapsed",
                key="pdf_uploader",
            )
            if uploaded is not None:
                st.info(f":material/description: Selected: **{uploaded.name}** ({uploaded.size / 1024:.0f} KB)")
                if st.button(
                    "Launch DocuMind Indexer",
                    icon=":material/rocket_launch:",
                    type="primary",
                    width="stretch",
                ):
                    with st.spinner("Analyzing structure and embedding knowledge..."):
                        try:
                            run_ingestion(uploaded.read(), uploaded.name)
                        except Exception as exc:
                            st.error(f"Could not process `{uploaded.name}`: {exc}")
    
    with hero_col2:
        st.markdown("""
            <div class='glass-card' style='display:flex; align-items:center; justify-content:center; flex-direction:column; text-align:center; min-height:350px;'>
                <div style='font-size: 5rem;'>📑</div>
                <h3 style='margin-top:20px;'>Intelligent Document Analysis</h3>
                <p style='color:#94a3b8;'>Upload your PDF on the left to unlock its knowledge. Perfect for research papers, manuals, and technical documents.</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center;'>Core Technologies</h3>", unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown("""
            <div class="glass-card">
                <div style='font-size: 2rem; margin-bottom:10px;'>🧠</div>
                <h4 style='color:#60a5fa;'>1 · Local Embeddings</h4>
                <p style='color:#94a3b8; font-size:0.9rem;'>
                    Processes text into 384-dimensional vectors using MiniLM-L6-v2. 
                    Runs 100% locally on your machine for privacy and speed.
                </p>
            </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
            <div class="glass-card">
                <div style='font-size: 2rem; margin-bottom:10px;'>🔍</div>
                <h4 style='color:#a855f7;'>2 · FAISS Retrieval</h4>
                <p style='color:#94a3b8; font-size:0.9rem;'>
                    Industry-standard vector database by Meta AI. 
                    Finds the exact sentence you need in sub-millisecond speeds.
                </p>
            </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
            <div class="glass-card">
                <div style='font-size: 2rem; margin-bottom:10px;'>⚡</div>
                <h4 style='color:#ec4899;'>3 · Groq Acceleration</h4>
                <p style='color:#94a3b8; font-size:0.9rem;'>
                    Answers generated via Groq Llama 3.1 8B. 
                    Streaming responses with grounded citations and page numbers.
                </p>
            </div>
        """, unsafe_allow_html=True)
    st.stop()


# --------------------------------------------------------------------------- #
# Chat experience
# --------------------------------------------------------------------------- #
if st.session_state.ingest_notice:
    st.toast(st.session_state.ingest_notice, icon="✅")
    st.session_state.ingest_notice = None

active = st.session_state.active_doc
st.write(f"### Chatting with: *{active['name']}*")

history = st.session_state.chat_history

# Render history ------------------------------------------------------------ #
for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("🔍 Show retrieved sources", icon=":material/source:"):
                for chunk in msg["sources"]:
                    meta = chunk["metadata"]
                    excerpt = chunk["content"].replace("\n", " ")[:300]
                    with st.container(border=True):
                        st.markdown(f"“{excerpt}…”")
                        st.caption(
                            f":material/location_on: {meta.get('source', '?')} · page {meta.get('page', '?')} "
                            f"· match {chunk['similarity'] * 100:.1f}%"
                        )

# New question -------------------------------------------------------------- #
QUICK_QUERIES = {
    ":material/description: Summarize": "Summarize the main points of this document in 5 short bullets.",
    ":material/lightbulb: Takeaways": "List the 3 most important takeaways from this document.",
    ":material/quiz: Core problem": "Explain the core problem or question this document addresses, in simple terms.",
}

followup_slot = st.bottom.empty()
raw_prompt = st.chat_input(
    "Ask a question about your uploaded document…",
)
prompt = raw_prompt.strip() if raw_prompt else ""

selected_quick = None
if not prompt and not history:
    with followup_slot.container():
        selected_quick = st.pills(
            "Quick actions:",
            list(QUICK_QUERIES.keys()),
            label_visibility="collapsed",
            wrap=False,
            key="quick_queries",
        )
if selected_quick:
    prompt = QUICK_QUERIES[selected_quick]

if prompt:
    history.append({"id": uuid.uuid4().hex, "role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not key_ok:
        with st.chat_message("assistant"):
            st.error(
                "A valid Groq API key is required to generate answers. Paste your "
                "free key from console.groq.com into the sidebar — retrieval still "
                "works without it, only the final answer step needs the API.",
                icon=":material/key_off:",
            )
        history.pop()  # keep state clean for a retry

    if key_ok:
        with st.chat_message("assistant"):
            with st.status(":shimmer[Thinking...]", type="compact") as status:
                st.write("Searching vector index...")
                retrieved = get_rag().retrieve_chunks(active["vector_store"], prompt, k=4)
                st.write(f"Found {len(retrieved)} relevant passages.")
                for chunk in retrieved:
                    st.markdown(
                        f":material/page_control: **p. {chunk['metadata'].get('page', '?')}** "
                        f"({chunk['similarity'] * 100:.0f}%) — "
                        f"{chunk['content'][:100].strip()}..."
                    )
                status.update(label="Information retrieved", state="complete")

            try:
                answer = st.write_stream(
                    get_rag().answer_stream(
                        prompt,
                        retrieved,
                        history[:-1],
                        groq_key=groq_api_key.strip() if key_ok else None,
                    ),
                    cursor=":primary[▍]",
                )
            except Exception as exc:
                st.error(f"Answer generation failed: {exc}", icon=":material/error:")
                history.pop()  # keep state clean for a retry

            else:
                history.append(
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved,
                    }
                )
                st.rerun()  # redraw so the source expander shows with the answer

