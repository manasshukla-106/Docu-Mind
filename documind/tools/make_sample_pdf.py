"""Generate the built-in sample document for DocuMind's demo button.

Usage:
    pip install fpdf2
    python tools/make_sample_pdf.py

Writes samples/sample-document.pdf.
"""

from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parent.parent / "samples" / "sample-document.pdf"

PAGES = {
    "1. Overview": [
        "DocuMind is a Retrieval-Augmented Generation (RAG) web application. A RAG system combines two techniques: retrieval, which finds the most relevant passages in a corpus, and generation, which uses a large language model to turn those passages into a natural-language answer. The goal is that every answer is grounded in the document, with page-level citations, instead of relying on the model's parametric memory.",
        "The application is built in Python on top of Streamlit, which provides the web user interface: a PDF uploader, a chat panel, and a sidebar that shows document statistics. LangChain supplies the text splitter, the vector-store abstraction, and the chat model integration, while FAISS provides fast in-memory similarity search over dense vectors.",
        "This white paper describes the full pipeline, from PDF ingestion to the streamed answer, and explains why each component exists. It is designed as a reference document that users can interrogate with natural-language questions such as \"How does the retrieval step work?\" or \"Why use FAISS instead of a plain list?\"",
    ],
    "2. Ingestion Pipeline": [
        "Ingestion happens once per document and consists of four steps. First, the PDF is read page by page with PyPDF, which extracts the text layer of every page. Pages that contain no extractable text, such as pure image pages in a scanned document, are skipped. Each extracted page is stored together with two pieces of metadata: the source file name and the one-based page number.",
        "Second, each page's text is split into overlapping chunks of roughly one thousand characters, with two hundred characters of overlap between neighbours. Overlapping chunks prevent a meaningful sentence from being cut in half at a chunk boundary, which would hurt retrieval quality. The splitter is recursive, so it first tries to break on paragraph breaks, then sentences, then words.",
        "Third, every chunk is converted into a 384-dimensional dense vector, called an embedding, using the all-MiniLM-L6-v2 sentence-transformers model. This model runs locally on the CPU, so no API key is required for the embedding step and no document text ever leaves the machine. Two texts that are close in meaning end up close in vector space.",
        "Fourth, the chunk embeddings are indexed in a FAISS local index, and the chunk text plus metadata are stored alongside it. Once this is done, the document is searchable: any later question can be embedded and matched against the index in milliseconds.",
    ],
    "3. Retrieval and Relevance Scoring": [
        "When the user asks a question, the question is embedded with the same local model and the FAISS index returns the four chunks with the smallest distance to the question vector. Because FAISS's default index works on normalised vectors, the returned score is an L2 distance ranging from zero, for identical vectors, to two, for opposite vectors. DocuMind converts that to an intuitive similarity percentage with the formula max(0, 1 - distance / 2), so 100 percent means the chunk matches the question almost exactly.",
        "Each retrieved chunk keeps its page number and file name, which the interface displays in a collapsible source panel under every answer. Showing these references is deliberate: it lets a user verify that the assistant is quoting the document, and it makes hallucination, the model inventing facts, much easier to spot and avoid.",
        "The number of retrieved chunks, called k, is a trade-off. A small k keeps the prompt focused and fast but risks missing the answer if it is spread across sections; a large k wastes tokens and can confuse the model with irrelevant text. DocuMind uses k = 4, which works well for documents up to a few hundred pages.",
    ],
    "4. Generation and Prompt Design": [
        "The generation step sends a single prompt to the Groq API, which serves Meta's Llama 3.1 8B model at roughly five hundred and sixty tokens per second. The prompt has three parts. The system part states the assistant's role and the hard rules: answer only from the provided context, cite sources inline like a source name plus page number, and say clearly when the context does not contain the answer instead of guessing.",
        "The context part concatenates the retrieved chunks, each labelled with its number, source file, and page. The final part is the user's question, preceded by up to four previous turns of conversation so the model can resolve follow-ups like \"and what about the cost?\". Keeping the history short limits token usage on very long sessions.",
        "The answer is generated token by token and streamed to the browser as it arrives, so the user sees the response build up in real time instead of waiting for the whole answer. The complete response, together with the chunks it was based on, is stored in the chat history for the follow-up turns.",
    ],
    "5. Evaluation and Limitations": [
        "A RAG system can fail in two distinct ways. Retrieval failure means the right passage was never retrieved, usually because the question uses different words than the document; answering failure means the right passage was retrieved but the model ignored it. A useful debugging habit is to inspect the retrieved chunks first, because fixing retrieval, for example by changing the chunk size, fixes the problem at the source.",
        "Known limitations of the current pipeline are documented honestly. Text extraction works only on PDFs with a real text layer, so scanned documents would need an OCR stage that is out of scope. Tables and figures are read as plain text and can come out garbled. Retrieval is semantic but not exhaustive: very long documents may bury a rare fact, which hybrid keyword search could supplement. Finally, the similarity percentage is a relative score, not a calibrated probability.",
        "Future work would add multi-document retrieval with per-file filtering, persistent indexes so documents survive a restart, and a small evaluation suite of question-answer pairs scored against the document. These upgrades would turn the single-document assistant into a document library chatbot.",
    ],
}


def build_pdf() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    for i, (title, paragraphs) in enumerate(PAGES.items()):
        if i > 0:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 20)
        pdf.cell(0, 10, "DocuMind Technical White Paper", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 11)
        pdf.cell(
            0, 7, "Retrieval-Augmented Generation over user-uploaded PDFs",
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.ln(6)
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for para in paragraphs:
            pdf.multi_cell(0, 6.5, para, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(PAGES)} pages)")


if __name__ == "__main__":
    build_pdf()
