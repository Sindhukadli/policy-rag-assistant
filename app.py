import math
import os
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader


def load_pages_from_source(pdf_source, source_name: str) -> list[dict]:
    """Extract text page-by-page with source file name and page number."""
    reader = PdfReader(pdf_source)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({
                "source": source_name,
                "page": idx,
                "text": text,
            })
    return pages


def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """Split each page's text into overlapping chunks while keeping source and page metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)
    for item in pages:
        source_name = item["source"]
        page_num = item["page"]
        text = item["text"]
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append({
                    "source": source_name,
                    "page": page_num,
                    "text": piece,
                })
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def get_embedding(client: genai.Client, text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return result.embeddings[0].values


def build_index(client: genai.Client, chunks: list[dict]) -> list[dict]:
    """Precompute embeddings once per document set so questions run fast."""
    indexed = []
    for chunk in chunks:
        vec = get_embedding(client, chunk["text"])
        indexed.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "embedding": vec,
        })
    return indexed


def retrieve_top_chunks(
    client: genai.Client,
    indexed_chunks: list[dict],
    question: str,
    top_k: int = 3,
) -> list[dict]:
    question_vec = get_embedding(client, question)
    scored = []
    for item in indexed_chunks:
        score = cosine_similarity(question_vec, item["embedding"])
        scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {
            "score": s,
            "source": it["source"],
            "page": it["page"],
            "text": it["text"],
        }
        for s, it in scored[:top_k]
    ]


def answer_with_rag(client: genai.Client, top_chunks: list[dict], question: str) -> str:
    context_blocks = []
    for c in top_chunks:
        block = "Source: " + str(c["source"]) + " | Page " + str(c["page"]) + "\n" + c["text"]
        context_blocks.append(block)
    context_text = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "You are a strict Enterprise Policy & SOP Assistant. "
        "Answer ONLY using the provided retrieved policy chunks. "
        "Include exact file and page citations like [policy.pdf - Page 1] for every claim. "
        "If the answer is not explicitly in the retrieved chunks, reply: "
        "'Not found in the provided policy document.'"
    )

    prompt = (
        f"RETRIEVED CONTEXT:\n{context_text}\n\n"
        f"USER QUESTION:\n{question}"
    )

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
        ),
    )
    return response.text or "No response generated."


def render_confidence_badge(top_chunks: list[dict]):
    if not top_chunks:
        return
    top_score = top_chunks[0]["score"]
    if top_score >= 0.70:
        st.success(f"High Retrieval Match — Top Cosine Similarity: {top_score:.2f}")
    elif top_score >= 0.50:
        st.warning(f"Moderate Retrieval Match — Top Cosine Similarity: {top_score:.2f}")
    else:
        st.info(f"Low Retrieval Match — Top Cosine Similarity: {top_score:.2f}")


# --- Streamlit Web UI ---
st.set_page_config(page_title="Enterprise Policy RAG Assistant", page_icon="📄", layout="wide")
st.title("📄 Enterprise Policy & SOP Q&A Assistant")
st.caption("Multi-PDF grounded Q&A with file & page citations, similarity scores, and chat history.")

if not os.environ.get("GEMINI_API_KEY"):
    st.error("GEMINI_API_KEY is not set in your terminal. Set it and restart Streamlit.")
    st.stop()

client = genai.Client()

with st.sidebar:
    st.header("⚙️ Retrieval Settings")
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=5, value=3)
    st.markdown("**Models:** `gemini-3.8-flash` + `gemini-embedding-001`")
    if st.button("🗑️ Clear Chat History"):
        st.session_state["messages"] = []
        st.rerun()

uploaded_pdfs = st.file_uploader(
    "Upload one or more Policy PDFs (or leave empty to use local policy.pdf)",
    type=["pdf"],
    accept_multiple_files=True,
)

sources_to_index: list[tuple[str, object]] = []
if uploaded_pdfs:
    for f in uploaded_pdfs:
        sources_to_index.append((f.name, f))
elif os.path.exists("policy.pdf"):
    sources_to_index.append(("policy.pdf", "policy.pdf"))

if not sources_to_index:
    st.warning("Please upload at least one PDF file or place policy.pdf in the project folder.")
    st.stop()

doc_signature = tuple(name for name, _ in sources_to_index)

if st.session_state.get("doc_signature") != doc_signature:
    with st.spinner(f"Reading and indexing {len(doc_signature)} document(s)..."):
        all_pages = []
        for name, src in sources_to_index:
            all_pages.extend(load_pages_from_source(src, name))
        chunks = chunk_pages(all_pages, chunk_size=500, overlap=100)
        st.session_state["indexed_chunks"] = build_index(client, chunks)
        st.session_state["doc_signature"] = doc_signature
        st.session_state["page_count"] = len(all_pages)
        st.session_state["messages"] = []

st.success(
    f"Indexed **{len(doc_signature)}** file(s) ({st.session_state['page_count']} pages total, "
    f"{len(st.session_state['indexed_chunks'])} chunks)"
)

if "messages" not in st.session_state:
    st.session_state["messages"] = []

st.markdown("**Quick Sample Questions:**")
c1, c2, c3 = st.columns(3)
selected_sample = None
if c1.button("Leave & Notice Rules"):
    selected_sample = "What is the leave policy or notice period mentioned in this document?"
if c2.button("WFH Policy Check"):
    selected_sample = "What is the work from home policy?"
if c3.button("Out-of-Scope Test: Dress Code"):
    selected_sample = "What is the dress code?"

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("chunks"):
            render_confidence_badge(msg["chunks"])
            with st.expander("View Retrieved Policy Chunks (Sources)"):
                for idx, ch in enumerate(msg["chunks"], start=1):
                    st.markdown(
                        f"**Chunk {idx} — {ch['source']} (Page {ch['page']}) | Similarity: {ch['score']:.2f}**"
                    )
                    st.write(ch["text"])
                    st.divider()

prompt_input = st.chat_input("Ask a question across your uploaded policy PDFs...")
active_question = selected_sample or prompt_input

if active_question and active_question.strip():
    q = active_question.strip()
    st.session_state["messages"].append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Searching relevant policy sections..."):
            top_chunks = retrieve_top_chunks(
                client,
                st.session_state["indexed_chunks"],
                q,
                top_k=top_k,
            )
            answer = answer_with_rag(client, top_chunks, q)

        st.markdown(answer)
        render_confidence_badge(top_chunks)
        with st.expander("View Retrieved Policy Chunks (Sources)"):
            for idx, ch in enumerate(top_chunks, start=1):
                st.markdown(
                    f"**Chunk {idx} — {ch['source']} (Page {ch['page']}) | Similarity: {ch['score']:.2f}**"
                )
                st.write(ch["text"])
                st.divider()

    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "chunks": top_chunks,
    })
    if selected_sample:
        st.rerun()