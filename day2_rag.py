import math
import os
from google import genai
from google.genai import types
from pypdf import PdfReader


def load_pages(pdf_path: str) -> list[dict]:
    """Extract text page-by-page with page numbers."""
    reader = PdfReader(pdf_path)
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": idx, "text": text})
    return pages


def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 100) -> list[dict]:
    """Split each page's text into overlapping chunks while keeping page metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)

    for item in pages:
        page_num = item["page"]
        text = item["text"]
        for start in range(0, len(text), step):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append({
                    "page": page_num,
                    "text": piece,
                })
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def get_embedding(client: genai.Client, text: str) -> list[float]:
    """Generate an embedding vector using Gemini."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return result.embeddings[0].values


def retrieve_top_chunks(
    client: genai.Client,
    chunks: list[dict],
    question: str,
    top_k: int = 3,
) -> list[dict]:
    """Rank chunks by similarity to the question and return top_k chunks."""
    question_vec = get_embedding(client, question)
    scored = []

    for chunk in chunks:
        chunk_vec = get_embedding(client, chunk["text"])
        score = cosine_similarity(question_vec, chunk_vec)
        scored.append((score, chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]


def answer_with_rag(client: genai.Client, top_chunks: list[dict], question: str) -> str:
    """Generate an answer grounded strictly in the retrieved chunks."""
    context_blocks = [
        f"[Source: Page {c['page']}]\n{c['text']}" for c in top_chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "You are a strict Enterprise Policy & SOP Assistant. "
        "Answer ONLY using the provided retrieved policy chunks. "
        "Include exact page citations like [Page 1] for every claim. "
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


if __name__ == "__main__":
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client()
    pages = load_pages("policy.pdf")
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)

    question = "What is the dress code?"
    relevant_chunks = retrieve_top_chunks(client, chunks, question, top_k=3)
    answer = answer_with_rag(client, relevant_chunks, question)

    print(f"\nTotal pages: {len(pages)} | Total chunks: {len(chunks)}")
    print("\n--- ANSWER ---\n")
    print(answer)