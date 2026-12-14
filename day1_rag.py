import os
from google import genai
from google.genai import types
from pypdf import PdfReader


def load_pdf_by_page(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages_text = []

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages_text.append(f"--- PAGE {idx} ---\n{text}")

    return "\n\n".join(pages_text)


def ask_policy_question(policy_context: str, question: str) -> str:
    client = genai.Client()

    system_instruction = (
        "You are a strict Enterprise Policy & SOP Assistant. "
        "Answer ONLY using the provided policy text. "
        "Include exact page citations like [Page 2] for every claim. "
        "If the answer is not explicitly in the policy text, reply: "
        "'Not found in the provided policy document.'"
    )

    prompt = (
        f"POLICY DOCUMENT:\n{policy_context}\n\n"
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

    pdf_file = "policy.pdf"
    context = load_pdf_by_page(pdf_file)

    sample_question = "What is the leave policy or notice period mentioned in this document?"
    answer = ask_policy_question(context, sample_question)
    print("\n--- ANSWER ---\n")
    print(answer)