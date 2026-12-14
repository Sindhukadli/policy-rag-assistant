# Enterprise Policy & SOP Q&A Assistant (Multi-PDF RAG)

An end-to-end Retrieval-Augmented Generation (RAG) web app built with Python, Google GenAI SDK, and Streamlit that answers policy questions across one or more PDFs with file & page citations, similarity confidence badges, chat history, and hallucination guardrails.

## Tech Stack
- Python, `google-genai` (`gemini-3.8-flash`, `gemini-embedding-001`)
- `pypdf`, `streamlit`

## Run Locally
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEMINI_API_KEY="your_api_key_here"
streamlit run app.py