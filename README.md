# Smart Support Ticket Assistant

A human-reviewed support ticket triage and reply assistant built with scikit-learn, LangChain, FAISS, Groq, FastAPI, and Streamlit.

## Run locally

```bash
uv sync
uv run uvicorn project.api:app --reload
```

In another terminal, run the Streamlit interface:

```bash
uv run streamlit run streamlit_app.py
```

Open <http://localhost:8501>. FastAPI docs are at <http://localhost:8000/docs>.

Add `GROQ_API_KEY=...` to `.env` to enable reply drafting. Without it, the API returns a review fallback. Never commit `.env`.

The app needs the trained classifiers in `models/` and the FAISS store in `knowledge_index/support_guide_faiss/`. The notebooks in the project root document Phases 1–4.

## Docker Compose

```bash
docker compose up --build
```

Open <http://localhost:8501>. Compose reads `GROQ_API_KEY` from the host environment or project `.env` and passes it to the API container.

## Review and privacy

The interface shows ticket predictions, masked text, retrieved citations, and a suggested reply. It never sends replies. Agents must review drafts. Current PII masking covers common email, phone, and account-ID patterns only; it is not comprehensive detection.
