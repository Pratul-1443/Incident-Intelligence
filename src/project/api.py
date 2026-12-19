"""FastAPI endpoints for the support ticket triage assistant."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
MODEL_DIR = ROOT / "models"
INDEX_DIR = ROOT / "knowledge_index" / "support_guide_faiss"

app = FastAPI(title="Smart Support Ticket Assistant", version="0.1.0")


class TicketRequest(BaseModel):
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(min_length=1, max_length=20_000)


class TicketAnalysis(BaseModel):
    predictions: dict[str, str]
    masked_ticket: str
    retrieved_sources: list[str]
    suggested_reply: str
    approval_required: bool = True


# Lightweight baseline masking for common email, phone, and account-like IDs.
# For production, use a tested PII detector and add organization-specific patterns.
PII_PATTERNS = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"(?<!\w)(?:\+?\d[\d .()\-]{7,}\d)(?!\w)"), "[PHONE]"),
    (re.compile(r"\b(?:account|customer|user)\s*(?:id|number|#)\s*[:#-]?\s*[A-Za-z0-9-]{4,}\b", re.I), "[ACCOUNT_ID]"),
]


def mask_pii(text: str) -> str:
    for pattern, replacement in PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


@lru_cache(maxsize=1)
def load_models() -> dict[str, Any]:
    models = {}
    for label in ("type", "queue", "priority"):
        path = MODEL_DIR / f"{label}_model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Classifier model missing: {path}")
        models[label] = joblib.load(path)
    return models


@lru_cache(maxsize=1)
def load_retriever():
    if not INDEX_DIR.exists():
        raise FileNotFoundError(f"FAISS index missing: {INDEX_DIR}; create it in Phase 2 first")
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "src" / "project" / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tickets/analyze", response_model=TicketAnalysis)
def analyze_ticket(ticket: TicketRequest):
    """Classify a ticket and return retrieved evidence plus an optional draft.

    This endpoint never sends a reply. A support agent must review and approve it.
    """
    safe_subject = mask_pii(ticket.subject)
    safe_body = mask_pii(ticket.body)
    ticket_text = f"{safe_subject} {safe_body}".strip()

    try:
        models = load_models()
        predictions = {name: str(model.predict([ticket_text])[0]) for name, model in models.items()}
        retriever = load_retriever()
        docs = retriever.similarity_search(ticket_text, k=4)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ticket analysis failed: {type(exc).__name__}") from exc

    evidence: list[str] = []
    source_names: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = Path(doc.metadata.get("source", "knowledge base")).name
        page = int(doc.metadata.get("page", -1)) + 1
        citation = f"[S{i}: {source}, page {page}]"
        source_names.append(citation)
        evidence.append(f"{citation}\n{doc.page_content}")
    context = "\n\n".join(evidence)

    fallback = "I could not find enough information in the knowledge guide. Please have a support agent review this ticket."
    draft = fallback
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if context and groq_key:
        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_groq import ChatGroq

            prompt = ChatPromptTemplate.from_messages([
                ("system", "Draft a concise, professional support reply using only the evidence. Do not invent policies, capabilities, timelines, or actions. Cite factual guidance with its [S#] source. If the evidence is insufficient, ask an agent to verify."),
                ("human", "Ticket:\n{ticket}\n\nEvidence:\n{context}\n\nDraft a reply for agent review."),
            ])
            chain = prompt | ChatGroq(
                groq_api_key=groq_key,
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                temperature=0,
            ) | StrOutputParser()
            draft = chain.invoke({"ticket": ticket_text, "context": context})
        except Exception:
            # Keep service available; do not leak provider errors or secrets.
            draft = "Reply drafting is temporarily unavailable. Please review the retrieved sources and respond manually."
    elif not context:
        source_names = []

    return TicketAnalysis(
        predictions=predictions,
        masked_ticket=ticket_text,
        retrieved_sources=source_names,
        suggested_reply=draft,
        approval_required=True,
    )
