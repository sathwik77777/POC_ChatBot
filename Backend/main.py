
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import traceback

from rag import retrieve, build_vectorstore

app = FastAPI(
    title="Local RAG Chatbot (POC)",
    description="Answers strictly from retrieved content. Irrelevant questions get a fallback.",
    version="1.0",
)

# Free local LLM: FLAN‑T5 (CPU-friendly)
try:
    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-small"
    )
except Exception as e:
    print("⚠ Failed to load FLAN-T5 model. Ensure internet on first run. Error:", e)
    traceback.print_exc()
    generator = None  # We'll handle this in the /ask route.


# Cosine distance threshold (smaller is more similar).
# Tune between 0.20 and 0.35 depending on your content.
MAX_ALLOWED_DISTANCE = 0.25


class Query(BaseModel):
    question: str


@app.on_event("startup")
def startup_event():
    print("🚀 Starting server... Building vector store...")
    try:
        build_vectorstore()
        print("✅ Vector store ready!")
    except Exception as e:
        print("❌ Vector store build failed:", e)
        traceback.print_exc()


# @app.get("/health")
# def health():
#     return {"status": "ok"}



@app.post("/ask")
def ask_question(payload: Query):
    question = (payload.question or "").strip()
    if not question:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "error": "Empty question"
        }

    if generator is None:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "error": "Text generation model not loaded"
        }

    # 1) Retrieval
    try:
        results = retrieve(question, top_k=3)
    except Exception as e:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "error": f"Retrieval crashed: {repr(e)}"
        }

    documents = results.get("documents") or [[]]
    distances = results.get("distances") or [[]]

    # Ensure shape: list-of-lists
    if not isinstance(documents, list) or (documents and not isinstance(documents[0], list)):
        documents = [documents]
    if not isinstance(distances, list) or (distances and not isinstance(distances[0], list)):
        distances = [distances]

    if not documents or not documents[0]:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": []
        }

    # 2) Distance guard
    first_batch = distances[0] if distances else []
    if not first_batch:
        # Be strict if we don't have distances
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "error": "Distances unavailable; strict fallback"
        }

    try:
        min_distance = float(min(first_batch))
    except Exception:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "error": "Distances malformed; strict fallback"
        }

    MAX_ALLOWED_DISTANCE = 0.25
    if min_distance > MAX_ALLOWED_DISTANCE:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "min_distance": min_distance
        }

    # 3) Build context & call LLM
    try:
        context_chunks = documents[0]
        context = "\n\n".join(context_chunks)[:4000]

        prompt = (
            "Answer the question strictly using ONLY the context below. "
            'If the answer is not present in the context, reply: '
            '"I don\'t have information about that in the provided documents".\n\n'
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        out = generator(prompt, max_new_tokens=150)[0]["generated_text"].strip()
    except Exception as e:
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "error": f"Generation failed: {repr(e)}"
        }

    # 4) Optional: block generic model replies
    if out.startswith(("As an AI", "Generally", "Typically", "I cannot")):
        return {
            "answer": "I don't have information about that in the provided documents",
            "context_used": [],
            "min_distance": min_distance
        }

    return {
        "answer": out,
        "context_used": context_chunks,
        "min_distance": min_distance
    }


