from fastapi import HTTPException
from app.rag.vector_store import search_documents
from app.rag.generator import generate_answer
from app.rag.evaluator import (
    calculate_context_relevance,
    estimate_hallucination_score,
    confidence_score
)


def run_rag_debugger(query: str, top_k: int = 3):
    retrieved_docs = search_documents(query, top_k=top_k)

    if not retrieved_docs:
        raise HTTPException(
            status_code=404,
            detail="No documents found in the index. Run POST /index first."
        )

    answer = generate_answer(query, retrieved_docs)
    relevance = calculate_context_relevance(query, retrieved_docs)
    hallucination = estimate_hallucination_score(answer, retrieved_docs)
    confidence = confidence_score(retrieved_docs, hallucination)

    return {
        "query": query,
        "answer": answer,
        "retrieved_documents": retrieved_docs,
        "context_relevance": relevance,
        "hallucination_score": hallucination,
        "confidence_score": confidence,
        "explanation": {
            "retrieval": "Documents are ranked by cosine similarity to the query embedding.",
            "hallucination": "Lower score means the answer is more supported by retrieved context.",
            "confidence": "Calculated from retrieval similarity and answer-context alignment."
        }
    }