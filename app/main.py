from fastapi import FastAPI, HTTPException
from app.schemas import QueryRequest
from app.rag.loader import load_documents
from app.rag.vector_store import index_documents
from app.rag.pipeline import run_rag_debugger

app = FastAPI(title="RAG Debugger Tool")


@app.get("/")
def root():
    return {"message": "RAG Debugger API is running"}


@app.post("/index")
def index():
    docs = load_documents()

    if not docs:
        raise HTTPException(
            status_code=404,
            detail="No .txt documents found in data/docs/. Add files and try again."
        )

    index_documents(docs)
    return {
        "message": "Documents indexed successfully",
        "total_documents": len(docs)
    }


@app.post("/debug")
def debug_rag(request: QueryRequest):
    return run_rag_debugger(query=request.query, top_k=request.top_k)