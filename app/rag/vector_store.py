import chromadb
from app.rag.embedder import get_embedding

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path="./chroma_db")
        _collection = _client.get_or_create_collection(
            name="rag_debugger_docs",
            metadata={"hnsw:space": "cosine"}
        )
    return _collection


def index_documents(docs):
    collection = _get_collection()
    ids, embeddings, documents, metadatas = [], [], [], []

    for doc in docs:
        ids.append(doc["id"])
        embeddings.append(get_embedding(doc["text"]))
        documents.append(doc["text"])
        metadatas.append({"source": doc["source"]})

    collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


def search_documents(query: str, top_k: int = 3):
    collection = _get_collection()
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    retrieved = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        retrieved.append({
            "id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "distance": round(distance, 4),
            "similarity_score": round(1 - distance, 4)
        })

    return retrieved