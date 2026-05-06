from pathlib import Path

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def load_documents(folder_path: str = "data/docs"):
    docs = []

    for file_path in Path(folder_path).glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        chunks = _chunk_text(text)

        for i, chunk in enumerate(chunks):
            docs.append({
                "id": f"{file_path.stem}_chunk_{i}",
                "source": str(file_path),
                "text": chunk
            })

    return docs