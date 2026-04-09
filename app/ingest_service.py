from pathlib import Path
from uuid import uuid4

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings


client = OpenAI(api_key=settings.openai_api_key)
qdrant = QdrantClient(url=settings.qdrant_url)

DATA_DIR = Path("data/documents")


def get_embedding(text: str) -> list[float]:
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=text,
    )
    return response.data[0].embedding


def split_text(text: str, chunk_size: int = 800) -> list[str]:
    text = text.strip()
    if not text:
        return []

    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def ensure_collection(vector_size: int = 1536) -> None:
    collections = qdrant.get_collections().collections
    names = {c.name for c in collections}

    if settings.collection_name not in names:
        qdrant.create_collection(
            collection_name=settings.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def ingest_documents() -> int:
    ensure_collection()

    total = 0
    points = []

    for path in DATA_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        chunks = split_text(text)

        for chunk in chunks:
            embedding = get_embedding(chunk)
            points.append(
                PointStruct(
                    id=str(uuid4()),
                    vector=embedding,
                    payload={
                        "text": chunk,
                        "source": path.name,
                    },
                )
            )
            total += 1

    if points:
        qdrant.upsert(
            collection_name=settings.collection_name,
            points=points,
        )

    return total
