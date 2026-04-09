from openai import OpenAI
from qdrant_client import QdrantClient

from app.config import settings


client = OpenAI(api_key=settings.openai_api_key)
qdrant = QdrantClient(url=settings.qdrant_url)


def get_embedding(text: str) -> list[float]:
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=text,
    )
    return response.data[0].embedding


def search_context(question: str, limit: int = 3) -> list[str]:
    embedding = get_embedding(question)

    hits = qdrant.search(
        collection_name=settings.collection_name,
        query_vector=embedding,
        limit=limit,
    )

    return [
        hit.payload.get("text", "")
        for hit in hits
        if hit.payload and hit.payload.get("text")
    ]


def answer_question(question: str) -> tuple[str, list[str]]:
    context_chunks = search_context(question)

    context_block = "\n\n".join(context_chunks) if context_chunks else "No context found."

    prompt = f"""
You are a helpful assistant.
Answer only based on the provided context.
If the answer is not in the context, say that you don't know.

Context:
{context_block}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": "You answer questions using retrieved context."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    answer = response.choices[0].message.content or "No answer generated."
    return answer, context_chunks
