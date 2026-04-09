import chromadb
from openai import OpenAI

from src.config import OPENAI_API_KEY, EMBEDDING_MODEL, CHROMA_PATH, COLLECTION_NAME

openai_client = OpenAI(api_key=OPENAI_API_KEY)

chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def embed_text(text: str) -> list[float]:
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def get_collection():
    return collection


def search_books(query: str, n_results: int = 5) -> dict:
    query_embedding = embed_text(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    return results