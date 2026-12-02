from functools import lru_cache
import numpy as np
from openai import OpenAI
from src.config import (CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, OPENAI_API_KEY, TOP_K)
from src.document_processor import preprocess_text


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split document text into overlapping word-based chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be between zero and chunk size."
        )

    text = preprocess_text(text)
    words = text.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


# creating openai client
@lru_cache(maxsize=1)
def get_openai_client():
    """Create and cache the OpenAI API client."""

    if not OPENAI_API_KEY:
        raise ValueError(
            "OpenAI API key is not configured."
        )

    return OpenAI(api_key=OPENAI_API_KEY, timeout=60.0, max_retries=2)


# Embedding generation
def generate_embeddings(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Generate embeddings for text chunks in batches."""
    if not texts:
        raise ValueError("No text provided for embedding.")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    if any(not text.strip() for text in texts):
        raise ValueError("Empty text cannot be embedded.")
    client = get_openai_client()
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        ordered_data = sorted(response.data, key=lambda item: item.index)
        embeddings.extend(item.embedding for item in ordered_data)
    if len(embeddings) != len(texts):
        raise ValueError("Embedding count mismatch.")
    return np.asarray(embeddings, dtype=np.float32)


# cosine similarity
def cosine_similarity(query_embedding: np.ndarray, document_embeddings: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between query and documents."""
    query_embedding = np.asarray(query_embedding, dtype=np.float32)
    document_embeddings = np.asarray(document_embeddings, dtype=np.float32)
    if query_embedding.ndim != 1:
        raise ValueError("Query embedding must be a vector.")
    if document_embeddings.ndim != 2:
        raise ValueError("Document embeddings must be a matrix.")
    if query_embedding.shape[0] != document_embeddings.shape[1]:
        raise ValueError("Embedding dimensions do not match.")
    dot_products = document_embeddings @ query_embedding
    query_norm = np.linalg.norm(query_embedding)
    document_norms = np.linalg.norm(document_embeddings, axis=1)
    denominator = document_norms * query_norm
    similarities = np.divide(dot_products, denominator, out=np.zeros_like(dot_products), where=denominator > 0)
    return np.clip(similarities, -1.0, 1.0)


# implementing document receive
def retrieve_relevant_chunks(query: str, chunks: list[str], document_embeddings: np.ndarray, top_k: int = TOP_K) -> list[dict]:
    """Retrieve the most relevant chunks for a search query."""
    if not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not chunks:
        raise ValueError("No document chunks available.")
    if len(chunks) != len(document_embeddings):
        raise ValueError("Chunk and embedding counts do not match.")
    if top_k <= 0:
        raise ValueError("Top K must be positive.")

    # Generating the search query embedding
    query_embedding = generate_embeddings([query])[0]

    # Calculating semantic similarity
    similarities = cosine_similarity(query_embedding, document_embeddings)

    # Ranking chunks by descending similarity
    top_k = min(top_k, len(chunks))
    ranked_indices = np.argsort(-similarities)[:top_k]
    results = []
    for index in ranked_indices:
        results.append({"chunk_id": int(index) + 1, "text": chunks[index], "similarity": float(similarities[index])})
    return results