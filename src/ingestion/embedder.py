"""Embedding generation using Google Gemini."""

import google.generativeai as genai

from src.config import settings


def initialize_embeddings():
    """Initialize the Gemini API client."""
    genai.configure(api_key=settings.google_api_key)


def generate_embedding(text: str) -> list[float]:
    """Generate embedding for a single text.

    Args:
        text: Text to embed.

    Returns:
        Embedding vector as list of floats.
    """
    result = genai.embed_content(
        model=settings.embedding_model,
        content=text,
    )
    return result["embedding"]


def generate_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a batch of texts.

    Args:
        texts: List of texts to embed.

    Returns:
        List of embedding vectors.
    """
    embeddings = []
    # Process in batches of 100 to avoid API limits
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for text in batch:
            embedding = generate_embedding(text)
            embeddings.append(embedding)

    return embeddings
