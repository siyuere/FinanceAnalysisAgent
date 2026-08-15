"""Text embedding utilities."""

from sentence_transformers import SentenceTransformer

from agent.config import settings


_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """Get or create the embedding model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(settings.embedding_model)
    return _embedding_model


async def embed_text(text: str) -> list[float]:
    """Embed a text string into a vector.

    Args:
        text: The text to embed

    Returns:
        List of floats representing the embedding
    """
    model = get_embedding_model()
    embedding = model.encode(text, convert_to_tensor=False)
    return embedding.tolist()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed multiple text strings.

    Args:
        texts: List of texts to embed

    Returns:
        List of embedding vectors
    """
    model = get_embedding_model()
    embeddings = model.encode(texts, convert_to_tensor=False)
    return [emb.tolist() for emb in embeddings]
