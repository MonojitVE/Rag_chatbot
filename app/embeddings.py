"""
A single CLIP model embeds BOTH text and images into the same 512-dim
vector space. That's what makes "search across text and images with one
query" possible -- a text query and a relevant image end up close together
in the same space, no separate index or translation step needed.
"""
from functools import lru_cache

from PIL import Image
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    return SentenceTransformer(settings.clip_model_name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = get_model()
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return vectors.tolist()


def embed_images(image_paths: list[str]) -> list[list[float]]:
    if not image_paths:
        return []
    model = get_model()
    images = [Image.open(p).convert("RGB") for p in image_paths]
    vectors = model.encode(images, convert_to_numpy=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    return embed_texts([query])[0]
