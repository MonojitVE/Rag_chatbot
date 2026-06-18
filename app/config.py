"""
Centralized config. Reads from environment variables / a local .env file
(see .env.example for the keys you need to set).
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # ChromaDB persist directory
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "multimodal_rag"

    # CLIP model used for BOTH text and image embeddings so they live in the
    # same vector space. 512-dim output
    clip_model_name: str = "clip-ViT-B-32"
    embedding_dim: int = 512

    media_dir: str = "media"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
