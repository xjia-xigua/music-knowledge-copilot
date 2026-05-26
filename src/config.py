from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Google Gemini
    google_api_key: str

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    # Model settings
    embedding_model: str = "models/gemini-embedding-001"
    llm_model: str = "models/models/gemini-2.5-flash"

    # Chunking settings
    chunk_size: int = 500
    chunk_overlap: int = 50

    # FAISS
    faiss_index_path: str = "data/faiss_index"

    model_config = {"env_file": ".env"}


settings = Settings()
