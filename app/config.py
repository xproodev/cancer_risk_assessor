"""Application configuration."""
import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings."""

    # Google Cloud / Vertex AI
    google_cloud_project: str = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    google_cloud_location: str = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    # Vector Database
    chroma_persist_directory: str = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "ng12_guidelines")

    # API Configuration
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    debug: bool = os.getenv("DEBUG", "true").lower() == "true"

    # Embedding Model
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "textembedding-gecko@003")

    # LLM Model
    llm_model: str = os.getenv("LLM_MODEL", "gemini-1.5-pro")

    # Data paths
    base_dir: Path = Path(__file__).parent.parent
    data_dir: Path = base_dir / "data"
    patients_file: Path = data_dir / "patients.json"
    pdf_dir: Path = data_dir / "pdfs"

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
