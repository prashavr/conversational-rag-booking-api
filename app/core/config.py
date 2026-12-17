
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # Application
    APP_NAME: str = "Conversational RAG & Interview Booking API"
    DEBUG: bool = False

    # Optional OpenAI configuration
    OPENAI_API_KEY: str | None = None

    # Qdrant vector database
    QDRANT_URL: str = "http://localhost:6333"

    # Redis conversation memory
    REDIS_URL: str = "redis://localhost:6379"
    REDIS_SESSION_TTL: int = 86400
    REDIS_MAX_HISTORY: int = 20

    # SQLite interview database
    DATABASE_URL: str = "sqlite:///./interviews.db"

    # Local Ollama language model
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1:8b"
    OLLAMA_TIMEOUT: float = 120.0

    # Interview booking state
    BOOKING_STATE_TTL: int = 1800

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
