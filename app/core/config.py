
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Conversational RAG & Interview Booking API"
    DEBUG: bool = True

    OPENAI_API_KEY: str | None = None

    QDRANT_URL: str = "http://localhost:6333"
    REDIS_URL: str = "redis://localhost:6379"
    REDIS_SESSION_TTL: int = 86400
    REDIS_MAX_HISTORY: int = 20

    DATABASE_URL: str = "sqlite:///./interviews.db"
    
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1:8b"
    OLLAMA_TIMEOUT: float = 120.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
