
from fastapi import FastAPI

from app.core.config import settings
from app.routers import documents
from app.routers import chat

app = FastAPI(
    title=settings.APP_NAME,
    description="An API for document-based conversations and interview scheduling.",
    version="1.0.0",
    debug=settings.DEBUG
)


app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/")
def home():
    return {
        "message": "Welcome to the Conversational RAG & Interview Booking API",
        "app_name": settings.APP_NAME
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
