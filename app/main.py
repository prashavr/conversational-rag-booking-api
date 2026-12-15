
from fastapi import FastAPI

app = FastAPI(
    title="Conversational RAG & Interview Booking API",
    description="An API for document-based conversations and interview scheduling.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to the Conversational RAG & Interview Booking API"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
