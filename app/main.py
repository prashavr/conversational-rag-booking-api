
import asyncio
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.db.database import Base, engine
from app.models import Interview

from app.routers import documents
from app.routers import chat
from app.routers import interviews


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    await asyncio.to_thread(
        Base.metadata.create_all,
        bind=engine
    )

    logger.info("Database initialization completed.")

    try:

        yield

    finally:

        await asyncio.to_thread(engine.dispose)

        logger.info("Database connections released.")


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "An API for document-based conversations "
        "and interview scheduling."
    ),
    version="1.0.0",
    debug=settings.DEBUG,
    lifespan=lifespan
)


app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(interviews.router)


@app.get("/")
def home():

    return {
        "message": (
            "Welcome to the Conversational RAG "
            "& Interview Booking API"
        ),
        "app_name": settings.APP_NAME
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }
