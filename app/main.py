from fastapi import FastAPI
from app.core.config import APP_NAME, APP_VERSION
from app.api.routes import router


# Initialize FastAPI application
app = FastAPI(
    title=APP_NAME,
    description="AI-powered knowledge assistant",
    version=APP_VERSION
)


# Register API routes
app.include_router(router)