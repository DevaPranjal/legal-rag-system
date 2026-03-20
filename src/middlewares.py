"""CORS middleware configuration."""

from fastapi.middleware.cors import CORSMiddleware


def setup_middlewares(app):
    """Configure CORS and other middleware for the FastAPI application."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
