"""
Kessler — AI-powered space traffic monitoring.

This is the FastAPI application entry point.  It wires up the routers,
configures CORS for the future frontend, and exposes the root health-check
endpoint.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import API_VERSION
from app.models.satellite import HealthResponse
from app.routers.satellite_router import router as satellite_router

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger("kessler")


# ---------------------------------------------------------------------------
# Application lifespan — runs on startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load satellite data on startup so the first request is fast."""
    import os
    if os.getenv("KESSLER_SKIP_PRELOAD") != "1":
        logger.info("Kessler starting up — pre-loading satellite data …")
        # Import here to avoid circular imports
        from app.services import satellite_service

        # Trigger an initial data load (results are cached automatically)
        records, warnings, _ = satellite_service.get_all_satellites()
        logger.info("Pre-loaded %d satellite records.", len(records))
        for w in warnings:
            logger.warning("Startup warning: %s", w)
    else:
        logger.info("Kessler starting up — preload skipped (KESSLER_SKIP_PRELOAD=1).")

    yield  # application runs

    logger.info("Kessler shutting down.")


# ---------------------------------------------------------------------------
# Create the FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Kessler",
    description="AI-powered space traffic monitoring and collision-warning system.",
    version=API_VERSION,
    lifespan=lifespan,
)

# CORS — allow everything for local development; tighten before production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the satellite router
app.include_router(satellite_router)


# ---------------------------------------------------------------------------
# Root health-check endpoint
# ---------------------------------------------------------------------------

@app.get(
    "/",
    response_model=HealthResponse,
    tags=["Health"],
    summary="API health check",
)
def health_check():
    """Return basic API status information."""
    return HealthResponse(version=API_VERSION)
