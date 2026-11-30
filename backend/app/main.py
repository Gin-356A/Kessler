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
from app.routers.ai_router import router as ai_router
from app.routers.collision_router import router as collision_router
from app.routers.knowledge_router import router as knowledge_router
from app.routers.maneuver_router import router as maneuver_router
from app.routers.orbit_router import router as orbit_router
from app.routers.risk_router import router as risk_router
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
    from app.services import collision_service, llm_service, optimization_service, satellite_service, secondary_screening_service, session_context_service

    collision_service.ensure_collision_executor()
    secondary_screening_service.ensure_secondary_screening_ready()
    llm_service.initialize_llm_service(allow_invalid_startup=True)
    session_context_service.initialize_session_store()

    if os.getenv("KESSLER_SKIP_PRELOAD") != "1":
        logger.info("Kessler starting up — loading persistent satellite cache …")
        db_warnings = satellite_service.load_persisted_cache()
        for w in db_warnings:
            logger.warning("Persistent cache warning: %s", w)

        summary = satellite_service.get_summary()
        if summary["total_tracked"] > 0:
            logger.info(
                "Loaded %d persisted satellite records (status=%s).",
                summary["total_tracked"],
                satellite_service.get_data_source_status(),
            )
        elif not satellite_service._is_offline_mode():
            records, warnings, _ = satellite_service.get_all_satellites()
            logger.info("Pre-loaded %d satellite records.", len(records))
            for w in warnings:
                logger.warning("Startup warning: %s", w)
        else:
            logger.info("Offline mode active with no persisted satellite records.")
    else:
        logger.info("Kessler starting up — preload skipped (KESSLER_SKIP_PRELOAD=1).")

    yield  # application runs

    secondary_screening_service.shutdown_secondary_screening()
    from app.services import kb_retrieval_service

    await llm_service.shutdown_llm_service()
    session_context_service.shutdown_session_store()
    kb_retrieval_service.shutdown_retrieval_service()
    optimization_service.release_all_reconstructions()
    collision_service.shutdown_collision_executor()
    satellite_service.shutdown_background_tasks()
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
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(ai_router)
app.include_router(satellite_router)
app.include_router(orbit_router)
app.include_router(collision_router)
app.include_router(risk_router)
app.include_router(maneuver_router)
app.include_router(knowledge_router)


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
