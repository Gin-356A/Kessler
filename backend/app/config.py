"""
Kessler configuration module.

Loads settings from environment variables (or a .env file) and provides
sensible defaults. All tuneable knobs live here so the rest of the code
never hard-codes magic values.
"""

import math
import os
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present (won't override existing env vars)
load_dotenv()


def _parse_int_env(name: str, default: str, minimum: int, maximum: int | None = None) -> int:
    raw = os.getenv(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be >= {minimum}" + (f" and <= {maximum}" if maximum is not None else ""))
    return value


def _parse_float_env(name: str, default: str, minimum: float, exclusive_min: bool = False) -> float:
    raw = os.getenv(name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite: {raw!r}")
    if (exclusive_min and value <= minimum) or (not exclusive_min and value < minimum):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {op} {minimum}")
    return value


def _parse_bool_env(name: str, default: str = "0") -> bool:
    raw = os.getenv(name, default).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _resolve_db_path(raw: str) -> str:
    candidate = Path(raw)
    if candidate.is_absolute():
        return str(candidate)
    backend_root = Path(__file__).resolve().parent.parent
    return str((backend_root / candidate).resolve())


def _parse_optional_utc_env(name: str) -> datetime | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    cleaned = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp for {name}: {raw!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware: {raw!r}")
    return parsed.astimezone(timezone.utc)


def validate_config() -> None:
    if ORBIT_DEFAULT_DURATION_HOURS > ORBIT_MAX_DURATION_HOURS:
        raise ValueError("ORBIT_DEFAULT_DURATION_HOURS cannot exceed ORBIT_MAX_DURATION_HOURS")
    if ORBIT_MIN_STEP_SECONDS > ORBIT_MAX_STEP_SECONDS:
        raise ValueError("ORBIT_MIN_STEP_SECONDS cannot exceed ORBIT_MAX_STEP_SECONDS")
    if not (ORBIT_MIN_STEP_SECONDS <= ORBIT_DEFAULT_STEP_SECONDS <= ORBIT_MAX_STEP_SECONDS):
        raise ValueError("ORBIT_DEFAULT_STEP_SECONDS must be within [ORBIT_MIN_STEP_SECONDS, ORBIT_MAX_STEP_SECONDS]")
    if ORBIT_POSITIONS_DEFAULT_LIMIT > ORBIT_POSITIONS_MAX_LIMIT:
        raise ValueError("ORBIT_POSITIONS_DEFAULT_LIMIT cannot exceed ORBIT_POSITIONS_MAX_LIMIT")
    if COLLISION_DEFAULT_HORIZON_HOURS > COLLISION_MAX_HORIZON_HOURS:
        raise ValueError("COLLISION_DEFAULT_HORIZON_HOURS cannot exceed COLLISION_MAX_HORIZON_HOURS")
    if COLLISION_MIN_STEP_SECONDS > COLLISION_MAX_STEP_SECONDS:
        raise ValueError("COLLISION_MIN_STEP_SECONDS cannot exceed COLLISION_MAX_STEP_SECONDS")
    if not (COLLISION_MIN_STEP_SECONDS <= COLLISION_DEFAULT_STEP_SECONDS <= COLLISION_MAX_STEP_SECONDS):
        raise ValueError("COLLISION_DEFAULT_STEP_SECONDS must be within [COLLISION_MIN_STEP_SECONDS, COLLISION_MAX_STEP_SECONDS]")
    if COLLISION_MIN_THRESHOLD_KM > COLLISION_MAX_THRESHOLD_KM:
        raise ValueError("COLLISION_MIN_THRESHOLD_KM cannot exceed COLLISION_MAX_THRESHOLD_KM")
    if not (COLLISION_MIN_THRESHOLD_KM <= COLLISION_DEFAULT_THRESHOLD_KM <= COLLISION_MAX_THRESHOLD_KM):
        raise ValueError("COLLISION_DEFAULT_THRESHOLD_KM must be within [COLLISION_MIN_THRESHOLD_KM, COLLISION_MAX_THRESHOLD_KM]")
    if COLLISION_DEFAULT_LIMIT > COLLISION_MAX_LIMIT:
        raise ValueError("COLLISION_DEFAULT_LIMIT cannot exceed COLLISION_MAX_LIMIT")

# ---------------------------------------------------------------------------
# CelesTrak API
# ---------------------------------------------------------------------------

# Base URL for the CelesTrak General Perturbations (GP) API
CELESTRAK_BASE_URL: str = os.getenv(
    "CELESTRAK_BASE_URL",
    "https://celestrak.org/NORAD/elements/gp.php",
)

# HTTP request timeout in seconds
REQUEST_TIMEOUT_SECONDS: int = _parse_int_env("REQUEST_TIMEOUT_SECONDS", "30", minimum=1)

# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

# Minimum cache refresh interval (seconds).
# CelesTrak updates GP data approximately every 2 hours; we must NOT
# poll more frequently.  See https://celestrak.org/usage-policy.php
CACHE_DURATION_SECONDS: int = _parse_int_env("CACHE_DURATION_SECONDS", "7200", minimum=7200)

# Cooldown after a failed CelesTrak request (seconds) to avoid hammering the
# provider on consecutive API calls when the cache is empty or expired.
CELESTRAK_FAILURE_COOLDOWN_SECONDS: int = _parse_int_env(
    "CELESTRAK_FAILURE_COOLDOWN_SECONDS", "300", minimum=0
)
KESSLER_CACHE_DB_PATH: str = _resolve_db_path(
    os.getenv("KESSLER_CACHE_DB_PATH", "data/kessler_cache.db")
)
KESSLER_OFFLINE_MODE: bool = _parse_bool_env("KESSLER_OFFLINE_MODE", "0")
KESSLER_DEMO_REFERENCE_TIME: datetime | None = _parse_optional_utc_env(
    "KESSLER_DEMO_REFERENCE_TIME"
)

# ---------------------------------------------------------------------------
# Orbital propagation (Step 2)
# ---------------------------------------------------------------------------

ORBIT_DEFAULT_DURATION_HOURS: float = _parse_float_env(
    "ORBIT_DEFAULT_DURATION_HOURS", "24", minimum=0.0, exclusive_min=True
)
ORBIT_MAX_DURATION_HOURS: float = _parse_float_env(
    "ORBIT_MAX_DURATION_HOURS", "72", minimum=0.0, exclusive_min=True
)
ORBIT_DEFAULT_STEP_SECONDS: int = _parse_int_env(
    "ORBIT_DEFAULT_STEP_SECONDS", "60", minimum=1
)
ORBIT_MIN_STEP_SECONDS: int = _parse_int_env(
    "ORBIT_MIN_STEP_SECONDS", "10", minimum=1
)
ORBIT_MAX_STEP_SECONDS: int = _parse_int_env(
    "ORBIT_MAX_STEP_SECONDS", "3600", minimum=1
)
ORBIT_MAX_SAMPLES_PER_OBJECT: int = _parse_int_env(
    "ORBIT_MAX_SAMPLES_PER_OBJECT", "10000", minimum=1
)
ORBIT_POSITIONS_DEFAULT_LIMIT: int = _parse_int_env(
    "ORBIT_POSITIONS_DEFAULT_LIMIT", "100", minimum=1
)
ORBIT_POSITIONS_MAX_LIMIT: int = _parse_int_env(
    "ORBIT_POSITIONS_MAX_LIMIT", "1000", minimum=1
)
ORBIT_EPOCH_AGE_WARNING_DAYS: float = _parse_float_env(
    "ORBIT_EPOCH_AGE_WARNING_DAYS", "7", minimum=0.0, exclusive_min=True
)
ORBIT_BATCH_MAX_OBJECT_TIME_SAMPLES: int = _parse_int_env(
    "ORBIT_BATCH_MAX_OBJECT_TIME_SAMPLES", "500000", minimum=1
)
ORBIT_BATCH_OBJECT_CHUNK_SIZE: int = _parse_int_env(
    "ORBIT_BATCH_OBJECT_CHUNK_SIZE", "100", minimum=1
)

COLLISION_DEFAULT_HORIZON_HOURS: float = _parse_float_env(
    "COLLISION_DEFAULT_HORIZON_HOURS", "24", minimum=0.0, exclusive_min=True
)
COLLISION_MAX_HORIZON_HOURS: float = _parse_float_env(
    "COLLISION_MAX_HORIZON_HOURS", "72", minimum=0.0, exclusive_min=True
)
COLLISION_DEFAULT_STEP_SECONDS: int = _parse_int_env(
    "COLLISION_DEFAULT_STEP_SECONDS", "60", minimum=1
)
COLLISION_MIN_STEP_SECONDS: int = _parse_int_env(
    "COLLISION_MIN_STEP_SECONDS", "10", minimum=1
)
COLLISION_MAX_STEP_SECONDS: int = _parse_int_env(
    "COLLISION_MAX_STEP_SECONDS", "120", minimum=1
)
COLLISION_DEFAULT_THRESHOLD_KM: float = _parse_float_env(
    "COLLISION_DEFAULT_THRESHOLD_KM", "15", minimum=0.0, exclusive_min=True
)
COLLISION_MIN_THRESHOLD_KM: float = _parse_float_env(
    "COLLISION_MIN_THRESHOLD_KM", "0.1", minimum=0.0, exclusive_min=True
)
COLLISION_MAX_THRESHOLD_KM: float = _parse_float_env(
    "COLLISION_MAX_THRESHOLD_KM", "100", minimum=0.0, exclusive_min=True
)
COLLISION_DEFAULT_LIMIT: int = _parse_int_env(
    "COLLISION_DEFAULT_LIMIT", "100", minimum=1
)
COLLISION_MAX_LIMIT: int = _parse_int_env(
    "COLLISION_MAX_LIMIT", "1000", minimum=1
)
COLLISION_TIME_BUCKET_SECONDS: int = _parse_int_env(
    "COLLISION_TIME_BUCKET_SECONDS", "60", minimum=1
)
COLLISION_REFINE_TOLERANCE_SECONDS: float = _parse_float_env(
    "COLLISION_REFINE_TOLERANCE_SECONDS", "0.005", minimum=0.0, exclusive_min=True
)
COLLISION_MAX_SUBDIVISION_DEPTH: int = _parse_int_env(
    "COLLISION_MAX_SUBDIVISION_DEPTH", "10", minimum=1
)
COLLISION_MIN_SUBDIVISION_INTERVAL_SECONDS: float = _parse_float_env(
    "COLLISION_MIN_SUBDIVISION_INTERVAL_SECONDS", "0.05", minimum=0.0, exclusive_min=True
)
COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING: int = _parse_int_env(
    "COLLISION_MAX_REFINEMENT_EVALS_PER_SCREENING", "50000", minimum=100
)
COLLISION_MAX_OBJECTS: int = _parse_int_env(
    "COLLISION_MAX_OBJECTS", "1000", minimum=2
)
COLLISION_MAX_PAIRS: int = _parse_int_env(
    "COLLISION_MAX_PAIRS", "500000", minimum=1
)
COLLISION_MAX_COARSE_PAIR_INTERVALS: int = _parse_int_env(
    "COLLISION_MAX_COARSE_PAIR_INTERVALS", "300000000", minimum=1000
)
COLLISION_MAX_CANDIDATE_INTERVALS: int = _parse_int_env(
    "COLLISION_MAX_CANDIDATE_INTERVALS", "100000", minimum=100
)
COLLISION_MAX_CONCURRENT_SCREENINGS: int = _parse_int_env(
    "COLLISION_MAX_CONCURRENT_SCREENINGS", "2", minimum=1
)
COLLISION_MAX_QUEUED_SCREENINGS: int = _parse_int_env(
    "COLLISION_MAX_QUEUED_SCREENINGS", "4", minimum=0
)
COLLISION_QUEUE_TIMEOUT_SECONDS: float = _parse_float_env(
    "COLLISION_QUEUE_TIMEOUT_SECONDS", "5.0", minimum=0.0, exclusive_min=True
)
COLLISION_SCREENING_TIMEOUT_SECONDS: float = _parse_float_env(
    "COLLISION_SCREENING_TIMEOUT_SECONDS", "30.0", minimum=0.0, exclusive_min=True
)
COLLISION_RESULT_CACHE_MAX_SIZE: int = _parse_int_env(
    "COLLISION_RESULT_CACHE_MAX_SIZE", "32", minimum=1
)
COLLISION_RESULT_CACHE_TTL_SECONDS: int = _parse_int_env(
    "COLLISION_RESULT_CACHE_TTL_SECONDS", "300", minimum=1
)
COLLISION_MAX_STORED_EVENTS: int = _parse_int_env(
    "COLLISION_MAX_STORED_EVENTS", "5000", minimum=1
)
COLLISION_PAIR_BATCH_SIZE: int = _parse_int_env(
    "COLLISION_PAIR_BATCH_SIZE", "5000", minimum=100
)
COLLISION_MAX_TEMP_MEMORY_MB: float = _parse_float_env(
    "COLLISION_MAX_TEMP_MEMORY_MB", "256.0", minimum=1.0
)

# ---------------------------------------------------------------------------
# Data sampling
# ---------------------------------------------------------------------------

# How many Starlink records to keep from the full dataset
STARLINK_SAMPLE_SIZE: int = _parse_int_env("STARLINK_SAMPLE_SIZE", "10", minimum=1)

# ---------------------------------------------------------------------------
# API metadata
# ---------------------------------------------------------------------------

API_VERSION: str = os.getenv("API_VERSION", "0.1.0")

# ISS NORAD catalog number
ISS_NORAD_ID: int = 25544

validate_config()
