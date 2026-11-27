"""
Kessler configuration module.

Loads settings from environment variables (or a .env file) and provides
sensible defaults. All tuneable knobs live here so the rest of the code
never hard-codes magic values.
"""

import os
from dotenv import load_dotenv

# Load .env file if present (won't override existing env vars)
load_dotenv()

# ---------------------------------------------------------------------------
# CelesTrak API
# ---------------------------------------------------------------------------

# Base URL for the CelesTrak General Perturbations (GP) API
CELESTRAK_BASE_URL: str = os.getenv(
    "CELESTRAK_BASE_URL",
    "https://celestrak.org/NORAD/elements/gp.php",
)

# HTTP request timeout in seconds
REQUEST_TIMEOUT_SECONDS: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "30"))

# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

# Minimum cache refresh interval (seconds).
# CelesTrak updates GP data approximately every 2 hours; we must NOT
# poll more frequently.  See https://celestrak.org/usage-policy.php
CACHE_DURATION_SECONDS: int = max(
    7200,  # hard floor — never go below 2 hours
    int(os.getenv("CACHE_DURATION_SECONDS", "7200")),
)

# ---------------------------------------------------------------------------
# Data sampling
# ---------------------------------------------------------------------------

# How many Starlink records to keep from the full dataset
STARLINK_SAMPLE_SIZE: int = int(os.getenv("STARLINK_SAMPLE_SIZE", "10"))

# ---------------------------------------------------------------------------
# API metadata
# ---------------------------------------------------------------------------

API_VERSION: str = os.getenv("API_VERSION", "0.1.0")

# ISS NORAD catalog number
ISS_NORAD_ID: int = 25544
