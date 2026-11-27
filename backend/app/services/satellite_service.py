"""
Satellite data collection and caching service.

Fetches OMM CSV data from the CelesTrak GP API, parses it, validates it,
and maintains a simple in-memory cache with configurable refresh intervals.

Key design decisions
--------------------
* CSV format is used instead of TLE because it supports 6+ digit NORAD IDs
  and contains standardised OMM fields that Skyfield can consume directly.
* The raw OMM dict is preserved on every record so Skyfield can build an
  EarthSatellite later without a second download.
* CelesTrak's usage policy mandates ≥ 2-hour intervals between refreshes;
  the cache enforces this as a hard floor.
"""

import csv
import io
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import httpx
from skyfield.api import EarthSatellite, load as sf_load

from app.config import (
    CACHE_DURATION_SECONDS,
    CELESTRAK_BASE_URL,
    ISS_NORAD_ID,
    REQUEST_TIMEOUT_SECONDS,
    STARLINK_SAMPLE_SIZE,
)
from app.models.satellite import (
    DataFreshness,
    SatelliteCategory,
    SatelliteRecord,
)

logger = logging.getLogger("kessler.service")

# ---------------------------------------------------------------------------
# Expected CSV headers (a subset — we only require these to be present)
# ---------------------------------------------------------------------------

REQUIRED_CSV_HEADERS = {
    "OBJECT_NAME",
    "NORAD_CAT_ID",
}

# Fields we try to read but that may legitimately be absent
OPTIONAL_ORBITAL_FIELDS = {
    "OBJECT_ID",
    "EPOCH",
    "INCLINATION",
    "ECCENTRICITY",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "MEAN_MOTION",
    "BSTAR",
}


# ---------------------------------------------------------------------------
# In-memory cache
# ---------------------------------------------------------------------------

class _CacheEntry:
    """Holds cached satellite records for a single category."""

    def __init__(self) -> None:
        self.records: List[SatelliteRecord] = []
        self.last_retrieved_at: Optional[datetime] = None
        self.freshness: DataFreshness = DataFreshness.UNKNOWN

    @property
    def is_expired(self) -> bool:
        if self.last_retrieved_at is None:
            return True
        age = (datetime.now(timezone.utc) - self.last_retrieved_at).total_seconds()
        return age >= CACHE_DURATION_SECONDS

    @property
    def age_seconds(self) -> float:
        if self.last_retrieved_at is None:
            return float("inf")
        return (datetime.now(timezone.utc) - self.last_retrieved_at).total_seconds()


# One cache entry per satellite category
_cache: Dict[SatelliteCategory, _CacheEntry] = {
    SatelliteCategory.ISS: _CacheEntry(),
    SatelliteCategory.STARLINK: _CacheEntry(),
    SatelliteCategory.DEBRIS: _CacheEntry(),
}


# ---------------------------------------------------------------------------
# Helpers — HTTP fetching
# ---------------------------------------------------------------------------

def _build_url(params: Dict[str, str]) -> str:
    """Build a CelesTrak GP API URL with properly encoded query parameters."""
    query = urlencode(params, quote_via=quote)
    return f"{CELESTRAK_BASE_URL}?{query}"


# Cached Skyfield builtin timescale (avoids repeated initialization or network calls)
_timescale = None


def _get_timescale():
    """Return a cached Skyfield builtin timescale."""
    global _timescale
    if _timescale is None:
        _timescale = sf_load.timescale(builtin=True)
    return _timescale


def validate_skyfield_omm(raw_omm: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Verify that a parsed OMM CSV row can be loaded by Skyfield's
    ``EarthSatellite.from_omm()``.

    Returns (is_valid, error_message).
    """
    try:
        ts = _get_timescale()
        EarthSatellite.from_omm(ts, raw_omm)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _fetch_csv(url: str) -> str:
    """
    Download CSV text from *url* with proper error handling.

    Raises
    ------
    httpx.HTTPStatusError  – for 4xx / 5xx responses.
    httpx.TimeoutException – on network timeout.
    httpx.RequestError     – for connection failures.
    """
    headers = {
        "Accept": "text/csv",
        "Accept-Encoding": "gzip, deflate",  # prefer compressed responses
    }
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        response = client.get(url, headers=headers, follow_redirects=True)
        response.raise_for_status()
        return response.text


# ---------------------------------------------------------------------------
# Helpers — CSV parsing
# ---------------------------------------------------------------------------

def _safe_float(value: Optional[str]) -> Optional[float]:
    """Convert a string to float, returning None for empty / invalid values."""
    if value is None or value.strip() == "":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _safe_int(value: Optional[str]) -> Optional[int]:
    """Convert a string to int, returning None for empty / invalid values."""
    if value is None or value.strip() == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _parse_csv(
    csv_text: str,
    category: SatelliteCategory,
    source_category: str,
) -> Tuple[List[SatelliteRecord], List[str]]:
    """
    Parse OMM CSV text into a list of SatelliteRecord objects.

    Returns (records, warnings).
    """
    warnings: List[str] = []
    records: List[SatelliteRecord] = []
    now_utc = datetime.now(timezone.utc)

    # Handle empty responses
    stripped = csv_text.strip()
    if not stripped:
        warnings.append(f"Empty CSV response for category '{source_category}'.")
        return records, warnings

    reader = csv.DictReader(io.StringIO(stripped))

    # Validate headers
    if reader.fieldnames is None:
        warnings.append(f"No CSV headers found for category '{source_category}'.")
        return records, warnings

    headers_set = set(reader.fieldnames)
    missing_headers = REQUIRED_CSV_HEADERS - headers_set
    if missing_headers:
        warnings.append(
            f"CSV for '{source_category}' is missing required headers: "
            f"{sorted(missing_headers)}"
        )
        return records, warnings

    for row_num, row in enumerate(reader, start=1):
        # --- Required fields ------------------------------------------------
        object_name = (row.get("OBJECT_NAME") or "").strip()
        norad_id = _safe_int(row.get("NORAD_CAT_ID"))

        if not object_name or norad_id is None:
            warnings.append(
                f"Row {row_num} in '{source_category}' skipped: "
                f"missing OBJECT_NAME or NORAD_CAT_ID."
            )
            continue

        # --- Build the record & check Skyfield OMM compatibility -----------
        raw_omm = dict(row)
        sf_valid, sf_err = validate_skyfield_omm(raw_omm)
        if not sf_valid:
            warnings.append(
                f"Row {row_num} ({object_name}, NORAD {norad_id}) in '{source_category}' "
                f"failed Skyfield OMM validation: {sf_err}"
            )

        try:
            record = SatelliteRecord(
                object_name=object_name,
                norad_cat_id=norad_id,
                object_id=(row.get("OBJECT_ID") or "").strip() or None,
                category=category,
                epoch=(row.get("EPOCH") or "").strip() or None,
                inclination=_safe_float(row.get("INCLINATION")),
                eccentricity=_safe_float(row.get("ECCENTRICITY")),
                ra_of_asc_node=_safe_float(row.get("RA_OF_ASC_NODE")),
                arg_of_pericenter=_safe_float(row.get("ARG_OF_PERICENTER")),
                mean_anomaly=_safe_float(row.get("MEAN_ANOMALY")),
                mean_motion=_safe_float(row.get("MEAN_MOTION")),
                bstar=_safe_float(row.get("BSTAR")),
                retrieved_at=now_utc,
                source_provider="celestrak",
                source_category=source_category,
                freshness=DataFreshness.FRESH,
                skyfield_valid=sf_valid,
                raw_omm=raw_omm,  # preserve the full OMM row for Skyfield
            )
            records.append(record)
        except Exception as exc:
            warnings.append(
                f"Row {row_num} in '{source_category}' failed validation: {exc}"
            )

    if not records:
        warnings.append(f"No valid records parsed from '{source_category}' CSV.")

    return records, warnings


# ---------------------------------------------------------------------------
# Public API — data fetching per category
# ---------------------------------------------------------------------------

def _fetch_and_parse(
    url: str,
    category: SatelliteCategory,
    source_category: str,
) -> Tuple[List[SatelliteRecord], List[str]]:
    """Fetch CSV from *url*, parse it, and return (records, warnings)."""
    warnings: List[str] = []
    try:
        csv_text = _fetch_csv(url)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 404:
            warnings.append(f"CelesTrak returned 404 for '{source_category}' — resource not found.")
        elif code == 403:
            warnings.append(f"CelesTrak returned 403 for '{source_category}' — access forbidden (rate-limited?).")
        elif code == 429:
            warnings.append(f"CelesTrak returned 429 for '{source_category}' — too many requests.")
        elif code >= 500:
            warnings.append(f"CelesTrak server error ({code}) for '{source_category}'.")
        else:
            warnings.append(f"HTTP {code} from CelesTrak for '{source_category}'.")
        return [], warnings
    except httpx.TimeoutException:
        warnings.append(f"Request timed out for '{source_category}'.")
        return [], warnings
    except httpx.RequestError as exc:
        warnings.append(f"Network error fetching '{source_category}': {exc}")
        return [], warnings

    return _parse_csv(csv_text, category, source_category)


def fetch_iss() -> Tuple[List[SatelliteRecord], List[str]]:
    """Fetch the ISS record from CelesTrak by catalog number."""
    url = _build_url({"CATNR": str(ISS_NORAD_ID), "FORMAT": "CSV"})
    return _fetch_and_parse(url, SatelliteCategory.ISS, f"CATNR_{ISS_NORAD_ID}")


def fetch_starlink() -> Tuple[List[SatelliteRecord], List[str]]:
    """
    Fetch the Starlink group and return a small representative sample.

    CelesTrak does not support a server-side limit for group queries,
    so we download the full group once and select a local sample.
    """
    url = _build_url({"GROUP": "starlink", "FORMAT": "CSV"})
    records, warnings = _fetch_and_parse(url, SatelliteCategory.STARLINK, "GROUP_starlink")

    # Keep only a small sample for development
    if len(records) > STARLINK_SAMPLE_SIZE:
        records = records[:STARLINK_SAMPLE_SIZE]
        warnings.append(
            f"Starlink dataset trimmed to {STARLINK_SAMPLE_SIZE} representative records."
        )
    return records, warnings


def fetch_debris() -> Tuple[List[SatelliteRecord], List[str]]:
    """
    Fetch Cosmos 2251 debris fragments from CelesTrak.

    Tries the official ``GROUP=cosmos-2251-debris`` query first, and falls
    back to ``NAME=COSMOS 2251 DEB`` if the group query returns no records.
    Each fragment is a real catalogued object — we never invent NORAD IDs.
    """
    group_url = _build_url({"GROUP": "cosmos-2251-debris", "FORMAT": "CSV"})
    records, warnings = _fetch_and_parse(
        group_url, SatelliteCategory.DEBRIS, "GROUP_cosmos-2251-debris"
    )
    if records:
        return records, warnings

    # Fall back to documented NAME query if the group was unavailable or empty
    name_url = _build_url({"NAME": "COSMOS 2251 DEB", "FORMAT": "CSV"})
    fallback_records, fallback_warnings = _fetch_and_parse(
        name_url, SatelliteCategory.DEBRIS, "NAME_COSMOS_2251_DEB"
    )
    return fallback_records, warnings + fallback_warnings


# ---------------------------------------------------------------------------
# Cache-aware public functions
# ---------------------------------------------------------------------------

def _refresh_category(
    category: SatelliteCategory,
    fetcher,
    force: bool = False,
) -> Tuple[List[SatelliteRecord], List[str]]:
    """
    Return cached records if still fresh, or fetch new data.

    Parameters
    ----------
    category : SatelliteCategory
    fetcher  : callable returning (records, warnings)
    force    : if True, bypass the cache — but still respect the 2-hour floor.
    """
    entry = _cache[category]
    warnings: List[str] = []

    # Respect the minimum refresh interval even on forced refresh
    if force and entry.last_retrieved_at is not None:
        if entry.age_seconds < CACHE_DURATION_SECONDS:
            warnings.append(
                f"Manual refresh blocked: minimum {CACHE_DURATION_SECONDS}s interval "
                f"not elapsed ({int(entry.age_seconds)}s since last fetch). "
                f"Returning cached data."
            )
            return entry.records, warnings

    # Return cache if still fresh and not forced
    if not force and not entry.is_expired and entry.records:
        return entry.records, []

    # Attempt to fetch new data
    records, fetch_warnings = fetcher()
    warnings.extend(fetch_warnings)

    if records:
        # Successful fetch — update cache
        entry.records = records
        entry.last_retrieved_at = datetime.now(timezone.utc)
        entry.freshness = DataFreshness.FRESH
    elif entry.records:
        # Fetch failed but we have stale data — serve it with a warning
        entry.freshness = DataFreshness.STALE
        for rec in entry.records:
            rec.freshness = DataFreshness.STALE
        warnings.append(
            f"Could not refresh '{category.value}' data. "
            f"Returning stale cached data from {entry.last_retrieved_at}."
        )
    # else: no cached data and fetch failed — warnings already explain why

    return entry.records, warnings


def get_iss(force: bool = False) -> Tuple[List[SatelliteRecord], List[str]]:
    """Return ISS records (from cache or freshly fetched)."""
    return _refresh_category(SatelliteCategory.ISS, fetch_iss, force)


def get_starlink(force: bool = False) -> Tuple[List[SatelliteRecord], List[str]]:
    """Return Starlink sample records."""
    return _refresh_category(SatelliteCategory.STARLINK, fetch_starlink, force)


def get_debris(force: bool = False) -> Tuple[List[SatelliteRecord], List[str]]:
    """Return Cosmos 2251 debris records."""
    return _refresh_category(SatelliteCategory.DEBRIS, fetch_debris, force)


def get_all_satellites(
    category: Optional[str] = None,
    limit: Optional[int] = None,
    force: bool = False,
) -> Tuple[List[SatelliteRecord], List[str], DataFreshness]:
    """
    Return satellite records across all (or one) category, with optional limit.

    Returns (records, warnings, overall_freshness).
    """
    all_records: List[SatelliteRecord] = []
    all_warnings: List[str] = []

    # Decide which categories to query
    if category:
        cat_lower = category.lower()
        fetchers = {
            "iss": get_iss,
            "starlink": get_starlink,
            "debris": get_debris,
        }
        if cat_lower not in fetchers:
            all_warnings.append(
                f"Unknown category '{category}'. Valid: iss, starlink, debris."
            )
            return [], all_warnings, DataFreshness.UNKNOWN
        recs, warns = fetchers[cat_lower](force=force)
        all_records.extend(recs)
        all_warnings.extend(warns)
    else:
        for getter in (get_iss, get_starlink, get_debris):
            recs, warns = getter(force=force)
            all_records.extend(recs)
            all_warnings.extend(warns)

    # Apply limit
    if limit is not None and limit > 0:
        all_records = all_records[:limit]

    # Determine overall freshness
    freshness_values = {r.freshness for r in all_records}
    if DataFreshness.STALE in freshness_values:
        overall = DataFreshness.STALE
    elif DataFreshness.FRESH in freshness_values:
        overall = DataFreshness.FRESH
    else:
        overall = DataFreshness.UNKNOWN

    return all_records, all_warnings, overall


def get_satellite_by_norad_id(norad_id: int) -> Optional[SatelliteRecord]:
    """
    Look up a single satellite by NORAD catalog ID across all cached data.

    Returns None if not found (caller should trigger a 404).
    """
    for entry in _cache.values():
        for rec in entry.records:
            if rec.norad_cat_id == norad_id:
                return rec
    return None


def get_summary() -> dict:
    """Return a summary dict of all cached data."""
    iss_recs = _cache[SatelliteCategory.ISS].records
    starlink_recs = _cache[SatelliteCategory.STARLINK].records
    debris_recs = _cache[SatelliteCategory.DEBRIS].records

    # Find the most recent retrieval timestamp across categories
    timestamps = [
        e.last_retrieved_at
        for e in _cache.values()
        if e.last_retrieved_at is not None
    ]
    last_retrieved = max(timestamps) if timestamps else None

    return {
        "total_tracked": len(iss_recs) + len(starlink_recs) + len(debris_recs),
        "iss_count": len(iss_recs),
        "starlink_count": len(starlink_recs),
        "debris_count": len(debris_recs),
        "last_retrieved_at": last_retrieved,
    }


def get_last_retrieved_at() -> Optional[datetime]:
    """Return the most recent retrieval timestamp across all categories."""
    timestamps = [
        e.last_retrieved_at for e in _cache.values() if e.last_retrieved_at is not None
    ]
    return max(timestamps) if timestamps else None


def reset_cache() -> None:
    """Clear all cached data.  Useful for testing."""
    for entry in _cache.values():
        entry.records = []
        entry.last_retrieved_at = None
        entry.freshness = DataFreshness.UNKNOWN
