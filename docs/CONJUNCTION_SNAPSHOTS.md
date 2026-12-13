# Conjunction snapshot lifecycle

## Identity and coverage

The satellite service captures a copy of the catalog after deterministic sampling and import overlays. Both screening entry points use `collision_service.catalog_identity` on this full catalog. The provider pool can have its own version because it may contain more records than the sampled catalog.

The orbital ID covers sorted NORAD identities, categories, import flags, epochs, orbital elements and numeric SGP4 inputs. Fetch time, freshness, origins, warnings and offline mode contribute to the separate metadata digest. The pair of identifiers selects an immutable snapshot.

Screening mode, category, target and time window determine the primary search. For example, satellites vs satellites excludes debris from primary pairs. Debris remains in the full snapshot for secondary screening. Use the summary's selected object count, pair counts, completeness and truncation fields to describe actual coverage. The latest-summary freshness indicator compares only the screened subset.

## Selection and reuse

1. The screening service retains serialized catalog records in the bounded snapshot store and registers trusted encounter evidence. Background jobs freeze their inputs at admission and check identity again before publishing results.
2. The dashboard sends the selected event ID and dataset ID. A supplied dataset ID must match the event in the evidence registry. The event handle also distinguishes search settings, reference times and source metadata.
3. Maneuver setup validates the trusted event, uses its frozen pair and pins the associated catalog through the evidence lease. Optimization and retained finalist reconstructions hold catalog leases. Secondary screening excludes the maneuver target and keys cached state arrays by the ordered identities of the remaining rows.
4. A provider refresh or an import invalidates live lookup shortcuts. Existing snapshots remain available under their original identities. New screenings may reuse matching cached results. Refresh never updates a frozen snapshot in place.

## Expiration and restart

The snapshot store defaults to eight catalogs and 32 MiB of estimated storage. Evidence has separate entry and memory limits. Unreferenced entries may be evicted. Running calculations and retained reconstructions protect their dependencies.

SQLite retains provider data. Encounter evidence and its exact snapshot binding are process-local. A restart, another worker or eviction can make an old encounter unavailable. A missing event returns HTTP 404. An expired snapshot for an otherwise trusted event returns HTTP 410. The dashboard offers **Rerun Screening** to return to Conjunctions with the loaded search settings. Select an encounter from the new results before planning a maneuver.

The deterministic regression suite runs from `backend` with `python -m pytest tests/test_snapshot_lifecycle.py -q`. It uses synthetic orbital elements and requires no provider access.
