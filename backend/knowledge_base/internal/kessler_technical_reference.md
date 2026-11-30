# Kessler Backend Technical Reference (Steps 1-4)

**Document Type:** Internal Technical Reference (distinct from external scientific publications)  
**Version:** `1.0.0` (`KESSLER-TECH-REF-1.0.0`)  
**Scope:** Implemented Kessler orbital conjunction and avoidance backend (Steps 1 through 4).

---

## 1. Recorded Backend Algorithm Versions

- **Collision Screening (`collision_service.py`):** `ALGORITHM_VERSION = "3.2.0"`
- **Conjunction Risk Assessment (`risk_service.py`):** `RISK_ALGORITHM_VERSION = "4.1.0"`
- **Impulsive Maneuver Physics & Propagation (`maneuver_service.py`):** `MANEUVER_ALGORITHM_VERSION = "4.5.0"`
- **Maneuver Optimization & Closest Approach (`optimization_service.py`):** `OPTIMIZATION_ALGORITHM_VERSION = "1.2.0"`
- **Secondary Conjunction Screening (`secondary_screening_service.py`):** `SECONDARY_SCREENING_ALGORITHM_VERSION = "1.1.0"`
- **Final Integrated Maneuver Assessment (`secondary_screening_service.py`):** `FINAL_ASSESSMENT_ALGORITHM_VERSION = "1.1.0"`

---

## 2. Satellite Data Sources, Freshness & Provenance (Step 1)

- Satellite orbital records are acquired from CelesTrak OMM GP CSV feeds (ISS `25544`, Starlink sample, and Cosmos 2251 debris) and persisted in SQLite (`kessler_cache.db`, with `kessler_cache_backup.db` fallback).
- Each `SatelliteRecord` preserves its `raw_omm` dictionary, `orbital_epoch_utc`, `retrieved_at_utc`, `data_source_status` (`live`, `persisted`, `backup`), and `DataFreshness` classification (`fresh`, `stale`, `expired`).
- Offline operation (`KESSLER_OFFLINE_MODE=1`) uses persisted SQLite data without live CelesTrak network calls.
- Immutable catalog snapshots (`ImmutableCatalogSnapshot`) bind downstream screening and maneuver results to a deterministic `dataset_id` and `dataset_metadata_digest`.

---

## 3. SGP4 Propagation & Coordinate Frames (Step 2)

- Orbit propagation in `orbit_service.py` constructs `skyfield.api.EarthSatellite.from_omm(ts, record.raw_omm)` and evaluates geocentric states via SGP4.
- **Cartesian Positions:** GCRS (Geocentric Celestial Reference System) in kilometers (`km`).
- **Cartesian Velocities:** GCRS in kilometers per second (`km/s`).
- **Time Scale:** UTC timestamps normalized to timezone-aware UTC (`datetime` with `timezone.utc`).
- Derived `EarthSatellite` objects are cached in an LRU cache keyed by OMM identity and invalidated if the underlying OMM record changes.

---

## 4. Conjunction Detection, TCA, Miss Distance & Screening Limitations (Step 3)

- `collision_service.py` screens object pairs (`SATELLITES_VS_DEBRIS`, etc.) over a coarse time grid, identifies candidate close-approach windows, and refines Time of Closest Approach (`tca_utc`), minimum separation (`minimum_separation_km`), and relative speed (`relative_speed_km_s`).
- Each detected `ConjunctionEvent` is issued as trusted evidence with an `evidence_id`, `dataset_id`, `dataset_metadata_digest`, and reference-counted lease (`acquire_trusted_evidence_lease_by_id`).
- **Screening Limitations:** Screening uses engineering heuristics (finite coarse grid + heuristic acceleration bounds) rather than certified mathematical completeness guarantees. High-relative-speed encounters or unmodeled orbit perturbations between coarse samples are subject to heuristic tolerance assumptions.

---

## 5. Deterministic Risk Scoring (Phase 4A — `4.1.0`)

- `risk_service.py` evaluates `POST /api/risk/assess` against trusted `ConjunctionEvent` records.
- Computes deterministic miss-distance-dominant composite risk scores combining separation (`RISK_SEPARATION_SCALE_KM`), time-to-TCA urgency (`RISK_URGENCY_HALF_LIFE_HOURS`), and relative velocity (`RISK_VELOCITY_HALF_KM_S`), plus `DataConfidence` penalties for stale/backup data or low screening completeness.
- Classifies events into `RiskLevel`: `LOW`, `MODERATE`, `HIGH`, or `CRITICAL` using configured score thresholds (`RISK_THRESHOLD_MODERATE`, `RISK_THRESHOLD_HIGH`, `RISK_THRESHOLD_CRITICAL`).
- **Explicit Disclosure:** Kessler risk scores are deterministic engineering heuristics and are **not** collision probabilities ($P_c$). Covariance-based collision probability is **not** implemented.

---

## 6. Hypothetical Impulsive Maneuver Simulation & Suitability (Phase 4B — `4.5.0`)

- `maneuver_service.py` and `maneuver_dynamics.py` simulate single hypothetical impulsive maneuvers via `POST /api/maneuvers/simulate`.
- **Context & Dynamics:** Builds an immutable `SimulationContext` bound to trusted conjunction evidence; propagates baseline and post-maneuver states using `scipy.integrate.solve_ivp(..., method="DOP853")` under `CENTRAL_PLUS_J2` gravity (Earth central body + $J_2$ zonal harmonic only; no atmospheric drag, SRP, or third-body perturbations).
- **Impulse Frame:** Input $\Delta v$ in the spacecraft RTN (Radial, Along-Track, Cross-Track) frame is transformed into GCRS at the burn epoch.
- **Numerical Diagnostics & Model Disagreement:** Evaluates relative energy drift, relative angular momentum drift, derivative consistency, continuous domain validity, and SGP4-vs-numerical `ModelDisagreementReport` (`MANEUVER_DISAGREEMENT_ACCEPTABLE_POS_KM = 5.0` km, `MANEUVER_DISAGREEMENT_EXCESSIVE_POS_KM = 25.0` km, `MANEUVER_DISAGREEMENT_ACCEPTABLE_VEL_KM_S = 0.01` km/s).
- **Suitability:** Simulations are classified as `SUITABLE_FOR_FURTHER_ASSESSMENT`, `REQUIRES_ADDITIONAL_VALIDATION`, or `UNSUITABLE`.
- **Explicit Disclosure:** All maneuver candidates retain `ManeuverCapabilityStatus.UNVERIFIED_HYPOTHETICAL`; spacecraft propulsion authority, thruster finite-burn losses, attitude constraints, and propellant budgets are not modeled.

---

## 7. Candidate Optimization & Closest Approach (Phase 4C — `1.2.0`)

- `optimization_service.py` (`POST /api/maneuvers/optimize`) generates impulsive maneuver candidates across the burn window and $\Delta v$ bounds, evaluates closest approaches via `closest_approach.py` (interval exclusion, subdivision, bracketing, and golden-section refinement with burn-epoch splitting), and enforces a centralized suitability predicate.
- Only `SUITABLE_FOR_FURTHER_ASSESSMENT` simulations enter the suitable candidate set (`SUITABLE_TARGET_MET` / `SUITABLE_BELOW_TARGET`); `REQUIRES_ADDITIONAL_VALIDATION`, `UNSUITABLE`, `INVALID`, and incomplete candidates are excluded from the Pareto frontier and finalist selections.
- Retains `FinalistReconstructionRecord`s preserving canonical nominal state/interval, burn-specific state/interval, dynamics/solver settings, `bound_target_separation_km`, and atomic evidence + catalog snapshot leases.

---

## 8. Secondary Conjunction Screening & Integrated Assessment (Phase 4D — `1.1.0`)

- `secondary_screening_service.py` powers `POST /api/maneuvers/secondary-screen` and `POST /api/maneuvers/assess`.
- Reconstructs canonical nominal and composite pre/post-burn maneuvered trajectories (`reconstruct_finalist_trajectory`), verifies reconstruction continuity, and screens eligible catalog objects in memory-bounded chunks (`SECONDARY_MAX_MEMORY_MB = 64.0` MB) using `SECONDARY_HEURISTIC_ACCEL_BOUND_KM_S2 = 0.022` km/s² and `find_all_closest_approaches`.
- Associates nominal and maneuvered encounters bidirectionally (`_associate_encounters`), detects `AMBIGUOUS_ASSOCIATION`, enforces `effective_target = max(bound_target_separation_km, target_original_separation_km)`, and evaluates `assess_maneuver_end_to_end` finalists in ascending `(delta_v.magnitude_m_s, burn_time_utc, candidate_id)` order.

---

## 9. Completeness Statuses, Reason Codes & Result Ownership

- **Assessment Statuses (`FinalAssessmentStatus`):** `screened_candidate_meets_modeled_constraints`, `screened_candidate_below_original_target`, `screened_candidate_secondary_conflict`, `requires_additional_validation`, `incomplete_secondary_screening`, `unsuitable_candidate`, `reconstruction_unavailable`, `no_suitable_candidate`, `no_maneuver_needed`, `partial_assessment`, `failed`.
- **Completeness (`ScreeningCompleteness`):** `complete`, `partial`, `incomplete`.
- **Result Ownership & Lifecycle:** Results from `/optimize`, `/secondary-screen`, and `/assess` are registered in `PublicResultEnvelope`s with TTL expiration and LRU eviction (`GET /api/maneuvers/results/{result_id}` returns `200`, `404` if never existed, or `410` if deleted/expired; `DELETE /api/maneuvers/results/{result_id}` releases dependent finalist reconstruction leases).

---

## 10. Explicit Scientific & Validation Disclosures

1. **Risk Scores Are Not Probabilities:** Kessler risk scores are deterministic engineering heuristics; covariance-based collision probability is not implemented.
2. **Hypothetical Maneuvers:** Maneuver capability remains `unverified_hypothetical`.
3. **Heuristic Completeness:** Conjunction and secondary screening use engineering heuristics (finite grids, `0.022 km/s^2` relative acceleration bound) rather than certified completeness guarantees.
4. **24-Hour Workload C Verification Status:** Both 24-hour Workload C synthetic benchmark fixtures evaluated previously produced zero suitable finalists from twelve evaluated candidates (`no_suitable_candidate` due to 24-hour SGP4-vs-`CENTRAL_PLUS_J2` drag disagreement on `25544`). Final Step 4 24-hour integrated performance validation remains **unverified**.
5. **Model Fidelity:** Backend model results are deterministic software outputs under simplified dynamics (`CENTRAL_PLUS_J2` / SGP4) and are **not** guaranteed physical ground truth.

---

## 11. Hybrid Deterministic Scientific Authority & AI Flight Director (Step 6)

- **Deterministic Authority Boundary:** `decision_support_service.py`, `intent_routing_service.py`, `grounded_context_service.py`, and `grounded_validation_service.py` keep all satellite identity, orbital elements, estimated two-body perigee/apogee altitudes, conjunction TCA/separation/relative velocity, heuristic risk classification, maneuver suitability (`no_suitable_candidate` vs. evaluated), secondary-screening completeness (`complete`, `partial`, `failed`), and `operationally_approved=False` under deterministic backend control.
- **Intent-Based Execution:** Deterministic factual queries execute with `SUCCEEDED_DETERMINISTIC` (`include_rag_evidence=False`, zero LLM inference); conceptual `general_scientific` queries use grounded RAG + `qwen3:4b-instruct`; mixed analytical queries preserve deterministic conclusions via `PARTIAL_RESULTS` if LLM explanation fails or is rejected.
- **Known Limitations:** Evaluation-contract mismatch in preserved `phase6d_eval_report.json` (`17/23` automated passes, unmet acceptance targets), heuristic abstention classification (`is_abstention`), two-body estimated perigee/apogee values, `64.29%` grounded LLM success (`0%` multi-turn evaluation accuracy, `20.91s` warm latency), and graceful deterministic fallback. Kessler is not operationally flight-ready and does not guarantee hallucination prevention.
