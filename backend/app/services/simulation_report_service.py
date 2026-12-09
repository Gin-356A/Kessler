"""
Step 11H & 28: Deterministic simulation report builder and in-memory PDF 1.4 exporter.
"""

from __future__ import annotations

import textwrap
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from app.models.simulation import (
    SimulationMode,
    SimulationReportCitation,
    SimulationReportResponse,
)
from app.services import simulation_ai_service


def _pdf_escape(text: str) -> str:
    ascii_safe = (
        text.replace("—", "-")
        .replace("–", "-")
        .replace("−", "-")
        .replace("Δ", "Delta-")
        .replace("±", "+/-")
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )
    return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_simulation_report(
    scenario_id: str,
    *,
    session_id: Optional[str] = None,
    ai_interpretation: Optional[str] = None,
    ai_evidence_version: Optional[str] = None,
    include_citations: bool = True,
) -> SimulationReportResponse:
    snapshot = simulation_ai_service.build_simulation_evidence_snapshot(
        scenario_id,
        session_id=session_id,
    )
    expected_ver = f"{snapshot.scenario_version}:{snapshot.avoidance_version}"

    citations_out: List[SimulationReportCitation] = []
    if include_citations:
        cits, _, _ = simulation_ai_service.retrieve_simulation_citations(
            snapshot,
            "conjunction assessment collision avoidance uncertainty limitations",
        )
        for c in cits:
            sec_parts = [
                p
                for p in (
                    " > ".join(c.heading_path) if c.heading_path else None,
                    f"p.{c.page_start}" if c.page_start else None,
                )
                if p
            ]
            citations_out.append(
                SimulationReportCitation(
                    title=c.doc_title,
                    section_or_page=", ".join(sec_parts) if sec_parts else None,
                    source_url=c.official_url or c.resolved_artifact_url,
                    chunk_id=c.chunk_id,
                )
            )

    mode_label = (
        "Hypothetical Counterfactual Collision (Mode B)"
        if snapshot.mode == SimulationMode.HYPOTHETICAL_COLLISION
        else "Predicted Close Approach (Mode A)"
    )
    exec_summary = (
        f"{mode_label} for {snapshot.primary_object.object_name} (NORAD {snapshot.primary_object.norad_cat_id}) "
        f"vs {snapshot.secondary_object.object_name} (NORAD {snapshot.secondary_object.norad_cat_id}). "
        f"Authoritative predicted minimum separation is {snapshot.original_miss_distance_km:.6f} km "
        f"({snapshot.original_miss_distance_km * 1000.0:.1f} m) at {snapshot.original_relative_velocity_km_s:.6f} km/s, "
        f"risk score {snapshot.original_risk_score}/100 ({snapshot.original_risk_classification or 'Unclassified'}, "
        f"confidence {snapshot.scientific_confidence or 'N/A'})."
    )

    ai_text: Optional[str] = None
    ai_status = "deterministic_only"
    ai_ver_used: Optional[str] = None
    if ai_interpretation and ai_interpretation.strip():
        if ai_evidence_version is None or ai_evidence_version == expected_ver:
            ai_text = ai_interpretation.strip()[:4000]
            ai_status = "included"
            ai_ver_used = expected_ver
        else:
            ai_status = "stale_excluded"

    report_id = f"rep_{uuid.uuid4().hex[:12]}"
    return SimulationReportResponse(
        report_id=report_id,
        title=f"Kessler Simulation Dossier - {snapshot.primary_object.object_name} vs {snapshot.secondary_object.object_name}",
        generated_at_utc=datetime.now(timezone.utc),
        evidence_snapshot=snapshot,
        executive_summary=exec_summary,
        ai_interpretation=ai_text,
        ai_interpretation_status=ai_status,
        ai_evidence_version=ai_ver_used,
        citations=citations_out,
        disclosures_and_limitations=snapshot.scientific_limitations,
    )


def render_simulation_report_pdf_bytes(report: SimulationReportResponse) -> bytes:
    """Render a deterministic multi-page PDF 1.4 document in memory without external libraries."""
    snap = report.evidence_snapshot
    lines: List[tuple[str, bool]] = []

    def add_heading(text: str) -> None:
        lines.append(("", False))
        lines.append((text.upper(), True))

    def add_wrapped(text: str, indent: str = "") -> None:
        for raw_line in text.splitlines():
            wrapped = textwrap.wrap(raw_line, width=88 - len(indent)) or [""]
            for w in wrapped:
                lines.append((f"{indent}{w}", False))

    lines.append(("KESSLER ORBITAL SIMULATION ENGINEERING DOSSIER", True))
    add_wrapped(f"Report ID: {report.report_id} | Generated UTC: {report.generated_at_utc.isoformat().replace('+00:00', 'Z')}")
    add_wrapped(f"Scenario ID: {snap.scenario_id} | Version: {snap.scenario_version} | Avoidance Ver: {snap.avoidance_version}")
    add_wrapped(f"Source: {snap.source_label} ({snap.source_type.value}) | Dataset: {snap.dataset_id or 'N/A'}")

    add_heading("1. Executive Summary")
    add_wrapped(report.executive_summary)

    add_heading("2. Spacecraft Information")
    add_wrapped(
        f"Primary: {snap.primary_object.object_name} (NORAD {snap.primary_object.norad_cat_id}, "
        f"Category: {snap.primary_object.category}, Epoch: {snap.primary_object.epoch or 'N/A'})"
    )
    add_wrapped(
        f"Secondary: {snap.secondary_object.object_name} (NORAD {snap.secondary_object.norad_cat_id}, "
        f"Category: {snap.secondary_object.category}, Epoch: {snap.secondary_object.epoch or 'N/A'})"
    )

    add_heading("3. Genuine Encounter Assessment")
    add_wrapped(f"Original TCA (UTC): {snap.original_tca_utc.isoformat().replace('+00:00', 'Z')}")
    add_wrapped(f"Original Minimum Separation: {snap.original_miss_distance_km:.6f} km ({snap.original_miss_distance_km * 1000.0:.1f} m)")
    add_wrapped(f"Relative Velocity (GCRS): {snap.original_relative_velocity_km_s:.6f} km/s")
    add_wrapped(
        f"Risk Score: {snap.original_risk_score} / 100 | Classification: {snap.original_risk_classification or 'Unclassified'} "
        f"| Confidence: {snap.scientific_confidence or 'N/A'}"
    )
    add_wrapped(f"Reference Frames: {', '.join(snap.reference_frames)} | Completeness: {snap.screening_completeness}")

    if snap.mode == SimulationMode.HYPOTHETICAL_COLLISION and snap.hypothetical_assumption is not None:
        ha = snap.hypothetical_assumption
        add_heading("4. Hypothetical Collision & Debris Visualization (Counterfactual)")
        add_wrapped(
            f"Counterfactual displacement applied to {snap.secondary_object.object_name}: "
            f"{ha.applied_displacement_magnitude_km:.6f} km ({ha.taper_function})."
        )
        add_wrapped(
            f"Simulated Miss Distance at Impact: {ha.hypothetical_miss_distance_km:.3f} km | "
            f"Representative Fragment Seed: {snap.representative_fragment_seed}"
        )
        add_wrapped("DISCLOSURE: Hypothetical impact is counterfactual; representative fragments are illustrative only.")

    if snap.maneuver_comparison is not None:
        mc = snap.maneuver_comparison
        add_heading("5. Avoidance Maneuver & Before-and-After Comparison")
        add_wrapped(
            f"Maneuvering Object: {snap.avoidance_target_object} | Burn UTC: "
            f"{snap.avoidance_burn_utc.isoformat().replace('+00:00', 'Z') if snap.avoidance_burn_utc else 'N/A'} "
            f"(Lead: {snap.avoidance_lead_time_seconds:.0f} s)"
        )
        add_wrapped(
            f"Delta-v RTN (m/s): {snap.avoidance_delta_v_rtn_m_s} | Total |Delta-v|: {mc.total_delta_v_m_s:.4f} m/s | "
            f"Model: {snap.avoidance_dynamics_model}"
        )
        add_wrapped(
            f"Original Miss: {mc.original_miss_distance_km:.6f} km | Adjusted Miss: {mc.adjusted_miss_distance_km:.6f} km | "
            f"Signed Change: {mc.signed_separation_change_km:+.6f} km | Outcome: {mc.outcome_classification.value}"
        )
        add_wrapped(
            f"Adjusted TCA Shift: {mc.tca_shift_seconds:+.4f} s | Secondary Screening: {mc.secondary_screening_status.value}"
        )

    add_heading("6. AI Interpretation")
    if report.ai_interpretation:
        add_wrapped(f"[AI Analysis grounded in evidence version {report.ai_evidence_version}]")
        add_wrapped(report.ai_interpretation)
    else:
        add_wrapped(
            f"No LLM analysis included (status: {report.ai_interpretation_status}). "
            "All numerical values above are generated deterministically from validated backend calculations."
        )

    add_heading("7. References and Scientific Limitations")
    if report.citations:
        for idx, c in enumerate(report.citations, start=1):
            add_wrapped(f"[{idx}] {c.title} ({c.section_or_page or 'excerpt'}) [chunk: {c.chunk_id}]")
    else:
        add_wrapped("No supporting knowledge-base citations were retrieved.")
    for lim in report.disclosures_and_limitations:
        add_wrapped(f"- {lim}")

    # Paginate into PDF 1.4 pages (52 lines per page)
    lines_per_page = 52
    pages: List[List[tuple[str, bool]]] = [
        lines[i : i + lines_per_page] for i in range(0, len(lines), lines_per_page)
    ] or [[("Kessler Report", True)]]

    objects: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_reg_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: List[int] = []
    pages_placeholder_id = len(objects) + 1
    objects.append(b"")  # placeholder for /Pages

    for page_lines in pages:
        stream_cmds: List[str] = ["BT", "/F1 9.5 Tf", "48 756 Td", "13 TL"]
        for text, is_bold in page_lines:
            font_tag = "/F2 10.5 Tf" if is_bold else "/F1 9.5 Tf"
            stream_cmds.append(f"{font_tag} ({_pdf_escape(text)}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")
        content_id = add_obj(
            b"<< /Length " + str(len(stream_bytes)).encode("ascii") + b" >>\nstream\n" + stream_bytes + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_placeholder_id} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_reg_id} 0 R /F2 {font_bold_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_placeholder_id - 1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_placeholder_id} 0 R >>".encode("ascii"))

    buf = bytearray(b"%PDF-1.4\n")
    offsets: List[int] = [0]
    for idx, obj_body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj_body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)
