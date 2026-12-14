"""
Step 11H & Step 12: Deterministic simulation report builder and branded multi-page PDF 1.4 exporter.
"""

from __future__ import annotations

import textwrap
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from app.models.simulation import (
    ManeuverOutcomeClassification,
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
        .replace("≤", "<=")
        .replace("≥", ">=")
        .replace("•", "-")
        .replace("·", "|")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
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
        seen_keys: set[tuple[str, Optional[str]]] = set()
        for c in cits:
            sec_parts = [
                p
                for p in (
                    " > ".join(c.heading_path) if c.heading_path else None,
                    f"p.{c.page_start}" if c.page_start else None,
                )
                if p
            ]
            sec_str = ", ".join(sec_parts) if sec_parts else None
            dedup_key = (c.doc_title, sec_str)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            citations_out.append(
                SimulationReportCitation(
                    title=c.doc_title,
                    section_or_page=sec_str,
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
        candidate = ai_interpretation.strip()
        if ai_evidence_version is not None and ai_evidence_version != expected_ver:
            ai_status = "stale_excluded"
        else:
            server_accepted = simulation_ai_service.get_accepted_ai_commentary(
                scenario_id,
                session_id,
                snapshot.scenario_version,
                snapshot.avoidance_version,
            )
            if server_accepted is not None and server_accepted.startswith(candidate):
                ai_text = server_accepted[:4000]
                ai_status = "included"
                ai_ver_used = expected_ver
            else:
                ai_status = "untrusted_excluded"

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
        disclosures_and_limitations=[
            *snapshot.scientific_limitations,
            *(["Simulation Lab compares its own trajectories. Its adjusted miss distance cannot substitute for the optimizer's numerical baseline and secondary screening."]
              if snapshot.maneuver_comparison is not None else []),
        ],
    )


@dataclass
class _PdfPageCanvas:
    cmds: List[str]
    y: float = 744.0


def render_simulation_report_pdf_bytes(report: SimulationReportResponse) -> bytes:
    """Render a branded, vector-charted, multi-page PDF 1.4 engineering dossier in memory."""
    snap = report.evidence_snapshot
    pages: List[_PdfPageCanvas] = []
    margin_x = 46.0
    content_w = 520.0
    bottom_y = 56.0

    def new_page(first_page: bool = False) -> _PdfPageCanvas:
        p = _PdfPageCanvas(cmds=[], y=744.0)
        pages.append(p)
        if first_page:
            # Navy header banner
            p.cmds.append("0.043 0.071 0.125 rg 46 720 520 46 re f")
            p.cmds.append("BT /F2 13 Tf 1 1 1 rg 58 746 Td (KESSLER ORBITAL SIMULATION ENGINEERING DOSSIER) Tj ET")
            mode_tag = (
                "MODE B: COUNTERFACTUAL HYPOTHETICAL COLLISION"
                if snap.mode == SimulationMode.HYPOTHETICAL_COLLISION
                else "MODE A: GENUINE PREDICTED CLOSE APPROACH"
            )
            p.cmds.append(f"BT /F1 8.5 Tf 0.85 0.89 0.96 rg 58 731 Td ({_pdf_escape(mode_tag)}) Tj ET")
            # Metadata box
            p.cmds.append("0.953 0.961 0.976 rg 46 664 520 50 re f")
            p.cmds.append("0.82 0.85 0.90 RG 0.6 w 46 664 520 50 re S")
            gen_iso = report.generated_at_utc.isoformat().replace("+00:00", "Z")
            meta1 = f"Report ID: {report.report_id}   |   Generated UTC: {gen_iso}"
            meta2 = f"Scenario: {snap.scenario_id} (v:{snap.scenario_version})   |   Avoidance Ver: {snap.avoidance_version}"
            meta3 = f"Source: {snap.source_label} ({snap.source_type.value})   |   Dataset: {snap.dataset_id or 'N/A'}"
            p.cmds.append(f"BT /F1 8.5 Tf 0.15 0.20 0.28 rg 56 699 Td ({_pdf_escape(meta1)}) Tj ET")
            p.cmds.append(f"BT /F1 8.5 Tf 0.15 0.20 0.28 rg 56 686 Td ({_pdf_escape(meta2)}) Tj ET")
            p.cmds.append(f"BT /F1 8.5 Tf 0.15 0.20 0.28 rg 56 673 Td ({_pdf_escape(meta3)}) Tj ET")
            p.y = 646.0
        else:
            p.cmds.append("0.82 0.85 0.90 RG 0.5 w 46 756 m 566 756 l S")
            p.cmds.append(
                f"BT /F1 8 Tf 0.35 0.40 0.48 rg 46 762 Td ({_pdf_escape(f'Kessler Simulation Dossier - {snap.scenario_id}')}) Tj ET"
            )
            p.y = 738.0
        return p

    cur = new_page(first_page=True)

    def ensure_space(needed_pt: float) -> None:
        nonlocal cur
        if cur.y - needed_pt < bottom_y:
            cur = new_page(first_page=False)

    def draw_section_header(num: int, title: str) -> None:
        ensure_space(40.0)
        cur.y -= 5.0
        label = f"{num}. {title.upper()}"
        cur.cmds.append(f"BT /F2 10.5 Tf 0.043 0.071 0.125 rg {margin_x:.1f} {cur.y:.1f} Td ({_pdf_escape(label)}) Tj ET")
        rule_y = cur.y - 3.5
        cur.cmds.append(f"0.78 0.82 0.88 RG 0.6 w {margin_x:.1f} {rule_y:.1f} m {margin_x + content_w:.1f} {rule_y:.1f} l S")
        cur.y -= 15.0

    def draw_lines(text: str, *, bold: bool = False, indent: float = 0.0, size: float = 8.8, leading: float = 11.4, color: str = "0.08 0.10 0.14") -> None:
        font = "/F2" if bold else "/F1"
        max_chars = max(40, int((content_w - indent) / (size * 0.52)))
        for raw_line in text.splitlines():
            wrapped = textwrap.wrap(raw_line, width=max_chars) or [""]
            for w in wrapped:
                ensure_space(leading + 2.0)
                cur.cmds.append(f"BT {font} {size:.1f} Tf {color} rg {margin_x + indent:.1f} {cur.y:.1f} Td ({_pdf_escape(w)}) Tj ET")
                cur.y -= leading

    def draw_kv_pair(k1: str, v1: str, k2: str, v2: str) -> None:
        ensure_space(15.0)
        cur.cmds.append(f"BT /F2 8.8 Tf 0.22 0.27 0.35 rg {margin_x:.1f} {cur.y:.1f} Td ({_pdf_escape(k1)}) Tj ET")
        cur.cmds.append(f"BT /F1 8.8 Tf 0.04 0.07 0.12 rg {margin_x + 115:.1f} {cur.y:.1f} Td ({_pdf_escape(v1)}) Tj ET")
        cur.cmds.append(f"BT /F2 8.8 Tf 0.22 0.27 0.35 rg {margin_x + 270:.1f} {cur.y:.1f} Td ({_pdf_escape(k2)}) Tj ET")
        cur.cmds.append(f"BT /F1 8.8 Tf 0.04 0.07 0.12 rg {margin_x + 375:.1f} {cur.y:.1f} Td ({_pdf_escape(v2)}) Tj ET")
        cur.y -= 13.0

    sec = 1
    draw_section_header(sec, "Executive Summary")
    draw_lines(report.executive_summary)

    sec += 1
    draw_section_header(sec, "Spacecraft & Orbital Metadata")
    draw_kv_pair(
        "Primary Object:",
        f"{snap.primary_object.object_name} ({snap.primary_object.norad_cat_id})",
        "Category / Epoch:",
        f"{snap.primary_object.category} / {(snap.primary_object.epoch or 'N/A')[:19]}",
    )
    draw_kv_pair(
        "Secondary Object:",
        f"{snap.secondary_object.object_name} ({snap.secondary_object.norad_cat_id})",
        "Category / Epoch:",
        f"{snap.secondary_object.category} / {(snap.secondary_object.epoch or 'N/A')[:19]}",
    )

    sec += 1
    draw_section_header(sec, "Genuine Encounter Assessment")
    draw_kv_pair(
        "Authoritative TCA:",
        snap.original_tca_utc.isoformat().replace("+00:00", "Z"),
        "Reference Frames:",
        ", ".join(snap.reference_frames),
    )
    draw_kv_pair(
        "Minimum Separation:",
        f"{snap.original_miss_distance_km:.6f} km ({snap.original_miss_distance_km * 1000.0:.1f} m)",
        "Rel. Speed (GCRS):",
        f"{snap.original_relative_velocity_km_s:.6f} km/s",
    )
    draw_kv_pair(
        "Heuristic Risk Score:",
        f"{snap.original_risk_score} / 100 ({snap.original_risk_classification or 'Unclassified'})",
        "Data Confidence:",
        f"{snap.scientific_confidence or 'N/A'} ({snap.screening_completeness})",
    )

    if snap.mode == SimulationMode.HYPOTHETICAL_COLLISION and snap.hypothetical_assumption is not None:
        sec += 1
        ha = snap.hypothetical_assumption
        draw_section_header(sec, "Hypothetical Collision & Debris Visualization (Counterfactual)")
        draw_lines(
            f"Counterfactual displacement applied to {snap.secondary_object.object_name}: "
            f"{ha.applied_displacement_magnitude_km:.6f} km ({ha.taper_function})."
        )
        draw_kv_pair(
            "Simulated Miss:",
            f"{ha.hypothetical_miss_distance_km:.3f} km",
            "Fragment Seed:",
            str(snap.representative_fragment_seed),
        )
        draw_lines(
            "DISCLOSURE: Hypothetical impact is counterfactual; representative fragments are illustrative only.",
            bold=True,
            color="0.58 0.25 0.04",
        )

    if snap.maneuver_comparison is not None:
        sec += 1
        mc = snap.maneuver_comparison
        draw_section_header(sec, "Avoidance Maneuver & Before-and-After Comparison")
        burn_iso = snap.avoidance_burn_utc.isoformat().replace("+00:00", "Z") if snap.avoidance_burn_utc else "N/A"
        draw_kv_pair("Maneuvering Object:", str(snap.avoidance_target_object), "Burn UTC:", f"{burn_iso} (Lead {snap.avoidance_lead_time_seconds:.0f}s)")
        draw_kv_pair("Delta-v RTN (m/s):", str(snap.avoidance_delta_v_rtn_m_s), "Total |Delta-v|:", f"{mc.total_delta_v_m_s:.4f} m/s ({snap.avoidance_dynamics_model})")
        draw_kv_pair("Original Miss:", f"{mc.original_miss_distance_km:.6f} km", "Adjusted Miss:", f"{mc.adjusted_miss_distance_km:.6f} km")
        draw_kv_pair("Signed Change:", f"{mc.signed_separation_change_km:+.6f} km", "Outcome:", mc.outcome_classification.value.upper())
        draw_kv_pair("Adjusted TCA Shift:", f"{mc.tca_shift_seconds:+.4f} s", "Secondary Screening:", mc.secondary_screening_status.value)

        # Vector Before-and-After Separation Bar Chart
        ensure_space(68.0)
        box_y = cur.y - 54.0
        cur.cmds.append(f"0.965 0.972 0.985 rg {margin_x:.1f} {box_y:.1f} {content_w:.1f} 52 re f")
        cur.cmds.append(f"0.82 0.85 0.90 RG 0.6 w {margin_x:.1f} {box_y:.1f} {content_w:.1f} 52 re S")
        max_km = max(mc.original_miss_distance_km, mc.adjusted_miss_distance_km, 0.001)
        bar_max_w = 270.0
        orig_w = max(8.0, (mc.original_miss_distance_km / max_km) * bar_max_w)
        adj_w = max(8.0, (mc.adjusted_miss_distance_km / max_km) * bar_max_w)
        if mc.outcome_classification == ManeuverOutcomeClassification.IMPROVED:
            adj_rgb = "0.020 0.588 0.412"
        elif mc.outcome_classification == ManeuverOutcomeClassification.WORSENED:
            adj_rgb = "0.863 0.149 0.149"
        else:
            adj_rgb = "0.851 0.467 0.024"
        y_orig = box_y + 32.0
        y_adj = box_y + 12.0
        cur.cmds.append(f"BT /F2 8 Tf 0.15 0.20 0.28 rg {margin_x + 10:.1f} {y_orig + 2:.1f} Td (Original Miss) Tj ET")
        cur.cmds.append(f"0.392 0.455 0.545 rg {margin_x + 95:.1f} {y_orig:.1f} {orig_w:.1f} 11 re f")
        cur.cmds.append(f"BT /F1 8 Tf 0.08 0.10 0.14 rg {margin_x + 95 + orig_w + 8:.1f} {y_orig + 2:.1f} Td ({_pdf_escape(f'{mc.original_miss_distance_km:.6f} km')}) Tj ET")

        cur.cmds.append(f"BT /F2 8 Tf 0.15 0.20 0.28 rg {margin_x + 10:.1f} {y_adj + 2:.1f} Td (Adjusted Miss) Tj ET")
        cur.cmds.append(f"{adj_rgb} rg {margin_x + 95:.1f} {y_adj:.1f} {adj_w:.1f} 11 re f")
        adj_lbl = f"{mc.adjusted_miss_distance_km:.6f} km ({mc.signed_separation_change_km:+.6f} km, {mc.outcome_classification.value})"
        cur.cmds.append(f"BT /F2 8 Tf 0.08 0.10 0.14 rg {margin_x + 95 + adj_w + 8:.1f} {y_adj + 2:.1f} Td ({_pdf_escape(adj_lbl)}) Tj ET")
        cur.y = box_y - 10.0

    sec += 1
    draw_section_header(sec, "AI Interpretation")
    if report.ai_interpretation:
        draw_lines(f"Validated AI commentary grounded in evidence version {report.ai_evidence_version}:", bold=True, color="0.18 0.29 0.75")
        draw_lines(report.ai_interpretation)
    else:
        draw_lines(
            f"No LLM analysis included (status: {report.ai_interpretation_status}). "
            "All numerical values above are generated deterministically from validated backend calculations."
        )

    sec += 1
    draw_section_header(sec, "Methodology, References & Scientific Limitations")
    draw_lines(
        f"Calculation Method: {getattr(snap, 'calculation_method', None) or 'SGP4/OMM + Golden-section TCA refinement'} | "
        f"Source Type: {snap.source_type.value}"
    )
    if report.citations:
        for idx, c in enumerate(report.citations, start=1):
            draw_lines(f"[{idx}] {c.title} ({c.section_or_page or 'excerpt'}) [chunk: {c.chunk_id}]", indent=6.0)
    else:
        draw_lines("No supporting knowledge-base citations were retrieved.")
    for lim in report.disclosures_and_limitations:
        draw_lines(f"- {lim}", indent=6.0)

    total_pages = len(pages)
    objects: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_reg_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: List[int] = []
    pages_placeholder_id = len(objects) + 1
    objects.append(b"")

    for page_idx, p in enumerate(pages, start=1):
        footer_txt = f"Kessler Space Traffic Monitoring  |  Report {report.report_id}  |  Page {page_idx} of {total_pages}"
        p.cmds.append("0.82 0.85 0.90 RG 0.5 w 46 42 m 566 42 l S")
        p.cmds.append(f"BT /F1 8 Tf 0.35 0.40 0.48 rg 46 30 Td ({_pdf_escape(footer_txt)}) Tj ET")
        stream_bytes = "\n".join(p.cmds).encode("latin-1", errors="replace")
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
