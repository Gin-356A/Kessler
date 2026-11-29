import json
import os
import shutil
from unittest.mock import patch

import httpx
import pytest

from app import config, kb_cli
from app.models.knowledge_base import DocumentValidationStatus
from app.services import knowledge_base_service


def _make_valid_pdf(text: str) -> bytes:
    safe_txt = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_txt}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(buf)


def _setup_temp_kb(tmp_path, sources_list=None):
    kb_dir = tmp_path / "kb"
    raw_dir = kb_dir / "raw"
    internal_dir = kb_dir / "internal"
    kb_dir.mkdir(parents=True, exist_ok=True)
    internal_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        os.path.join(config.KB_BASE_DIR, "internal", "kessler_technical_reference.md"),
        internal_dir / "kessler_technical_reference.md",
    )
    sources_path = kb_dir / "sources.json"
    if sources_list is None:
        shutil.copy2(config.KB_SOURCES_PATH, sources_path)
    else:
        sources_path.write_text(json.dumps({"schema_version": "1.0.0", "sources": sources_list}, indent=2), encoding="utf-8")
    manifest_path = kb_dir / "manifest.json"
    return str(kb_dir), str(raw_dir), str(sources_path), str(manifest_path)


def _make_mock_sources():
    return [
        {
            "doc_id": "primary_pdf",
            "version_identity": "P-PDF-1",
            "title": "Primary PDF",
            "authors": ["NASA"],
            "publisher": "NASA",
            "publication_date": None,
            "revision": "Rev 2",
            "source_url": "https://ntrs.nasa.gov/doc.pdf",
            "allowed_domains": ["ntrs.nasa.gov"],
            "expected_format": "pdf",
            "language": "en",
            "topic_categories": ["conjunction_assessment"],
            "source_authority": "primary",
            "document_type": "technical_handbook",
            "usage_permissions": {
                "local_acquisition": "allowed",
                "automated_indexing": "allowed",
                "redistribution": "restricted",
            },
            "is_internal": False,
            "identity_keywords": ["conjunction assessment", "nasa"],
            "min_text_chars": 40,
        },
        {
            "doc_id": "primary_html_multi",
            "version_identity": "P-HTML-1",
            "title": "Primary Multi HTML",
            "authors": ["NASA"],
            "publisher": "NASA",
            "source_url": "https://nodis3.gsfc.nasa.gov/index.cfm",
            "allowed_domains": ["nodis3.gsfc.nasa.gov"],
            "expected_format": "html",
            "language": "en",
            "topic_categories": ["policy"],
            "source_authority": "primary",
            "document_type": "procedural_requirements",
            "usage_permissions": {
                "local_acquisition": "allowed",
                "automated_indexing": "allowed",
                "redistribution": "restricted",
            },
            "is_internal": False,
            "multi_page_html": True,
            "chapter_link_substrings": ["chapter_"],
            "identity_keywords": ["8079.1", "conjunction"],
            "min_text_chars": 40,
        },
        {
            "doc_id": "primary_landing",
            "version_identity": "P-LAND-1",
            "title": "Primary Landing PDF",
            "authors": ["Vallado"],
            "publisher": "CelesTrak",
            "source_url": "https://celestrak.org/pub/",
            "allowed_domains": ["celestrak.org"],
            "expected_format": "pdf",
            "language": "en",
            "topic_categories": ["sgp4"],
            "source_authority": "primary",
            "document_type": "conference_paper",
            "usage_permissions": {
                "local_acquisition": "allowed",
                "automated_indexing": "allowed",
                "redistribution": "restricted",
            },
            "is_internal": False,
            "resolve_landing_page": True,
            "landing_link_keywords": ["2006-6753", ".pdf"],
            "identity_keywords": ["spacetrack", "sgp4"],
            "min_text_chars": 40,
        },
        {
            "doc_id": "supp_unresolved_perm",
            "version_identity": "S-PERM-1",
            "title": "Supplementary Unresolved Permission",
            "authors": ["ESA"],
            "publisher": "ESA",
            "source_url": "https://sdup.esoc.esa.int/esa.pdf",
            "allowed_domains": ["sdup.esoc.esa.int"],
            "expected_format": "pdf",
            "language": "en",
            "topic_categories": ["space_debris"],
            "source_authority": "supplementary",
            "document_type": "standard",
            "usage_permissions": {
                "local_acquisition": "allowed",
                "automated_indexing": "unresolved",
                "redistribution": "restricted",
            },
            "is_internal": False,
            "identity_keywords": ["space debris", "esa"],
            "min_text_chars": 40,
        },
        {
            "doc_id": "kessler_internal_technical_reference",
            "version_identity": "KESSLER-TECH-REF-1.0.0",
            "title": "Kessler Backend Technical Reference (Steps 1-4)",
            "authors": ["Kessler Engineering"],
            "publisher": "Kessler Internal",
            "source_url": None,
            "allowed_domains": [],
            "expected_format": "markdown",
            "language": "en",
            "topic_categories": ["kessler_architecture"],
            "source_authority": "internal",
            "document_type": "internal_technical_reference",
            "usage_permissions": {
                "local_acquisition": "allowed",
                "automated_indexing": "allowed",
                "redistribution": "allowed",
            },
            "is_internal": True,
            "internal_relative_path": "internal/kessler_technical_reference.md",
            "identity_keywords": ["kessler", "sgp4"],
            "min_text_chars": 200,
        },
    ]


class TestPhase5AKnowledgeBase:
    def test_real_sources_registry_and_offline_internal_validation(self, tmp_path):
        kb_dir, _, sources_path, manifest_path = _setup_temp_kb(tmp_path)
        with patch("httpx.Client", side_effect=AssertionError("Network call forbidden")):
            rep1 = knowledge_base_service.validate_corpus_offline(sources_path, kb_dir, manifest_path)
            rep2 = knowledge_base_service.validate_corpus_offline(sources_path, kb_dir, manifest_path)
        assert rep1.corpus_version == rep2.corpus_version
        assert rep1.primary_ready is False
        assert rep1.total_sources == 8
        internal_doc = [d for d in rep1.documents if d.is_internal][0]
        assert internal_doc.validation_status == DocumentValidationStatus.VALIDATED_ACTIVE
        assert internal_doc.indexing_eligible is True
        assert internal_doc.sha256 is not None

    def test_acquisition_landing_multipage_permissions_and_reproducibility(self, tmp_path):
        kb_dir, raw_dir, sources_path, manifest_path = _setup_temp_kb(tmp_path, _make_mock_sources())
        pdf_primary = _make_valid_pdf("NASA Conjunction Assessment and Collision Avoidance Best Practices Handbook Volume 1.")
        pdf_vallado = _make_valid_pdf("Revisiting Spacetrack Report #3 SGP4 propagation equations and validation.")
        pdf_esa = _make_valid_pdf("ESA Space Debris Mitigation Requirements ESSB-ST-U-007 standard document.")
        html_main = (
            "<html><head><title>NPR 8079.1</title><script>evil()</script></head><body>"
            "<p>NASA NPR 8079.1 Conjunction Analysis and Collision Avoidance requirements overview text.</p>"
            "<a href='chapter_1.cfm'>Chapter 1</a></body></html>"
        ).encode("utf-8")
        html_ch1 = (
            "<html><head><title>Chapter 1</title></head><body>"
            "<p>Chapter 1 substantive requirements for conjunction screening and collision avoidance maneuvers across NASA missions.</p>"
            "</body></html>"
        ).encode("utf-8")
        html_landing = (
            "<html><head><title>AIAA 2006-6753</title></head><body>"
            "<a href='https://celestrak.org/pub/AIAA-2006-6753.pdf'>Download Paper 2006-6753</a></body></html>"
        ).encode("utf-8")

        routes = {
            "https://ntrs.nasa.gov/doc.pdf": (200, {"content-type": "application/pdf"}, pdf_primary),
            "https://nodis3.gsfc.nasa.gov/index.cfm": (200, {"content-type": "text/html"}, html_main),
            "https://nodis3.gsfc.nasa.gov/chapter_1.cfm": (200, {"content-type": "text/html"}, html_ch1),
            "https://celestrak.org/pub/": (200, {"content-type": "text/html"}, html_landing),
            "https://celestrak.org/pub/AIAA-2006-6753.pdf": (200, {"content-type": "application/pdf"}, pdf_vallado),
            "https://sdup.esoc.esa.int/esa.pdf": (200, {"content-type": "application/pdf"}, pdf_esa),
        }

        def handler(request: httpx.Request) -> httpx.Response:
            code, hdrs, body = routes[str(request.url)]
            return httpx.Response(code, headers=hdrs, content=body)

        transport = httpx.MockTransport(handler)
        rep = knowledge_base_service.acquire_corpus(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(transport=transport, follow_redirects=False),
        )
        assert rep.primary_ready is True
        assert rep.indexing_eligible_count == 4
        assert rep.awaiting_permission_count == 1
        by_id = {d.doc_id: d for d in rep.documents}
        assert by_id["primary_pdf"].page_count == 1
        assert len(by_id["primary_html_multi"].chapter_artifacts) == 1
        assert by_id["primary_landing"].resolved_url == "https://celestrak.org/pub/AIAA-2006-6753.pdf"
        assert by_id["supp_unresolved_perm"].validation_status == DocumentValidationStatus.AWAITING_PERMISSION
        assert by_id["supp_unresolved_perm"].indexing_eligible is False

        with patch("httpx.Client", side_effect=AssertionError("Network call forbidden")):
            rep_off = knowledge_base_service.validate_corpus_offline(sources_path, kb_dir, manifest_path)
        assert rep_off.corpus_version == rep.corpus_version
        assert rep_off.primary_ready is True

    def test_security_redirects_size_limit_corruption_and_identity_mismatch(self, tmp_path):
        sources = [_make_mock_sources()[0]]
        kb_dir, raw_dir, sources_path, manifest_path = _setup_temp_kb(tmp_path, sources)

        def bad_redirect_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "https://evil.example.com/payload.pdf"})

        rep_red = knowledge_base_service.acquire_corpus(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(bad_redirect_handler), follow_redirects=False),
        )
        assert rep_red.primary_ready is False
        assert rep_red.documents[0].validation_status == DocumentValidationStatus.UNAVAILABLE

        def html_error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>404 Not Found</html>")

        rep_err = knowledge_base_service.acquire_corpus(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(transport=httpx.MockTransport(html_error_handler), follow_redirects=False),
        )
        assert rep_err.documents[0].validation_status == DocumentValidationStatus.FAILED_VALIDATION
        assert "UNEXPECTED_HTML_INSTEAD_OF_PDF" in rep_err.documents[0].failure_reasons

        wrong_pdf = _make_valid_pdf("Completely unrelated recipe book about baking sourdough bread at home.")
        rep_mismatch = knowledge_base_service.acquire_corpus(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=wrong_pdf)),
                follow_redirects=False,
            ),
        )
        assert "PUBLICATION_IDENTITY_MISMATCH" in rep_mismatch.documents[0].failure_reasons

        corrupt_pdf = b"%PDF-1.4\ncorrupted-garbage-bytes"
        rep_corrupt = knowledge_base_service.acquire_corpus(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=corrupt_pdf)),
                follow_redirects=False,
            ),
        )
        assert any(r.startswith("CORRUPTED_PDF") for r in rep_corrupt.documents[0].failure_reasons)

        valid_pdf = _make_valid_pdf("NASA Conjunction Assessment and Collision Avoidance Best Practices Handbook.")
        with patch.object(config, "KB_MAX_DOWNLOAD_BYTES", 50):
            rep_big = knowledge_base_service.acquire_corpus(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                raw_dir=raw_dir,
                manifest_path=manifest_path,
                client_factory=lambda: httpx.Client(
                    transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=valid_pdf)),
                    follow_redirects=False,
                ),
            )
            assert rep_big.documents[0].validation_status == DocumentValidationStatus.UNAVAILABLE

        with pytest.raises(knowledge_base_service.PathSecurityError):
            knowledge_base_service._resolve_safe_path(kb_dir, "../escape.pdf")

    def test_remote_change_preservation_hash_mismatch_duplicates_and_cli(self, tmp_path):
        s1 = _make_mock_sources()[0]
        s2 = dict(s1, doc_id="primary_pdf_dup", source_url="https://ntrs.nasa.gov/dup.pdf")
        kb_dir, raw_dir, sources_path, manifest_path = _setup_temp_kb(tmp_path, [s1, s2])

        pdf_v1 = _make_valid_pdf("NASA Conjunction Assessment Handbook version one content text.")
        pdf_v2 = _make_valid_pdf("NASA Conjunction Assessment Handbook version two updated content.")

        rep1 = knowledge_base_service.acquire_corpus(
            doc_ids=["primary_pdf"],
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_v1)),
                follow_redirects=False,
            ),
        )
        hash_v1 = rep1.documents[0].sha256

        rep_chg = knowledge_base_service.acquire_corpus(
            doc_ids=["primary_pdf"],
            approve_updates=False,
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_v2)),
                follow_redirects=False,
            ),
        )
        assert rep_chg.documents[0].sha256 == hash_v1
        assert any("REMOTE_CONTENT_CHANGED_APPROVAL_REQUIRED" in r for r in rep_chg.documents[0].failure_reasons)

        rep_app = knowledge_base_service.acquire_corpus(
            doc_ids=["primary_pdf"],
            approve_updates=True,
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            client_factory=lambda: httpx.Client(
                transport=httpx.MockTransport(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_v2)),
                follow_redirects=False,
            ),
        )
        assert rep_app.documents[0].sha256 != hash_v1

        imp_file = tmp_path / "manual.pdf"
        imp_file.write_bytes(pdf_v2)
        rep_dup = knowledge_base_service.import_document(
            "primary_pdf_dup",
            str(imp_file),
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            raw_dir=raw_dir,
            manifest_path=manifest_path,
        )
        assert any("DUPLICATE_CONTENT_WITH:primary_pdf" in r for r in rep_dup.documents[1].failure_reasons)
        assert rep_dup.documents[1].indexing_eligible is False

        with open(os.path.join(kb_dir, rep_app.documents[0].relative_path), "wb") as f:
            f.write(b"%PDF-1.4\ntampered")
        rep_tamper = knowledge_base_service.validate_corpus_offline(sources_path, kb_dir, manifest_path)
        assert "SHA256_MISMATCH" in rep_tamper.documents[0].failure_reasons
        assert rep_tamper.primary_ready is False

        with (
            patch.object(config, "KB_BASE_DIR", kb_dir),
            patch.object(config, "KB_RAW_DIR", raw_dir),
            patch.object(config, "KB_SOURCES_PATH", sources_path),
            patch.object(config, "KB_MANIFEST_PATH", manifest_path),
        ):
            rc_val = kb_cli.main(["validate"])
            rc_st = kb_cli.main(["status"])
        assert rc_val == 1
        assert rc_st == 1
