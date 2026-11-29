import hashlib
import json
import os
import shutil
from unittest.mock import patch

import httpx
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from app import config, kb_cli
from app.models.knowledge_base_processing import (
    ChunkingConfig,
    ContentKind,
    ExtractionQualityState,
    TokenizerMetadata,
)
from app.services import (
    kb_chunking_service,
    kb_extraction_service,
    kb_processing_service,
    kb_tokenizer_service,
    knowledge_base_service,
)
from tests.test_knowledge_base import _make_valid_pdf


def _provision_offline_test_tokenizer(tok_base_dir: str) -> str:
    dest_dir = kb_tokenizer_service.get_tokenizer_asset_dir(tok_base_dir, config.KB_EMBEDDING_MODEL_ID)
    os.makedirs(dest_dir, exist_ok=True)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for i in range(500):
        vocab[f"tok{i}"] = i + 4
    for w in (
        "NASA",
        "Conjunction",
        "Assessment",
        "Handbook",
        "NPR",
        "8079.1",
        "shall",
        "must",
        "Pc",
        "1e-4",
        "km",
        "Kessler",
        "SGP4",
        "GCRS",
        "unverified_hypothetical",
        "Table",
        "Param",
        "Value",
        "Miss",
        "5.0",
        "Chapter",
        "Section",
    ):
        if w not in vocab:
            vocab[w] = len(vocab)

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tok_json_path = os.path.join(dest_dir, "tokenizer.json")
    tok.save(tok_json_path)
    with open(os.path.join(dest_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump({"model_max_length": 512}, f)
    with open(os.path.join(dest_dir, "special_tokens_map.json"), "w", encoding="utf-8") as f:
        json.dump({"cls_token": "[CLS]", "sep_token": "[SEP]"}, f)

    sha = hashlib.sha256(open(tok_json_path, "rb").read()).hexdigest()
    meta = TokenizerMetadata(
        model_id=config.KB_EMBEDDING_MODEL_ID,
        revision=config.KB_EMBEDDING_MODEL_REVISION,
        model_max_length=512,
        special_tokens_overhead=2,
        tokenizer_asset_sha256=sha,
    )
    with open(os.path.join(dest_dir, "asset_manifest.json"), "w", encoding="utf-8") as f:
        f.write(meta.model_dump_json(indent=2) + "\n")
    return dest_dir


def _setup_phase5b_env(tmp_path):
    kb_dir = tmp_path / "kb"
    raw_dir = kb_dir / "raw"
    proc_dir = kb_dir / "processed"
    tok_dir = kb_dir / "tokenizer"
    internal_dir = kb_dir / "internal"
    internal_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        os.path.join(config.KB_BASE_DIR, "internal", "kessler_technical_reference.md"),
        internal_dir / "kessler_technical_reference.md",
    )
    _provision_offline_test_tokenizer(str(tok_dir))

    sources = [
        {
            "doc_id": "nasa_pdf",
            "version_identity": "NASA-PDF-1",
            "title": "NASA Conjunction Assessment Handbook",
            "authors": ["NASA"],
            "publisher": "NASA",
            "source_url": "https://ntrs.nasa.gov/hb.pdf",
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
            "min_text_chars": 30,
        },
        {
            "doc_id": "nasa_html",
            "version_identity": "NASA-NPR-1",
            "title": "NASA NPR 8079.1",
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
            "min_text_chars": 30,
        },
        {
            "doc_id": "vallado_excluded",
            "version_identity": "VALLADO-1",
            "title": "Vallado Spacetrack Report 3",
            "authors": ["Vallado"],
            "publisher": "AIAA",
            "source_url": "https://celestrak.org/v.pdf",
            "allowed_domains": ["celestrak.org"],
            "expected_format": "pdf",
            "language": "en",
            "topic_categories": ["sgp4"],
            "source_authority": "supplementary",
            "document_type": "conference_paper",
            "usage_permissions": {
                "local_acquisition": "allowed",
                "automated_indexing": "unresolved",
                "redistribution": "restricted",
            },
            "is_internal": False,
            "identity_keywords": ["spacetrack", "sgp4"],
            "min_text_chars": 30,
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
    sources_path = kb_dir / "sources.json"
    sources_path.write_text(json.dumps({"schema_version": "1.0.0", "sources": sources}, indent=2), encoding="utf-8")
    manifest_path = kb_dir / "manifest.json"

    pdf_nasa = _make_valid_pdf(
        "NASA Conjunction Assessment Handbook: Pc threshold 1e-4, miss distance delta-v 2.5 m/s, alpha=0.05."
    )
    pdf_val = _make_valid_pdf("Revisiting Spacetrack Report #3 SGP4 propagation equations.")
    html_main = (
        "<html><head><title>NPR 8079.1</title><script>bad()</script></head><body><nav>Menu</nav>"
        "<main><h1 id='sec1'>1.1 Policy</h1><p>1.1.1 NASA missions shall screen conjunctions using NPR 8079.1.</p>"
        "<table><tr><th>Param</th><th>Value</th></tr><tr><td>Pc</td><td>1e-4</td></tr></table>"
        "<a href='chapter_1.cfm'>Chapter 1</a></main></body></html>"
    ).encode("utf-8")
    html_ch1 = (
        "<html><body><main><h2 id='ch1'>2.1 Screening</h2>"
        "<p>2.1.1 Operators shall evaluate collision avoidance maneuver options whenever predicted miss distance is below 5.0 km and probability exceeds threshold.</p>"
        "</main></body></html>"
    ).encode("utf-8")

    routes = {
        "https://ntrs.nasa.gov/hb.pdf": (200, {"content-type": "application/pdf"}, pdf_nasa),
        "https://nodis3.gsfc.nasa.gov/index.cfm": (200, {"content-type": "text/html"}, html_main),
        "https://nodis3.gsfc.nasa.gov/chapter_1.cfm": (200, {"content-type": "text/html"}, html_ch1),
        "https://celestrak.org/v.pdf": (200, {"content-type": "application/pdf"}, pdf_val),
    }
    transport = httpx.MockTransport(lambda r: httpx.Response(routes[str(r.url)][0], headers=routes[str(r.url)][1], content=routes[str(r.url)][2]))
    knowledge_base_service.acquire_corpus(
        sources_path=str(sources_path),
        kb_base_dir=str(kb_dir),
        raw_dir=str(raw_dir),
        manifest_path=str(manifest_path),
        client_factory=lambda: httpx.Client(transport=transport, follow_redirects=False),
    )
    return str(kb_dir), str(sources_path), str(manifest_path), str(proc_dir), str(tok_dir)


class TestPhase5BProcessingAndValidation:
    def test_end_to_end_processing_exclusion_determinism_and_offline_validation(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
        cfg = ChunkingConfig(preferred_tokens=80, hard_max_tokens=128, overlap_tokens=16, min_tokens=10)

        with patch("httpx.Client", side_effect=AssertionError("Network call forbidden")):
            rep1 = kb_processing_service.process_corpus(
                chunk_cfg=cfg,
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
            )
            rep2 = kb_processing_service.process_corpus(
                rebuild=True,
                chunk_cfg=cfg,
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
            )
            val_rep = kb_processing_service.validate_processed_corpus_offline(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                chunk_cfg=cfg,
            )

        assert rep1.ready_for_indexing is True
        assert rep1.processing_id == rep2.processing_id
        assert rep1.total_chunks == rep2.total_chunks
        assert val_rep.processing_id == rep1.processing_id
        assert rep1.oversized_chunks_count == 0
        assert rep1.duplicate_chunk_ids_count == 0
        assert rep1.missing_or_invalid_provenance_count == 0

        doc_ids = {d.doc_id for d in rep1.document_reports}
        assert doc_ids == {"nasa_pdf", "nasa_html", "kessler_internal_technical_reference"}
        assert "vallado_excluded" not in doc_ids

        chunks = kb_processing_service.inspect_processed_chunks(processed_dir=proc_dir, limit=200)
        assert all(ch.doc_id != "vallado_excluded" for ch in chunks)
        assert all(ch.token_count <= 128 for ch in chunks)
        assert any(ch.doc_id == "nasa_pdf" and ch.page_start == 1 for ch in chunks)
        assert any(ch.doc_id == "nasa_html" and "chapter_1" in (ch.resolved_artifact_url or "") for ch in chunks)
        assert any(ch.doc_id == "nasa_html" and ContentKind.TABLE in ch.content_kinds for ch in chunks)
        assert any(ch.doc_id == "kessler_internal_technical_reference" and "unverified_hypothetical" in ch.source_text for ch in chunks)

    def test_normalization_symbols_oversized_splitting_and_invalid_configs(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
        tokenizer = kb_tokenizer_service.load_offline_tokenizer(tok_dir)

        norm, notes = kb_extraction_service.normalize_text_conservative(
            "Conjunction\nassess-\nment: Δv = -2.5e-3 km/s, AIAA-2006-6753, μ = 398600.44 km³/s²."
        )
        assert "assessment:" in norm
        assert "AIAA-2006-6753" in norm
        assert "-2.5e-3 km/s" in norm
        assert "Δv" in norm
        assert any("HYPHEN_WRAP_REPAIRED" in n for n in notes)

        with pytest.raises(ValueError):
            kb_chunking_service.validate_chunking_config(
                ChunkingConfig(preferred_tokens=100, hard_max_tokens=80, overlap_tokens=10, min_tokens=10),
                512,
            )
        with pytest.raises(ValueError):
            kb_chunking_service.validate_chunking_config(
                ChunkingConfig(preferred_tokens=300, hard_max_tokens=600, overlap_tokens=10, min_tokens=10),
                512,
            )

        long_cfg = ChunkingConfig(preferred_tokens=40, hard_max_tokens=64, overlap_tokens=8, min_tokens=10)
        long_text = " ".join(f"tok{i % 200}" for i in range(180))
        sources = json.loads(open(sources_path, encoding="utf-8").read())["sources"]
        from app.models.knowledge_base import DocumentMetadataRecord

        manifest = knowledge_base_service.load_manifest(manifest_path)
        doc_rec = [d for d in manifest.documents if d.doc_id == "kessler_internal_technical_reference"][0]
        from app.models.knowledge_base_processing import NormalizedSourceSegment

        seg = NormalizedSourceSegment(
            segment_id="seg_long_01",
            doc_id=doc_rec.doc_id,
            artifact_path=doc_rec.relative_path,
            artifact_sha256=doc_rec.sha256,
            heading_path=("Section 1",),
            content_kind=ContentKind.PROSE,
            raw_text=long_text,
            normalized_text=long_text,
            segment_sha256=hashlib.sha256(long_text.encode("utf-8")).hexdigest(),
            quality_state=ExtractionQualityState.RELIABLE,
            sequence_index=0,
            token_count=tokenizer.count_tokens(long_text, add_special_tokens=False),
            char_count=len(long_text),
            is_indexable=True,
        )
        split_chunks = kb_chunking_service.chunk_document_segments(
            doc_rec, [seg], tokenizer, long_cfg, "cv1", "pid1"
        )
        assert len(split_chunks) >= 3
        assert all(c.token_count <= 64 for c in split_chunks)
        assert kb_chunking_service.compute_substantive_coverage([seg], split_chunks) == pytest.approx(1.0)
        seg_map = {seg.segment_id: seg}
        for c in split_chunks:
            assert kb_chunking_service.verify_chunk_provenance(c, seg_map, tokenizer, 64) == []

    def test_permission_revocation_corrupt_output_stale_id_and_locking(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
        cfg = ChunkingConfig(preferred_tokens=80, hard_max_tokens=128, overlap_tokens=16, min_tokens=10)
        kb_processing_service.process_corpus(
            chunk_cfg=cfg,
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
        )

        lock_path = os.path.join(proc_dir, ".processing.lock")
        with open(lock_path, "w", encoding="utf-8") as lf:
            lf.write("99999\n")
        with pytest.raises(kb_processing_service.ConcurrentProcessingError):
            kb_processing_service.process_corpus(
                rebuild=True,
                chunk_cfg=cfg,
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
            )
        os.remove(lock_path)

        chunks_path = os.path.join(proc_dir, "active", "chunks.jsonl")
        orig_bytes = open(chunks_path, "rb").read()
        with open(chunks_path, "wb") as f:
            f.write(b"corrupted-jsonl\n")
        with pytest.raises(kb_processing_service.ProcessingError, match="SHA-256 mismatch"):
            kb_processing_service.validate_processed_corpus_offline(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                chunk_cfg=cfg,
            )
        with open(chunks_path, "wb") as f:
            f.write(orig_bytes)

        src_payload = json.loads(open(sources_path, encoding="utf-8").read())
        src_payload["sources"][0]["usage_permissions"]["automated_indexing"] = "unresolved"
        open(sources_path, "w", encoding="utf-8").write(json.dumps(src_payload, indent=2))
        with pytest.raises(kb_processing_service.ProcessingError, match="not ready"):
            kb_processing_service.validate_processed_corpus_offline(
                sources_path=sources_path,
                kb_base_dir=kb_dir,
                manifest_path=manifest_path,
                processed_dir=proc_dir,
                tokenizer_dir=tok_dir,
                chunk_cfg=cfg,
            )

    def test_cli_exit_codes_and_inspect_filters(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
        with (
            patch.object(config, "KB_BASE_DIR", kb_dir),
            patch.object(config, "KB_SOURCES_PATH", sources_path),
            patch.object(config, "KB_MANIFEST_PATH", manifest_path),
            patch.object(config, "KB_PROCESSED_DIR", proc_dir),
            patch.object(config, "KB_TOKENIZER_DIR", tok_dir),
            patch.object(config, "KB_CHUNK_PREFERRED_TOKENS", 80),
            patch.object(config, "KB_CHUNK_HARD_MAX_TOKENS", 128),
            patch.object(config, "KB_CHUNK_OVERLAP_TOKENS", 16),
            patch.object(config, "KB_CHUNK_MIN_TOKENS", 10),
        ):
            assert kb_cli.main(["process"]) == 0
            assert kb_cli.main(["validate-processed"]) == 0
            assert kb_cli.main(["process-status"]) == 0
            assert kb_cli.main(["inspect-chunks", "--doc-id", "nasa_pdf", "--limit", "2"]) == 0
            assert kb_cli.main(["inspect-chunks", "--query", "Pc", "--eligible-only", "--limit", "2"]) == 0

    def test_blank_page_front_matter_toc_headings_and_duplicate_title_prefix(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
        manifest = knowledge_base_service.load_manifest(manifest_path)
        doc_rec = [d for d in manifest.documents if d.doc_id == "kessler_internal_technical_reference"][0]
        prefix = kb_chunking_service.build_contextual_prefix(
            doc_rec, (doc_rec.title, "1. Recorded Backend Algorithm Versions")
        )
        assert prefix.count(doc_rec.title) == 1

        from pypdf import PdfWriter

        p1 = _make_valid_pdf("National Aeronautics and Space Administration NASA-SP-20205011318")
        p2 = _make_valid_pdf("1.0 Scope\n\nThis handbook establishes conjunction assessment best practices.")
        p3 = _make_valid_pdf("THIS PAGE INTENTIONALLY LEFT BLANK")
        p4 = _make_valid_pdf("Table of Contents\n\n1.0 Scope ............ 1\n2.0 Risk ............ 5")
        p5 = _make_valid_pdf("Conjunction assessment requires screening every active payload.")

        from pypdf import PdfReader
        from io import BytesIO

        writer = PdfWriter()
        for raw_p in (p1, p2, p3, p4, p5):
            writer.append(PdfReader(BytesIO(raw_p)))
        pdf_path = tmp_path / "multi_page.pdf"
        with open(pdf_path, "wb") as f:
            writer.write(f)
        pdf_bytes = pdf_path.read_bytes()

        pdf_doc = [d for d in manifest.documents if d.doc_id == "nasa_pdf"][0]
        rel_pdf = "raw/nasa_pdf/multi_page.pdf"
        with open(os.path.join(kb_dir, rel_pdf), "wb") as f:
            f.write(pdf_bytes)
        pdf_doc_mod = pdf_doc.model_copy(
            update={
                "relative_path": rel_pdf,
                "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
            }
        )
        tok = kb_tokenizer_service.load_offline_tokenizer(tok_dir)
        segs, _, _ = kb_extraction_service.extract_pdf_document(pdf_doc_mod, kb_dir, tok)
        excluded_reasons = {s.exclusion_reason for s in segs if not s.is_indexable}
        assert "COVER_PAGE_BOILERPLATE" in excluded_reasons
        assert "INTENTIONALLY_BLANK_PAGE_NOTICE" in excluded_reasons
        assert "TABLE_OF_CONTENTS" in excluded_reasons
        idx_segs = [s for s in segs if s.is_indexable]
        assert any("best practices" in s.normalized_text for s in idx_segs)
        assert any("active payload" in s.normalized_text for s in idx_segs)
        for s in idx_segs:
            assert all("BLANK" not in h.upper() for h in s.heading_path)
            assert all("TABLE OF CONTENTS" not in h.upper() for h in s.heading_path)

    def test_pua_leading_chars_coverage_html_tables_and_quality_propagation(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir = _setup_phase5b_env(tmp_path)
        tok = kb_tokenizer_service.load_offline_tokenizer(tok_dir)
        manifest = knowledge_base_service.load_manifest(manifest_path)
        doc_rec = [d for d in manifest.documents if d.doc_id == "kessler_internal_technical_reference"][0]

        from app.models.knowledge_base_processing import NormalizedSourceSegment

        pua_text = "\uf05b \uf05d\uf07b \uf07d\n" + " ".join(f"tok{i % 200}" for i in range(120))
        seg = NormalizedSourceSegment(
            segment_id="seg_pua_01",
            doc_id=doc_rec.doc_id,
            artifact_path=doc_rec.relative_path,
            artifact_sha256=doc_rec.sha256,
            heading_path=("Section A",),
            content_kind=ContentKind.PROSE,
            raw_text=pua_text,
            normalized_text=pua_text,
            segment_sha256=hashlib.sha256(pua_text.encode("utf-8")).hexdigest(),
            quality_state=ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED,
            quality_warnings=("UNRELIABLE_EQUATION_ENCODING",),
            sequence_index=0,
            token_count=tok.count_tokens(pua_text, add_special_tokens=False),
            char_count=len(pua_text),
            is_indexable=True,
        )
        cfg = ChunkingConfig(preferred_tokens=40, hard_max_tokens=64, overlap_tokens=8, min_tokens=10)
        chunks = kb_chunking_service.chunk_document_segments(doc_rec, [seg], tok, cfg, "cv1", "pid1")
        assert kb_chunking_service.compute_substantive_coverage([seg], chunks) == pytest.approx(1.0)
        assert all(c.quality_state == ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED for c in chunks)
        assert all(c.indexing_eligible is False for c in chunks)
        for c in chunks:
            assert kb_chunking_service.verify_chunk_provenance(c, {seg.segment_id: seg}, tok, 64) == []

        html_doc = [d for d in manifest.documents if d.doc_id == "nasa_html"][0]
        sample_html = (
            "<html><body><main>"
            "<table><tr><td>NASA Procedural Requirements</td><td>NPR 8079.1 Effective Date: June 27, 2023 Expiration Date: June 27, 2028</td></tr></table>"
            "<table><tr><td>TOC</td><td>Preface</td><td>Chapter1</td></tr><tr><td>Footer</td></tr></table>"
            "<table role='presentation'><tr><td><p>Substantive prose inside a layout container is preserved cleanly.</p></td></tr></table>"
            "<table><tr><th colspan='2'>Orbital Regime</th><th>Threshold</th></tr>"
            "<tr><td>LEO</td><td>Primary</td><td>1e-4</td></tr></table>"
            "</main></body></html>"
        ).encode("utf-8")
        rel_h = "raw/nasa_html/tables_test.html"
        os.makedirs(os.path.dirname(os.path.join(kb_dir, rel_h)), exist_ok=True)
        with open(os.path.join(kb_dir, rel_h), "wb") as f:
            f.write(sample_html)
        h_segs = kb_extraction_service._extract_single_html_artifact(
            html_doc, rel_h, hashlib.sha256(sample_html).hexdigest(), "https://nodis3.gsfc.nasa.gov/t.html", kb_dir, tok, 0
        )
        nav_excl = [s for s in h_segs if not s.is_indexable]
        assert len(nav_excl) == 2
        assert all(s.exclusion_reason == "HTML_NAVIGATION_OR_BANNER_TABLE" for s in nav_excl)
        idx_h = [s for s in h_segs if s.is_indexable]
        assert any("layout container is preserved" in s.normalized_text and s.content_kind == ContentKind.PROSE for s in idx_h)
        data_tbls = [s for s in idx_h if s.content_kind == ContentKind.TABLE]
        assert len(data_tbls) == 1
        assert "Orbital Regime" in data_tbls[0].normalized_text
        assert "AMBIGUOUS_TABLE_COLUMN_ALIGNMENT" not in data_tbls[0].quality_warnings
