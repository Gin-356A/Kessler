import json
import os
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config, kb_cli
from app.main import app
from app.models.knowledge_base import SourceAuthority
from app.models.knowledge_base_retrieval import (
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    ProvisionedRerankerManifest,
    QueryIntent,
    RetrievalMode,
)
from app.services import (
    collision_service,
    kb_embedding_service,
    kb_evaluation_service,
    kb_indexing_service,
    kb_lexical_service,
    kb_reranker_service,
    kb_retrieval_service,
    kb_tokenizer_service,
    satellite_service,
    secondary_screening_service,
)
from tests.test_knowledge_base_indexing import _setup_phase5c_env


class _FakeRerankerTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


class _FakeRerankerEngine:
    def __init__(self, fail: bool = False) -> None:
        self._fail = fail
        self.manifest = ProvisionedRerankerManifest(
            model_id="BAAI/bge-reranker-base",
            revision="2cfc18c9415c912f9d8155881c133215df768a70",
            architecture="XLMRobertaForSequenceClassification",
            max_seq_length=512,
            tokenizer_asset_sha256="fake-tok-sha",
            total_bytes=1024,
            provisioned_at_utc=datetime.now(timezone.utc),
        )

    def score_pairs(self, query, passages):
        if self._fail:
            raise RuntimeError("Reranker inference failed")
        q_toks = set(kb_lexical_service.tokenize_scientific(query))
        out = []
        for p in passages:
            p_toks = set(kb_lexical_service.tokenize_scientific(p))
            overlap = len(q_toks.intersection(p_toks))
            sc = float(overlap) - 1.5 if overlap > 0 else -6.0
            if "unverified_hypothetical" in p and "maneuver" in query.lower():
                sc += 2.0
            out.append((sc, 1))
        return out


@pytest.fixture(autouse=True)
def _patch_chunk_cfg_for_retrieval_tests():
    with (
        patch.object(config, "KB_CHUNK_HARD_MAX_TOKENS", 128),
        patch.object(config, "KB_CHUNK_PREFERRED_TOKENS", 80),
        patch.object(config, "KB_CHUNK_OVERLAP_TOKENS", 16),
        patch.object(config, "KB_CHUNK_MIN_TOKENS", 10),
    ):
        yield


class TestPhase5DRetrievalAndEvaluation:
    def test_scientific_query_processing_and_bm25_math(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)
        tok = kb_tokenizer_service.load_offline_tokenizer(tok_dir)

        with pytest.raises(kb_lexical_service.QueryValidationError, match="empty"):
            kb_lexical_service.process_scientific_query("   ", tok)
        with pytest.raises(kb_lexical_service.QueryValidationError, match="control"):
            kb_lexical_service.process_scientific_query("hello\x00world", tok)
        with pytest.raises(kb_lexical_service.QueryValidationError, match="token limit"):
            kb_lexical_service.process_scientific_query(" ".join(["Kessler"] * 300), tok)

        pq_pc = kb_lexical_service.process_scientific_query("Pc threshold 1e-4 for conjunction", tok)
        assert "probability of collision" in pq_pc.expanded_terms
        assert "1e-4" in pq_pc.lexical_terms

        pq_ambig = kb_lexical_service.process_scientific_query("California CA tax rate", tok)
        assert "conjunction assessment" not in pq_ambig.expanded_terms

        pq_mixed = kb_lexical_service.process_scientific_query(
            "Compare NASA NPR 8079.1 screening with Kessler deterministic risk score", tok
        )
        assert pq_mixed.intent == QueryIntent.MIXED

        kb_indexing_service.build_vector_index(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            engine_override=engine,
        )
        kb_retrieval_service.clear_retrieval_state()
        snap = kb_retrieval_service._get_or_load_snapshot(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
        )
        try:
            assert snap.bm25_index.search(["nonexistent_term_xyz"], top_k=5) == []
            res_filtered = snap.bm25_index.search(
                ["1e-4"], top_k=5, doc_ids={"nasa_pdf"}
            )
            assert all(ch.doc_id == "nasa_pdf" for ch, _ in res_filtered)
        finally:
            kb_retrieval_service._release_snapshot(snap)
            kb_retrieval_service.clear_retrieval_state()

    def test_hybrid_rrf_reranker_fallback_citations_cache_and_abstention(self, tmp_path):
        kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)
        kb_indexing_service.build_vector_index(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            engine_override=engine,
        )
        kb_retrieval_service.clear_retrieval_state()
        fake_rr = _FakeRerankerEngine()

        req = KnowledgeRetrievalRequest(
            query="Pc threshold 1e-4",
            top_k=3,
            mode=RetrievalMode.HYBRID_RERANKED,
            include_diagnostics=True,
        )
        res1 = kb_retrieval_service.retrieve_evidence(
            req,
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            emb_override=engine,
            rerank_override=fake_rr,
        )
        assert res1.actual_retrieval_mode == RetrievalMode.HYBRID_RERANKED
        with patch.dict(os.environ, {"KESSLER_LOW_MEMORY_RAG": "1"}), patch(
            "app.services.compute_metrics.memory", return_value=(8192, 1000)
        ):
            fallback = kb_retrieval_service.retrieve_evidence(
                req, sources_path=sources_path, kb_base_dir=kb_dir, manifest_path=manifest_path,
                processed_dir=proc_dir, tokenizer_dir=tok_dir, model_base_dir=model_dir,
                chroma_dir=chroma_dir,
            )
            assert fallback.actual_retrieval_mode == RetrievalMode.LEXICAL_ONLY
            assert fallback.degraded and "LOW_MEMORY_LEXICAL_FALLBACK" in fallback.warnings
            assert fallback.evidence_items
        assert len(res1.evidence_items) >= 1
        assert res1.served_from_cache is False
        for it in res1.evidence_items:
            assert it.citation.doc_id != "vallado_excluded"
            assert len(it.citation.supporting_text) > 0

        res_cached = kb_retrieval_service.retrieve_evidence(
            req,
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            emb_override=engine,
            rerank_override=fake_rr,
        )
        assert res_cached.served_from_cache is True

        req_ood = KnowledgeRetrievalRequest(
            query="sourdough bread baking recipe",
            top_k=3,
            mode=RetrievalMode.HYBRID_RERANKED,
        )
        res_ood = kb_retrieval_service.retrieve_evidence(
            req_ood,
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            emb_override=engine,
            rerank_override=fake_rr,
        )
        assert res_ood.sufficiency_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE
        assert res_ood.evidence_items == ()

        kb_retrieval_service.clear_retrieval_state()
        res_fb = kb_retrieval_service.retrieve_evidence(
            KnowledgeRetrievalRequest(query="miss distance 5.0 km", top_k=3, mode=RetrievalMode.HYBRID_RERANKED),
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            emb_override=engine,
            rerank_override=_FakeRerankerEngine(fail=True),
            allow_rerank_fallback=True,
        )
        assert res_fb.degraded is True
        assert res_fb.actual_retrieval_mode == RetrievalMode.HYBRID_RRF

        kb_retrieval_service.clear_retrieval_state()

    def test_evaluation_metrics_dataset_splits_and_fastapi_endpoints(self, tmp_path):
        m = kb_evaluation_service.compute_ranking_metrics(
            ["c1", "c2", "c3", "c4", "c5"],
            {"c1": 3, "c3": 2, "c9": 3},
            binary_threshold=2,
        )
        assert m["recall_at_5"] == pytest.approx(2.0 / 3.0)
        assert m["mrr_at_10"] == pytest.approx(1.0)
        assert 0.0 < m["ndcg_at_5"] <= 1.0

        ds, ds_sha = kb_evaluation_service.load_evaluation_dataset()
        dev_qs = [q for q in ds["queries"] if q["split"] == "dev"]
        held_qs = [q for q in ds["queries"] if q["split"] == "held_out"]
        assert len(dev_qs) + len(held_qs) >= 60
        assert len(held_qs) >= 20
        assert any(not q["answerable"] for q in dev_qs)
        assert any(not q["answerable"] for q in held_qs)

        kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)
        kb_indexing_service.build_vector_index(
            sources_path=sources_path,
            kb_base_dir=kb_dir,
            manifest_path=manifest_path,
            processed_dir=proc_dir,
            tokenizer_dir=tok_dir,
            model_base_dir=model_dir,
            chroma_dir=chroma_dir,
            engine_override=engine,
        )
        kb_retrieval_service.clear_retrieval_state()
        fake_rr = _FakeRerankerEngine()

        with (
            patch.object(config, "KB_BASE_DIR", kb_dir),
            patch.object(config, "KB_SOURCES_PATH", sources_path),
            patch.object(config, "KB_MANIFEST_PATH", manifest_path),
            patch.object(config, "KB_PROCESSED_DIR", proc_dir),
            patch.object(config, "KB_TOKENIZER_DIR", tok_dir),
            patch.object(config, "KB_EMBEDDING_MODEL_DIR", model_dir),
            patch.object(config, "KB_CHROMA_DIR", chroma_dir),
            patch.object(kb_embedding_service, "load_offline_embedding_engine", return_value=engine),
            patch.object(kb_reranker_service, "load_offline_reranker", return_value=fake_rr),
        ):
            try:
                with TestClient(app) as client:
                    r_st = client.get("/api/knowledge/status")
                    assert r_st.status_code == 200
                    assert r_st.json()["state"] in ("ready", "degraded")

                    r_ok = client.post(
                        "/api/knowledge/retrieve",
                        json={"query": "Pc threshold 1e-4", "top_k": 3, "mode": "hybrid_reranked"},
                    )
                    assert r_ok.status_code == 200
                    body = r_ok.json()
                    assert body["evidence_contract_version"] == "1.0.0"
                    assert body["actual_retrieval_mode"] == "hybrid_reranked"

                    r_422 = client.post("/api/knowledge/retrieve", json={"query": "   ", "top_k": 3})
                    assert r_422.status_code == 422

                    assert kb_cli.main(["retrieval-status"]) == 0
                    assert kb_cli.main(["retrieve", "--query", "Kessler risk score", "--top-k", "2"]) == 0
            finally:
                collision_service.ensure_collision_executor()
                secondary_screening_service.ensure_secondary_screening_ready()
        kb_retrieval_service.clear_retrieval_state()


def test_phase5d_concept_discrimination_and_stability(tmp_path):
    kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)
    kb_indexing_service.build_vector_index(
        sources_path=sources_path,
        kb_base_dir=kb_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tok_dir,
        model_base_dir=model_dir,
        chroma_dir=chroma_dir,
        engine_override=engine,
    )
    tok = kb_tokenizer_service.load_offline_tokenizer(tok_dir)

    pq_pc = kb_lexical_service.process_scientific_query("What probability of collision threshold triggers CAM?", tok)
    assert "pc_collision_risk" in pq_pc.concept_tags
    assert "pc_threshold" in pq_pc.concept_tags
    assert "fragmentation_probability" in pq_pc.negative_concepts

    pq_hyp = kb_lexical_service.process_scientific_query("Hypothetical maneuver limitations", tok)
    assert pq_hyp.intent == QueryIntent.KESSLER_IMPLEMENTATION
    assert "UNVERIFIED_HYPOTHETICAL" in pq_hyp.expanded_terms

    class _ConstantReranker:
        manifest = ProvisionedRerankerManifest(
            model_id="BAAI/bge-reranker-base",
            revision="2cfc18c9415c912f9d8155881c133215df768a70",
            architecture="XLMRobertaForSequenceClassification",
            max_seq_length=512,
            asset_hashes=(),
            tokenizer_asset_sha256="abc",
            total_bytes=1,
            provisioned_at_utc="2026-11-29T00:00:00Z",
        )

        def score_pairs(self, query: str, passages):
            out = []
            for p in passages:
                if "trackable fragments" in p.lower():
                    out.append((3.0, 1))
                elif "1e-04" in p.lower() or "1e-4" in p.lower():
                    out.append((2.0, 1))
                else:
                    out.append((-0.8, 1))
            return out

    kb_retrieval_service.clear_retrieval_state()
    r1 = kb_retrieval_service.retrieve_evidence(
        KnowledgeRetrievalRequest(query="Probability of collision threshold 1e-4", top_k=3, mode=RetrievalMode.HYBRID_RERANKED),
        sources_path=sources_path,
        kb_base_dir=kb_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tok_dir,
        model_base_dir=model_dir,
        chroma_dir=chroma_dir,
        emb_override=engine,
        rerank_override=_ConstantReranker(),
        rerank_top_n=3,
    )
    r2 = kb_retrieval_service.retrieve_evidence(
        KnowledgeRetrievalRequest(query="Probability of collision threshold 1e-4", top_k=3, mode=RetrievalMode.HYBRID_RERANKED),
        sources_path=sources_path,
        kb_base_dir=kb_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tok_dir,
        model_base_dir=model_dir,
        chroma_dir=chroma_dir,
        emb_override=engine,
        rerank_override=_ConstantReranker(),
        rerank_top_n=5,
    )
    assert r1.evidence_items and r2.evidence_items
    assert r1.evidence_items[0].final_score == pytest.approx(r2.evidence_items[0].final_score, abs=1e-9)

    r_out = kb_retrieval_service.retrieve_evidence(
        KnowledgeRetrievalRequest(query="Explain Vallado Spacetrack Report #3 Fortran implementation.", top_k=3),
        sources_path=sources_path,
        kb_base_dir=kb_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tok_dir,
        model_base_dir=model_dir,
        chroma_dir=chroma_dir,
        emb_override=engine,
        rerank_override=_ConstantReranker(),
    )
    assert r_out.sufficiency_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE
    assert r_out.evidence_items == ()
    kb_retrieval_service.clear_retrieval_state()


def test_phase5d_five_ablations_and_config_comparison(tmp_path):
    kb_dir, sources_path, manifest_path, proc_dir, tok_dir, model_dir, chroma_dir, engine, _ = _setup_phase5c_env(tmp_path)
    kb_indexing_service.build_vector_index(
        sources_path=sources_path,
        kb_base_dir=kb_dir,
        manifest_path=manifest_path,
        processed_dir=proc_dir,
        tokenizer_dir=tok_dir,
        model_base_dir=model_dir,
        chroma_dir=chroma_dir,
        engine_override=engine,
    )
    ds_path = tmp_path / "mini_eval.json"
    ds_payload = {
        "dataset_version": "1.0.0",
        "judgment_provenance": "test",
        "queries": [
            {
                "id": "q1",
                "split": "dev",
                "topic": "pc_thresholds",
                "query": "Probability of collision threshold 1e-4",
                "answerable": True,
                "expected_doc_ids": ["nasa_npr_8079_1"],
                "grade_3_terms": ["1e-04"],
                "grade_2_terms": ["mitigation"],
            },
            {
                "id": "q2",
                "split": "dev",
                "topic": "unanswerable",
                "query": "What are the ESA ESSB-ST-U-007 post-mission disposal lifetime limits?",
                "answerable": False,
                "expected_doc_ids": [],
                "grade_3_terms": [],
                "grade_2_terms": [],
            },
        ],
    }
    ds_path.write_text(json.dumps(ds_payload), encoding="utf-8")

    kb_retrieval_service.clear_retrieval_state()
    fake_rr = _FakeRerankerEngine()
    with (
        patch.object(config, "KB_BASE_DIR", kb_dir),
        patch.object(config, "KB_SOURCES_PATH", sources_path),
        patch.object(config, "KB_MANIFEST_PATH", manifest_path),
        patch.object(config, "KB_PROCESSED_DIR", proc_dir),
        patch.object(config, "KB_TOKENIZER_DIR", tok_dir),
        patch.object(config, "KB_EMBEDDING_MODEL_DIR", model_dir),
        patch.object(config, "KB_CHROMA_DIR", chroma_dir),
        patch.object(kb_embedding_service, "load_offline_embedding_engine", return_value=engine),
        patch.object(kb_reranker_service, "load_offline_reranker", return_value=fake_rr),
    ):
        rep = kb_evaluation_service.evaluate_retrieval_methods(
            split="dev",
            dataset_path=str(ds_path),
            emb_override=engine,
            rerank_override=fake_rr,
        )
        assert set(rep["methods"].keys()) == {
            "A_semantic_only",
            "B_bm25_only",
            "C_hybrid_rrf",
            "D_hybrid_reranked_raw",
            "E_final_source_aware_dedup",
        }
        e_met = rep["methods"]["E_final_source_aware_dedup"]
        assert "abstention_confusion_matrix" in e_met
        assert "candidate_stage_recall" in e_met
        assert e_met["abstention_precision"] == pytest.approx(1.0)
        assert e_met["abstention_recall"] == pytest.approx(1.0)

        cmp_rep = kb_evaluation_service.compare_dev_configurations(
            dataset_path=str(ds_path),
            emb_override=engine,
            rerank_override=fake_rr,
        )
        assert cmp_rep["intermediate_score_reuse"] is True
        assert len(cmp_rep["configurations"]) == 3
    kb_retrieval_service.clear_retrieval_state()


def test_phase5d_lifespan_shutdown_and_collision_executor_reinit(tmp_path):
    from app.models.collision import ScreeningMode
    from app.models.satellite import DataFreshness, DataSourceStatus, SatelliteCategory, SatelliteRecord
    from app.services.collision_service import ScreeningOverloadError

    ex1 = collision_service.ensure_collision_executor()
    ex2 = collision_service.ensure_collision_executor()
    assert ex1 is ex2
    assert not collision_service._shutdown_flag.is_set()

    now = datetime.now(timezone.utc)
    rec1 = SatelliteRecord(
        object_name="SAT-A",
        norad_cat_id=99001,
        category=SatelliteCategory.STARLINK,
        source_category="starlink",
        epoch="2026-11-29T00:00:00Z",
        mean_motion=15.0,
        eccentricity=0.001,
        inclination=53.0,
        ra_of_asc_node=0.0,
        arg_of_pericenter=0.0,
        mean_anomaly=0.0,
        bstar=0.0,
        raw_omm={"OBJECT_NAME": "SAT-A", "NORAD_CAT_ID": 99001},
        retrieved_at=now,
        freshness=DataFreshness.FRESH,
    )
    rec2 = rec1.model_copy(update={"object_name": "SAT-B", "norad_cat_id": 99002, "raw_omm": {"OBJECT_NAME": "SAT-B", "NORAD_CAT_ID": 99002}})

    def _dummy_eval(obj_idx, sample_times):
        n_t = len(sample_times)
        p = np.zeros((n_t, 3), dtype=np.float64)
        v = np.zeros((n_t, 3), dtype=np.float64)
        p[:, 0] = 7000.0 + (obj_idx * 50.0)
        v[:, 1] = 7.5
        m = np.ones(n_t, dtype=bool)
        return p, v, m

    snap_payload = (
        {SatelliteCategory.ISS: [rec1], SatelliteCategory.DEBRIS: [rec2]},
        {},
        {SatelliteCategory.ISS: DataSourceStatus.PERSISTED, SatelliteCategory.DEBRIS: DataSourceStatus.PERSISTED},
        True,
    )

    with (
        patch.object(satellite_service, "KESSLER_CACHE_DB_PATH", str(tmp_path / "lifecycle_test.db")),
        patch.object(satellite_service, "capture_dataset_snapshot", return_value=snap_payload),
    ):
        satellite_service.reset_cache()
        collision_service.clear_collision_cache()
        try:
            collision_service.shutdown_collision_executor()
            assert collision_service._shutdown_flag.is_set()
            assert collision_service._executor is None
            with pytest.raises(ScreeningOverloadError, match="shutting down"):
                collision_service.screen_collisions(
                    mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                    horizon_hours=0.1,
                    step_seconds=60,
                    threshold_km=1.0,
                    evaluator=_dummy_eval,
                )

            ex3 = collision_service.ensure_collision_executor()
            assert ex3 is not None
            assert ex3 is not ex1
            assert not getattr(ex3, "_shutdown", False)
            assert not collision_service._shutdown_flag.is_set()
            assert collision_service.ensure_collision_executor() is ex3

            scr1 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                horizon_hours=0.1,
                step_seconds=60,
                threshold_km=1.0,
                evaluator=_dummy_eval,
            )
            assert scr1.summary.eligible_pairs == 1
            assert scr1.summary.fully_screened_pairs == 1
            assert scr1.events == []

            with TestClient(app) as client:
                r = client.get("/api/knowledge/status")
                assert r.status_code == 200
            assert collision_service._shutdown_flag.is_set()
            collision_service.ensure_collision_executor()
            secondary_screening_service.ensure_secondary_screening_ready()

            scr2 = collision_service.screen_collisions(
                mode=ScreeningMode.SATELLITES_VS_DEBRIS,
                horizon_hours=0.1,
                step_seconds=60,
                threshold_km=1.0,
                evaluator=_dummy_eval,
            )
            assert scr2.summary.eligible_pairs == 1
            assert scr2.summary.fully_screened_pairs == 1
        finally:
            collision_service.clear_collision_cache()
            collision_service.ensure_collision_executor()
            secondary_screening_service.ensure_secondary_screening_ready()
            satellite_service.reset_cache()
