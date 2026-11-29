import argparse
import sys

from app.models.knowledge_base import CorpusReadinessReport
from app.models.knowledge_base_indexing import IndexManifest, IndexValidationReport
from app.models.knowledge_base_processing import ExtractionQualityState, ProcessingQualityReport
from app.models.knowledge_base_retrieval import KnowledgeRetrievalRequest, RetrievalMode
from app.services import (
    kb_embedding_service,
    kb_evaluation_service,
    kb_indexing_service,
    kb_processing_service,
    kb_reranker_service,
    kb_retrieval_service,
    kb_tokenizer_service,
    knowledge_base_service,
)


def _print_report(report: CorpusReadinessReport) -> None:
    print(f"Corpus Version       : {report.corpus_version}")
    print(f"Primary Corpus Ready : {report.primary_ready}")
    print(
        f"Counts               : total={report.total_sources}, active={report.validated_active_count}, "
        f"indexing_eligible={report.indexing_eligible_count}, unavailable={report.unavailable_count}, "
        f"awaiting_permission={report.awaiting_permission_count}, failed={report.failed_validation_count}"
    )
    if report.primary_blockers:
        print("Primary Blockers:")
        for b in report.primary_blockers:
            print(f"  - {b}")
    if report.supplementary_warnings:
        print("Supplementary Warnings:")
        for w in report.supplementary_warnings:
            print(f"  - {w}")
    print("Documents:")
    for d in report.documents:
        extra = ""
        if d.page_count is not None:
            extra += f" pages={d.page_count}"
        if d.chapter_artifacts:
            extra += f" chapters={len(d.chapter_artifacts)}"
        if d.sha256:
            extra += f" sha256={d.sha256[:12]}"
        print(
            f"  [{d.source_authority.value}] {d.doc_id} | status={d.validation_status.value} | "
            f"eligible={d.indexing_eligible}{extra}"
        )
        if d.failure_reasons:
            print(f"      reasons: {', '.join(d.failure_reasons)}")


def _print_processing_report(report: ProcessingQualityReport) -> None:
    print(f"Processing ID        : {report.processing_id}")
    print(f"Corpus Version       : {report.corpus_version}")
    print(f"Ready For Indexing   : {report.ready_for_indexing}")
    print(
        f"Totals               : docs={report.total_documents_processed}, segments={report.total_segments}, "
        f"chunks={report.total_chunks}, dup_ids={report.duplicate_chunk_ids_count}, "
        f"prov_errors={report.missing_or_invalid_provenance_count}, oversized={report.oversized_chunks_count}, "
        f"bytes={report.output_total_bytes}, time={report.processing_time_seconds:.3f}s"
    )
    if report.blockers:
        print("Blockers:")
        for b in report.blockers:
            print(f"  - {b}")
    if report.supplementary_warnings:
        print("Supplementary Warnings:")
        for w in report.supplementary_warnings:
            print(f"  - {w}")
    print("Document Quality Reports:")
    for d in report.document_reports:
        print(
            f"  [{d.source_authority.value}] {d.doc_id} ({d.format.value}) | "
            f"units={d.extracted_pages_or_artifacts}/{d.expected_pages_or_artifacts} | "
            f"cov={d.substantive_source_coverage:.3f} | chunks={d.chunk_count} "
            f"(tok min/med/mean/max={d.min_chunk_tokens}/{d.median_chunk_tokens:.1f}/{d.mean_chunk_tokens:.1f}/{d.max_chunk_tokens})"
        )
        if d.empty_or_image_only_pages:
            print(f"      empty/image_only pages: {list(d.empty_or_image_only_pages)}")
        if d.warnings:
            print(f"      warnings: {', '.join(d.warnings[:6])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.kb_cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p_acq = sub.add_parser("acquire")
    p_acq.add_argument("--doc-id", action="append", dest="doc_ids", default=None)
    p_acq.add_argument("--approve-updates", action="store_true")

    p_imp = sub.add_parser("import")
    p_imp.add_argument("--doc-id", required=True)
    p_imp.add_argument("--file", required=True)
    p_imp.add_argument("--resolved-url", default=None)
    p_imp.add_argument("--approve-updates", action="store_true")

    sub.add_parser("validate")
    sub.add_parser("status")

    sub.add_parser("provision-tokenizer")

    p_proc = sub.add_parser("process")
    p_proc.add_argument("--rebuild", action="store_true")

    sub.add_parser("validate-processed")
    sub.add_parser("process-status")

    p_insp = sub.add_parser("inspect-chunks")
    p_insp.add_argument("--doc-id", default=None)
    p_insp.add_argument("--chunk-id", default=None)
    p_insp.add_argument("--quality", default=None, choices=[q.value for q in ExtractionQualityState])
    p_insp.add_argument("--query", default=None)
    p_insp.add_argument("--eligible-only", action="store_true")
    p_insp.add_argument("--limit", type=int, default=5)

    sub.add_parser("provision-model")

    p_bidx = sub.add_parser("build-index")
    p_bidx.add_argument("--rebuild", action="store_true")
    p_bidx.add_argument("--batch-size", type=int, default=None)
    p_bidx.add_argument("--device", default=None)

    sub.add_parser("validate-index")
    sub.add_parser("index-status")

    p_srch = sub.add_parser("search-index")
    p_srch.add_argument("--query", required=True)
    p_srch.add_argument("--top-k", type=int, default=5)

    sub.add_parser("provision-reranker")
    sub.add_parser("retrieval-status")
    sub.add_parser("warm-retrieval")

    p_ret = sub.add_parser("retrieve")
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--mode", default="hybrid_reranked", choices=[m.value for m in RetrievalMode])
    p_ret.add_argument("--top-k", type=int, default=5)
    p_ret.add_argument("--doc-id", action="append", dest="doc_ids", default=None)

    p_eval = sub.add_parser("eval-retrieval")
    p_eval.add_argument("--split", default="dev", choices=["dev", "held_out", "regression"])
    p_eval.add_argument("--export", default=None)

    p_cmp = sub.add_parser("compare-configs")
    p_cmp.add_argument("--export", default=None)

    sub.add_parser("config-freeze")

    args = parser.parse_args(argv)
    try:
        if args.command == "acquire":
            report = knowledge_base_service.acquire_corpus(
                doc_ids=args.doc_ids,
                approve_updates=args.approve_updates,
            )
            _print_report(report)
            return 0 if report.primary_ready else 1
        if args.command == "import":
            report = knowledge_base_service.import_document(
                doc_id=args.doc_id,
                file_path=args.file,
                resolved_url=args.resolved_url,
                approve_updates=args.approve_updates,
            )
            _print_report(report)
            return 0 if report.primary_ready else 1
        if args.command == "validate":
            report = knowledge_base_service.validate_corpus_offline()
            _print_report(report)
            return 0 if report.primary_ready else 1
        if args.command == "status":
            report = knowledge_base_service.get_corpus_status()
            _print_report(report)
            return 0 if report.primary_ready else 1
        if args.command == "provision-tokenizer":
            meta = kb_tokenizer_service.provision_tokenizer_assets()
            print(
                f"Provisioned tokenizer: model={meta.model_id} rev={meta.revision} "
                f"max_len={meta.model_max_length} overhead={meta.special_tokens_overhead} "
                f"sha256={meta.tokenizer_asset_sha256[:12]}"
            )
            return 0
        if args.command == "process":
            rep = kb_processing_service.process_corpus(rebuild=args.rebuild)
            _print_processing_report(rep)
            return 0 if rep.ready_for_indexing else 1
        if args.command == "validate-processed":
            rep = kb_processing_service.validate_processed_corpus_offline()
            _print_processing_report(rep)
            return 0 if rep.ready_for_indexing else 1
        if args.command == "process-status":
            rep = kb_processing_service.validate_processed_corpus_offline()
            _print_processing_report(rep)
            return 0 if rep.ready_for_indexing else 1
        if args.command == "inspect-chunks":
            q_filter = ExtractionQualityState(args.quality) if args.quality else None
            chunks = kb_processing_service.inspect_processed_chunks(
                doc_id=args.doc_id,
                chunk_id=args.chunk_id,
                quality_state=q_filter,
                query=args.query,
                eligible_only=args.eligible_only,
                limit=args.limit,
            )
            for ch in chunks:
                print(
                    f"[{ch.doc_id}] chunk_id={ch.chunk_id} seq={ch.chunk_sequence} "
                    f"pages={ch.page_start}-{ch.page_end} tokens={ch.token_count} "
                    f"quality={ch.quality_state.value} eligible={ch.indexing_eligible} dup={ch.exact_duplicate_of}"
                )
                print(f"  prefix : {ch.contextual_prefix}")
                print(f"  preview: {ch.source_text[:160].replace(chr(10), ' ')}")
            return 0
        if args.command == "provision-model":
            m = kb_embedding_service.provision_embedding_model()
            print(
                f"Provisioned model: id={m.model_id} rev={m.revision} dim={m.embedding_dimension} "
                f"pooling={m.pooling_mode} max_len={m.max_seq_length} bytes={m.total_bytes} "
                f"tok_sha={m.tokenizer_asset_sha256[:12]}"
            )
            return 0
        if args.command == "build-index":
            im: IndexManifest = kb_indexing_service.build_vector_index(
                rebuild=args.rebuild,
                batch_size=args.batch_size,
                device=args.device,
            )
            st = im.build_stats
            print(
                f"Index ID             : {im.index_id}\n"
                f"Generation           : {im.active_generation}\n"
                f"Ready For Retrieval  : {im.ready_for_retrieval}\n"
                f"Counts               : eligible={st.eligible_chunks}, excluded={st.excluded_chunks}, "
                f"new={st.newly_generated_embeddings}, reused={st.reused_embeddings}, indexed={st.indexed_records}\n"
                f"Timings (s)          : load={st.model_load_seconds:.3f}, embed={st.embedding_seconds:.3f}, "
                f"write={st.index_write_seconds:.3f}, total={st.total_build_seconds:.3f}, rate={st.embeddings_per_second:.1f}/s\n"
                f"Sizes / RSS          : model_mb={st.model_size_bytes/(1024*1024):.2f}, "
                f"index_mb={st.index_size_bytes/(1024*1024):.2f}, peak_rss_mb={st.peak_rss_mb:.2f}\n"
                f"Per-Doc Counts       : {im.per_doc_counts}"
            )
            return 0 if im.ready_for_retrieval else 1
        if args.command == "validate-index":
            vr: IndexValidationReport = kb_indexing_service.validate_index_offline()
            print(
                f"Index ID             : {vr.index_id}\n"
                f"Valid                : {vr.valid}\n"
                f"Counts               : expected={vr.expected_count}, actual={vr.actual_count}, "
                f"missing={vr.missing_ids_count}, unexpected={vr.unexpected_ids_count}, "
                f"meta_err={vr.metadata_mismatch_count}, vec_err={vr.vector_error_count}\n"
                f"Query Latency (ms)   : cold={vr.cold_query_ms}, warm={vr.warm_query_ms}"
            )
            if vr.blockers:
                print("Blockers:")
                for b in vr.blockers:
                    print(f"  - {b}")
            return 0 if vr.valid else 1
        if args.command == "index-status":
            im = kb_indexing_service.get_index_manifest()
            vr = kb_indexing_service.validate_index_offline()
            print(
                f"Index ID             : {im.index_id}\n"
                f"Corpus / Processing  : {im.corpus_version} / {im.processing_id}\n"
                f"Valid / Ready        : {vr.valid} / {im.ready_for_retrieval}\n"
                f"Expected / Actual    : {vr.expected_count} / {vr.actual_count}\n"
                f"Per-Doc Counts       : {im.per_doc_counts}"
            )
            return 0 if vr.valid else 1
        if args.command == "search-index":
            sr = kb_indexing_service.diagnostic_search(args.query, top_k=args.top_k)
            print(
                f"Index={sr.index_id} | QueryTokens={sr.query_token_count} | Latency={sr.query_latency_ms:.2f}ms"
            )
            for idx_m, m in enumerate(sr.matches, start=1):
                print(
                    f"  {idx_m}. [{m.doc_id}] chunk={m.chunk_id} pages={m.page_start}-{m.page_end} "
                    f"dist={m.cosine_distance:.4f} sim={m.cosine_similarity:.4f} | {m.source_text_preview[:140]}"
                )
            return 0
        if args.command == "provision-reranker":
            rm = kb_reranker_service.provision_reranker_model()
            print(
                f"Provisioned reranker: id={rm.model_id} rev={rm.revision} arch={rm.architecture} "
                f"max_len={rm.max_seq_length} bytes={rm.total_bytes} tok_sha={rm.tokenizer_asset_sha256[:12]}"
            )
            return 0
        if args.command == "retrieval-status":
            st = kb_retrieval_service.get_retrieval_status()
            print(
                f"State={st.state} | Index={st.index_id} | Corpus={st.corpus_version} | "
                f"EmbProv={st.embedding_model_provisioned} | RerankProv={st.reranker_model_provisioned} | "
                f"Loaded={st.models_loaded} | Eligible={st.eligible_chunks_count} | Warnings={st.warnings}"
            )
            return 0 if st.state in ("ready", "degraded", "provisioned") else 1
        if args.command == "warm-retrieval":
            snap = kb_retrieval_service._get_or_load_snapshot()
            try:
                kb_retrieval_service._get_engines(RetrievalMode.HYBRID_RERANKED)
            finally:
                kb_retrieval_service._release_snapshot(snap)
            print(f"Warmed retrieval snapshot index={snap.index_id} chunks={len(snap.chunks_by_id)}")
            return 0
        if args.command == "retrieve":
            req = KnowledgeRetrievalRequest(
                query=args.query,
                top_k=args.top_k,
                doc_ids=tuple(args.doc_ids) if args.doc_ids else None,
                mode=RetrievalMode(args.mode),
                include_diagnostics=True,
            )
            res = kb_retrieval_service.retrieve_evidence(req)
            print(
                f"Mode={res.actual_retrieval_mode.value} | Sufficiency={res.sufficiency_state.value} | "
                f"Degraded={res.degraded} | Items={len(res.evidence_items)} | TotalMs={res.timings_ms.get('total_ms', 0.0):.1f}"
            )
            for it in res.evidence_items:
                c = it.citation
                print(
                    f"  {it.rank}. [{c.doc_id}] chunk={c.chunk_id} pages={c.page_start}-{c.page_end} "
                    f"score={it.final_score:.4f} rrf={it.rrf_score} rr={it.reranker_raw_score}"
                )
                print(f"     text: {c.supporting_text[:140].replace(chr(10), ' ')}")
            return 0
        if args.command == "eval-retrieval":
            rep = kb_evaluation_service.evaluate_retrieval_methods(
                split=args.split,
                export_path=args.export,
            )
            print(
                f"Eval Split={rep['split']} | DatasetSHA={rep['dataset_sha256']} | Index={rep['index_id']}"
            )
            for m_name, m_vals in rep["methods"].items():
                print(
                    f"  {m_name}: nDCG@5={m_vals['ndcg_at_5']:.4f} MRR@10={m_vals['mrr_at_10']:.4f} "
                    f"R@5={m_vals['recall_at_5']:.4f} Hit@5={m_vals['hit_rate_at_5']:.4f} "
                    f"AbstP={m_vals['abstention_precision']:.2f} AbstR={m_vals['abstention_recall']:.2f} "
                    f"MedMs={m_vals['median_latency_ms']:.1f}"
                )
            return 0
        if args.command == "compare-configs":
            rep = kb_evaluation_service.compare_dev_configurations(export_path=args.export)
            print(
                f"Config Comparison Split={rep['split']} | DatasetSHA={rep['dataset_sha256']} | Index={rep['index_id']}"
            )
            for cfg in rep["configurations"]:
                print(
                    f"  {cfg['name']}: topN={cfg['rerank_top_n']} w=({cfg['rerank_weight']},{cfg['rrf_weight']}) "
                    f"nDCG@5={cfg['ndcg_at_5']:.4f} MRR@10={cfg['mrr_at_10']:.4f} "
                    f"R@5={cfg['recall_at_5']:.4f} Hit@5={cfg['hit_rate_at_5']:.4f} "
                    f"AbstP={cfg['abstention_precision']:.2f} AbstR={cfg['abstention_recall']:.2f}"
                )
            return 0
        if args.command == "config-freeze":
            from app import config
            from app.services import kb_lexical_service
            snap = kb_retrieval_service._get_or_load_snapshot()
            try:
                res_sample = kb_retrieval_service.retrieve_evidence(
                    KnowledgeRetrievalRequest(query="probability of collision", top_k=1, mode=RetrievalMode.HYBRID_RRF)
                )
                print(
                    f"AlgorithmVersion={kb_retrieval_service.RETRIEVAL_ALGORITHM_VERSION} | "
                    f"TerminologyVersion={kb_lexical_service.TERMINOLOGY_VERSION} | "
                    f"RankingConfigID={res_sample.ranking_config_id} | "
                    f"Corpus={snap.corpus_version} | Processing={snap.processing_id} | Index={snap.index_id} | "
                    f"RerankTopN={config.KB_RERANKER_TOP_N} | Weights=({config.KB_RERANKER_FUSION_WEIGHT},{config.KB_RRF_FUSION_WEIGHT}) | "
                    f"SuffThresholds=({config.KB_SUFFICIENCY_MIN_RERANK_SCORE},{config.KB_SUFFICIENCY_LIMITED_RERANK_SCORE})"
                )
            finally:
                kb_retrieval_service._release_snapshot(snap)
            return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
