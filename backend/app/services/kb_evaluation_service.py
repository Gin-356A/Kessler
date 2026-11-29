import hashlib
import json
import math
import os
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app import config
from app.models.knowledge_base_processing import ProcessedChunkRecord
from app.models.knowledge_base_retrieval import (
    EvidenceSufficiencyState,
    KnowledgeRetrievalRequest,
    RetrievalMode,
)
from app.services import kb_embedding_service, kb_indexing_service, kb_reranker_service, kb_retrieval_service


def load_evaluation_dataset(dataset_path: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    path = dataset_path or config.KB_EVAL_DATASET_PATH
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    return json.loads(raw.decode("utf-8")), sha


def _judge_chunk_relevance(
    query_spec: Dict[str, Any],
    chunk: ProcessedChunkRecord,
) -> int:
    if not query_spec.get("answerable", True):
        return 0
    exp_docs = set(query_spec.get("expected_doc_ids") or ())
    if exp_docs and chunk.doc_id not in exp_docs:
        return 0
    low = chunk.source_text.lower()
    g3 = [t.lower() for t in (query_spec.get("grade_3_terms") or ())]
    g2 = [t.lower() for t in (query_spec.get("grade_2_terms") or ())]
    if g3 and all(t in low for t in g3):
        return 3
    if g2 and all(t in low for t in g2):
        return 2
    if g2 and any(t in low for t in g2):
        return 1
    return 0


def compute_ranking_metrics(
    ranked_chunk_ids: Sequence[str],
    grades_by_id: Dict[str, int],
    binary_threshold: int = 2,
) -> Dict[str, float]:
    relevant_set = {cid for cid, g in grades_by_id.items() if g >= binary_threshold}
    n_rel = len(relevant_set)

    top5 = list(ranked_chunk_ids[:5])
    top10 = list(ranked_chunk_ids[:10])

    rel_in_5 = sum(1 for cid in top5 if cid in relevant_set)
    rel_in_10 = sum(1 for cid in top10 if cid in relevant_set)

    recall_5 = (rel_in_5 / n_rel) if n_rel > 0 else 0.0
    recall_10 = (rel_in_10 / n_rel) if n_rel > 0 else 0.0
    prec_5 = (rel_in_5 / 5.0) if top5 else 0.0
    hit_5 = 1.0 if rel_in_5 > 0 else 0.0

    mrr_10 = 0.0
    for idx, cid in enumerate(top10, start=1):
        if cid in relevant_set:
            mrr_10 = 1.0 / idx
            break

    def _ndcg(k: int) -> float:
        sub = list(ranked_chunk_ids[:k])
        dcg = sum((2 ** grades_by_id.get(cid, 0) - 1) / math.log2(i + 1) for i, cid in enumerate(sub, start=1))
        ideal_grades = sorted((g for g in grades_by_id.values() if g > 0), reverse=True)[:k]
        idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal_grades, start=1))
        return (dcg / idcg) if idcg > 0.0 else 0.0

    return {
        "recall_at_5": recall_5,
        "recall_at_10": recall_10,
        "precision_at_5": prec_5,
        "mrr_at_10": mrr_10,
        "ndcg_at_5": _ndcg(5),
        "ndcg_at_10": _ndcg(10),
        "hit_at_5": hit_5,
    }


def _stage_recall(candidate_ids: Sequence[str], relevant_set: set[str]) -> float:
    if not relevant_set:
        return 0.0
    hits = sum(1 for cid in set(candidate_ids) if cid in relevant_set)
    return hits / len(relevant_set)


def evaluate_retrieval_methods(
    split: str = "dev",
    dataset_path: Optional[str] = None,
    export_path: Optional[str] = None,
    emb_override: Optional[kb_embedding_service.LocalEmbeddingEngine] = None,
    rerank_override: Optional[kb_reranker_service.LocalRerankerEngine] = None,
    include_per_query: bool = True,
) -> Dict[str, Any]:
    dataset, ds_sha = load_evaluation_dataset(dataset_path)
    queries = [q for q in dataset.get("queries", []) if q.get("split") == split]
    if not queries:
        raise ValueError(f"No evaluation queries found for split {split!r}.")

    snap = kb_retrieval_service._get_or_load_snapshot()
    try:
        chunks = list(snap.chunks_by_id.values())
    finally:
        kb_retrieval_service._release_snapshot(snap)

    judgments_by_qid: Dict[str, Dict[str, int]] = {}
    for q in queries:
        qid = q["id"]
        gmap: Dict[str, int] = {}
        for ch in chunks:
            g = _judge_chunk_relevance(q, ch)
            if g > 0:
                gmap[ch.chunk_id] = g
        judgments_by_qid[qid] = gmap

    methods = [
        ("A_semantic_only", RetrievalMode.SEMANTIC_ONLY, False, False),
        ("B_bm25_only", RetrievalMode.LEXICAL_ONLY, False, False),
        ("C_hybrid_rrf", RetrievalMode.HYBRID_RRF, False, False),
        ("D_hybrid_reranked_raw", RetrievalMode.HYBRID_RERANKED, False, False),
        ("E_final_source_aware_dedup", RetrievalMode.HYBRID_RERANKED, True, True),
    ]

    method_reports: Dict[str, Any] = {}
    final_per_query: List[Dict[str, Any]] = []
    for m_name, m_mode, use_adj, use_dedup in methods:
        kb_retrieval_service.clear_retrieval_state()
        ans_metrics: List[Dict[str, float]] = []
        stage_diags: List[Dict[str, float]] = []
        latencies: List[float] = []
        abstain_tp = 0
        abstain_fp = 0
        abstain_fn = 0
        abstain_tn = 0
        unans_total = 0
        unans_false_support = 0
        ans_suff: Dict[str, int] = defaultdict(int)
        unans_suff: Dict[str, int] = defaultdict(int)
        cit_total = 0
        cit_valid = 0
        dup_total = 0
        per_topic: Dict[str, List[float]] = defaultdict(list)

        for q in queries:
            req = KnowledgeRetrievalRequest(
                query=q["query"],
                top_k=5,
                mode=m_mode,
                include_diagnostics=True,
            )
            diag_out: Dict[str, Any] = {}
            res = kb_retrieval_service.retrieve_evidence(
                req,
                emb_override=emb_override,
                rerank_override=rerank_override,
                allow_rerank_fallback=False,
                apply_source_and_concept_adjustments=use_adj,
                apply_overlap_dedup=use_dedup,
                diagnostics_out=diag_out,
            )
            latencies.append(res.timings_ms.get("total_ms", 0.0))
            cids = [it.chunk_id for it in res.evidence_items]
            hashes = [it.citation.chunk_content_hash for it in res.evidence_items]
            dup_total += len(hashes) - len(set(hashes))
            cit_total += len(res.evidence_items)
            cit_valid += len(res.evidence_items)

            if q.get("answerable", True):
                ans_suff[res.sufficiency_state.value] += 1
                met = compute_ranking_metrics(cids, judgments_by_qid[q["id"]])
                ans_metrics.append(met)
                per_topic[q["topic"]].append(met["ndcg_at_5"])
                rel_set = {cid for cid, g in judgments_by_qid[q["id"]].items() if g >= 2}
                stage_diags.append(
                    {
                        "semantic_recall": _stage_recall(diag_out.get("semantic_ids", []), rel_set),
                        "bm25_recall": _stage_recall(diag_out.get("bm25_ids", []), rel_set),
                        "union_recall": _stage_recall(diag_out.get("union_ids", []), rel_set),
                        "rrf_top_n_recall": _stage_recall(diag_out.get("rrf_top_n_ids", []), rel_set),
                        "rerank_output_top5_recall": _stage_recall(
                            diag_out.get("rerank_output_ids", [])[:5], rel_set
                        ),
                        "final_top5_recall": _stage_recall(cids[:5], rel_set),
                    }
                )
                if res.sufficiency_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE:
                    abstain_fp += 1
                else:
                    abstain_tn += 1
                if include_per_query and m_name == "E_final_source_aware_dedup":
                    final_per_query.append(
                        {
                            "id": q["id"],
                            "topic": q["topic"],
                            "answerable": True,
                            "sufficiency_state": res.sufficiency_state.value,
                            "ndcg_at_5": met["ndcg_at_5"],
                            "hit_at_5": met["hit_at_5"],
                            "top_chunk_ids": cids[:5],
                            "top_reranker_raw_score": (
                                res.evidence_items[0].reranker_raw_score if res.evidence_items else None
                            ),
                            "warnings": list(res.warnings),
                        }
                    )
            else:
                unans_total += 1
                unans_suff[res.sufficiency_state.value] += 1
                if res.sufficiency_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE:
                    abstain_tp += 1
                else:
                    abstain_fn += 1
                    unans_false_support += 1
                if include_per_query and m_name == "E_final_source_aware_dedup":
                    final_per_query.append(
                        {
                            "id": q["id"],
                            "topic": q["topic"],
                            "answerable": False,
                            "sufficiency_state": res.sufficiency_state.value,
                            "ndcg_at_5": None,
                            "hit_at_5": None,
                            "top_chunk_ids": cids[:5],
                            "top_reranker_raw_score": (
                                res.evidence_items[0].reranker_raw_score if res.evidence_items else None
                            ),
                            "warnings": list(res.warnings),
                        }
                    )

        n_ans = max(1, len(ans_metrics))
        lat_sorted = sorted(latencies)
        p95_idx = min(len(lat_sorted) - 1, max(0, int(0.95 * len(lat_sorted)) - 1))
        abst_prec = (abstain_tp / (abstain_tp + abstain_fp)) if (abstain_tp + abstain_fp) > 0 else 1.0
        abst_rec = (abstain_tp / (abstain_tp + abstain_fn)) if (abstain_tp + abstain_fn) > 0 else 1.0
        agg = {
            "answerable_queries": len(ans_metrics),
            "unanswerable_queries": unans_total,
            "recall_at_5": sum(m["recall_at_5"] for m in ans_metrics) / n_ans,
            "recall_at_10": sum(m["recall_at_10"] for m in ans_metrics) / n_ans,
            "precision_at_5": sum(m["precision_at_5"] for m in ans_metrics) / n_ans,
            "mrr_at_10": sum(m["mrr_at_10"] for m in ans_metrics) / n_ans,
            "ndcg_at_5": sum(m["ndcg_at_5"] for m in ans_metrics) / n_ans,
            "ndcg_at_10": sum(m["ndcg_at_10"] for m in ans_metrics) / n_ans,
            "hit_rate_at_5": sum(m["hit_at_5"] for m in ans_metrics) / n_ans,
            "duplicate_rate": (dup_total / cit_total) if cit_total > 0 else 0.0,
            "citation_validity_rate": (cit_valid / cit_total) if cit_total > 0 else 1.0,
            "abstention_precision": abst_prec,
            "abstention_recall": abst_rec,
            "abstention_confusion_matrix": {
                "tp": abstain_tp,
                "fp": abstain_fp,
                "fn": abstain_fn,
                "tn": abstain_tn,
            },
            "answerable_sufficiency": dict(ans_suff),
            "unanswerable_sufficiency": dict(unans_suff),
            "unsupported_false_support_rate": (unans_false_support / max(1, unans_total)),
            "candidate_stage_recall": {
                k: sum(d[k] for d in stage_diags) / n_ans
                for k in (
                    "semantic_recall",
                    "bm25_recall",
                    "union_recall",
                    "rrf_top_n_recall",
                    "rerank_output_top5_recall",
                    "final_top5_recall",
                )
            },
            "median_latency_ms": float(statistics.median(latencies)) if latencies else 0.0,
            "p95_latency_ms": float(lat_sorted[p95_idx]) if lat_sorted else 0.0,
            "per_topic_ndcg5": {k: sum(v) / len(v) for k, v in sorted(per_topic.items())},
        }
        method_reports[m_name] = agg

    report: Dict[str, Any] = {
        "schema_version": "1.1.0",
        "split": split,
        "dataset_version": dataset.get("dataset_version"),
        "dataset_sha256": ds_sha,
        "judgment_provenance": dataset.get("judgment_provenance"),
        "corpus_version": snap.corpus_version,
        "processing_id": snap.processing_id,
        "index_id": snap.index_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "methods": method_reports,
    }
    if include_per_query:
        report["per_query_diagnostics"] = final_per_query
    if export_path:
        os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as ef:
            json.dump(report, ef, indent=2)
    return report


def compare_dev_configurations(
    configs: Optional[Sequence[Dict[str, Any]]] = None,
    dataset_path: Optional[str] = None,
    export_path: Optional[str] = None,
    emb_override: Optional[kb_embedding_service.LocalEmbeddingEngine] = None,
    rerank_override: Optional[kb_reranker_service.LocalRerankerEngine] = None,
) -> Dict[str, Any]:
    dataset, ds_sha = load_evaluation_dataset(dataset_path)
    queries = [q for q in dataset.get("queries", []) if q.get("split") == "dev"]
    if not queries:
        raise ValueError("No dev evaluation queries found.")

    snap = kb_retrieval_service._get_or_load_snapshot()
    try:
        chunks = list(snap.chunks_by_id.values())
    finally:
        kb_retrieval_service._release_snapshot(snap)

    judgments_by_qid: Dict[str, Dict[str, int]] = {}
    for q in queries:
        gmap: Dict[str, int] = {}
        for ch in chunks:
            g = _judge_chunk_relevance(q, ch)
            if g > 0:
                gmap[ch.chunk_id] = g
        judgments_by_qid[q["id"]] = gmap

    cfg_list = list(
        configs
        or (
            {"name": "top8_rr65_rrf35", "rerank_top_n": 8, "rerank_weight": 0.65, "rrf_weight": 0.35},
            {"name": "top10_rr65_rrf35", "rerank_top_n": 10, "rerank_weight": 0.65, "rrf_weight": 0.35},
            {"name": "top12_rr75_rrf25", "rerank_top_n": 12, "rerank_weight": 0.75, "rrf_weight": 0.25},
        )
    )

    _, _, rr_engine = kb_retrieval_service._get_engines(
        RetrievalMode.HYBRID_RERANKED,
        emb_override=emb_override,
        rerank_override=rerank_override,
    )
    rr_id = rr_engine.manifest.model_id if rr_engine is not None else "none"
    rr_rev = rr_engine.manifest.revision if rr_engine is not None else "none"
    rr_max_seq = rr_engine.manifest.max_seq_length if rr_engine is not None else 0

    shared_rr_cache: Dict[str, Dict[str, Tuple[float, int]]] = {}
    results: List[Dict[str, Any]] = []

    for cfg in cfg_list:
        kb_retrieval_service.clear_retrieval_state()
        ans_metrics: List[Dict[str, float]] = []
        abstain_tp = 0
        abstain_fp = 0
        abstain_fn = 0
        for q in queries:
            q_identity = f"{q['id']}|{q['query']}|{rr_id}|{rr_rev}|{rr_max_seq}|{snap.corpus_version}|{snap.index_id}"
            q_scores = shared_rr_cache.setdefault(q_identity, {})
            req = KnowledgeRetrievalRequest(
                query=q["query"],
                top_k=5,
                mode=RetrievalMode.HYBRID_RERANKED,
                include_diagnostics=False,
            )
            res = kb_retrieval_service.retrieve_evidence(
                req,
                emb_override=emb_override,
                rerank_override=rerank_override,
                allow_rerank_fallback=False,
                rerank_top_n=int(cfg["rerank_top_n"]),
                rerank_weight=float(cfg["rerank_weight"]),
                rrf_weight=float(cfg["rrf_weight"]),
                precomputed_rerank_scores=q_scores,
            )
            cids = [it.chunk_id for it in res.evidence_items]
            if q.get("answerable", True):
                ans_metrics.append(compute_ranking_metrics(cids, judgments_by_qid[q["id"]]))
                if res.sufficiency_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE:
                    abstain_fp += 1
            else:
                if res.sufficiency_state == EvidenceSufficiencyState.NO_RELEVANT_EVIDENCE:
                    abstain_tp += 1
                else:
                    abstain_fn += 1

        n_ans = max(1, len(ans_metrics))
        results.append(
            {
                "name": cfg["name"],
                "rerank_top_n": int(cfg["rerank_top_n"]),
                "rerank_weight": float(cfg["rerank_weight"]),
                "rrf_weight": float(cfg["rrf_weight"]),
                "ndcg_at_5": sum(m["ndcg_at_5"] for m in ans_metrics) / n_ans,
                "mrr_at_10": sum(m["mrr_at_10"] for m in ans_metrics) / n_ans,
                "recall_at_5": sum(m["recall_at_5"] for m in ans_metrics) / n_ans,
                "hit_rate_at_5": sum(m["hit_at_5"] for m in ans_metrics) / n_ans,
                "abstention_precision": (abstain_tp / (abstain_tp + abstain_fp)) if (abstain_tp + abstain_fp) > 0 else 1.0,
                "abstention_recall": (abstain_tp / (abstain_tp + abstain_fn)) if (abstain_tp + abstain_fn) > 0 else 1.0,
            }
        )

    out = {
        "schema_version": "1.0.0",
        "split": "dev",
        "dataset_sha256": ds_sha,
        "corpus_version": snap.corpus_version,
        "index_id": snap.index_id,
        "reranker_model_id": rr_id,
        "reranker_revision": rr_rev,
        "intermediate_score_reuse": True,
        "configurations": results,
    }
    if export_path:
        os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
        with open(export_path, "w", encoding="utf-8") as ef:
            json.dump(out, ef, indent=2)
    return out
