import ctypes
import hashlib
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import chromadb
import numpy as np
from chromadb.config import Settings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from app import config
from app.services import kb_embedding_service, kb_indexing_service, kb_tokenizer_service

L2_NORM_TOL = 1e-5
MAX_COMP_DIFF_TOL = 1e-4
MIN_COSINE_SIM_TOL = 0.99999
COSINE_DIST_TOL = 1e-5
SELF_MATCH_DIST_TOL = 1e-5


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(65536)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _get_peak_rss_mb() -> float:
    if os.name != "nt":
        return 0.0
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PMC),
            ctypes.c_ulong,
        ]
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _select_stratified_sample(admitted, target_min: int = 36):
    by_doc = defaultdict(list)
    for item in admitted:
        by_doc[item[0].doc_id].append(item)

    selected = []
    seen_ids = set()
    for doc_id in sorted(by_doc.keys()):
        items = sorted(by_doc[doc_id], key=lambda x: (x[0].token_count, x[0].chunk_id))
        n = len(items)
        pick_indices = sorted(
            {
                0,
                max(0, n // 4),
                max(0, n // 2),
                max(0, (3 * n) // 4),
                max(0, n - 1),
            }
        )
        for idx in pick_indices:
            ch = items[idx][0]
            if ch.chunk_id not in seen_ids:
                selected.append(items[idx])
                seen_ids.add(ch.chunk_id)
        for item in items:
            ch = item[0]
            if ch.page_start is not None and ch.page_end is not None and ch.page_end > ch.page_start:
                if ch.chunk_id not in seen_ids:
                    selected.append(item)
                    seen_ids.add(ch.chunk_id)
                break

    if len(selected) < target_min:
        for item in sorted(admitted, key=lambda x: (x[0].doc_id, x[0].chunk_sequence)):
            if item[0].chunk_id not in seen_ids:
                selected.append(item)
                seen_ids.add(item[0].chunk_id)
            if len(selected) >= target_min:
                break

    return selected


def main() -> int:
    t0 = time.perf_counter()
    db_path = config.KESSLER_CACHE_DB_PATH
    bak_path = os.path.join(os.path.dirname(db_path), "kessler_cache_backup.db")
    db_hash_before = _sha256_file(db_path)
    bak_hash_before = _sha256_file(bak_path)

    manifest = kb_indexing_service.get_index_manifest()
    corpus_version, proc_id, admitted, _, eligible_sha = kb_indexing_service._admit_eligible_chunks(
        None, None, None, None, None
    )
    _, model_manifest = kb_embedding_service.verify_provisioned_model()
    emb_cfg = kb_embedding_service.default_embedding_config(
        batch_size=manifest.embedding_config.batch_size,
        device=manifest.embedding_config.device,
    )
    recomputed_id = kb_indexing_service.compute_index_id(
        corpus_version, proc_id, eligible_sha, model_manifest, emb_cfg, manifest.collection_name
    )
    print(
        f"INDEX_IDENTITY: published={manifest.index_id} recomputed={recomputed_id} "
        f"corpus={corpus_version} proc={proc_id} eligible={len(admitted)}"
    )
    assert recomputed_id == manifest.index_id, (
        f"Index ID mismatch: published={manifest.index_id}, recomputed={recomputed_id}"
    )

    gen_dir = os.path.join(config.KB_CHROMA_DIR, "generations", manifest.active_generation)
    client = chromadb.PersistentClient(path=gen_dir, settings=Settings(anonymized_telemetry=False))
    try:
        col = client.get_collection(name=manifest.collection_name, embedding_function=None)
        space = (col.metadata or {}).get("hnsw:space")
        print(f"CHROMA_COLLECTION: name={manifest.collection_name} space={space} count={col.count()}")
        assert space == "cosine", f"Expected cosine distance metric, got {space!r}"

        persisted_ids: List[str] = []
        persisted_vecs_list: List[np.ndarray] = []
        total = col.count()
        for offset in range(0, total, 200):
            batch = col.get(limit=200, offset=offset, include=["embeddings", "metadatas"])
            b_ids = batch.get("ids") or []
            b_embs = batch.get("embeddings")
            assert b_embs is not None
            for i, cid in enumerate(b_ids):
                persisted_ids.append(cid)
                persisted_vecs_list.append(np.asarray(b_embs[i], dtype=np.float32))

        expected_ids = [ch.chunk_id for ch, _, _ in admitted]
        assert len(persisted_ids) == len(expected_ids), (
            f"Record count mismatch: persisted={len(persisted_ids)} expected={len(expected_ids)}"
        )
        assert set(persisted_ids) == set(expected_ids), "Persisted ID set does not match expected eligible IDs"

        all_vecs = np.vstack(persisted_vecs_list).astype(np.float32)
        assert all_vecs.shape == (len(expected_ids), 384)
        assert np.all(np.isfinite(all_vecs))
        all_norms = np.linalg.norm(all_vecs, axis=1)
        max_all_norm_err = float(np.max(np.abs(all_norms - 1.0)))
        print(f"PERSISTED_VECTORS: shape={all_vecs.shape} dtype={all_vecs.dtype} max_norm_err={max_all_norm_err:.3e}")
        assert max_all_norm_err <= L2_NORM_TOL, f"Persisted norm error {max_all_norm_err:.3e} > {L2_NORM_TOL}"

        vec_by_id: Dict[str, np.ndarray] = {cid: all_vecs[i] for i, cid in enumerate(persisted_ids)}

        sample = _select_stratified_sample(admitted, target_min=36)
        doc_dist = dict(Counter(ch.doc_id for ch, _, _ in sample))
        tok_vals = [ch.token_count for ch, _, _ in sample]
        print(
            f"SAMPLE: count={len(sample)} docs={len(doc_dist)} dist={doc_dist} "
            f"token_range=({min(tok_vals)}, {max(tok_vals)}) ids={[ch.chunk_id for ch, _, _ in sample]}"
        )
        assert len(sample) >= 32
        assert len(doc_dist) == 6

        engine = kb_embedding_service.load_offline_embedding_engine(batch_size=32, device="cpu")
        off_tok = kb_tokenizer_service.load_offline_tokenizer()
        sample_texts: List[str] = []
        for ch, serialized, _ in sample:
            tc = off_tok.count_tokens(serialized, add_special_tokens=True)
            assert tc == ch.token_count, f"Token count mismatch on {ch.chunk_id}: {tc} != {ch.token_count}"
            assert tc <= config.KB_CHUNK_HARD_MAX_TOKENS
            sample_texts.append(serialized)

        fresh_vecs_32 = engine.embed_documents(sample_texts)
        cfg_bs7 = kb_embedding_service.default_embedding_config(batch_size=7, device="cpu")
        engine_bs7 = kb_embedding_service.LocalEmbeddingEngine(
            engine._model, engine.manifest, cfg_bs7, engine.tokenizer
        )
        fresh_vecs_7 = engine_bs7.embed_documents(sample_texts)

        max_comp_diff = 0.0
        mean_comp_diffs: List[float] = []
        min_cos_sim = 1.0
        max_bs_diff = float(np.max(np.abs(fresh_vecs_32 - fresh_vecs_7)))
        for idx, (ch, _, _) in enumerate(sample):
            p_vec = vec_by_id[ch.chunk_id]
            f_vec = fresh_vecs_32[idx]
            diff = np.abs(f_vec - p_vec)
            c_max = float(np.max(diff))
            c_mean = float(np.mean(diff))
            cos_sim = float(np.dot(f_vec, p_vec))
            max_comp_diff = max(max_comp_diff, c_max)
            mean_comp_diffs.append(c_mean)
            min_cos_sim = min(min_cos_sim, cos_sim)
            assert c_max <= MAX_COMP_DIFF_TOL, (
                f"Component diff failed on {ch.chunk_id}: {c_max:.3e} > {MAX_COMP_DIFF_TOL}"
            )
            assert cos_sim >= MIN_COSINE_SIM_TOL, (
                f"Cosine similarity failed on {ch.chunk_id}: {cos_sim:.7f} < {MIN_COSINE_SIM_TOL}"
            )

        print(
            f"FRESH_VS_PERSISTED: max_comp_diff={max_comp_diff:.3e} "
            f"mean_comp_diff={float(np.mean(mean_comp_diffs)):.3e} "
            f"min_cos_sim={min_cos_sim:.7f} batch32_vs_batch7_max_diff={max_bs_diff:.3e}"
        )
        assert max_bs_diff <= MAX_COMP_DIFF_TOL

        queries = [
            "Probability of collision threshold",
            "Time of closest approach",
            "Kessler deterministic risk score",
            "Hypothetical maneuver limitations",
        ]
        for q in queries:
            q_vec, q_toks = engine.embed_query(q)
            exact_dists = 1.0 - (all_vecs @ q_vec)
            exact_order = np.argsort(exact_dists)[:5]
            exact_top5 = [(persisted_ids[int(i)], float(exact_dists[int(i)])) for i in exact_order]

            c_res = col.query(query_embeddings=[q_vec.tolist()], n_results=5, include=["distances"])
            c_ids = (c_res.get("ids") or [[]])[0]
            c_dists = [float(d) for d in (c_res.get("distances") or [[]])[0]]

            max_q_err = 0.0
            for cid, c_d in zip(c_ids, c_dists):
                ex_d = 1.0 - float(np.dot(vec_by_id[cid], q_vec))
                err = abs(c_d - ex_d)
                max_q_err = max(max_q_err, err)
                assert err <= COSINE_DIST_TOL, (
                    f"Query={q!r} chunk={cid}: chroma_dist={c_d:.7f} exact_dist={ex_d:.7f} err={err:.3e}"
                )

            exact_id_set = {x[0] for x in exact_top5}
            recall_at_5 = len(exact_id_set.intersection(set(c_ids))) / 5.0
            print(
                f"QUERY_VERIFY: q={q!r} toks={q_toks} recall@5={recall_at_5:.2f} "
                f"max_dist_err={max_q_err:.3e} exact_top5={[x[0] for x in exact_top5]} chroma_top5={c_ids}"
            )

        self_match_samples = []
        seen_sm_docs = set()
        for ch, _, _ in sample:
            if ch.doc_id not in seen_sm_docs:
                self_match_samples.append(ch)
                seen_sm_docs.add(ch.doc_id)

        for ch in self_match_samples:
            sv = vec_by_id[ch.chunk_id]
            s_res = col.query(query_embeddings=[sv.tolist()], n_results=5, include=["distances"])
            s_ids = (s_res.get("ids") or [[]])[0]
            s_dists = [float(d) for d in (s_res.get("distances") or [[]])[0]]
            print(
                f"SELF_MATCH: doc={ch.doc_id} query_cid={ch.chunk_id} "
                f"top_ids={s_ids[:3]} top_dists={[round(x, 7) for x in s_dists[:3]]}"
            )
            assert ch.chunk_id in s_ids, (
                f"Self-match missing {ch.chunk_id}; returned={s_ids} dists={s_dists}"
            )
            pos = s_ids.index(ch.chunk_id)
            assert abs(s_dists[pos]) <= SELF_MATCH_DIST_TOL, (
                f"Self-match distance {s_dists[pos]:.3e} > {SELF_MATCH_DIST_TOL} for {ch.chunk_id}"
            )

        del col
    finally:
        kb_indexing_service._close_chroma_client(client)

    db_hash_after = _sha256_file(db_path)
    bak_hash_after = _sha256_file(bak_path)
    assert db_hash_before == db_hash_after, "Primary satellite DB hash changed"
    assert bak_hash_before == bak_hash_after, "Backup satellite DB hash changed"

    elapsed = time.perf_counter() - t0
    print(
        f"VERIFICATION_COMPLETE: elapsed={elapsed:.3f}s peak_rss_mb={_get_peak_rss_mb():.2f} "
        f"db_sha256={db_hash_after}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
