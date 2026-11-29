import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app import config
from app.models.knowledge_base import SourceAuthority
from app.models.knowledge_base_processing import ProcessedChunkRecord
from app.models.knowledge_base_retrieval import ProcessedQuery, QueryIntent
from app.services import kb_tokenizer_service

TERMINOLOGY_VERSION = "1.1.0"
LEXICAL_TOKENIZER_VERSION = "1.0.0"

_SCI_TOKEN_RE = re.compile(r"[a-z0-9Δμσπραβγθω]+(?:[._-][a-z0-9Δμσπραβγθω]+)*")
_ORBITAL_CONTEXT_RE = re.compile(
    r"\b(?:conjunction|collision|avoidance|maneuver|orbit|orbital|satellite|debris|screening|nasa|cara|npr|threshold|miss|tca|pc|sgp4|tle|omm)\b",
    re.IGNORECASE,
)


class QueryValidationError(Exception):
    pass


def tokenize_scientific(text: str) -> Tuple[str, ...]:
    norm = unicodedata.normalize("NFC", text).lower()
    norm = norm.replace("δv", "delta-v").replace("Δv", "delta-v")
    tokens = _SCI_TOKEN_RE.findall(norm)
    return tuple(t for t in tokens if len(t) >= 1)


def _classify_intent(norm_query: str) -> QueryIntent:
    low = norm_query.lower()
    has_kessler = any(
        k in low
        for k in (
            "kessler",
            "deterministic risk",
            "risk score",
            "unverified_hypothetical",
            "model disagreement",
            "secondary screening",
            "dop853",
            "central_plus_j2",
            "algorithm version",
            "endpoint",
            "/api/",
            "hypothetical maneuver",
            "maneuver limitation",
            "maneuver suitability",
            "maneuver candidate",
        )
    )
    has_npr = any(k in low for k in ("npr 8079", "8079.1", "shall ", "nasa requirement", "procedural requirement"))
    has_hb = any(k in low for k in ("handbook", "best practice", "cara", "sp-20205011318"))
    has_sci = any(
        k in low
        for k in (
            "probability of collision",
            "pc ",
            "covariance",
            "time of closest approach",
            "tca",
            "miss distance",
            "delta-v",
            "sgp4",
            "rtn",
        )
    )
    if has_kessler and (has_npr or has_hb or has_sci):
        return QueryIntent.MIXED
    if has_kessler:
        return QueryIntent.KESSLER_IMPLEMENTATION
    if has_npr:
        return QueryIntent.NASA_REQUIREMENT
    if has_hb:
        return QueryIntent.NASA_BEST_PRACTICE
    if has_sci:
        return QueryIntent.SCIENTIFIC_METHODOLOGY
    return QueryIntent.GENERAL


def process_scientific_query(
    query: str,
    offline_tokenizer: Optional[kb_tokenizer_service.OfflineTokenizer] = None,
    max_query_tokens: Optional[int] = None,
) -> ProcessedQuery:
    if not isinstance(query, str):
        raise QueryValidationError("Query must be a string.")
    if any(ord(ch) < 32 and ch not in ("\n", "\t") for ch in query):
        raise QueryValidationError("Query contains unsupported control characters.")
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFC", query)).strip()
    if not norm:
        raise QueryValidationError("Query cannot be empty.")
    if len(norm) > 4000:
        raise QueryValidationError("Query exceeds maximum character length (4000).")

    tok_limit = max_query_tokens or config.KB_QUERY_MAX_TOKENS
    tok = offline_tokenizer if offline_tokenizer is not None else kb_tokenizer_service.load_offline_tokenizer()
    tok_count = tok.count_tokens(norm, add_special_tokens=True)
    if tok_count > tok_limit:
        raise QueryValidationError(
            f"Query exceeds maximum token limit ({tok_count} > {tok_limit}); silent truncation is prohibited."
        )

    low = norm.lower()
    in_orbital_ctx = bool(_ORBITAL_CONTEXT_RE.search(norm))
    expansions: List[str] = []

    if re.search(r"\bp_?c\b", low) and "probability of collision" not in low:
        expansions.append("probability of collision")
    if "probability of collision" in low and not re.search(r"\bpc\b", low):
        expansions.append("Pc")
    if re.search(r"\btca\b", low) and "time of closest approach" not in low:
        expansions.append("time of closest approach")
    if "time of closest approach" in low and not re.search(r"\btca\b", low):
        expansions.append("TCA")
    if "miss distance" in low and "closest approach separation" not in low:
        expansions.append("closest approach separation")
    if re.search(r"(?:delta-v|deltav|δv|Δv)", low):
        if "velocity impulse" not in low:
            expansions.append("velocity impulse")
    if in_orbital_ctx and re.search(r"\bca\b", low) and "conjunction assessment" not in low:
        expansions.append("conjunction assessment")
    if in_orbital_ctx and re.search(r"\bcam\b", low) and "collision avoidance maneuver" not in low:
        expansions.append("collision avoidance maneuver")
    if re.search(r"\btle\b", low) and "two-line element" not in low:
        expansions.append("two-line element")
    if re.search(r"\brtn\b", low) and "radial" not in low:
        expansions.append("radial along-track cross-track")
    if "risk score" in low and "kessler" in low and "deterministic" not in low:
        expansions.append("deterministic risk score")
    if "secondary screening" in low and "conjunction" not in low:
        expansions.append("secondary conjunction screening")
    if ("hypothetical maneuver" in low or "maneuver limitation" in low) and "unverified_hypothetical" not in low:
        expansions.append("UNVERIFIED_HYPOTHETICAL")

    concept_tags: List[str] = []
    negative_concepts: List[str] = []
    asks_frag = any(w in low for w in ("fragment", "fragmentation", "trackable fragment", "debris generation", "p_f", "pf"))
    asks_pc = bool(re.search(r"\bp_?c\b", low) or "probability of collision" in low or "collision probability" in low)
    if asks_pc and not asks_frag:
        concept_tags.append("pc_collision_risk")
        negative_concepts.append("fragmentation_probability")
        if any(w in low for w in ("threshold", "trigger", "mitigation", "remediation", "maneuver", "decision")):
            concept_tags.append("pc_threshold")
            if "mitigation threshold" not in low and "remediation" not in low:
                expansions.append("mitigation threshold")
    if (re.search(r"\btca\b", low) or "time of closest approach" in low) and not any(
        w in low for w in ("lead time", "late maneuver", "execution", "days before", "predictive duration", "screening duration")
    ):
        concept_tags.append("tca_definition")
    if "miss distance" in low or "screening volume" in low:
        concept_tags.append("miss_distance_screening")
        if "hard-body radius" not in low and "hard body radius" not in low:
            expansions.append("hard-body radius")
    if "maneuver" in low and any(w in low for w in ("lead time", "trade-off", "tradeoff", "delta-v")):
        concept_tags.append("maneuver_lead_time")
    if "disagreement" in low or "requires_additional_validation" in low:
        concept_tags.append("model_disagreement")
    if "appendices" in low or "appendix" in low or "volume 2" in low:
        concept_tags.append("handbook_appendices")

    unique_exp = tuple(dict.fromkeys(expansions))
    base_tokens = list(tokenize_scientific(norm))
    for exp_phrase in unique_exp:
        for t in tokenize_scientific(exp_phrase):
            base_tokens.append(t)

    semantic_q = f"{norm} ({'; '.join(unique_exp)})" if unique_exp else norm
    intent = _classify_intent(norm)

    return ProcessedQuery(
        original_query=query,
        normalized_query=norm,
        lexical_terms=tuple(base_tokens),
        semantic_query=semantic_q,
        expanded_terms=unique_exp,
        concept_tags=tuple(dict.fromkeys(concept_tags)),
        negative_concepts=tuple(dict.fromkeys(negative_concepts)),
        intent=intent,
        embedding_token_count=tok_count,
        terminology_version=TERMINOLOGY_VERSION,
    )


class BM25Index:
    def __init__(
        self,
        chunks: Sequence[ProcessedChunkRecord],
        eligible_chunks_sha256: str,
        processing_id: str,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0.0 or b < 0.0 or b > 1.0:
            raise ValueError(f"Invalid BM25 parameters: k1={k1}, b={b}")
        self.k1 = float(k1)
        self.b = float(b)
        self.processing_id = processing_id
        self.eligible_chunks_sha256 = eligible_chunks_sha256
        self.lexical_index_id = hashlib.sha256(
            repr(
                (
                    LEXICAL_TOKENIZER_VERSION,
                    TERMINOLOGY_VERSION,
                    eligible_chunks_sha256,
                    processing_id,
                    self.k1,
                    self.b,
                )
            ).encode("utf-8")
        ).hexdigest()[:16]

        self._chunks: List[ProcessedChunkRecord] = list(chunks)
        self._doc_freqs: Counter[str] = Counter()
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._doc_lens: List[int] = []

        for idx, ch in enumerate(self._chunks):
            heading_txt = " ".join(
                h for h in ch.heading_path if h.lower().strip() != ch.title.lower().strip()
            )
            full_lex_text = f"{ch.source_text}\n{heading_txt}" if heading_txt else ch.source_text
            toks = tokenize_scientific(full_lex_text)
            self._doc_lens.append(len(toks))
            tf = Counter(toks)
            for term, freq in tf.items():
                self._doc_freqs[term] += 1
                self._postings[term].append((idx, freq))

        self._n_docs = len(self._chunks)
        self._avgdl = (sum(self._doc_lens) / self._n_docs) if self._n_docs > 0 else 1.0

    def idf(self, term: str) -> float:
        df = self._doc_freqs.get(term, 0)
        if df == 0 or self._n_docs == 0:
            return 0.0
        return math.log(((self._n_docs - df + 0.5) / (df + 0.5)) + 1.0)

    def search(
        self,
        query_terms: Sequence[str],
        top_k: int = 30,
        doc_ids: Optional[Set[str]] = None,
        source_authorities: Optional[Set[SourceAuthority]] = None,
    ) -> List[Tuple[ProcessedChunkRecord, float]]:
        if self._n_docs == 0 or not query_terms or top_k <= 0:
            return []

        q_counts = Counter(query_terms)
        scores: Dict[int, float] = defaultdict(float)

        for term, q_mult in q_counts.items():
            idf_val = self.idf(term)
            if idf_val <= 0.0:
                continue
            for doc_idx, tf in self._postings.get(term, ()):
                ch = self._chunks[doc_idx]
                if doc_ids is not None and ch.doc_id not in doc_ids:
                    continue
                if source_authorities is not None and ch.source_authority not in source_authorities:
                    continue
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self._avgdl)))
                tf_norm = (tf * (self.k1 + 1.0)) / max(1e-9, denom)
                scores[doc_idx] += idf_val * tf_norm * min(2.0, 1.0 + 0.2 * (q_mult - 1))

        ranked = [
            (self._chunks[idx], float(sc))
            for idx, sc in scores.items()
            if math.isfinite(sc) and sc > 0.0
        ]
        ranked.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return ranked[:top_k]
