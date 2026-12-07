import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from io import BytesIO
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import httpx

try:
    from pypdf import PdfReader
except ImportError:  # Optional PDF inspection dependency
    PdfReader = None  # type: ignore[assignment,misc]

from app import config
from app.models.knowledge_base import (
    ApprovedSourceDefinition,
    ChapterArtifactRecord,
    CorpusManifest,
    CorpusReadinessReport,
    DocumentFormat,
    DocumentMetadataRecord,
    DocumentValidationStatus,
    PermissionStatus,
    SourceAuthority,
)

_DOC_ID_RE = re.compile(r"^[a-z0-9_]+$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")
_HTML_ERROR_MARKERS = (
    "404 not found",
    "403 forbidden",
    "access denied",
    "just a moment...",
    "enable javascript and cookies",
    "attention required! | cloudflare",
)


class KnowledgeBaseError(Exception):
    pass


class PathSecurityError(KnowledgeBaseError):
    pass


class AcquisitionError(KnowledgeBaseError):
    pass


class _HtmlTextAndLinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: List[str] = []
        self.text_parts: List[str] = []
        self.links: List[Tuple[str, str]] = []
        self._current_href: Optional[str] = None
        self._current_link_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        if t == "a" and self._skip_depth == 0:
            attr_map = dict(attrs)
            href = attr_map.get("href")
            if href:
                self._current_href = href.strip()
                self._current_link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        if t == "a" and self._current_href is not None:
            self.links.append((self._current_href, " ".join(self._current_link_text).strip()))
            self._current_href = None
            self._current_link_text = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        stripped = " ".join(data.split())
        if not stripped:
            return
        if self._in_title:
            self.title_parts.append(stripped)
        if self._current_href is not None:
            self._current_link_text.append(stripped)
        self.text_parts.append(stripped)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_filename(name: str, default_ext: str) -> str:
    base = os.path.basename(name.strip())
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    if not cleaned or cleaned in (".", ".."):
        cleaned = f"document{default_ext}"
    if "." not in cleaned:
        cleaned = f"{cleaned}{default_ext}"
    return cleaned[:120]


def _resolve_safe_path(base_dir: str, rel_path: str) -> str:
    if not rel_path or os.path.isabs(rel_path):
        raise PathSecurityError(f"Unsafe relative path: {rel_path!r}")
    norm_parts = rel_path.replace("\\", "/").split("/")
    if any(p in ("", ".", "..") for p in norm_parts):
        raise PathSecurityError(f"Path traversal segment in relative path: {rel_path!r}")
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_real, *norm_parts))
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise PathSecurityError(f"Resolved path escapes base directory: {rel_path!r}")
    return target_real


def _to_posix_rel(base_dir: str, abs_path: str) -> str:
    rel = os.path.relpath(os.path.realpath(abs_path), os.path.realpath(base_dir))
    return rel.replace("\\", "/")


def _atomic_write_bytes(target_path: str, data: bytes) -> None:
    parent = os.path.dirname(target_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".kb_tmp_", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _validate_url_allowed(url: str, allowed_domains: Sequence[str]) -> None:
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise AcquisitionError(f"Only HTTPS URLs are permitted: {url!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise AcquisitionError(f"Missing hostname in URL: {url!r}")
    allowed_lower = {d.lower() for d in allowed_domains}
    if host not in allowed_lower:
        raise AcquisitionError(f"Domain '{host}' is not in approved allowlist {sorted(allowed_lower)}.")


def _extract_html_info(raw_bytes: bytes) -> Tuple[str, str, List[Tuple[str, str]]]:
    text_html = raw_bytes.decode("utf-8", errors="replace")
    parser = _HtmlTextAndLinkExtractor()
    parser.feed(text_html)
    parser.close()
    title = " ".join(parser.title_parts).strip()
    body_text = " ".join(parser.text_parts).strip()
    return title, body_text, parser.links


def _validate_content_bytes(
    source: ApprovedSourceDefinition,
    raw_bytes: bytes,
    content_type: Optional[str] = None,
) -> Tuple[Optional[int], List[str]]:
    reasons: List[str] = []
    if not raw_bytes:
        return None, ["EMPTY_FILE"]

    if source.expected_format == DocumentFormat.PDF:
        ct = (content_type or "").lower()
        head = raw_bytes[:512].lstrip().lower()
        if "text/html" in ct or head.startswith(b"<!doctype html") or head.startswith(b"<html"):
            return None, ["UNEXPECTED_HTML_INSTEAD_OF_PDF"]
        if not raw_bytes[:8].startswith(b"%PDF-"):
            return None, ["INVALID_PDF_HEADER"]
        if PdfReader is None:
            return None, ["OPTIONAL_DEPENDENCY_MISSING_PYPDF"]
        try:
            reader = PdfReader(BytesIO(raw_bytes))
            if reader.is_encrypted:
                return None, ["ENCRYPTED_PDF_UNSUPPORTED"]
            page_count = len(reader.pages)
            if page_count < 1:
                return None, ["PDF_ZERO_PAGES"]
            extracted_parts: List[str] = []
            for p_idx in range(min(page_count, 10)):
                txt = reader.pages[p_idx].extract_text() or ""
                extracted_parts.append(txt)
            extracted = " ".join(" ".join(extracted_parts).split())
        except Exception as exc:
            return None, [f"CORRUPTED_PDF: {type(exc).__name__}"]

        if len(extracted) < source.min_text_chars:
            reasons.append("PDF_INSUFFICIENT_EXTRACTED_TEXT")
        low_text = extracted.lower()
        if source.identity_keywords and not any(k.lower() in low_text for k in source.identity_keywords):
            reasons.append("PUBLICATION_IDENTITY_MISMATCH")
        return page_count, reasons

    if source.expected_format == DocumentFormat.HTML:
        title, body_text, _ = _extract_html_info(raw_bytes)
        combined_low = f"{title} {body_text}".lower()
        if any(marker in combined_low for marker in _HTML_ERROR_MARKERS) and len(body_text) < 1500:
            reasons.append("HTML_ERROR_OR_ACCESS_PAGE")
        if len(body_text) < source.min_text_chars:
            reasons.append("HTML_INSUFFICIENT_SUBSTANTIVE_TEXT")
        if source.identity_keywords and not any(k.lower() in combined_low for k in source.identity_keywords):
            reasons.append("PUBLICATION_IDENTITY_MISMATCH")
        return None, reasons

    if source.expected_format == DocumentFormat.MARKDOWN:
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if len(text) < source.min_text_chars:
            reasons.append("MARKDOWN_INSUFFICIENT_TEXT")
        low_text = text.lower()
        if source.identity_keywords and not any(k.lower() in low_text for k in source.identity_keywords):
            reasons.append("PUBLICATION_IDENTITY_MISMATCH")
        return None, reasons

    return None, ["UNSUPPORTED_FORMAT"]


def _fetch_bytes_with_client(
    client: httpx.Client,
    url: str,
    allowed_domains: Sequence[str],
    max_bytes: int,
    max_retries: int,
) -> Tuple[bytes, str, Optional[str]]:
    current_url = url
    _validate_url_allowed(current_url, allowed_domains)

    for _hop in range(6):
        last_exc: Optional[Exception] = None
        resp_bytes: Optional[bytes] = None
        resp_ct: Optional[str] = None
        redirect_target: Optional[str] = None

        for attempt in range(max_retries + 1):
            try:
                with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            raise AcquisitionError(f"Redirect without Location header from {current_url}")
                        next_url = urljoin(current_url, loc)
                        _validate_url_allowed(next_url, allowed_domains)
                        redirect_target = next_url
                        break

                    if resp.status_code in (401, 403, 404, 451):
                        raise AcquisitionError(f"HTTP {resp.status_code} access restriction for {current_url}")

                    if resp.status_code in (429, 503):
                        ra_raw = resp.headers.get("retry-after")
                        delay = 0.25 * (2 ** attempt)
                        if ra_raw and ra_raw.strip().isdigit():
                            delay = min(5.0, float(int(ra_raw.strip())))
                        if attempt < max_retries:
                            time.sleep(delay)
                            continue
                        raise AcquisitionError(f"HTTP {resp.status_code} rate/availability limit for {current_url}")

                    if resp.status_code >= 400:
                        raise AcquisitionError(f"HTTP {resp.status_code} error for {current_url}")

                    cl_raw = resp.headers.get("content-length")
                    if cl_raw and cl_raw.strip().isdigit() and int(cl_raw.strip()) > max_bytes:
                        raise AcquisitionError(
                            f"Download exceeds size limit ({int(cl_raw.strip())} > {max_bytes} bytes)."
                        )

                    chunks: List[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise AcquisitionError(f"Streaming download exceeded {max_bytes} bytes limit.")
                        chunks.append(chunk)
                    resp_bytes = b"".join(chunks)
                    resp_ct = resp.headers.get("content-type")
                    break
            except AcquisitionError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(0.2 * (2 ** attempt))
                    continue
                raise AcquisitionError(f"Network error fetching {current_url}: {type(exc).__name__}: {exc}") from exc

        if redirect_target is not None:
            current_url = redirect_target
            continue
        if resp_bytes is not None:
            return resp_bytes, current_url, resp_ct
        if last_exc is not None:
            raise AcquisitionError(str(last_exc))

    raise AcquisitionError(f"Exceeded maximum redirects for {url}")


def load_approved_sources(sources_path: Optional[str] = None) -> Tuple[ApprovedSourceDefinition, ...]:
    path = sources_path or config.KB_SOURCES_PATH
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    sources: List[ApprovedSourceDefinition] = []
    seen_ids: set[str] = set()
    for item in payload.get("sources", []):
        src = ApprovedSourceDefinition.model_validate(item)
        if not _DOC_ID_RE.match(src.doc_id):
            raise KnowledgeBaseError(f"Invalid doc_id {src.doc_id!r}")
        if src.doc_id in seen_ids:
            raise KnowledgeBaseError(f"Duplicate doc_id {src.doc_id!r} in sources registry.")
        seen_ids.add(src.doc_id)
        sources.append(src)
    return tuple(sources)


def load_manifest(manifest_path: Optional[str] = None) -> Optional[CorpusManifest]:
    path = manifest_path or config.KB_MANIFEST_PATH
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return CorpusManifest.model_validate(json.load(f))


def save_manifest_atomic(manifest: CorpusManifest, manifest_path: Optional[str] = None) -> None:
    path = manifest_path or config.KB_MANIFEST_PATH
    data = (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, data)


def compute_corpus_version(documents: Sequence[DocumentMetadataRecord]) -> str:
    eligible = sorted(
        (d.doc_id, d.version_identity, d.sha256)
        for d in documents
        if d.indexing_eligible
        and d.validation_status == DocumentValidationStatus.VALIDATED_ACTIVE
        and d.sha256 is not None
    )
    if not eligible:
        return "empty"
    return hashlib.sha256(repr(eligible).encode("utf-8")).hexdigest()[:16]


def build_readiness_report(manifest: CorpusManifest) -> CorpusReadinessReport:
    primary_blockers: List[str] = []
    supplementary_warnings: List[str] = []
    val_active = 0
    idx_eligible = 0
    unavail = 0
    awaiting_perm = 0
    failed_val = 0

    for doc in manifest.documents:
        if doc.validation_status == DocumentValidationStatus.VALIDATED_ACTIVE:
            val_active += 1
        elif doc.validation_status == DocumentValidationStatus.UNAVAILABLE:
            unavail += 1
        elif doc.validation_status == DocumentValidationStatus.AWAITING_PERMISSION:
            awaiting_perm += 1
        elif doc.validation_status == DocumentValidationStatus.FAILED_VALIDATION:
            failed_val += 1

        if doc.indexing_eligible:
            idx_eligible += 1

        if doc.source_authority in (SourceAuthority.PRIMARY, SourceAuthority.INTERNAL):
            if not (doc.validation_status == DocumentValidationStatus.VALIDATED_ACTIVE and doc.indexing_eligible):
                reason_str = ",".join(doc.failure_reasons) if doc.failure_reasons else doc.validation_status.value
                primary_blockers.append(f"{doc.doc_id}: {reason_str}")
        elif doc.source_authority == SourceAuthority.SUPPLEMENTARY:
            if not (doc.validation_status == DocumentValidationStatus.VALIDATED_ACTIVE and doc.indexing_eligible):
                reason_str = ",".join(doc.failure_reasons) if doc.failure_reasons else doc.validation_status.value
                supplementary_warnings.append(f"{doc.doc_id}: {reason_str}")

    return CorpusReadinessReport(
        corpus_version=manifest.corpus_version,
        primary_ready=len(primary_blockers) == 0,
        total_sources=len(manifest.documents),
        validated_active_count=val_active,
        indexing_eligible_count=idx_eligible,
        unavailable_count=unavail,
        awaiting_permission_count=awaiting_perm,
        failed_validation_count=failed_val,
        primary_blockers=tuple(primary_blockers),
        supplementary_warnings=tuple(supplementary_warnings),
        documents=manifest.documents,
    )


def _status_from_validation(
    source: ApprovedSourceDefinition,
    reasons: List[str],
) -> Tuple[DocumentValidationStatus, bool]:
    if reasons:
        return DocumentValidationStatus.FAILED_VALIDATION, False
    if source.usage_permissions.automated_indexing == PermissionStatus.UNRESOLVED:
        return DocumentValidationStatus.AWAITING_PERMISSION, False
    if source.usage_permissions.automated_indexing == PermissionStatus.RESTRICTED:
        return DocumentValidationStatus.VALIDATED_ACTIVE, False
    return DocumentValidationStatus.VALIDATED_ACTIVE, True


def _validate_internal_source(
    source: ApprovedSourceDefinition,
    kb_base_dir: str,
    now_utc: datetime,
) -> DocumentMetadataRecord:
    assert source.internal_relative_path is not None
    try:
        abs_path = _resolve_safe_path(kb_base_dir, source.internal_relative_path)
    except PathSecurityError as exc:
        return DocumentMetadataRecord(
            doc_id=source.doc_id,
            version_identity=source.version_identity,
            title=source.title,
            authors=source.authors,
            publisher=source.publisher,
            publication_date=source.publication_date,
            revision=source.revision,
            source_url=source.source_url,
            resolved_url=None,
            retrieved_at_utc=now_utc,
            relative_path=source.internal_relative_path,
            format=source.expected_format,
            language=source.language,
            topic_categories=source.topic_categories,
            source_authority=source.source_authority,
            document_type=source.document_type,
            usage_permissions=source.usage_permissions,
            is_internal=True,
            validation_status=DocumentValidationStatus.FAILED_VALIDATION,
            indexing_eligible=False,
            failure_reasons=(str(exc),),
        )

    if not os.path.exists(abs_path):
        return DocumentMetadataRecord(
            doc_id=source.doc_id,
            version_identity=source.version_identity,
            title=source.title,
            authors=source.authors,
            publisher=source.publisher,
            publication_date=source.publication_date,
            revision=source.revision,
            source_url=source.source_url,
            resolved_url=None,
            retrieved_at_utc=now_utc,
            relative_path=source.internal_relative_path,
            format=source.expected_format,
            language=source.language,
            topic_categories=source.topic_categories,
            source_authority=source.source_authority,
            document_type=source.document_type,
            usage_permissions=source.usage_permissions,
            is_internal=True,
            validation_status=DocumentValidationStatus.UNAVAILABLE,
            indexing_eligible=False,
            failure_reasons=("INTERNAL_DOCUMENT_MISSING",),
        )

    with open(abs_path, "rb") as f:
        raw_bytes = f.read()
    page_count, reasons = _validate_content_bytes(source, raw_bytes)
    status, eligible = _status_from_validation(source, reasons)
    return DocumentMetadataRecord(
        doc_id=source.doc_id,
        version_identity=source.version_identity,
        title=source.title,
        authors=source.authors,
        publisher=source.publisher,
        publication_date=source.publication_date,
        revision=source.revision,
        source_url=None,
        resolved_url=None,
        retrieved_at_utc=now_utc,
        relative_path=source.internal_relative_path,
        format=source.expected_format,
        language=source.language,
        size_bytes=len(raw_bytes),
        sha256=_sha256_bytes(raw_bytes),
        page_count=page_count,
        topic_categories=source.topic_categories,
        source_authority=source.source_authority,
        document_type=source.document_type,
        usage_permissions=source.usage_permissions,
        is_internal=True,
        validation_status=status,
        indexing_eligible=eligible,
        failure_reasons=tuple(reasons),
    )


def _select_landing_target(
    source: ApprovedSourceDefinition,
    base_url: str,
    raw_bytes: bytes,
) -> Optional[str]:
    _, _, links = _extract_html_info(raw_bytes)
    best_score = 0
    best_url: Optional[str] = None
    for href, link_text in links:
        cand = urljoin(base_url, href)
        try:
            _validate_url_allowed(cand, source.allowed_domains)
        except AcquisitionError:
            continue
        low_cand = cand.lower()
        low_txt = link_text.lower()
        score = 0
        if source.expected_format == DocumentFormat.PDF and low_cand.endswith(".pdf"):
            score += 3
        for kw in source.landing_link_keywords:
            k = kw.lower()
            if k in low_cand:
                score += 4
            if k in low_txt:
                score += 2
        if score > best_score:
            best_score = score
            best_url = cand
    return best_url if best_score > 0 else None


def _acquire_single_source(
    source: ApprovedSourceDefinition,
    existing_entry: Optional[DocumentMetadataRecord],
    kb_base_dir: str,
    raw_dir: str,
    client: httpx.Client,
    approve_updates: bool,
    now_utc: datetime,
) -> DocumentMetadataRecord:
    if source.is_internal:
        return _validate_internal_source(source, kb_base_dir, now_utc)

    assert source.source_url is not None
    target_url = source.source_url
    try:
        initial_bytes, resolved_url, ct = _fetch_bytes_with_client(
            client,
            target_url,
            source.allowed_domains,
            config.KB_MAX_DOWNLOAD_BYTES,
            config.KB_MAX_RETRIES,
        )
        if source.resolve_landing_page and (
            (ct or "").lower().startswith("text/html")
            or initial_bytes[:64].lstrip().lower().startswith((b"<!doctype", b"<html"))
        ):
            resolved_link = _select_landing_target(source, resolved_url, initial_bytes)
            if resolved_link is None:
                raise AcquisitionError("Could not resolve publication link on approved landing page.")
            raw_bytes, resolved_url, ct = _fetch_bytes_with_client(
                client,
                resolved_link,
                source.allowed_domains,
                config.KB_MAX_DOWNLOAD_BYTES,
                config.KB_MAX_RETRIES,
            )
        else:
            raw_bytes = initial_bytes
    except AcquisitionError as exc:
        if existing_entry is not None and existing_entry.relative_path:
            try:
                old_abs = _resolve_safe_path(kb_base_dir, existing_entry.relative_path)
                if os.path.exists(old_abs):
                    return existing_entry.model_copy(
                        update={
                            "failure_reasons": existing_entry.failure_reasons + (f"REFRESH_FAILED_PRESERVED: {exc}",)
                        }
                    )
            except PathSecurityError:
                pass
        return DocumentMetadataRecord(
            doc_id=source.doc_id,
            version_identity=source.version_identity,
            title=source.title,
            authors=source.authors,
            publisher=source.publisher,
            publication_date=source.publication_date,
            revision=source.revision,
            source_url=source.source_url,
            resolved_url=None,
            retrieved_at_utc=now_utc,
            relative_path=None,
            format=source.expected_format,
            language=source.language,
            topic_categories=source.topic_categories,
            source_authority=source.source_authority,
            document_type=source.document_type,
            usage_permissions=source.usage_permissions,
            is_internal=False,
            validation_status=DocumentValidationStatus.UNAVAILABLE,
            indexing_eligible=False,
            failure_reasons=(str(exc),),
        )

    page_count, reasons = _validate_content_bytes(source, raw_bytes, ct)
    new_hash = _sha256_bytes(raw_bytes)
    if reasons:
        if existing_entry is not None and existing_entry.relative_path:
            try:
                old_abs = _resolve_safe_path(kb_base_dir, existing_entry.relative_path)
                if os.path.exists(old_abs):
                    return existing_entry.model_copy(
                        update={
                            "failure_reasons": existing_entry.failure_reasons
                            + (f"REMOTE_VALIDATION_FAILED_PRESERVED: {','.join(reasons)}",)
                        }
                    )
            except PathSecurityError:
                pass
        return DocumentMetadataRecord(
            doc_id=source.doc_id,
            version_identity=source.version_identity,
            title=source.title,
            authors=source.authors,
            publisher=source.publisher,
            publication_date=source.publication_date,
            revision=source.revision,
            source_url=source.source_url,
            resolved_url=resolved_url,
            retrieved_at_utc=now_utc,
            relative_path=None,
            format=source.expected_format,
            language=source.language,
            size_bytes=len(raw_bytes),
            sha256=new_hash,
            page_count=page_count,
            topic_categories=source.topic_categories,
            source_authority=source.source_authority,
            document_type=source.document_type,
            usage_permissions=source.usage_permissions,
            is_internal=False,
            validation_status=DocumentValidationStatus.FAILED_VALIDATION,
            indexing_eligible=False,
            failure_reasons=tuple(reasons),
        )

    if (
        existing_entry is not None
        and existing_entry.sha256 is not None
        and existing_entry.sha256 != new_hash
        and existing_entry.validation_status in (DocumentValidationStatus.VALIDATED_ACTIVE, DocumentValidationStatus.AWAITING_PERMISSION)
        and not approve_updates
    ):
        return existing_entry.model_copy(
            update={
                "failure_reasons": existing_entry.failure_reasons
                + (f"REMOTE_CONTENT_CHANGED_APPROVAL_REQUIRED: new_sha256={new_hash[:12]}",)
            }
        )

    ext = ".pdf" if source.expected_format == DocumentFormat.PDF else ".html"
    url_leaf = os.path.basename(urlparse(resolved_url).path) or f"{source.doc_id}{ext}"
    safe_name = _sanitize_filename(url_leaf, ext)
    doc_dir = os.path.join(raw_dir, source.doc_id)
    dest_abs = os.path.join(doc_dir, safe_name)
    _resolve_safe_path(kb_base_dir, _to_posix_rel(kb_base_dir, dest_abs))

    if not (os.path.exists(dest_abs) and existing_entry is not None and existing_entry.sha256 == new_hash):
        _atomic_write_bytes(dest_abs, raw_bytes)

    chapters: List[ChapterArtifactRecord] = []
    if source.multi_page_html and source.expected_format == DocumentFormat.HTML:
        _, _, links = _extract_html_info(raw_bytes)
        seen_urls: set[str] = {resolved_url}
        chap_urls: List[str] = []
        for href, _ in links:
            cand = urljoin(resolved_url, href)
            if cand in seen_urls:
                continue
            if any(sub.lower() in cand.lower() for sub in source.chapter_link_substrings):
                try:
                    _validate_url_allowed(cand, source.allowed_domains)
                    seen_urls.add(cand)
                    chap_urls.append(cand)
                except AcquisitionError:
                    continue
            if len(chap_urls) >= config.KB_MAX_HTML_CHAPTERS:
                break

        for c_idx, c_url in enumerate(chap_urls):
            try:
                c_bytes, c_res_url, c_ct = _fetch_bytes_with_client(
                    client,
                    c_url,
                    source.allowed_domains,
                    config.KB_MAX_DOWNLOAD_BYTES,
                    config.KB_MAX_RETRIES,
                )
                c_title, c_body, _ = _extract_html_info(c_bytes)
                if len(c_body) < 100:
                    continue
                c_hash = _sha256_bytes(c_bytes)
                c_name = _sanitize_filename(f"chapter_{c_idx:02d}_{c_hash[:8]}.html", ".html")
                c_abs = os.path.join(doc_dir, "chapters", c_name)
                _atomic_write_bytes(c_abs, c_bytes)
                chapters.append(
                    ChapterArtifactRecord(
                        chapter_url=c_res_url,
                        relative_path=_to_posix_rel(kb_base_dir, c_abs),
                        size_bytes=len(c_bytes),
                        sha256=c_hash,
                        title=c_title or None,
                    )
                )
            except AcquisitionError:
                continue

    status, eligible = _status_from_validation(source, [])
    return DocumentMetadataRecord(
        doc_id=source.doc_id,
        version_identity=source.version_identity,
        title=source.title,
        authors=source.authors,
        publisher=source.publisher,
        publication_date=source.publication_date,
        revision=source.revision,
        source_url=source.source_url,
        resolved_url=resolved_url,
        retrieved_at_utc=now_utc,
        relative_path=_to_posix_rel(kb_base_dir, dest_abs),
        chapter_artifacts=tuple(chapters),
        format=source.expected_format,
        language=source.language,
        size_bytes=len(raw_bytes),
        sha256=new_hash,
        page_count=page_count,
        topic_categories=source.topic_categories,
        source_authority=source.source_authority,
        document_type=source.document_type,
        usage_permissions=source.usage_permissions,
        is_internal=False,
        validation_status=status,
        indexing_eligible=eligible,
        failure_reasons=(),
    )


def _flag_duplicate_hashes(records: List[DocumentMetadataRecord]) -> Tuple[DocumentMetadataRecord, ...]:
    seen_hashes: Dict[str, str] = {}
    out: List[DocumentMetadataRecord] = []
    for rec in records:
        if rec.sha256 is not None and rec.validation_status in (
            DocumentValidationStatus.VALIDATED_ACTIVE,
            DocumentValidationStatus.AWAITING_PERMISSION,
        ):
            prev_id = seen_hashes.get(rec.sha256)
            if prev_id is not None and prev_id != rec.doc_id:
                out.append(
                    rec.model_copy(
                        update={
                            "validation_status": DocumentValidationStatus.FAILED_VALIDATION,
                            "indexing_eligible": False,
                            "failure_reasons": rec.failure_reasons + (f"DUPLICATE_CONTENT_WITH:{prev_id}",),
                        }
                    )
                )
                continue
            seen_hashes[rec.sha256] = rec.doc_id
        out.append(rec)
    return tuple(out)


def acquire_corpus(
    doc_ids: Optional[Sequence[str]] = None,
    approve_updates: bool = False,
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    raw_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> CorpusReadinessReport:
    base_dir = kb_base_dir or config.KB_BASE_DIR
    r_dir = raw_dir or config.KB_RAW_DIR
    m_path = manifest_path or config.KB_MANIFEST_PATH
    sources = load_approved_sources(sources_path)
    existing_manifest = load_manifest(m_path)
    existing_map = {d.doc_id: d for d in existing_manifest.documents} if existing_manifest else {}
    target_set = set(doc_ids) if doc_ids else None
    if target_set is not None:
        known_ids = {s.doc_id for s in sources}
        unknown = sorted(target_set - known_ids)
        if unknown:
            raise KnowledgeBaseError(f"Unknown approved doc_id(s): {unknown}")

    now_utc = datetime.now(timezone.utc)
    timeout = httpx.Timeout(
        connect=config.KB_CONNECT_TIMEOUT_SECONDS,
        read=config.KB_READ_TIMEOUT_SECONDS,
        write=10.0,
        pool=10.0,
    )
    client = (
        client_factory()
        if client_factory is not None
        else httpx.Client(timeout=timeout, verify=True, follow_redirects=False)
    )
    records: List[DocumentMetadataRecord] = []
    try:
        for src in sources:
            prev = existing_map.get(src.doc_id)
            if target_set is not None and src.doc_id not in target_set:
                if prev is not None:
                    records.append(prev)
                elif src.is_internal:
                    records.append(_validate_internal_source(src, base_dir, now_utc))
                else:
                    records.append(
                        DocumentMetadataRecord(
                            doc_id=src.doc_id,
                            version_identity=src.version_identity,
                            title=src.title,
                            authors=src.authors,
                            publisher=src.publisher,
                            publication_date=src.publication_date,
                            revision=src.revision,
                            source_url=src.source_url,
                            format=src.expected_format,
                            language=src.language,
                            topic_categories=src.topic_categories,
                            source_authority=src.source_authority,
                            document_type=src.document_type,
                            usage_permissions=src.usage_permissions,
                            is_internal=False,
                            validation_status=DocumentValidationStatus.PENDING,
                            indexing_eligible=False,
                            failure_reasons=("NOT_REQUESTED_IN_TARGET_SET",),
                        )
                    )
                continue
            records.append(
                _acquire_single_source(src, prev, base_dir, r_dir, client, approve_updates, now_utc)
            )
    finally:
        client.close()

    deduped = _flag_duplicate_hashes(records)
    manifest = CorpusManifest(
        corpus_version=compute_corpus_version(deduped),
        generated_at_utc=now_utc,
        documents=deduped,
    )
    save_manifest_atomic(manifest, m_path)
    return build_readiness_report(manifest)


def import_document(
    doc_id: str,
    file_path: str,
    resolved_url: Optional[str] = None,
    approve_updates: bool = False,
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    raw_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> CorpusReadinessReport:
    base_dir = kb_base_dir or config.KB_BASE_DIR
    r_dir = raw_dir or config.KB_RAW_DIR
    m_path = manifest_path or config.KB_MANIFEST_PATH
    sources = load_approved_sources(sources_path)
    src_map = {s.doc_id: s for s in sources}
    if doc_id not in src_map:
        raise KnowledgeBaseError(f"Unknown approved doc_id: {doc_id!r}")
    src = src_map[doc_id]
    if src.is_internal:
        raise KnowledgeBaseError("Internal reference documents cannot be manually imported.")
    if not os.path.isfile(file_path):
        raise KnowledgeBaseError(f"Import source file does not exist: {file_path!r}")
    if os.path.getsize(file_path) > config.KB_MAX_DOWNLOAD_BYTES:
        raise KnowledgeBaseError("Import file exceeds KB_MAX_DOWNLOAD_BYTES.")

    with open(file_path, "rb") as f:
        raw_bytes = f.read()

    page_count, reasons = _validate_content_bytes(src, raw_bytes)
    if reasons:
        raise KnowledgeBaseError(f"Imported file failed validation: {','.join(reasons)}")

    new_hash = _sha256_bytes(raw_bytes)
    existing_manifest = load_manifest(m_path)
    existing_map = {d.doc_id: d for d in existing_manifest.documents} if existing_manifest else {}
    prev = existing_map.get(doc_id)
    if (
        prev is not None
        and prev.sha256 is not None
        and prev.sha256 != new_hash
        and prev.validation_status in (DocumentValidationStatus.VALIDATED_ACTIVE, DocumentValidationStatus.AWAITING_PERMISSION)
        and not approve_updates
    ):
        raise KnowledgeBaseError(
            f"Existing validated document differs (sha256={prev.sha256[:12]}). Pass approve_updates=True to replace."
        )

    ext = ".pdf" if src.expected_format == DocumentFormat.PDF else ".html"
    safe_name = _sanitize_filename(os.path.basename(file_path), ext)
    dest_abs = os.path.join(r_dir, doc_id, safe_name)
    _resolve_safe_path(base_dir, _to_posix_rel(base_dir, dest_abs))
    _atomic_write_bytes(dest_abs, raw_bytes)

    now_utc = datetime.now(timezone.utc)
    status, eligible = _status_from_validation(src, [])
    new_rec = DocumentMetadataRecord(
        doc_id=src.doc_id,
        version_identity=src.version_identity,
        title=src.title,
        authors=src.authors,
        publisher=src.publisher,
        publication_date=src.publication_date,
        revision=src.revision,
        source_url=src.source_url,
        resolved_url=resolved_url or src.source_url,
        retrieved_at_utc=now_utc,
        relative_path=_to_posix_rel(base_dir, dest_abs),
        format=src.expected_format,
        language=src.language,
        size_bytes=len(raw_bytes),
        sha256=new_hash,
        page_count=page_count,
        topic_categories=src.topic_categories,
        source_authority=src.source_authority,
        document_type=src.document_type,
        usage_permissions=src.usage_permissions,
        is_internal=False,
        validation_status=status,
        indexing_eligible=eligible,
        failure_reasons=(),
    )

    updated_records: List[DocumentMetadataRecord] = []
    for s in sources:
        if s.doc_id == doc_id:
            updated_records.append(new_rec)
        elif s.doc_id in existing_map:
            updated_records.append(existing_map[s.doc_id])
        elif s.is_internal:
            updated_records.append(_validate_internal_source(s, base_dir, now_utc))
        else:
            updated_records.append(
                DocumentMetadataRecord(
                    doc_id=s.doc_id,
                    version_identity=s.version_identity,
                    title=s.title,
                    authors=s.authors,
                    publisher=s.publisher,
                    publication_date=s.publication_date,
                    revision=s.revision,
                    source_url=s.source_url,
                    format=s.expected_format,
                    language=s.language,
                    topic_categories=s.topic_categories,
                    source_authority=s.source_authority,
                    document_type=s.document_type,
                    usage_permissions=s.usage_permissions,
                    is_internal=False,
                    validation_status=DocumentValidationStatus.UNAVAILABLE,
                    indexing_eligible=False,
                    failure_reasons=("NOT_ACQUIRED",),
                )
            )

    deduped = _flag_duplicate_hashes(updated_records)
    manifest = CorpusManifest(
        corpus_version=compute_corpus_version(deduped),
        generated_at_utc=now_utc,
        documents=deduped,
    )
    save_manifest_atomic(manifest, m_path)
    return build_readiness_report(manifest)


def validate_corpus_offline(
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> CorpusReadinessReport:
    base_dir = kb_base_dir or config.KB_BASE_DIR
    m_path = manifest_path or config.KB_MANIFEST_PATH
    sources = load_approved_sources(sources_path)
    existing_manifest = load_manifest(m_path)
    existing_map = {d.doc_id: d for d in existing_manifest.documents} if existing_manifest else {}
    now_utc = datetime.now(timezone.utc)

    validated: List[DocumentMetadataRecord] = []
    for src in sources:
        if src.is_internal:
            validated.append(_validate_internal_source(src, base_dir, now_utc))
            continue

        prev = existing_map.get(src.doc_id)
        if prev is None or not prev.relative_path:
            validated.append(
                DocumentMetadataRecord(
                    doc_id=src.doc_id,
                    version_identity=src.version_identity,
                    title=src.title,
                    authors=src.authors,
                    publisher=src.publisher,
                    publication_date=src.publication_date,
                    revision=src.revision,
                    source_url=src.source_url,
                    resolved_url=prev.resolved_url if prev else None,
                    retrieved_at_utc=prev.retrieved_at_utc if prev else None,
                    relative_path=None,
                    format=src.expected_format,
                    language=src.language,
                    topic_categories=src.topic_categories,
                    source_authority=src.source_authority,
                    document_type=src.document_type,
                    usage_permissions=src.usage_permissions,
                    is_internal=False,
                    validation_status=DocumentValidationStatus.UNAVAILABLE,
                    indexing_eligible=False,
                    failure_reasons=prev.failure_reasons if (prev and prev.failure_reasons) else ("LOCAL_FILE_NOT_ACQUIRED",),
                )
            )
            continue

        try:
            abs_path = _resolve_safe_path(base_dir, prev.relative_path)
        except PathSecurityError as exc:
            validated.append(
                prev.model_copy(
                    update={
                        "validation_status": DocumentValidationStatus.FAILED_VALIDATION,
                        "indexing_eligible": False,
                        "failure_reasons": (str(exc),),
                    }
                )
            )
            continue

        if not os.path.exists(abs_path):
            validated.append(
                prev.model_copy(
                    update={
                        "validation_status": DocumentValidationStatus.UNAVAILABLE,
                        "indexing_eligible": False,
                        "failure_reasons": ("LOCAL_FILE_MISSING",),
                    }
                )
            )
            continue

        with open(abs_path, "rb") as f:
            raw_bytes = f.read()
        actual_hash = _sha256_bytes(raw_bytes)
        reasons: List[str] = []
        if prev.sha256 is not None and actual_hash != prev.sha256:
            reasons.append("SHA256_MISMATCH")
        page_count, content_reasons = _validate_content_bytes(src, raw_bytes)
        reasons.extend(content_reasons)

        valid_chapters: List[ChapterArtifactRecord] = []
        for ch in prev.chapter_artifacts:
            try:
                ch_abs = _resolve_safe_path(base_dir, ch.relative_path)
                if not os.path.exists(ch_abs):
                    reasons.append(f"CHAPTER_MISSING:{ch.relative_path}")
                    continue
                with open(ch_abs, "rb") as cf:
                    ch_bytes = cf.read()
                if _sha256_bytes(ch_bytes) != ch.sha256:
                    reasons.append(f"CHAPTER_SHA256_MISMATCH:{ch.relative_path}")
                    continue
                valid_chapters.append(ch)
            except PathSecurityError as exc:
                reasons.append(str(exc))

        status, eligible = _status_from_validation(src, reasons)
        validated.append(
            prev.model_copy(
                update={
                    "title": src.title,
                    "authors": src.authors,
                    "publisher": src.publisher,
                    "publication_date": src.publication_date,
                    "revision": src.revision,
                    "topic_categories": src.topic_categories,
                    "source_authority": src.source_authority,
                    "document_type": src.document_type,
                    "usage_permissions": src.usage_permissions,
                    "size_bytes": len(raw_bytes),
                    "sha256": actual_hash,
                    "page_count": page_count,
                    "chapter_artifacts": tuple(valid_chapters),
                    "validation_status": status,
                    "indexing_eligible": eligible,
                    "failure_reasons": tuple(reasons),
                }
            )
        )

    deduped = _flag_duplicate_hashes(validated)
    manifest = CorpusManifest(
        corpus_version=compute_corpus_version(deduped),
        generated_at_utc=now_utc,
        documents=deduped,
    )
    save_manifest_atomic(manifest, m_path)
    return build_readiness_report(manifest)


def get_corpus_status(
    sources_path: Optional[str] = None,
    kb_base_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> CorpusReadinessReport:
    m_path = manifest_path or config.KB_MANIFEST_PATH
    existing = load_manifest(m_path)
    if existing is not None:
        return build_readiness_report(existing)
    return validate_corpus_offline(sources_path, kb_base_dir, m_path)
