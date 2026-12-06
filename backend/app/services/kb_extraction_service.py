from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from bs4 import BeautifulSoup, Tag
except ImportError:  # Optional HTML extraction dependency
    BeautifulSoup = None  # type: ignore[assignment,misc]
    Tag = object  # type: ignore[assignment,misc]

try:
    from pypdf import PdfReader
except ImportError:  # Optional PDF extraction dependency
    PdfReader = None  # type: ignore[assignment,misc]

from app.models.knowledge_base import DocumentFormat, DocumentMetadataRecord
from app.models.knowledge_base_processing import (
    ContentKind,
    ExtractionQualityState,
    NormalizedSourceSegment,
    PageQualitySummary,
)
from app.services.kb_tokenizer_service import OfflineTokenizer
from app.services.knowledge_base_service import _resolve_safe_path, _sha256_bytes

EXTRACTION_VERSION = "1.1.0"
NORMALIZATION_VERSION = "1.1.0"

_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\r?\n([a-z]{2,})")
_REQ_ID_RE = re.compile(r"^(?:\d+(?:\.\d+)+|[A-Z]{2,}-\d+|REQ-\d+)\b")
_HEADING_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^\n]{2,100})$")
_CAPTION_RE = re.compile(r"^(?:Table|Figure|Fig\.|Equation)\s+\d+(?:[.-]\d+)*[:.\s]", re.IGNORECASE)
_MATH_CHARS_RE = re.compile(r"[=±×÷∑∫√≤≥≠≈Δμσπραβγθω]")
_BLANK_NOTICE_RE = re.compile(r"^(?:this\s+)?page\s+(?:is\s+)?intentionally\s+left\s+blank\.?$", re.IGNORECASE)
_PAGE_NUM_ONLY_RE = re.compile(r"^(?:[ivxlcdm]+|\d+|page\s+\d+(?:\s+of\s+\d+)?)$", re.IGNORECASE)
_TOC_DOT_LINE_RE = re.compile(r"\.{4,}\s*(?:[ivxlcdm]+|\d+)\s*$", re.IGNORECASE)
_MULTI_COL_BODY_RE = re.compile(r"\S.{9,}\s{4,}\S.{9,}")
_PUA_RE = re.compile(r"[\ue000-\uf8ff]")


def _segment_id(doc_id: str, artifact_sha: str, seq: int, norm_text: str) -> str:
    payload = f"{doc_id}|{artifact_sha}|{seq}|{norm_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def normalize_text_conservative(raw_text: str) -> Tuple[str, Tuple[str, ...]]:
    notes: List[str] = []
    nfc = unicodedata.normalize("NFC", raw_text)
    if nfc != raw_text:
        notes.append("UNICODE_NFC_NORMALIZED")
    text = nfc.replace("\r\n", "\n").replace("\r", "\n")
    repaired, n_hyp = _HYPHEN_WRAP_RE.subn(r"\1\2", text)
    if n_hyp > 0:
        notes.append(f"HYPHEN_WRAP_REPAIRED:{n_hyp}")
    lines = []
    for ln in repaired.split("\n"):
        if ln.lstrip().startswith("|"):
            lines.append(ln.strip())
        else:
            lines.append(re.sub(r"[ \t]+", " ", ln).strip())
    joined = "\n".join(lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return collapsed, tuple(notes)


def _is_non_substantive_pdf_block(
    norm_txt: str,
    page_num: int,
    doc: DocumentMetadataRecord,
) -> Optional[str]:
    low = norm_txt.lower().strip()
    if _BLANK_NOTICE_RE.match(low):
        return "INTENTIONALLY_BLANK_PAGE_NOTICE"
    if _PAGE_NUM_ONLY_RE.match(low):
        return "STANDALONE_PAGE_NUMBER"
    lines = [ln.strip() for ln in norm_txt.splitlines() if ln.strip()]
    if lines:
        if low.startswith(("table of contents", "list of figures", "list of tables")):
            return "TABLE_OF_CONTENTS"
        dot_lines = sum(1 for ln in lines if _TOC_DOT_LINE_RE.search(ln))
        if dot_lines >= 2 or (len(lines) >= 2 and dot_lines / len(lines) >= 0.4):
            return "TABLE_OF_CONTENTS"
    if page_num == 1 and len(norm_txt) < 350 and "." not in norm_txt:
        if any(
            tok in low
            for tok in (
                "national aeronautics and space administration",
                "office of the chief engineer",
                doc.version_identity.lower().replace("-", ""),
                "nasa-sp-",
            )
        ) or len(lines) <= 8:
            return "COVER_PAGE_BOILERPLATE"
    return None


def _is_valid_heading(line: str, doc: DocumentMetadataRecord) -> bool:
    st = line.strip()
    low = st.lower()
    if not st or len(st) > 110:
        return False
    if _BLANK_NOTICE_RE.match(low) or _PAGE_NUM_ONLY_RE.match(low) or _TOC_DOT_LINE_RE.search(st):
        return False
    if low in ("table of contents", "list of figures", "list of tables"):
        return False
    if low == doc.title.lower().strip():
        return False
    if _HEADING_NUM_RE.match(st):
        return True
    if st.isupper() and 4 <= len(st) <= 80 and not st.endswith(".") and any(ch.isalpha() for ch in st):
        return True
    return False


def _classify_block_and_quality(
    text: str,
    explicit_kind: Optional[ContentKind] = None,
) -> Tuple[ContentKind, ExtractionQualityState, Tuple[str, ...]]:
    warnings: List[str] = []
    q_state = ExtractionQualityState.RELIABLE

    if "\ufffd" in text:
        warnings.append("REPLACEMENT_CHARACTER_DETECTED")
        q_state = ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED
    if _PUA_RE.search(text):
        warnings.append("PRIVATE_USE_GLYPH_DETECTED")
        if q_state == ExtractionQualityState.RELIABLE:
            q_state = ExtractionQualityState.WARNINGS
    ctrl_cnt = sum(1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\t"))
    if ctrl_cnt > 0:
        warnings.append(f"CONTROL_CHARACTERS_DETECTED:{ctrl_cnt}")
        q_state = ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED

    low = text.lower()
    if explicit_kind is not None:
        kind = explicit_kind
    elif low.startswith(("warning:", "caution:", "note:", "important:", "disclaimer:")):
        kind = ContentKind.WARNING
    elif _CAPTION_RE.match(text):
        kind = ContentKind.CAPTION
    elif _REQ_ID_RE.match(text) or (" shall " in f" {low} " or " must " in f" {low} "):
        kind = ContentKind.REQUIREMENT
    elif "definition" in low[:40] or re.match(r"^[A-Za-z0-9 ()/-]{2,40}:\s+\S", text):
        kind = ContentKind.DEFINITION
    elif text.lstrip().startswith("|") and "\n|" in text:
        kind = ContentKind.TABLE
    elif len(_MATH_CHARS_RE.findall(text)) >= 2 and len(text) < 400:
        kind = ContentKind.EQUATION
    elif re.match(r"^(?:[-*•]|\d+[.)])\s+", text.lstrip()):
        kind = ContentKind.LIST_ITEM
    else:
        kind = ContentKind.PROSE

    if kind == ContentKind.EQUATION and ("\ufffd" in text or "??" in text or _PUA_RE.search(text)):
        warnings.append("UNRELIABLE_EQUATION_ENCODING")
        q_state = ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED
    elif kind == ContentKind.TABLE:
        rows = [r for r in text.splitlines() if r.strip().startswith("|")]
        if rows:
            col_counts = {r.count("|") for r in rows}
            if len(col_counts) > 2:
                warnings.append("AMBIGUOUS_TABLE_COLUMN_ALIGNMENT")
                q_state = ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED

    if q_state == ExtractionQualityState.RELIABLE and warnings:
        q_state = ExtractionQualityState.WARNINGS

    return kind, q_state, tuple(warnings)


def _split_pdf_page_blocks(page_text: str, doc: DocumentMetadataRecord) -> List[Tuple[str, Optional[ContentKind]]]:
    blocks: List[Tuple[str, Optional[ContentKind]]] = []
    raw_paras = re.split(r"\n\s*\n", page_text)
    for para in raw_paras:
        p = para.strip()
        if not p:
            continue
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if not lines:
            continue
        if len(lines) == 1 and _is_valid_heading(lines[0], doc):
            blocks.append((lines[0], ContentKind.HEADING))
        else:
            blocks.append(("\n".join(lines), None))
    return blocks


def extract_pdf_document(
    doc: DocumentMetadataRecord,
    kb_base_dir: str,
    tokenizer: OfflineTokenizer,
) -> Tuple[List[NormalizedSourceSegment], List[PageQualitySummary], List[str]]:
    assert doc.relative_path is not None
    assert doc.sha256 is not None
    abs_path = _resolve_safe_path(kb_base_dir, doc.relative_path)
    if PdfReader is None:
        raise ImportError("Optional dependency 'pypdf' is required to extract PDF documents.")
    reader = PdfReader(abs_path)
    total_pages = len(reader.pages)
    doc_warnings: List[str] = []

    raw_labels: List[Optional[str]] = []
    try:
        labels = list(reader.page_labels)
        if len(labels) == total_pages:
            raw_labels = [str(lb).strip() if lb is not None else None for lb in labels]
        else:
            raw_labels = [None] * total_pages
    except Exception:
        raw_labels = [None] * total_pages

    page_raw_texts: List[str] = []
    first_lines: Counter[str] = Counter()
    last_lines: Counter[str] = Counter()
    for page in reader.pages:
        txt = page.extract_text() or ""
        page_raw_texts.append(txt)
        non_empty = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if non_empty:
            first_lines[non_empty[0]] += 1
            last_lines[non_empty[-1]] += 1

    min_repeat = max(3, int(0.35 * total_pages)) if total_pages >= 4 else total_pages + 1
    repeated_headers = {ln for ln, cnt in first_lines.items() if cnt >= min_repeat and len(ln) <= 120}
    repeated_footers = {ln for ln, cnt in last_lines.items() if cnt >= min_repeat and len(ln) <= 120}
    if repeated_headers or repeated_footers:
        doc_warnings.append("REPEATED_HEADERS_OR_FOOTERS_STRIPPED")

    segments: List[NormalizedSourceSegment] = []
    page_summaries: List[PageQualitySummary] = []
    heading_stack: List[str] = []
    seq = 0

    for idx, raw_page in enumerate(page_raw_texts):
        page_num = idx + 1
        page_label = raw_labels[idx]
        lines = raw_page.splitlines()
        cleaned_lines: List[str] = []
        for li, ln in enumerate(lines):
            st = ln.strip()
            if li == 0 and st in repeated_headers:
                continue
            if li == len(lines) - 1 and st in repeated_footers:
                continue
            cleaned_lines.append(ln)
        cleaned_page = "\n".join(cleaned_lines).strip()

        if len(cleaned_page) < 20:
            seg_text = f"[Page {page_num} empty or image-only; no extractable text]"
            seg = NormalizedSourceSegment(
                segment_id=_segment_id(doc.doc_id, doc.sha256, seq, seg_text),
                doc_id=doc.doc_id,
                artifact_path=doc.relative_path,
                artifact_sha256=doc.sha256,
                artifact_url=doc.resolved_url or doc.source_url,
                page_number=page_num,
                page_label=page_label,
                heading_path=tuple(heading_stack),
                content_kind=ContentKind.PROSE,
                raw_text=raw_page,
                normalized_text=seg_text,
                segment_sha256=_sha256_bytes(seg_text.encode("utf-8")),
                quality_state=ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED,
                quality_warnings=("EMPTY_OR_IMAGE_ONLY_PAGE",),
                normalization_notes=(),
                sequence_index=seq,
                token_count=tokenizer.count_tokens(seg_text, add_special_tokens=False),
                char_count=len(seg_text),
                is_indexable=False,
                exclusion_reason="EMPTY_OR_IMAGE_ONLY_PAGE",
            )
            segments.append(seg)
            seq += 1
            page_summaries.append(
                PageQualitySummary(
                    page_number=page_num,
                    page_label=page_label,
                    char_count=len(cleaned_page),
                    segment_count=0,
                    status="empty_or_image_only",
                    warnings=("EMPTY_OR_IMAGE_ONLY_PAGE",),
                )
            )
            continue

        blocks = _split_pdf_page_blocks(cleaned_page, doc)
        page_seg_count = 0
        page_warns: List[str] = []
        multi_col_hits = sum(
            1
            for ln in cleaned_lines
            if not _TOC_DOT_LINE_RE.search(ln) and _MULTI_COL_BODY_RE.search(ln.strip())
        )
        if multi_col_hits >= 3:
            page_warns.append("POSSIBLE_MULTI_COLUMN_OR_TABULAR_LAYOUT")

        for blk_raw, explicit_kind in blocks:
            norm_txt, norm_notes = normalize_text_conservative(blk_raw)
            if not norm_txt:
                continue
            excl_reason = _is_non_substantive_pdf_block(norm_txt, page_num, doc)
            if excl_reason is not None:
                seg = NormalizedSourceSegment(
                    segment_id=_segment_id(doc.doc_id, doc.sha256, seq, norm_txt),
                    doc_id=doc.doc_id,
                    artifact_path=doc.relative_path,
                    artifact_sha256=doc.sha256,
                    artifact_url=doc.resolved_url or doc.source_url,
                    page_number=page_num,
                    page_label=page_label,
                    heading_path=tuple(heading_stack),
                    content_kind=ContentKind.PROSE,
                    raw_text=blk_raw,
                    normalized_text=norm_txt,
                    segment_sha256=_sha256_bytes(norm_txt.encode("utf-8")),
                    quality_state=ExtractionQualityState.RELIABLE,
                    quality_warnings=(),
                    normalization_notes=norm_notes,
                    sequence_index=seq,
                    token_count=tokenizer.count_tokens(norm_txt, add_special_tokens=False),
                    char_count=len(norm_txt),
                    is_indexable=False,
                    exclusion_reason=excl_reason,
                )
                segments.append(seg)
                seq += 1
                continue

            if explicit_kind == ContentKind.HEADING and _is_valid_heading(norm_txt, doc):
                heading_stack = [norm_txt[:120]]
            kind, q_state, blk_warns = _classify_block_and_quality(norm_txt, explicit_kind)
            all_warns = tuple(dict.fromkeys(list(blk_warns) + page_warns))
            sec_m = _HEADING_NUM_RE.match(heading_stack[-1]) if heading_stack else None
            sec_id = sec_m.group(1) if sec_m else None

            seg = NormalizedSourceSegment(
                segment_id=_segment_id(doc.doc_id, doc.sha256, seq, norm_txt),
                doc_id=doc.doc_id,
                artifact_path=doc.relative_path,
                artifact_sha256=doc.sha256,
                artifact_url=doc.resolved_url or doc.source_url,
                page_number=page_num,
                page_label=page_label,
                heading_path=tuple(heading_stack),
                section_id=sec_id,
                content_kind=kind,
                raw_text=blk_raw,
                normalized_text=norm_txt,
                segment_sha256=_sha256_bytes(norm_txt.encode("utf-8")),
                quality_state=q_state,
                quality_warnings=all_warns,
                normalization_notes=norm_notes,
                sequence_index=seq,
                token_count=tokenizer.count_tokens(norm_txt, add_special_tokens=False),
                char_count=len(norm_txt),
                is_indexable=True,
            )
            segments.append(seg)
            seq += 1
            page_seg_count += 1

        page_summaries.append(
            PageQualitySummary(
                page_number=page_num,
                page_label=page_label,
                char_count=len(cleaned_page),
                segment_count=page_seg_count,
                status="ok" if page_seg_count > 0 else "non_substantive_excluded",
                warnings=tuple(page_warns),
            )
        )

    return segments, page_summaries, doc_warnings


def _classify_html_table(table_tag: Tag) -> str:
    if table_tag.find("table") is not None or str(table_tag.get("role", "")).lower() == "presentation":
        return "layout"
    txt_low = " ".join(table_tag.get_text(" ", strip=True).split()).lower()
    if (
        "effective date:" in txt_low and "expiration date:" in txt_low and len(table_tag.find_all("tr")) <= 2
    ) or (
        "toc" in txt_low and "preface" in txt_low and "chapter" in txt_low
    ) or (
        "nodis" in txt_low and "chapter1" in txt_low
    ):
        return "navigation_or_banner"
    return "data"


def _table_to_markdown(table_tag: Tag) -> Tuple[str, bool]:
    rows_out: List[str] = []
    caption = table_tag.find("caption")
    if caption:
        cap_txt = " ".join(caption.get_text(" ", strip=True).split())
        if cap_txt:
            rows_out.append(f"Table Caption: {cap_txt}")

    trs = table_tag.find_all("tr", recursive=False)
    if not trs:
        trs = [tr for tr in table_tag.find_all("tr") if tr.find_parent("table") == table_tag]

    grid: List[List[Optional[str]]] = []
    max_cols = 0
    for tr in trs:
        row_cells: List[Optional[str]] = []
        col_idx = 0
        while len(grid) > 0 and col_idx < len(grid[-1]) and len(row_cells) == col_idx:
            row_cells.append(None)
        row_cells = []
        col_idx = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            val = " ".join(cell.get_text(" ", strip=True).split())
            try:
                cs = max(1, int(cell.get("colspan", 1)))
            except (TypeError, ValueError):
                cs = 1
            try:
                rs = max(1, int(cell.get("rowspan", 1)))
            except (TypeError, ValueError):
                rs = 1
            while col_idx < len(row_cells) and row_cells[col_idx] is not None:
                col_idx += 1
            for dc in range(cs):
                while len(row_cells) <= col_idx + dc:
                    row_cells.append(None)
                row_cells[col_idx + dc] = val if dc == 0 else ""
            if rs > 1:
                for dr in range(1, rs):
                    while len(grid) + 1 <= len(grid) + dr:
                        pass
            col_idx += cs
        max_cols = max(max_cols, len(row_cells))
        grid.append(row_cells)

    if not grid or max_cols == 0:
        return "", False

    padded_rows: List[List[str]] = []
    ambiguous = False
    raw_lengths = {len(r) for r in grid}
    if len(raw_lengths) > 2:
        ambiguous = True
    for r in grid:
        padded = [c if c is not None else "" for c in r] + [""] * (max_cols - len(r))
        if any(padded):
            padded_rows.append(padded)

    if not padded_rows:
        return "", False

    rows_out.append("| " + " | ".join(padded_rows[0]) + " |")
    rows_out.append("| " + " | ".join(["---"] * max_cols) + " |")
    for pr in padded_rows[1:]:
        rows_out.append("| " + " | ".join(pr) + " |")

    tfoot = table_tag.find("tfoot")
    if tfoot:
        ft_txt = " ".join(tfoot.get_text(" ", strip=True).split())
        if ft_txt:
            rows_out.append(f"Table Footnote: {ft_txt}")

    return "\n".join(rows_out), ambiguous


def _extract_single_html_artifact(
    doc: DocumentMetadataRecord,
    rel_path: str,
    artifact_sha: str,
    artifact_url: Optional[str],
    kb_base_dir: str,
    tokenizer: OfflineTokenizer,
    start_seq: int,
) -> List[NormalizedSourceSegment]:
    abs_path = _resolve_safe_path(kb_base_dir, rel_path)
    with open(abs_path, "rb") as f:
        raw_bytes = f.read()
    if _sha256_bytes(raw_bytes) != artifact_sha:
        raise ValueError(f"Artifact SHA-256 mismatch for {rel_path}")

    if BeautifulSoup is None:
        raise ImportError("Optional dependency 'beautifulsoup4' is required to extract HTML documents.")
    soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="replace"), "html.parser")
    for junk in soup.find_all(["script", "style", "noscript", "nav", "footer", "aside"]):
        junk.decompose()

    root = soup.find("main") or soup.find("article") or soup.find(id="content") or soup.body or soup
    segments: List[NormalizedSourceSegment] = []
    heading_stack: List[str] = []
    current_anchor: Optional[str] = None
    seq = start_seq
    nav_table_ids: set[int] = set()
    data_table_ids: set[int] = set()

    for tbl in root.find_all("table"):
        t_cls = _classify_html_table(tbl)
        if t_cls == "navigation_or_banner":
            nav_table_ids.add(id(tbl))
        elif t_cls == "data":
            data_table_ids.add(id(tbl))

    target_tags = root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "pre"])
    seen_texts: set[str] = set()

    for tag in target_tags:
        parent_tables = tag.find_parents("table")
        if any(id(pt) in nav_table_ids for pt in parent_tables):
            continue
        if tag.name != "table" and any(id(pt) in data_table_ids for pt in parent_tables):
            continue
        if tag.name == "table" and any(id(pt) in data_table_ids for pt in parent_tables):
            continue

        anchor = tag.get("id") or tag.get("name")
        if not anchor:
            a_tag = tag.find("a", attrs={"name": True}) or tag.find("a", attrs={"id": True})
            if a_tag:
                anchor = a_tag.get("name") or a_tag.get("id")
        if anchor:
            current_anchor = str(anchor).strip()

        if tag.name == "table":
            t_cls = _classify_html_table(tag)
            if t_cls == "navigation_or_banner":
                raw_nav = " ".join(tag.get_text(" ", strip=True).split())
                if raw_nav:
                    segments.append(
                        NormalizedSourceSegment(
                            segment_id=_segment_id(doc.doc_id, artifact_sha, seq, raw_nav),
                            doc_id=doc.doc_id,
                            artifact_path=rel_path,
                            artifact_sha256=artifact_sha,
                            artifact_url=artifact_url,
                            heading_path=tuple(heading_stack),
                            section_anchor=current_anchor,
                            content_kind=ContentKind.PROSE,
                            raw_text=raw_nav,
                            normalized_text=raw_nav,
                            segment_sha256=_sha256_bytes(raw_nav.encode("utf-8")),
                            quality_state=ExtractionQualityState.RELIABLE,
                            quality_warnings=(),
                            normalization_notes=(),
                            sequence_index=seq,
                            token_count=tokenizer.count_tokens(raw_nav, add_special_tokens=False),
                            char_count=len(raw_nav),
                            is_indexable=False,
                            exclusion_reason="HTML_NAVIGATION_OR_BANNER_TABLE",
                        )
                    )
                    seq += 1
                continue
            if t_cls == "layout":
                continue
            raw_blk, ambig = _table_to_markdown(tag)
            norm_txt, norm_notes = normalize_text_conservative(raw_blk)
            if len(norm_txt) < 15:
                continue
            kind, q_state, blk_warns = _classify_block_and_quality(norm_txt, ContentKind.TABLE)
            if ambig and "AMBIGUOUS_TABLE_COLUMN_ALIGNMENT" not in blk_warns:
                blk_warns = blk_warns + ("AMBIGUOUS_TABLE_COLUMN_ALIGNMENT",)
                q_state = ExtractionQualityState.MANUAL_INTERPRETATION_REQUIRED
            sec_m = _HEADING_NUM_RE.match(heading_stack[-1]) if heading_stack else None
            segments.append(
                NormalizedSourceSegment(
                    segment_id=_segment_id(doc.doc_id, artifact_sha, seq, norm_txt),
                    doc_id=doc.doc_id,
                    artifact_path=rel_path,
                    artifact_sha256=artifact_sha,
                    artifact_url=artifact_url,
                    heading_path=tuple(heading_stack),
                    section_id=sec_m.group(1) if sec_m else None,
                    section_anchor=current_anchor,
                    content_kind=kind,
                    raw_text=raw_blk,
                    normalized_text=norm_txt,
                    segment_sha256=_sha256_bytes(norm_txt.encode("utf-8")),
                    quality_state=q_state,
                    quality_warnings=blk_warns,
                    normalization_notes=norm_notes,
                    sequence_index=seq,
                    token_count=tokenizer.count_tokens(norm_txt, add_special_tokens=False),
                    char_count=len(norm_txt),
                    is_indexable=True,
                )
            )
            seq += 1
            continue

        if tag.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag.name[1])
            h_txt, _ = normalize_text_conservative(tag.get_text(" ", strip=True))
            if not h_txt or h_txt.lower() == doc.title.lower().strip():
                continue
            heading_stack = heading_stack[: max(0, level - 1)] + [h_txt[:120]]
            sec_m = _HEADING_NUM_RE.match(h_txt)
            segments.append(
                NormalizedSourceSegment(
                    segment_id=_segment_id(doc.doc_id, artifact_sha, seq, h_txt),
                    doc_id=doc.doc_id,
                    artifact_path=rel_path,
                    artifact_sha256=artifact_sha,
                    artifact_url=artifact_url,
                    heading_path=tuple(heading_stack),
                    section_id=sec_m.group(1) if sec_m else None,
                    section_anchor=current_anchor,
                    content_kind=ContentKind.HEADING,
                    raw_text=h_txt,
                    normalized_text=h_txt,
                    segment_sha256=_sha256_bytes(h_txt.encode("utf-8")),
                    quality_state=ExtractionQualityState.RELIABLE,
                    quality_warnings=(),
                    normalization_notes=(),
                    sequence_index=seq,
                    token_count=tokenizer.count_tokens(h_txt, add_special_tokens=False),
                    char_count=len(h_txt),
                    is_indexable=True,
                )
            )
            seq += 1
            continue

        if tag.name == "pre":
            raw_blk = tag.get_text("\n", strip=True)
            explicit_kind: Optional[ContentKind] = ContentKind.CODE_BLOCK
        elif tag.name == "li":
            raw_blk = f"- {tag.get_text(' ', strip=True)}"
            explicit_kind = ContentKind.LIST_ITEM
        else:
            raw_blk = tag.get_text(" ", strip=True)
            explicit_kind = None

        norm_txt, norm_notes = normalize_text_conservative(raw_blk)
        if len(norm_txt) < 15:
            continue
        if norm_txt in seen_texts and len(norm_txt) < 120:
            continue
        seen_texts.add(norm_txt)

        kind, q_state, blk_warns = _classify_block_and_quality(norm_txt, explicit_kind)
        sec_m = _HEADING_NUM_RE.match(heading_stack[-1]) if heading_stack else None

        segments.append(
            NormalizedSourceSegment(
                segment_id=_segment_id(doc.doc_id, artifact_sha, seq, norm_txt),
                doc_id=doc.doc_id,
                artifact_path=rel_path,
                artifact_sha256=artifact_sha,
                artifact_url=artifact_url,
                heading_path=tuple(heading_stack),
                section_id=sec_m.group(1) if sec_m else None,
                section_anchor=current_anchor,
                content_kind=kind,
                raw_text=raw_blk,
                normalized_text=norm_txt,
                segment_sha256=_sha256_bytes(norm_txt.encode("utf-8")),
                quality_state=q_state,
                quality_warnings=blk_warns,
                normalization_notes=norm_notes,
                sequence_index=seq,
                token_count=tokenizer.count_tokens(norm_txt, add_special_tokens=False),
                char_count=len(norm_txt),
                is_indexable=True,
            )
        )
        seq += 1

    return segments


def extract_html_document(
    doc: DocumentMetadataRecord,
    kb_base_dir: str,
    tokenizer: OfflineTokenizer,
) -> Tuple[List[NormalizedSourceSegment], int, List[str]]:
    assert doc.relative_path is not None
    assert doc.sha256 is not None
    all_segs = _extract_single_html_artifact(
        doc,
        doc.relative_path,
        doc.sha256,
        doc.resolved_url or doc.source_url,
        kb_base_dir,
        tokenizer,
        start_seq=0,
    )
    extracted_artifacts = 1
    warnings: List[str] = []
    seen_ch_hashes: set[str] = {doc.sha256}
    for ch in doc.chapter_artifacts:
        if ch.sha256 in seen_ch_hashes:
            warnings.append(f"DUPLICATE_CHAPTER_ARTIFACT_SKIPPED:{ch.relative_path}")
            extracted_artifacts += 1
            continue
        seen_ch_hashes.add(ch.sha256)
        ch_segs = _extract_single_html_artifact(
            doc,
            ch.relative_path,
            ch.sha256,
            ch.chapter_url,
            kb_base_dir,
            tokenizer,
            start_seq=len(all_segs),
        )
        all_segs.extend(ch_segs)
        extracted_artifacts += 1
    return all_segs, extracted_artifacts, warnings


def extract_markdown_document(
    doc: DocumentMetadataRecord,
    kb_base_dir: str,
    tokenizer: OfflineTokenizer,
) -> Tuple[List[NormalizedSourceSegment], List[str]]:
    assert doc.relative_path is not None
    assert doc.sha256 is not None
    abs_path = _resolve_safe_path(kb_base_dir, doc.relative_path)
    with open(abs_path, "r", encoding="utf-8") as f:
        raw_md = f.read()

    segments: List[NormalizedSourceSegment] = []
    heading_stack: List[str] = []
    seq = 0
    lines = raw_md.splitlines()
    i = 0
    buf: List[str] = []

    def _flush_buf(explicit_kind: Optional[ContentKind] = None) -> None:
        nonlocal seq
        if not buf:
            return
        blk_raw = "\n".join(buf).strip()
        buf.clear()
        if not blk_raw or blk_raw == "---":
            return
        norm_txt, norm_notes = normalize_text_conservative(blk_raw)
        if not norm_txt:
            return
        kind, q_state, blk_warns = _classify_block_and_quality(norm_txt, explicit_kind)
        sec_m = _HEADING_NUM_RE.match(heading_stack[-1]) if heading_stack else None
        segments.append(
            NormalizedSourceSegment(
                segment_id=_segment_id(doc.doc_id, doc.sha256, seq, norm_txt),
                doc_id=doc.doc_id,
                artifact_path=doc.relative_path,
                artifact_sha256=doc.sha256,
                artifact_url=None,
                heading_path=tuple(heading_stack),
                section_id=sec_m.group(1) if sec_m else None,
                content_kind=kind,
                raw_text=blk_raw,
                normalized_text=norm_txt,
                segment_sha256=_sha256_bytes(norm_txt.encode("utf-8")),
                quality_state=q_state,
                quality_warnings=blk_warns,
                normalization_notes=norm_notes,
                sequence_index=seq,
                token_count=tokenizer.count_tokens(norm_txt, add_special_tokens=False),
                char_count=len(norm_txt),
                is_indexable=True,
            )
        )
        seq += 1

    while i < len(lines):
        ln = lines[i]
        hm = re.match(r"^(#{1,6})\s+(.+)$", ln)
        if hm:
            _flush_buf()
            level = len(hm.group(1))
            h_txt, _ = normalize_text_conservative(hm.group(2).strip())
            if h_txt.lower() != doc.title.lower().strip():
                heading_stack = heading_stack[: max(0, level - 1)] + [h_txt[:120]]
            buf.append(h_txt)
            _flush_buf(ContentKind.HEADING)
            i += 1
            continue
        if ln.strip().startswith("```"):
            _flush_buf()
            code_lines = [ln]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                code_lines.append(lines[i])
                i += 1
            buf.extend(code_lines)
            _flush_buf(ContentKind.CODE_BLOCK)
            continue
        if not ln.strip():
            _flush_buf()
            i += 1
            continue
        buf.append(ln)
        i += 1
    _flush_buf()

    return segments, []


def extract_document_segments(
    doc: DocumentMetadataRecord,
    kb_base_dir: str,
    tokenizer: OfflineTokenizer,
) -> Tuple[List[NormalizedSourceSegment], List[PageQualitySummary], int, List[str]]:
    if doc.format == DocumentFormat.PDF:
        segs, page_sums, warns = extract_pdf_document(doc, kb_base_dir, tokenizer)
        return segs, page_sums, len(page_sums), warns
    if doc.format == DocumentFormat.HTML:
        segs, art_cnt, warns = extract_html_document(doc, kb_base_dir, tokenizer)
        return segs, [], art_cnt, warns
    if doc.format == DocumentFormat.MARKDOWN:
        segs, warns = extract_markdown_document(doc, kb_base_dir, tokenizer)
        return segs, [], 1, warns
    raise ValueError(f"Unsupported format: {doc.format}")
