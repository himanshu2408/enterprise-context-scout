"""Lossless LaTeX, Markdown, PDF, AsciiDoc, reST, and SGML document chunking API."""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final
from uuid import NAMESPACE_DNS, UUID, uuid4, uuid5

from context_scout.ingestion.markup_parsers import (
    _LATEX_REF_PREFIX_MAP as _LATEX_REF_PREFIX_MAP,
)
from context_scout.ingestion.markup_parsers import (
    _LICENSE_MARKERS as _LICENSE_MARKERS,
)
from context_scout.ingestion.markup_parsers import (
    _MATH_ENV_NAMES as _MATH_ENV_NAMES,
)
from context_scout.ingestion.markup_parsers import (
    DISPLAY_MATH_BLOCK_PATTERN as DISPLAY_MATH_BLOCK_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    LATEX_SECTION_PATTERN as LATEX_SECTION_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    LATEX_TABLE_PATTERN as LATEX_TABLE_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    MATH_BLOCK_PATTERN as MATH_BLOCK_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    MD_HEADING_PATTERN as MD_HEADING_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    MD_TABLE_ROW_PATTERN as MD_TABLE_ROW_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    MIN_PDF_CHAR_COUNT as MIN_PDF_CHAR_COUNT,
)
from context_scout.ingestion.markup_parsers import (
    MIN_PDF_CHUNK_COUNT as MIN_PDF_CHUNK_COUNT,
)
from context_scout.ingestion.markup_parsers import (
    MIN_TEX_CHAR_COUNT as MIN_TEX_CHAR_COUNT,
)
from context_scout.ingestion.markup_parsers import (
    PDF_MAGIC_BYTES as PDF_MAGIC_BYTES,
)
from context_scout.ingestion.markup_parsers import (
    PDF_SECTION_PATTERN as PDF_SECTION_PATTERN,
)
from context_scout.ingestion.markup_parsers import (
    ContentValidationResult as ContentValidationResult,
)
from context_scout.ingestion.markup_parsers import (
    DocumentChunk as DocumentChunk,
)
from context_scout.ingestion.markup_parsers import (
    LatexDocParser as LatexDocParser,
)
from context_scout.ingestion.markup_parsers import (
    MarkdownTableChunker as MarkdownTableChunker,
)
from context_scout.ingestion.markup_parsers import (
    ParsedSection as ParsedSection,
)
from context_scout.ingestion.markup_parsers import (
    PdfDocParser as PdfDocParser,
)
from context_scout.ingestion.markup_parsers import (
    clean_latex_artifacts as clean_latex_artifacts,
)
from context_scout.ingestion.markup_parsers import (
    estimate_tokens as estimate_tokens,
)
from context_scout.ingestion.markup_parsers import (
    is_license_or_stub_text as is_license_or_stub_text,
)
from context_scout.ingestion.markup_parsers import (
    validate_pdf_extraction as validate_pdf_extraction,
)
from context_scout.ingestion.markup_parsers import (
    validate_tex_source as validate_tex_source,
)
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, DocumentScope

logger = logging.getLogger(__name__)

_SGML_ENTITIES: Final[dict[str, str]] = {
    "&mdash;": "--",
    "&ndash;": "-",
    "&nbsp;": " ",
    "&hellip;": "...",
    "&lsquo;": "'",
    "&rsquo;": "'",
    "&ldquo;": '"',
    "&rdquo;": '"',
    "&copy;": "(c)",
    "&reg;": "(R)",
    "&trade;": "(TM)",
    "&productname;": "PostgreSQL",
}

_PATTERN_LANG_BY_SUFFIX: Final[dict[str, str]] = {
    ".sql": "sql",
    ".tf": "hcl",
    ".thrift": "thrift",
}


def strip_mdx_boilerplate(raw_text: str) -> str:
    """Strips top-level MDX import/export JSX lines outside code fences while keeping content."""
    if not raw_text.strip():
        return ""
    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_re = re.compile(r"^\s*(`{3,}|~{3,})")

    for line in raw_text.splitlines():
        if in_fence:
            out_lines.append(line)
            s = line.strip()
            if len(s) >= fence_len and set(s) == {fence_char}:
                in_fence = False
            continue
        fm = fence_re.match(line)
        if fm:
            marker = fm.group(1)
            in_fence = True
            fence_char = marker[0]
            fence_len = len(marker)
            out_lines.append(line)
            continue
        stripped = line.strip()
        if re.match(
            r"^(?:import\s+.+\s+from\s+['\"].+['\"]|export\s+(?:const|default|function)\b)",
            stripped,
        ):
            continue
        out_lines.append(line)
    return "\n".join(out_lines).strip()


def parse_asciidoc_to_markdown(raw_text: str) -> str:
    """Normalizes AsciiDoc headings and source blocks into Markdown for atomic chunking."""
    if not raw_text.strip():
        return ""
    out_lines: list[str] = []
    in_block = False
    pending_lang = ""
    lines = raw_text.splitlines()
    for line in lines:
        stripped = line.strip()
        if not in_block:
            if stripped.startswith(":") and stripped.endswith(":"):
                continue
            attr_match = re.match(r"^:([A-Za-z0-9_-]+):\s+.*$", stripped)
            if attr_match and not out_lines:
                continue
            src_match = re.match(r"^\[source\s*,?\s*([A-Za-z0-9_+-]*)\]$", stripped, re.IGNORECASE)
            if src_match:
                pending_lang = src_match.group(1).strip().lower()
                continue
            if stripped == "----":
                in_block = True
                out_lines.append(f"```{pending_lang}".rstrip())
                pending_lang = ""
                continue
            head_match = re.match(r"^(={1,4})\s+(.+)$", stripped)
            if head_match:
                level = len(head_match.group(1))
                out_lines.append(f"{'#' * level} {head_match.group(2).strip()}")
                continue
            out_lines.append(line)
        else:
            if stripped == "----":
                in_block = False
                out_lines.append("```")
            else:
                out_lines.append(line)
    if in_block:
        out_lines.append("```")
    return "\n".join(out_lines).strip()


def _unescape_sgml_text(raw: str) -> str:
    text = raw
    for ent, rep in _SGML_ENTITIES.items():
        text = text.replace(ent, rep)
    text = html.unescape(text)
    return re.sub(r"&([a-zA-Z][a-zA-Z0-9._-]{1,30});", r"\1", text)


_XML_UNSAFE_DECL_RE: Final[re.Pattern[str]] = re.compile(
    r"<!\s*(?:ENTITY|ELEMENT|ATTLIST|NOTATION)\b",
    re.IGNORECASE,
)
_XML_DOCTYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"<!\s*DOCTYPE\b([^>]{0,512})>",
    re.IGNORECASE | re.DOTALL,
)


def assert_safe_xml_sgml_declarations(raw_text: str, *, strict_xml: bool = False) -> None:
    """Rejects XML ENTITY/DTD declarations to prevent XXE/billion-laughs expansion (ECS-040)."""
    if not raw_text:
        return
    if _XML_UNSAFE_DECL_RE.search(raw_text):
        raise ValueError(
            "Blocked document containing forbidden <!ENTITY/<!ELEMENT/<!ATTLIST declaration."
        )
    stripped_l = raw_text.lstrip()
    is_xml = strict_xml or stripped_l.startswith("<?xml")
    for m in _XML_DOCTYPE_RE.finditer(raw_text):
        if is_xml:
            raise ValueError("Blocked XML document containing forbidden <!DOCTYPE declaration.")
        body = m.group(1)
        if (
            "[" in body
            or '"' in body
            or "'" in body
            or re.search(r"\b(?:SYSTEM|PUBLIC)\b", body, re.IGNORECASE)
        ):
            raise ValueError("Blocked document containing external/subset <!DOCTYPE declaration.")


def extract_sgml_docbook_text(raw_text: str) -> str:
    """Converts DocBook/SGML documentation to clean Markdown prose with fenced SQL blocks."""
    if not raw_text.strip():
        return ""
    assert_safe_xml_sgml_declarations(raw_text, strict_xml=False)
    text = re.sub(r"<!--.*?-->", " ", raw_text, flags=re.DOTALL)

    code_blocks: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        inner = re.sub(r"<[^>]+>", "", match.group(1))
        cleaned_code = _unescape_sgml_text(inner).strip("\n")
        token = f"\n__SGML_CODE_BLOCK_{len(code_blocks)}__\n"
        code_blocks.append(f"```sql\n{cleaned_code}\n```")
        return token

    text = re.sub(
        r"<(?:programlisting|screen|synopsis)\b[^>]*>(.*?)</(?:programlisting|screen|synopsis)>",
        _stash_code,
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    def _replace_heading(level: int) -> Callable[[re.Match[str]], str]:
        hashes = "#" * level

        def _inner(m: re.Match[str]) -> str:
            title_txt = _unescape_sgml_text(re.sub(r"<[^>]+>", " ", m.group(1))).strip()
            return f"\n{hashes} {title_txt}\n" if title_txt else "\n"

        return _inner

    text = re.sub(
        r"<(?:chapter|book|part|reference)\b[^>]*>\s*<title\b[^>]*>(.*?)</title>",
        _replace_heading(1),
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"<(?:sect1|refentry|refsect1)\b[^>]*>(?:\s*<refmeta>.*?</refmeta>)?\s*<(?:title|refentrytitle)\b[^>]*>(.*?)</(?:title|refentrytitle)>",
        _replace_heading(2),
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"<(?:sect2|sect3|refsect2|refsect3|formalpara)\b[^>]*>\s*<title\b[^>]*>(.*?)</title>",
        _replace_heading(3),
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"<glossentry\b[^>]*>\s*<glossterm\b[^>]*>(.*?)</glossterm>",
        _replace_heading(3),
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    text = re.sub(
        r"<title\b[^>]*>(.*?)</title>",
        _replace_heading(3),
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    text = re.sub(r"<listitem\b[^>]*>", "\n- ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"</(?:para|simpara|entry|row|listitem|sect[1-4]|chapter|refsect[1-3])>",
        "\n",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = _unescape_sgml_text(text)

    for idx, block in enumerate(code_blocks):
        text = text.replace(f"__SGML_CODE_BLOCK_{idx}__", f"\n{block}\n")

    cleaned_lines: list[str] = []
    in_fence = False
    for ln in text.splitlines():
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            cleaned_lines.append(ln.strip())
            continue
        if in_fence:
            cleaned_lines.append(ln.rstrip())
        else:
            collapsed = re.sub(r"[ \t]{2,}", " ", ln).strip()
            if collapsed or (cleaned_lines and cleaned_lines[-1] != ""):
                cleaned_lines.append(collapsed)
    return "\n".join(cleaned_lines).strip()


def parse_rst_to_markdown(raw_text: str) -> str:
    """Converts reStructuredText section underlines and code-block directives to Markdown."""
    if not raw_text.strip():
        return ""
    lines = raw_text.splitlines()
    out_lines: list[str] = []
    i = 0
    underline_levels = {"=": "#", "-": "##", "~": "###", "^": "####"}
    in_code_block = False
    code_indent = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if in_code_block:
            if not stripped:
                out_lines.append("")
                i += 1
                continue
            cur_indent = len(line) - len(line.lstrip(" "))
            if cur_indent >= code_indent and code_indent > 0:
                out_lines.append(line[code_indent:])
                i += 1
                continue
            in_code_block = False
            code_indent = 0
            out_lines.append("```")

        code_dir = re.match(
            r"^\.\.\s+(?:code-block|sourcecode)::\s*([A-Za-z0-9_+-]*)\s*$",
            stripped,
        )
        if code_dir:
            lang = code_dir.group(1).strip().lower()
            out_lines.append(f"```{lang}".rstrip())
            i += 1
            while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith(":")):
                i += 1
            if i < len(lines):
                code_indent = max(1, len(lines[i]) - len(lines[i].lstrip(" ")))
                in_code_block = True
            else:
                out_lines.append("```")
            continue

        if i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if (
                stripped
                and len(nxt) >= 3
                and len(set(nxt)) == 1
                and nxt[0] in underline_levels
                and len(nxt) >= min(len(stripped), 3)
            ):
                hashes = underline_levels[nxt[0]]
                out_lines.append(f"{hashes} {stripped}")
                i += 2
                continue

        out_lines.append(line)
        i += 1

    if in_code_block:
        out_lines.append("```")
    return "\n".join(out_lines).strip()


def _infer_title_and_heading(text: str, file_path: Path) -> tuple[str, str]:
    doc_title = file_path.stem.replace("_", " ").replace("-", " ").title()
    section_heading = "Overview"
    for ln in text.splitlines():
        s_ln = ln.strip()
        if s_ln.startswith("# "):
            doc_title = s_ln[2:].strip()
            break
        t_m = re.search(r"\\title\{([^\}]+)\}", s_ln)
        if t_m:
            doc_title = t_m.group(1).strip()
            break
    for ln in text.splitlines():
        s_ln = ln.strip()
        if s_ln.startswith("## "):
            section_heading = s_ln[3:].strip()
            break
        sec_m = re.search(r"\\section\*?\{([^\}]+)\}", s_ln)
        if sec_m:
            section_heading = sec_m.group(1).strip()
            break
    return doc_title, section_heading


def _infer_corpus_metadata(rel_path: str) -> dict[str, str]:
    parts = Path(rel_path).parts
    meta: dict[str, str] = {}
    for part in parts:
        if part in ("train", "eval_holdout"):
            meta["split"] = part
        elif part in (
            "STORAGE_LAKEHOUSE",
            "BATCH_MPP_ENGINES",
            "STREAMING_CDC",
            "MODELING_QUALITY_GOV",
        ):
            meta["sub_scope"] = part
    if "repos" in parts:
        idx = parts.index("repos")
        if idx + 1 < len(parts):
            meta["source_repo"] = parts[idx + 1]
    return meta


def chunk_custom_domain_document(
    *,
    file_path: Path,
    text: str,
    raw_bytes: bytes,
    domain_id: str,
    rel_path: str,
    blob_sha: str,
    min_chunk_tokens: int = 400,
    max_chunk_tokens: int = 800,
    tenant_id: UUID = DEFAULT_TENANT_ID,
) -> list[DocumentChunk]:
    """Splits any supported custom knowledge document into bounded 400-800 token DocumentChunks."""
    suffix = file_path.suffix.lower()
    if suffix in (".xml", ".xhtml", ".svg", ".drawio", ".html", ".htm", ".sgml", ".docbook"):
        assert_safe_xml_sgml_declarations(
            text, strict_xml=suffix in (".xml", ".xhtml", ".svg", ".drawio")
        )
    safe_slug = re.sub(r"[^A-Za-z0-9_.:/-]+", "_", rel_path)
    doc_id = f"{domain_id}:{safe_slug}"
    source_uri = f"urn:{domain_id}:{rel_path}"
    doc_title, default_heading = _infer_title_and_heading(text, file_path)
    chunks: list[DocumentChunk] = []

    if suffix == ".pdf" and raw_bytes.startswith(PDF_MAGIC_BYTES):
        from context_scout.ingestion.docling_extractor import get_doc_extractor

        extracted_pdf = get_doc_extractor().extract(raw_bytes, filename=file_path.name)
        if extracted_pdf.tables_markdown and extracted_pdf.markdown_text.strip():
            chunks = MarkdownTableChunker().parse_and_chunk(
                doc_id=doc_id,
                doc_title=doc_title,
                source_uri=source_uri,
                market_scope=DocumentScope.GLOBAL_MULTI,
                markdown_content=extracted_pdf.markdown_text,
                min_chunk_tokens=min_chunk_tokens,
                max_chunk_tokens=max_chunk_tokens,
            )
        if not chunks:
            chunks = PdfDocParser().chunk_pdf(
                doc_id=doc_id,
                doc_title=doc_title,
                source_uri=source_uri,
                market_scope=DocumentScope.GLOBAL_MULTI,
                pdf_bytes=raw_bytes,
                min_chunk_tokens=min_chunk_tokens,
                max_chunk_tokens=max_chunk_tokens,
            )
    elif suffix in (".docx", ".pptx", ".html", ".htm"):
        from context_scout.ingestion.docling_extractor import get_doc_extractor

        extracted_doc = get_doc_extractor().extract(
            raw_bytes if raw_bytes else text.encode("utf-8", errors="replace"),
            filename=file_path.name,
        )
        md_doc = extracted_doc.markdown_text.strip()
        if md_doc:
            doc_title, default_heading = _infer_title_and_heading(md_doc, file_path)
            chunks = MarkdownTableChunker().parse_and_chunk(
                doc_id=doc_id,
                doc_title=doc_title,
                source_uri=source_uri,
                market_scope=DocumentScope.GLOBAL_MULTI,
                markdown_content=md_doc,
                min_chunk_tokens=min_chunk_tokens,
                max_chunk_tokens=max_chunk_tokens,
            )
    elif suffix == ".tex":
        latex_parser = LatexDocParser()
        sections = latex_parser.parse_latex(text)
        chunks = latex_parser.chunk_paper(
            doc_id=doc_id,
            doc_title=doc_title,
            source_uri=source_uri,
            market_scope=DocumentScope.GLOBAL_MULTI,
            sections=sections,
            min_chunk_tokens=min_chunk_tokens,
            max_chunk_tokens=max_chunk_tokens,
        )
    elif suffix in (".md", ".mdx", ".adoc", ".sgml", ".rst"):
        if suffix == ".mdx":
            md_text = strip_mdx_boilerplate(text)
        elif suffix == ".adoc":
            md_text = parse_asciidoc_to_markdown(text)
        elif suffix == ".sgml":
            md_text = extract_sgml_docbook_text(text) if "<" in text and ">" in text else text
        elif suffix == ".rst":
            md_text = parse_rst_to_markdown(text)
        else:
            md_text = text
        doc_title, default_heading = _infer_title_and_heading(md_text, file_path)
        chunks = MarkdownTableChunker().parse_and_chunk(
            doc_id=doc_id,
            doc_title=doc_title,
            source_uri=source_uri,
            market_scope=DocumentScope.GLOBAL_MULTI,
            markdown_content=md_text,
            min_chunk_tokens=min_chunk_tokens,
            max_chunk_tokens=max_chunk_tokens,
        )
    elif suffix in _PATTERN_LANG_BY_SUFFIX:
        lang = _PATTERN_LANG_BY_SUFFIX[suffix]
        wrapped = f"# Reference Pattern: {rel_path}\n\n```{lang}\n{text.strip()}\n```"
        tok_count = estimate_tokens(wrapped)
        if tok_count <= max_chunk_tokens * 2:
            chunks = [
                DocumentChunk(
                    chunk_id=uuid4(),
                    doc_id=doc_id,
                    doc_title=f"{file_path.name} ({rel_path})",
                    source_uri=source_uri,
                    market_scope=DocumentScope.GLOBAL_MULTI,
                    section_heading=f"Reference Pattern ({lang})",
                    verbatim_content=wrapped,
                    formulas_latex=[],
                    tables_markdown=[],
                    token_count_approx=tok_count,
                )
            ]
        else:
            paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
            grouped: list[str] = []
            buf: list[str] = []
            buf_toks = 0
            for para in paragraphs:
                p_toks = estimate_tokens(para)
                if buf and buf_toks + p_toks > max_chunk_tokens and buf_toks >= min_chunk_tokens:
                    grouped.append("\n\n".join(buf))
                    buf = [para]
                    buf_toks = p_toks
                else:
                    buf.append(para)
                    buf_toks += p_toks
            if buf:
                grouped.append("\n\n".join(buf))
            for part_idx, part_txt in enumerate(grouped, start=1):
                part_md = (
                    f"# Reference Pattern: {rel_path} (Part {part_idx})\n\n"
                    f"```{lang}\n{part_txt}\n```"
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=uuid4(),
                        doc_id=doc_id,
                        doc_title=f"{file_path.name} ({rel_path})",
                        source_uri=source_uri,
                        market_scope=DocumentScope.GLOBAL_MULTI,
                        section_heading=f"Reference Pattern ({lang}) #{part_idx}",
                        verbatim_content=part_md,
                        formulas_latex=[],
                        tables_markdown=[],
                        token_count_approx=estimate_tokens(part_md),
                    )
                )

    if not chunks and text.strip():
        clean_fallback = text.strip()
        if suffix == ".html":
            clean_fallback = html.unescape(re.sub(r"<[^>]+>", " ", clean_fallback))
            clean_fallback = re.sub(r"\s{2,}", " ", clean_fallback).strip()
        if clean_fallback:
            chunks = LatexDocParser().chunk_paper(
                doc_id=doc_id,
                doc_title=doc_title,
                source_uri=source_uri,
                market_scope=DocumentScope.GLOBAL_MULTI,
                sections=[
                    ParsedSection(
                        heading=default_heading,
                        level=1,
                        content=clean_fallback,
                    )
                ],
                min_chunk_tokens=min_chunk_tokens,
                max_chunk_tokens=max_chunk_tokens,
            )

    extra_meta = _infer_corpus_metadata(rel_path)
    total_chunks = len(chunks)
    ns_domain = domain_id if tenant_id == DEFAULT_TENANT_ID else f"{tenant_id}:{domain_id}"
    finalized: list[DocumentChunk] = []
    for idx, ch in enumerate(chunks):
        det_uuid = uuid5(NAMESPACE_DNS, f"{ns_domain}:doc:{rel_path}:{idx}")
        heading = (
            ch.section_heading
            if ch.section_heading and ch.section_heading != "Main"
            else default_heading
        )
        chunk_meta: dict[str, object] = {
            "filename": file_path.name,
            "rel_path": rel_path,
            "blob_sha": blob_sha,
            "chunk_index": idx,
            "total_chunks": total_chunks,
            "source_format": suffix.lstrip("."),
            **extra_meta,
        }
        finalized.append(
            DocumentChunk(
                chunk_id=det_uuid,
                doc_id=ch.doc_id,
                doc_title=ch.doc_title,
                source_uri=ch.source_uri,
                market_scope=ch.market_scope,
                section_heading=heading,
                verbatim_content=ch.verbatim_content,
                formulas_latex=ch.formulas_latex,
                tables_markdown=ch.tables_markdown,
                token_count_approx=ch.token_count_approx,
                metadata_json=chunk_meta,
            )
        )
    return finalized


__all__ = [
    "DISPLAY_MATH_BLOCK_PATTERN",
    "LATEX_SECTION_PATTERN",
    "LATEX_TABLE_PATTERN",
    "MATH_BLOCK_PATTERN",
    "MD_HEADING_PATTERN",
    "MD_TABLE_ROW_PATTERN",
    "MIN_PDF_CHAR_COUNT",
    "MIN_PDF_CHUNK_COUNT",
    "MIN_TEX_CHAR_COUNT",
    "PDF_MAGIC_BYTES",
    "PDF_SECTION_PATTERN",
    "ContentValidationResult",
    "DocumentChunk",
    "LatexDocParser",
    "MarkdownTableChunker",
    "ParsedSection",
    "PdfDocParser",
    "assert_safe_xml_sgml_declarations",
    "chunk_custom_domain_document",
    "clean_latex_artifacts",
    "estimate_tokens",
    "extract_sgml_docbook_text",
    "is_license_or_stub_text",
    "parse_asciidoc_to_markdown",
    "parse_rst_to_markdown",
    "strip_mdx_boilerplate",
    "validate_pdf_extraction",
    "validate_tex_source",
]
