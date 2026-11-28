"""LaTeX, Markdown table, and PDF structural parsers with formula preservation."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final
from uuid import UUID, uuid4

import pypdf.errors
from pypdf import PdfReader

from context_scout.db.repositories import DocChunkRecord
from context_scout.schemas.contracts import DocumentScope

logger = logging.getLogger(__name__)


_MATH_ENV_NAMES = (
    r"equation|equation\*|align|align\*|gather|gather\*|multline|multline\*|flalign|flalign\*|"
    r"eqnarray|eqnarray\*"
)

# Display-only math block pattern (excludes inline $...$ so sentences are never split mid-sentence)
DISPLAY_MATH_BLOCK_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(\\begin\{{(?:{_MATH_ENV_NAMES})\}}.*?\\end\{{(?:{_MATH_ENV_NAMES})\}}|"
    r"\\\[.*?\\\]|"
    r"\$\$.*?\$\$)",
    re.DOTALL,
)

# Atomic math block pattern: \begin{equation}...\end{equation}, \[...\], $$...$$, $...$
MATH_BLOCK_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(\\begin\{{(?:{_MATH_ENV_NAMES})\}}.*?\\end\{{(?:{_MATH_ENV_NAMES})\}}|"
    r"\\\[.*?\\\]|"
    r"\$\$.*?\$\$|"
    r"(?<!\\)\$(?!\d+\s)[^\$\n]+?(?<!\\)\$)",
    re.DOTALL,
)

_LATEX_REF_PREFIX_MAP: Final[dict[str, str]] = {
    "fig": "Figure",
    "figure": "Figure",
    "tab": "Table",
    "table": "Table",
    "sec": "Section",
    "section": "Section",
    "subsec": "Section",
    "eq": "Equation",
    "eqn": "Equation",
    "thm": "Theorem",
    "lem": "Lemma",
    "lemma": "Lemma",
    "prop": "Proposition",
    "cor": "Corollary",
    "def": "Definition",
    "alg": "Algorithm",
    "app": "Appendix",
}

_LICENSE_MARKERS: Final[tuple[str, ...]] = (
    "apache license",
    "licensed to the apache software foundation",
    "spdx-license-identifier",
    "without warranties or conditions of any kind",
    "limitations under the license",
    "permission is hereby granted, free of charge",
    "redistribution and use in source and binary forms",
)


def clean_latex_artifacts(text: str) -> str:
    """Strips \\label{...} and expands \\cref/\\autoref/\\ref macros into readable text."""
    cleaned = re.sub(r"\\label\{[^}]*\}", "", text)

    def _expand_ref(match: re.Match[str]) -> str:
        macro = match.group(1).lower()
        target = match.group(2).strip()
        if ":" in target:
            prefix, label = target.split(":", 1)
            human_prefix = _LATEX_REF_PREFIX_MAP.get(prefix.lower(), prefix.capitalize())
            return f"{human_prefix} {label}"
        if macro == "eqref":
            return f"Equation ({target})"
        return target

    cleaned = re.sub(
        r"\\(cref|Cref|autoref|eqref|ref)\{([^}]+)\}",
        _expand_ref,
        cleaned,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def is_license_or_stub_text(text: str) -> bool:
    """Returns True if text is empty, punctuation-only stub, or pure license boilerplate."""
    stripped = text.strip()
    if not stripped:
        return True
    # Strip markdown frontmatter/separators when checking substance
    body_only = re.sub(r"^---.*?---\s*", "", stripped, flags=re.DOTALL).strip()
    if not body_only or len(re.findall(r"[A-Za-z0-9]", body_only)) < 12:
        return True

    low = body_only.lower()
    if any(marker in low for marker in _LICENSE_MARKERS):
        non_license_lines = [
            ln.strip()
            for ln in body_only.splitlines()
            if ln.strip()
            and not any(
                m in ln.lower()
                for m in (
                    *_LICENSE_MARKERS,
                    "http://www.apache.org/licenses",
                    "https://www.apache.org/licenses",
                    "copyright ",
                    "see the license for the specific",
                    "you may obtain a copy of the license",
                    "unless required by applicable law",
                    "distributed under the license is distributed",
                )
            )
            and ln.strip() not in ("---", "```")
        ]
        remaining = " ".join(non_license_lines).strip()
        if len(remaining) < 140 or len(re.findall(r"[A-Za-z]{3,}", remaining)) < 20:
            return True
    return False


# Atomic LaTeX tabular pattern
LATEX_TABLE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\\begin\{table\*?\}.*?\\end\{table\*?\}|"
    r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}",
    re.DOTALL,
)

# LaTeX section headers
LATEX_SECTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\\(section|subsection|subsubsection)\*?\{([^}]+)\}",
    re.IGNORECASE,
)

# Markdown section headers
MD_HEADING_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(#{1,4})\s+(.+)$",
    re.MULTILINE,
)

# Markdown table row pattern
MD_TABLE_ROW_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*\|?[^|\r\n]*(?:\|[^|\r\n]*)+\|?\s*$",
    re.MULTILINE,
)


def estimate_tokens(text: str) -> int:
    """Estimates LLM token count using word and symbol tokenization (approx 1.25 tokens/word)."""
    if not text.strip():
        return 0
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return max(1, len(tokens))


@dataclass(frozen=True)
class ParsedSection:
    """A semantic section extracted from a research paper."""

    heading: str
    level: int  # 1 for section, 2 for subsection, 3 for subsubsection
    content: str
    formulas_latex: list[str] = field(default_factory=list)
    tables_markdown: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DocumentChunk:
    """A bounded document chunk with guaranteed formula and table preservation."""

    chunk_id: UUID
    doc_id: str
    doc_title: str
    source_uri: str
    market_scope: DocumentScope | str
    section_heading: str
    verbatim_content: str
    formulas_latex: list[str]
    tables_markdown: list[str]
    token_count_approx: int
    metadata_json: dict[str, object] = field(default_factory=dict)

    def to_doc_chunk_record(
        self,
        domain_id: str,
        contextual_header: str,
        allowed_scopes: list[str],
        embedding: list[float],
        authority_weight: float = 1.0,
        published_date: date | None = None,
    ) -> DocChunkRecord:
        """Converts chunk to database record for storage and search."""
        return DocChunkRecord(
            chunk_id=self.chunk_id,
            domain_id=domain_id,
            doc_id=self.doc_id,
            doc_title=self.doc_title,
            source_uri=self.source_uri,
            market_scope=self.market_scope,
            published_date=published_date,
            authority_weight=authority_weight,
            section_heading=self.section_heading,
            contextual_header=contextual_header,
            verbatim_content=self.verbatim_content,
            metadata_json=self.metadata_json,
            allowed_scopes=allowed_scopes,
            embedding=embedding,
        )


PDF_MAGIC_BYTES: Final[bytes] = b"%PDF-"
MIN_PDF_CHAR_COUNT: Final[int] = 3000
MIN_PDF_CHUNK_COUNT: Final[int] = 3
MIN_TEX_CHAR_COUNT: Final[int] = 3000


@dataclass(frozen=True)
class ContentValidationResult:
    """Validation result for extracted document sources."""

    is_valid: bool
    char_count: int
    chunk_count: int
    error_message: str | None = None


def validate_pdf_extraction(
    pdf_bytes: bytes,
    extracted_text: str,
    chunks: list[DocumentChunk],
    min_chars: int = MIN_PDF_CHAR_COUNT,
    min_chunks: int = MIN_PDF_CHUNK_COUNT,
) -> ContentValidationResult:
    """Validates that PDF bytes begin with %PDF-, yield >= min_chars and >= min_chunks."""
    if not pdf_bytes.startswith(PDF_MAGIC_BYTES):
        return ContentValidationResult(
            is_valid=False,
            char_count=len(extracted_text),
            chunk_count=len(chunks),
            error_message="Invalid PDF header: missing %PDF- magic bytes",
        )
    clean_text = extracted_text.strip()
    if len(clean_text) < min_chars:
        return ContentValidationResult(
            is_valid=False,
            char_count=len(clean_text),
            chunk_count=len(chunks),
            error_message=(
                f"Extracted characters ({len(clean_text)}) below minimum required ({min_chars})"
            ),
        )
    if len(chunks) < min_chunks:
        return ContentValidationResult(
            is_valid=False,
            char_count=len(clean_text),
            chunk_count=len(chunks),
            error_message=(
                f"Generated chunks ({len(chunks)}) below minimum required ({min_chunks})"
            ),
        )
    return ContentValidationResult(
        is_valid=True,
        char_count=len(clean_text),
        chunk_count=len(chunks),
        error_message=None,
    )


def validate_tex_source(
    tex_content: str,
    min_chars: int = MIN_TEX_CHAR_COUNT,
) -> ContentValidationResult:
    """Validates that LaTeX source yields >= min_chars characters."""
    clean_tex = tex_content.strip()
    if len(clean_tex) < min_chars:
        return ContentValidationResult(
            is_valid=False,
            char_count=len(clean_tex),
            chunk_count=0,
            error_message=(
                f"LaTeX content length ({len(clean_tex)}) below minimum required ({min_chars})"
            ),
        )
    return ContentValidationResult(
        is_valid=True,
        char_count=len(clean_tex),
        chunk_count=0,
        error_message=None,
    )


class LatexDocParser:
    """Structure-aware LaTeX parser with lossless mathematical equation and table chunking."""

    def validate_source(
        self,
        tex_content: str,
        min_chars: int = 3000,
    ) -> ContentValidationResult:
        """Validates that LaTeX source satisfies the minimum length requirement."""
        return validate_tex_source(tex_content, min_chars=min_chars)

    def parse_latex(self, tex_content: str) -> list[ParsedSection]:
        """Parses LaTeX into structured sections while preserving mathematical formulas."""
        # Strip document wrapper if present
        body = tex_content
        doc_match = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex_content, re.DOTALL)
        if doc_match:
            body = doc_match.group(1)
            # Strip any nested \begin{document} / \end{document} and duplicate \documentclass
            body = re.sub(r"\\documentclass\s*(?:\[[^\]]*\])?\s*\{[^}]*\}", "", body)
            body = re.sub(r"\\(?:begin|end)\s*\{document\}", "", body)

        body = clean_latex_artifacts(body)

        matches = list(LATEX_SECTION_PATTERN.finditer(body))
        if not matches:
            formulas = MATH_BLOCK_PATTERN.findall(body)
            tables = LATEX_TABLE_PATTERN.findall(body)
            return [
                ParsedSection(
                    heading="Document Body",
                    level=1,
                    content=body.strip(),
                    formulas_latex=formulas,
                    tables_markdown=tables,
                )
            ]

        sections: list[ParsedSection] = []
        # Any text before the first section heading
        first_start = matches[0].start()
        if first_start > 0:
            preamble_content = body[:first_start].strip()
            if preamble_content:
                sections.append(
                    ParsedSection(
                        heading="Preamble / Abstract",
                        level=1,
                        content=preamble_content,
                        formulas_latex=MATH_BLOCK_PATTERN.findall(preamble_content),
                        tables_markdown=LATEX_TABLE_PATTERN.findall(preamble_content),
                    )
                )

        level_map = {"section": 1, "subsection": 2, "subsubsection": 3}
        for i, match in enumerate(matches):
            kind = match.group(1).lower()
            heading_text = match.group(2).strip()
            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            sec_body = body[start_pos:end_pos].strip()

            formulas = MATH_BLOCK_PATTERN.findall(sec_body)
            tables = LATEX_TABLE_PATTERN.findall(sec_body)

            sections.append(
                ParsedSection(
                    heading=heading_text,
                    level=level_map.get(kind, 1),
                    content=sec_body,
                    formulas_latex=formulas,
                    tables_markdown=tables,
                )
            )

        return sections

    def _split_into_atomic_blocks(self, text: str) -> list[str]:
        """Splits content into atomic blocks: display equations and tables remain unbroken.

        Inline $...$ math stays attached to its surrounding paragraph so sentences
        are never severed mid-sentence.
        """
        blocks: list[str] = []
        pos = 0

        # Pattern matching either a display LaTeX math environment or a LaTeX table
        combined_pattern = re.compile(
            rf"({DISPLAY_MATH_BLOCK_PATTERN.pattern}|{LATEX_TABLE_PATTERN.pattern})",
            re.DOTALL,
        )

        def _append_paragraphs(segment: str) -> None:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", segment) if p.strip()]
            for para in paragraphs:
                # If a paragraph begins with dangling punctuation immediately after a display
                # equation (e.g. ". It remains..." or ", where..."), keep the punctuation
                # attached to the preceding block or merge short continuations.
                if blocks and re.match(r"^[.,;:!?)\]]+", para):
                    punct_match = re.match(r"^([.,;:!?)\]]+)\s*(.*)$", para, re.DOTALL)
                    if punct_match:
                        blocks[-1] = f"{blocks[-1]}{punct_match.group(1)}"
                        rest = punct_match.group(2).strip()
                        if rest:
                            blocks.append(rest)
                        continue
                blocks.append(para)

        for match in combined_pattern.finditer(text):
            preceding = text[pos : match.start()].strip()
            if preceding:
                _append_paragraphs(preceding)

            # Atomic block (display equation or table)
            block = match.group(0).strip()
            if block:
                blocks.append(block)
            pos = match.end()

        trailing = text[pos:].strip()
        if trailing:
            _append_paragraphs(trailing)

        return blocks

    def chunk_paper(
        self,
        doc_id: str,
        doc_title: str,
        source_uri: str,
        market_scope: DocumentScope | str,
        sections: list[ParsedSection],
        min_chunk_tokens: int = 400,
        max_chunk_tokens: int = 800,
    ) -> list[DocumentChunk]:
        """Chunks parsed sections into 400-800 token chunks without splitting formulas."""
        chunks: list[DocumentChunk] = []

        # Track hierarchical breadcrumb
        breadcrumb_stack: list[tuple[int, str]] = []

        for sec in sections:
            # Update breadcrumb stack
            while breadcrumb_stack and breadcrumb_stack[-1][0] >= sec.level:
                breadcrumb_stack.pop()
            breadcrumb_stack.append((sec.level, sec.heading))
            full_heading = " > ".join(h for _, h in breadcrumb_stack)

            blocks = self._split_into_atomic_blocks(sec.content)
            if not blocks:
                continue

            current_blocks: list[str] = []
            current_tokens = 0

            for block in blocks:
                block_tokens = estimate_tokens(block)

                # If adding this block exceeds max_chunk_tokens and we already have content
                if (
                    current_tokens + block_tokens > max_chunk_tokens
                    and current_tokens >= min_chunk_tokens
                ):
                    chunk_text = "\n\n".join(current_blocks)
                    if not is_license_or_stub_text(chunk_text):
                        chunks.append(
                            DocumentChunk(
                                chunk_id=uuid4(),
                                doc_id=doc_id,
                                doc_title=doc_title,
                                source_uri=source_uri,
                                market_scope=market_scope,
                                section_heading=full_heading,
                                verbatim_content=chunk_text,
                                formulas_latex=MATH_BLOCK_PATTERN.findall(chunk_text),
                                tables_markdown=LATEX_TABLE_PATTERN.findall(chunk_text),
                                token_count_approx=current_tokens,
                            )
                        )
                    current_blocks = [block]
                    current_tokens = block_tokens
                else:
                    current_blocks.append(block)
                    current_tokens += block_tokens

            if current_blocks:
                chunk_text = "\n\n".join(current_blocks)
                if not is_license_or_stub_text(chunk_text):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=uuid4(),
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_uri=source_uri,
                            market_scope=market_scope,
                            section_heading=full_heading,
                            verbatim_content=chunk_text,
                            formulas_latex=MATH_BLOCK_PATTERN.findall(chunk_text),
                            tables_markdown=LATEX_TABLE_PATTERN.findall(chunk_text),
                            token_count_approx=current_tokens,
                        )
                    )

        return chunks


class MarkdownTableChunker:
    """Structure-aware Markdown chunker keeping pipe tables intact."""

    def parse_and_chunk(
        self,
        doc_id: str,
        doc_title: str,
        source_uri: str,
        market_scope: DocumentScope | str,
        markdown_content: str,
        min_chunk_tokens: int = 400,
        max_chunk_tokens: int = 800,
    ) -> list[DocumentChunk]:
        """Chunks Markdown text ensuring pipe tables are never split."""
        lines = markdown_content.splitlines()
        chunks: list[DocumentChunk] = []

        current_heading = "Main"
        current_lines: list[str] = []
        current_tokens = 0
        in_table = False
        table_lines: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0
        fence_lines: list[str] = []

        def flush_chunk() -> None:
            nonlocal current_lines, current_tokens
            if current_lines:
                chunk_text = "\n".join(current_lines).strip()
                if chunk_text and not is_license_or_stub_text(chunk_text):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=uuid4(),
                            doc_id=doc_id,
                            doc_title=doc_title,
                            source_uri=source_uri,
                            market_scope=market_scope,
                            section_heading=current_heading,
                            verbatim_content=chunk_text,
                            formulas_latex=MATH_BLOCK_PATTERN.findall(chunk_text),
                            tables_markdown=[
                                t.group(0)
                                for t in re.finditer(
                                    r"(?:^\s*\|?[^|\r\n]*(?:\|[^|\r\n]*)+\|?\s*$\n?)+",
                                    chunk_text,
                                    re.MULTILINE,
                                )
                            ],
                            token_count_approx=current_tokens,
                        )
                    )
                current_lines = []
                current_tokens = 0

        def commit_atomic_block(block_lines: list[str]) -> None:
            nonlocal current_tokens
            if not block_lines:
                return
            block_text = "\n".join(block_lines)
            block_tokens = estimate_tokens(block_text)
            if (
                current_tokens + block_tokens > max_chunk_tokens
                and current_tokens >= min_chunk_tokens
            ):
                flush_chunk()
            current_lines.extend(block_lines)
            current_tokens += block_tokens

        fence_open_re = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

        for line in lines:
            if in_fence:
                fence_lines.append(line)
                stripped_fence = line.strip()
                if len(stripped_fence) >= fence_len and set(stripped_fence) == {fence_char}:
                    commit_atomic_block(fence_lines)
                    fence_lines = []
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
                continue

            fence_match = fence_open_re.match(line)
            if fence_match:
                if in_table:
                    commit_atomic_block(table_lines)
                    table_lines = []
                    in_table = False
                marker = fence_match.group(1)
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_lines = [line]
                continue

            # Check for Markdown heading
            head_match = MD_HEADING_PATTERN.match(line)
            if head_match:
                if in_table:
                    # Flush table first
                    current_lines.extend(table_lines)
                    current_tokens += estimate_tokens("\n".join(table_lines))
                    table_lines = []
                    in_table = False

                if current_tokens >= min_chunk_tokens:
                    flush_chunk()
                current_heading = head_match.group(2).strip()
                current_lines.append(line)
                current_tokens += estimate_tokens(line)
                continue

            # Check for Markdown table line
            if MD_TABLE_ROW_PATTERN.match(line):
                in_table = True
                table_lines.append(line)
                continue
            else:
                if in_table:
                    # Table ended, treat entire table as atomic block
                    commit_atomic_block(table_lines)
                    table_lines = []
                    in_table = False

                line_tokens = estimate_tokens(line)
                is_blank = not line.strip()
                at_sentence_end = (
                    bool(current_lines)
                    and bool(current_lines[-1].strip())
                    and current_lines[-1].rstrip().endswith((".", "!", "?", ":"))
                )
                if current_tokens >= min_chunk_tokens and (
                    (is_blank and current_tokens + line_tokens > max_chunk_tokens - 80)
                    or (at_sentence_end and current_tokens + line_tokens > max_chunk_tokens)
                    or current_tokens + line_tokens > max_chunk_tokens + 150
                ):
                    flush_chunk()
                current_lines.append(line)
                current_tokens += line_tokens

        if in_fence and fence_lines:
            commit_atomic_block(fence_lines)

        if in_table:
            current_lines.extend(table_lines)
            current_tokens += estimate_tokens("\n".join(table_lines))

        flush_chunk()
        return chunks


# Standard PDF section headers pattern
PDF_SECTION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:[0-9]+\.?\s+)?(Abstract|Introduction|Related Work|Literature Review|"
    r"Data and Methodology|Methodology|Model Specification|Empirical Results|"
    r"Architecture Overview|System Design|Security Considerations|Operational Runbook|"
    r"Performance Evaluation|Discussion|Conclusion|References))\b",
    re.IGNORECASE | re.MULTILINE,
)


class PdfDocParser:
    """Extracts structured sections and chunks from raw PDF bytes (Docling SPI + pypdf)."""

    def __init__(self, doc_extractor: Any | None = None) -> None:
        self._doc_extractor = doc_extractor

    def extract_text(self, pdf_bytes: bytes) -> str:
        """Extracts structured Markdown/text across all pages in the PDF."""
        if not pdf_bytes or len(pdf_bytes) < 32 or not pdf_bytes.startswith(PDF_MAGIC_BYTES):
            return ""
        if self._doc_extractor is not None:
            try:
                extracted = self._doc_extractor.extract(pdf_bytes, filename="document.pdf")
                if extracted.markdown_text.strip():
                    return str(extracted.markdown_text).replace("\x00", "").strip()
            except Exception as exc:
                logger.debug("DocExtractorSPI failed on PDF bytes, falling back to pypdf: %s", exc)
        try:
            reader = PdfReader(io.BytesIO(pdf_bytes))
            pages_text: list[str] = []
            for page in reader.pages:
                text = (page.extract_text() or "").replace("\x00", "")
                if text.strip():
                    pages_text.append(text.strip())
            return "\n\n".join(pages_text)
        except (
            pypdf.errors.PyPdfError,
            OSError,
            ValueError,
            IndexError,
            KeyError,
            EOFError,
        ) as exc:
            logger.debug("Failed to extract text from PDF bytes: %s", exc)
            return ""

    def parse_pdf(self, pdf_bytes: bytes) -> list[ParsedSection]:
        """Extracts semantic sections from PDF bytes."""
        if not pdf_bytes or len(pdf_bytes) < 32:
            return []
        try:
            full_text = self.extract_text(pdf_bytes)
        except Exception as exc:
            logger.debug("Unexpected error during PDF parsing: %s", exc)
            return []

        if not full_text.strip():
            return []

        matches = list(PDF_SECTION_PATTERN.finditer(full_text))
        if not matches:
            return [
                ParsedSection(
                    heading="Document Body",
                    level=1,
                    content=full_text,
                    formulas_latex=[],
                    tables_markdown=[],
                )
            ]

        sections: list[ParsedSection] = []
        first_start = matches[0].start()
        if first_start > 0:
            preamble = full_text[:first_start].strip()
            if preamble:
                sections.append(
                    ParsedSection(
                        heading="Title / Header",
                        level=1,
                        content=preamble,
                    )
                )

        for i, match in enumerate(matches):
            heading = match.group(0).strip()
            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
            body = full_text[start_pos:end_pos].strip()
            sections.append(
                ParsedSection(
                    heading=heading,
                    level=1,
                    content=body,
                )
            )

        return sections

    def chunk_pdf(
        self,
        doc_id: str,
        doc_title: str,
        source_uri: str,
        market_scope: DocumentScope | str,
        pdf_bytes: bytes,
        min_chunk_tokens: int = 400,
        max_chunk_tokens: int = 800,
    ) -> list[DocumentChunk]:
        """Parses and chunks PDF bytes into standard DocumentChunk objects."""
        if not pdf_bytes or len(pdf_bytes) < 32:
            return []
        try:
            sections = self.parse_pdf(pdf_bytes)
            if not sections:
                return []
            latex_parser = LatexDocParser()
            return latex_parser.chunk_paper(
                doc_id=doc_id,
                doc_title=doc_title,
                source_uri=source_uri,
                market_scope=market_scope,
                sections=sections,
                min_chunk_tokens=min_chunk_tokens,
                max_chunk_tokens=max_chunk_tokens,
            )
        except Exception as exc:
            logger.debug("Unexpected error during PDF chunking: %s", exc)
            return []

    def validate_and_chunk(
        self,
        doc_id: str,
        doc_title: str,
        source_uri: str,
        market_scope: DocumentScope | str,
        pdf_bytes: bytes,
        min_chars: int = MIN_PDF_CHAR_COUNT,
        min_chunks: int = MIN_PDF_CHUNK_COUNT,
        min_chunk_tokens: int = 400,
        max_chunk_tokens: int = 800,
    ) -> tuple[ContentValidationResult, list[DocumentChunk]]:
        """Extracts text, parses chunks, and validates PDF against quality thresholds."""
        text = self.extract_text(pdf_bytes)
        chunks = self.chunk_pdf(
            doc_id=doc_id,
            doc_title=doc_title,
            source_uri=source_uri,
            market_scope=market_scope,
            pdf_bytes=pdf_bytes,
            min_chunk_tokens=min_chunk_tokens,
            max_chunk_tokens=max_chunk_tokens,
        )
        val = validate_pdf_extraction(
            pdf_bytes=pdf_bytes,
            extracted_text=text,
            chunks=chunks,
            min_chars=min_chars,
            min_chunks=min_chunks,
        )
        return val, chunks
