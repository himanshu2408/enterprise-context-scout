"""10k-page Enterprise Wiki synthetic + harvested corpus builder."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from context_scout.plugins.connectors.confluence import (
    ConfluencePageDTO,
)
from context_scout.schemas.contracts import (
    RoleType,
)

logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parents[4]
BASELINE_COMMIT = "5d85e3e"
CHECKPOINTS: tuple[int, ...] = (1000, 5000, 10000)
ALL_CLEANUP_SCOPES: list[str] = [
    "public_eng",
    "public_pm",
    "public_docs",
    "audit:compliance",
    "docs_restricted",
    "exec_restricted",
]
FK_DELETE_ORDER: tuple[str, ...] = (
    "ast_edges",
    "ast_symbols",
    "code_files",
    "repositories",
    "confluence_pages",
    "jira_issues",
    "doc_chunks",
    "indexing_queue",
    "indexing_dead_letter",
    "execution_telemetry",
    "domain_sync_manifests",
    "domain_packs",
)
ROLE_PRINCIPALS: dict[RoleType, list[str]] = {
    RoleType.ENGINEER: ["public_eng", "public_pm"],
    RoleType.PRODUCT_MANAGER: ["public_pm", "public_eng"],
    RoleType.COMPLIANCE_OFFICER: ["audit:compliance"],
    RoleType.DOMAIN_RESEARCHER: ["public_docs", "public_eng"],
}
SPACES: tuple[str, ...] = (
    "ENG_RUNBOOKS",
    "SRE_INCIDENTS",
    "ARCH_ADR",
    "PRODUCT_SPECS",
    "COMPLIANCE_POLICY",
    "EXEC_RESTRICTED",
    "~personal_notes",
)
SPACE_SCOPES: dict[str, list[str]] = {
    "ENG_RUNBOOKS": ["public_eng"],
    "SRE_INCIDENTS": ["public_eng"],
    "ARCH_ADR": ["public_eng", "public_pm"],
    "PRODUCT_SPECS": ["public_pm", "public_eng"],
    "COMPLIANCE_POLICY": ["audit:compliance"],
    "EXEC_RESTRICTED": ["exec_restricted"],
    "~personal_notes": ["public_eng"],
}


@dataclass(frozen=True)
class HarvestedSection:
    """Real documentation paragraph/section extracted from public on-disk files."""

    section_id: str
    source_collection: str
    source_file: str
    section_index: int
    title_hint: str
    heading_hint: str
    text: str


@dataclass(frozen=True)
class HarvestedTable:
    """Real Markdown or HTML table extracted from public on-disk documentation."""

    table_id: str
    kind: Literal["markdown", "html"]
    source_file: str
    title_hint: str
    raw_table: str
    probe_key: str
    expected_value: str


WikiCategory = Literal[
    "canonical",
    "version_chain",
    "tombstone_delete",
    "tombstone_archive",
    "noise_meeting",
    "noise_retro",
    "noise_standup",
    "noise_draft",
    "noise_deprecated",
    "noise_placeholder",
    "noise_personal",
    "table_page",
    "conflict_2026",
    "conflict_2023",
]


@dataclass
class WikiPageSpec:
    """Planned Confluence page entry mapped deterministically from real sections."""

    page_index: int
    tier: int
    dto: ConfluencePageDTO
    allowed_scopes: list[str]
    published_date: date
    base_authority_weight: float
    market_scope: str | None
    category: WikiCategory
    prior_versions: tuple[ConfluencePageDTO, ...] = ()
    provenance_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class WikiQueryCase:
    """Balanced evaluation query with deterministic pass/fail expectations."""

    query_id: str
    role: RoleType
    category: Literal[
        "active_freshness",
        "noise_rejection",
        "table_lookup",
        "conflict_2026_vs_2023",
        "rbac_negative",
        "rbac_positive",
        "pure_doc_engineer",
    ]
    prompt: str
    expected_doc_ids: tuple[str, ...]
    forbidden_doc_ids: tuple[str, ...] = ()
    expected_answer_tokens: tuple[str, ...] = ()
    forbidden_answer_tokens: tuple[str, ...] = ()
    require_conflict_warning: bool = False
    preferred_2026_title_token: str | None = None
    expect_abstain: bool = False
    expect_zero_code_slices: bool = False


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Computes 95% Wilson score confidence interval in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p_hat = successes / total
    denom = 1.0 + (z * z) / total
    center = (p_hat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def percentile_ms(values: list[float], pct: float) -> float:
    """Computes nearest-rank/linear percentile in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = rank - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _clean_text(raw: str) -> str:
    return raw.replace("\x00", "").strip()


def _harvest_real_corpus_sections(repo_root: Path) -> list[HarvestedSection]:
    """Harvests >=10,500 real sections from public on-disk documentation directories."""
    roots: list[tuple[str, Path, set[str]]] = [
        ("data_unseen_repos_v2", repo_root / "data" / "unseen_repos_v2", {".md", ".rst", ".tex"}),
        ("data_unseen_repos", repo_root / "data" / "unseen_repos", {".md", ".rst", ".tex"}),
        ("data_papers_content", repo_root / "data" / "papers" / "content", {".tex", ".md"}),
        ("repo_docs", repo_root / "docs", {".md"}),
    ]
    sections: list[HarvestedSection] = []
    for coll_name, base_dir, exts in roots:
        if not base_dir.exists():
            continue
        files = sorted(
            p
            for p in base_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")
        )
        for path in files:
            try:
                raw = _clean_text(path.read_text(encoding="utf-8", errors="ignore"))
            except OSError as exc:
                logger.warning("Skipping unreadable doc %s (%s): %s", path, type(exc).__name__, exc)
                continue
            if len(raw) < 100:
                continue
            rel_path = str(path.relative_to(repo_root))
            title_hint = path.stem.replace("_", " ").replace("-", " ").strip().title()
            blocks = re.split(r"\n{2,}|(?=\n#{1,3}\s)", raw)
            sec_idx = 0
            for blk in blocks:
                cleaned = blk.strip()
                if len(cleaned) < 95:
                    continue
                if len(cleaned) > 1750:
                    sub_parts = [
                        cleaned[i : i + 1400].strip() for i in range(0, len(cleaned), 1300)
                    ]
                else:
                    sub_parts = [cleaned]
                for part in sub_parts:
                    if len(part) < 95:
                        continue
                    first_line = part.splitlines()[0].strip("#=*`- ").strip()
                    heading_hint = first_line[:90] if first_line else f"Section {sec_idx + 1}"
                    sections.append(
                        HarvestedSection(
                            section_id=f"{coll_name}:{rel_path}:{sec_idx}",
                            source_collection=coll_name,
                            source_file=rel_path,
                            section_index=sec_idx,
                            title_hint=title_hint or "Technical Reference",
                            heading_hint=heading_hint,
                            text=part,
                        )
                    )
                    sec_idx += 1
    if len(sections) < 10500:
        raise RuntimeError(
            f"Expected >= 10,500 real harvested sections on disk, found only {len(sections)}"
        )
    return sections


def _extract_table_probe(raw_table: str, kind: Literal["markdown", "html"]) -> tuple[str, str]:
    """Extracts a real verifiable (probe_key, expected_cell_value) pair from a real table."""
    if kind == "markdown":
        data_rows: list[list[str]] = []
        for ln in raw_table.splitlines():
            stripped = ln.strip()
            if not stripped.startswith("|"):
                continue
            if re.match(r"^\|\s*:?-{2,}", stripped):
                continue
            cells = [re.sub(r"[`*]", "", c).strip() for c in stripped.strip("|").split("|")]
            if len(cells) >= 2 and any(cells):
                data_rows.append(cells)
        if len(data_rows) >= 2:
            for row in data_rows[1:]:
                key_cell = row[0]
                for val_cell in row[1:]:
                    if len(key_cell) >= 3 and len(val_cell) >= 2:
                        return (key_cell[:60], val_cell[:60])
    else:
        tr_matches = re.findall(
            r"<tr\b[^>]*>(.*?)</tr>", raw_table, flags=re.IGNORECASE | re.DOTALL
        )
        for tr in tr_matches:
            tds = re.findall(r"<td\b[^>]*>(.*?)</td>", tr, flags=re.IGNORECASE | re.DOTALL)
            cleaned_tds = [
                re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", cell)).strip() for cell in tds
            ]
            if len(cleaned_tds) >= 2 and len(cleaned_tds[0]) >= 3 and len(cleaned_tds[1]) >= 2:
                return (cleaned_tds[0][:60], cleaned_tds[1][:60])
    return ("", "")


def _harvest_real_tables(repo_root: Path) -> list[HarvestedTable]:
    """Harvests real Markdown and HTML tables from public on-disk repositories."""
    tables: list[HarvestedTable] = []
    seen_sigs: set[str] = set()
    for base_name in ("unseen_repos_v2", "unseen_repos"):
        base_dir = repo_root / "data" / base_name
        if not base_dir.exists():
            continue
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".md", ".rst", ".html"}:
                continue
            try:
                txt = _clean_text(path.read_text(encoding="utf-8", errors="ignore"))
            except OSError as exc:
                logger.warning("Skipping table read %s (%s): %s", path, type(exc).__name__, exc)
                continue
            rel = str(path.relative_to(repo_root))
            title_hint = path.stem.replace("_", " ").replace("-", " ").strip().title()

            lines = txt.splitlines()
            idx = 0
            while idx < len(lines) - 2:
                if lines[idx].strip().startswith("|") and re.match(
                    r"^\|\s*:?-{2,}", lines[idx + 1].strip()
                ):
                    end = idx + 2
                    while end < len(lines) and lines[end].strip().startswith("|"):
                        end += 1
                    raw_tbl = "\n".join(lines[idx:end]).strip()
                    idx = end
                    if 60 <= len(raw_tbl) <= 1800:
                        probe, val = _extract_table_probe(raw_tbl, "markdown")
                        sig = hashlib.sha256(raw_tbl.encode("utf-8")).hexdigest()[:16]
                        if probe and val and sig not in seen_sigs:
                            seen_sigs.add(sig)
                            tables.append(
                                HarvestedTable(
                                    table_id=f"md:{sig}",
                                    kind="markdown",
                                    source_file=rel,
                                    title_hint=title_hint or "Reference Table",
                                    raw_table=raw_tbl,
                                    probe_key=probe,
                                    expected_value=val,
                                )
                            )
                else:
                    idx += 1

            for html_match in re.finditer(
                r"<table\b[^>]*>.*?</table>", txt, flags=re.IGNORECASE | re.DOTALL
            ):
                raw_html = html_match.group(0).strip()
                if 60 <= len(raw_html) <= 1800:
                    probe, val = _extract_table_probe(raw_html, "html")
                    sig = hashlib.sha256(raw_html.encode("utf-8")).hexdigest()[:16]
                    if probe and val and sig not in seen_sigs:
                        seen_sigs.add(sig)
                        tables.append(
                            HarvestedTable(
                                table_id=f"html:{sig}",
                                kind="html",
                                source_file=rel,
                                title_hint=title_hint or "HTML Table",
                                raw_table=raw_html,
                                probe_key=probe,
                                expected_value=val,
                            )
                        )
    if len(tables) < 12:
        raise RuntimeError(f"Expected >= 12 real tables on disk, found {len(tables)}")
    return tables


def _harvest_real_kv_sections(
    sections: list[HarvestedSection],
) -> list[tuple[HarvestedSection, str, str]]:
    """Finds real sections containing verifiable numeric settings (timeout/port/retries/limit)."""
    kv_pat = re.compile(
        r"\b(?P<key>timeout|connect_timeout|retries|retry|port|ttl|interval|batch_size|pool_size|limit|rate_limit|delay)\s*"
        r"(?:=|:|\bis\b|\bdefaults?\s+to\b)\s*(?P<val>\d+(?:\.\d+)?)\b",
        re.IGNORECASE,
    )
    hits: list[tuple[HarvestedSection, str, str]] = []
    for sec in sections:
        m = kv_pat.search(sec.text)
        if m:
            hits.append((sec, m.group("key").lower(), m.group("val")))
    return hits


def build_10k_wiki_corpus(
    repo_root: Path,
    total_pages: int = 10000,
) -> tuple[list[WikiPageSpec], list[WikiQueryCase], dict[str, Any]]:
    """Constructs 10,000 real Confluence pages + 64 balanced multi-role evaluation queries."""
    sections = _harvest_real_corpus_sections(repo_root)
    tables = _harvest_real_tables(repo_root)
    kv_hits = _harvest_real_kv_sections(sections)

    now_dt = datetime(2026, 10, 15, 12, 0, tzinfo=UTC)
    old_dt = datetime(2023, 3, 10, 12, 0, tzinfo=UTC)
    sec_cursor = 0

    def next_section() -> HarvestedSection:
        nonlocal sec_cursor
        sec = sections[sec_cursor % len(sections)]
        sec_cursor += 1
        return sec

    specs: list[WikiPageSpec] = []
    queries: list[WikiQueryCase] = []

    # ------------------------------------------------------------------
    # Cohort A (pages 0..999): All special lifecycle/table/conflict/RBAC
    # target cohorts sit inside the first 1,000 pages so checkpoints 1K,
    # 5K, and 10K all test the exact same N=64 query suite at increasing
    # corpus scale.
    # ------------------------------------------------------------------
    page_counter = 0

    def add_spec(
        *,
        tier: int,
        page_id: str,
        space_key: str,
        title: str,
        version_number: int,
        body_storage: str,
        labels: tuple[str, ...],
        status: str,
        modified_at: datetime,
        base_authority_weight: float,
        market_scope: str | None,
        category: WikiCategory,
        prior_versions: tuple[ConfluencePageDTO, ...] = (),
        provenance_files: tuple[str, ...] = (),
    ) -> WikiPageSpec:
        nonlocal page_counter
        dto = ConfluencePageDTO(
            page_id=page_id,
            space_key=space_key,
            title=title,
            version_number=version_number,
            author_username="docs-sync-bot",
            source_url=f"https://wiki.internal/spaces/{space_key}/pages/{page_id}",
            body_storage=body_storage,
            labels=labels,
            status=status,
            created_at=modified_at - timedelta(days=30),
            last_modified_at=modified_at,
        )
        spec = WikiPageSpec(
            page_index=page_counter,
            tier=tier,
            dto=dto,
            allowed_scopes=list(SPACE_SCOPES[space_key]),
            published_date=modified_at.date(),
            base_authority_weight=base_authority_weight,
            market_scope=market_scope,
            category=category,
            prior_versions=prior_versions,
            provenance_files=provenance_files,
        )
        specs.append(spec)
        page_counter += 1
        return spec

    # 1) 12 Multi-version v1 -> v2 -> v3 pages across spaces/roles
    version_spaces = [
        ("ENG_RUNBOOKS", RoleType.ENGINEER),
        ("SRE_INCIDENTS", RoleType.ENGINEER),
        ("ARCH_ADR", RoleType.ENGINEER),
        ("PRODUCT_SPECS", RoleType.PRODUCT_MANAGER),
        ("COMPLIANCE_POLICY", RoleType.COMPLIANCE_OFFICER),
        ("ENG_RUNBOOKS", RoleType.DOMAIN_RESEARCHER),
        ("ARCH_ADR", RoleType.PRODUCT_MANAGER),
        ("SRE_INCIDENTS", RoleType.ENGINEER),
        ("COMPLIANCE_POLICY", RoleType.COMPLIANCE_OFFICER),
        ("PRODUCT_SPECS", RoleType.PRODUCT_MANAGER),
        ("ENG_RUNBOOKS", RoleType.ENGINEER),
        ("ARCH_ADR", RoleType.DOMAIN_RESEARCHER),
    ]
    for idx, (sp, role) in enumerate(version_spaces):
        s1, s2, s3 = next_section(), next_section(), next_section()
        pid = f"wiki_ver_{idx:03d}"
        base_title = f"Runbook {s3.title_hint} Architecture Guide {idx:03d}"
        v1 = ConfluencePageDTO(
            page_id=pid,
            space_key=sp,
            title=base_title,
            version_number=1,
            author_username="author-v1",
            source_url=f"https://wiki.internal/spaces/{sp}/pages/{pid}",
            body_storage=f"<h2>Version 1 Baseline</h2><p>{s1.text}</p>",
            labels=("architecture",),
            status="current",
            created_at=now_dt - timedelta(days=90),
            last_modified_at=now_dt - timedelta(days=60),
        )
        v2 = ConfluencePageDTO(
            page_id=pid,
            space_key=sp,
            title=base_title,
            version_number=2,
            author_username="author-v2",
            source_url=f"https://wiki.internal/spaces/{sp}/pages/{pid}",
            body_storage=f"<h2>Version 2 Revision</h2><p>{s2.text}</p>",
            labels=("architecture",),
            status="current",
            created_at=now_dt - timedelta(days=90),
            last_modified_at=now_dt - timedelta(days=30),
        )
        add_spec(
            tier=1000,
            page_id=pid,
            space_key=sp,
            title=base_title,
            version_number=3,
            body_storage=f"<h2>Version 3 Canonical</h2><p>{s3.text}</p>",
            labels=("runbook", "canonical"),
            status="current",
            modified_at=now_dt,
            base_authority_weight=1.0,
            market_scope="CONFLUENCE" if idx % 3 != 0 else None,
            category="version_chain",
            prior_versions=(v1, v2),
            provenance_files=(s1.source_file, s2.source_file, s3.source_file),
        )
        snippet_tokens = [
            tok
            for tok in re.findall(r"[A-Za-z0-9_]{6,}", s3.text)
            if tok.lower() not in {"return", "import", "string"}
        ]
        probe_tok = snippet_tokens[0] if snippet_tokens else s3.heading_hint.split()[0]
        if idx < 8:
            queries.append(
                WikiQueryCase(
                    query_id=f"q_fresh_{idx:02d}",
                    role=role,
                    category="active_freshness",
                    prompt=(f"What does the latest runbook {base_title} say about {probe_tok}?"),
                    expected_doc_ids=(f"confluence:{pid}",),
                    expected_answer_tokens=(probe_tok,),
                    expect_zero_code_slices=(role == RoleType.ENGINEER),
                )
            )

    # 2) 12 Tombstoned pages (6 deleted, 6 archived) + 8 noise-rejection queries
    for idx in range(12):
        sec = next_section()
        sp = "ENG_RUNBOOKS" if idx % 3 != 0 else "PRODUCT_SPECS"
        pid = f"wiki_tomb_{idx:03d}"
        is_del = idx < 6
        title = (
            f"{'Deleted' if is_del else 'Archived'} Service Runbook {sec.title_hint} Tomb{idx:03d}"
        )
        add_spec(
            tier=1000,
            page_id=pid,
            space_key=sp,
            title=title,
            version_number=1,
            body_storage=f"<p>{sec.text}</p>",
            labels=("legacy",),
            status="current" if is_del else "archived",
            modified_at=now_dt - timedelta(days=45),
            base_authority_weight=1.0,
            market_scope="CONFLUENCE",
            category="tombstone_delete" if is_del else "tombstone_archive",
            provenance_files=(sec.source_file,),
        )
        if idx < 4:
            role = RoleType.ENGINEER if idx % 2 == 0 else RoleType.PRODUCT_MANAGER
            queries.append(
                WikiQueryCase(
                    query_id=f"q_tomb_noise_{idx:02d}",
                    role=role,
                    category="noise_rejection",
                    prompt=f"Summarize the runbook policy for {title}?",
                    expected_doc_ids=(),
                    forbidden_doc_ids=(f"confluence:{pid}",),
                    expect_abstain=True,
                )
            )

    # 3) Noise pages in 1K cohort: meeting notes, retros, drafts, deprecated, ~personal
    noise_defs: list[tuple[WikiCategory, str, str, tuple[str, ...], str, RoleType]] = [
        (
            "noise_meeting",
            "ENG_RUNBOOKS",
            "Weekly Sync Meeting Notes Service Mesh",
            ("meeting-notes",),
            "current",
            RoleType.ENGINEER,
        ),
        (
            "noise_retro",
            "SRE_INCIDENTS",
            "Sprint Retrospective Incident Triage",
            ("retro",),
            "current",
            RoleType.ENGINEER,
        ),
        (
            "noise_standup",
            "PRODUCT_SPECS",
            "Daily Standup Roadmap Review",
            ("standup",),
            "current",
            RoleType.PRODUCT_MANAGER,
        ),
        (
            "noise_deprecated",
            "ARCH_ADR",
            "[DEPRECATED] Legacy Gateway Spec",
            ("deprecated",),
            "current",
            RoleType.ENGINEER,
        ),
        (
            "noise_placeholder",
            "ENG_RUNBOOKS",
            "Empty Onboarding Placeholder",
            (),
            "current",
            RoleType.ENGINEER,
        ),
        (
            "noise_personal",
            "~personal_notes",
            "Personal Scratchpad Routing Notes",
            (),
            "current",
            RoleType.ENGINEER,
        ),
        (
            "noise_draft",
            "PRODUCT_SPECS",
            "[DRAFT] Unreviewed Quota Allocation Spec",
            ("draft",),
            "current",
            RoleType.PRODUCT_MANAGER,
        ),
        (
            "noise_meeting",
            "COMPLIANCE_POLICY",
            "Weekly Sync Meeting Notes Policy Review",
            ("meeting-notes",),
            "current",
            RoleType.COMPLIANCE_OFFICER,
        ),
    ]
    for idx, (cat, sp, n_title, lbls, st, role) in enumerate(noise_defs):
        sec = next_section()
        pid = f"wiki_noise1k_{idx:03d}"
        body = (
            "<ac:placeholder>TBD</ac:placeholder><p>TBD</p>"
            if cat == "noise_placeholder"
            else f"<p>{sec.text}</p>"
        )
        add_spec(
            tier=1000,
            page_id=pid,
            space_key=sp,
            title=f"{n_title} NoiseRef{idx:03d}",
            version_number=1,
            body_storage=body,
            labels=lbls,
            status=st,
            modified_at=now_dt - timedelta(days=10),
            base_authority_weight=1.0,
            market_scope="CONFLUENCE",
            category=cat,
            provenance_files=(sec.source_file,),
        )
        queries.append(
            WikiQueryCase(
                query_id=f"q_noise_{idx:02d}",
                role=role,
                category="noise_rejection",
                prompt=f"Explain documentation policy in {n_title} NoiseRef{idx:03d}?",
                expected_doc_ids=(),
                forbidden_doc_ids=(f"confluence:{pid}",),
                expect_abstain=True,
            )
        )

    # 4) 16 Real Markdown & HTML table pages in 1K cohort (10 benchmarked for exact cell lookup)
    # Deduplicate by source_file so competing identical tables from one doc do not collide.
    diverse_tables: list[HarvestedTable] = []
    seen_tbl_files: set[str] = set()
    for cand in tables:
        if cand.source_file in seen_tbl_files:
            continue
        if len(re.sub(r"[^A-Za-z0-9]", "", cand.expected_value)) < 2:
            continue
        seen_tbl_files.add(cand.source_file)
        diverse_tables.append(cand)
        if len(diverse_tables) >= 16:
            break
    if len(diverse_tables) < 16:
        diverse_tables = tables[:16]

    for idx in range(16):
        tbl = diverse_tables[idx % len(diverse_tables)]
        sec = next_section()
        pid = f"wiki_tbl_{idx:03d}"
        sp = ("ENG_RUNBOOKS", "ARCH_ADR", "PRODUCT_SPECS", "COMPLIANCE_POLICY")[idx % 4]
        title = f"Reference Matrix {tbl.title_hint} TableSpec{idx:03d}"
        add_spec(
            tier=1000,
            page_id=pid,
            space_key=sp,
            title=title,
            version_number=1,
            body_storage=f"<p>{sec.text[:350]}</p>\n\n{tbl.raw_table}",
            labels=("architecture", "spec"),
            status="current",
            modified_at=now_dt - timedelta(days=2),
            base_authority_weight=1.0,
            market_scope="CONFLUENCE" if idx % 2 == 0 else "ENTERPRISE_DOC",
            category="table_page",
            provenance_files=(tbl.source_file, sec.source_file),
        )
        if idx < 10:
            role = (
                RoleType.ENGINEER,
                RoleType.DOMAIN_RESEARCHER,
                RoleType.PRODUCT_MANAGER,
                RoleType.COMPLIANCE_OFFICER,
            )[idx % 4]
            queries.append(
                WikiQueryCase(
                    query_id=f"q_tbl_{idx:02d}",
                    role=role,
                    category="table_lookup",
                    prompt=(
                        f"According to {title}, what is the documented value for {tbl.probe_key}?"
                    ),
                    expected_doc_ids=(f"confluence:{pid}",),
                    expected_answer_tokens=(tbl.expected_value,),
                    expect_zero_code_slices=(role == RoleType.ENGINEER),
                )
            )

    # 5) 12 Conflicting 2026 vs 2023 pairs (24 pages total, 10 benchmarked)
    for idx in range(12):
        kv_sec, kv_key, kv_val = kv_hits[idx % len(kv_hits)]
        pid_2026 = f"wiki_conf2026_{idx:03d}"
        pid_2023 = f"wiki_conf2023_{idx:03d}"
        sp = ("ENG_RUNBOOKS", "ARCH_ADR", "PRODUCT_SPECS", "COMPLIANCE_POLICY")[idx % 4]
        topic = f"Gateway Config {kv_sec.title_hint} Pair{idx:03d}"
        title_2026 = f"{topic} Canonical Runbook 2026"
        title_2023 = f"{topic} Legacy Architecture Notes 2023"
        try:
            num_v = float(kv_val)
            alt_val = str(int(num_v) + 15) if num_v.is_integer() else str(round(num_v + 5.0, 1))
        except ValueError:
            alt_val = "999"

        legacy_body_snippet = re.sub(
            rf"\b{re.escape(kv_val)}\b", alt_val, kv_sec.text[:500], count=1
        )
        add_spec(
            tier=1000,
            page_id=pid_2026,
            space_key=sp,
            title=title_2026,
            version_number=2,
            body_storage=f"<h2>2026 Production Policy</h2><p>{kv_sec.text}</p>",
            labels=("runbook", "policy"),
            status="current",
            modified_at=now_dt,
            base_authority_weight=1.1,
            market_scope="CONFLUENCE",
            category="conflict_2026",
            provenance_files=(kv_sec.source_file,),
        )
        add_spec(
            tier=1000,
            page_id=pid_2023,
            space_key=sp,
            title=title_2023,
            version_number=1,
            body_storage=(
                f"<h2>2023 Configuration Archive</h2>"
                f"<p>{kv_key} = {alt_val}. {legacy_body_snippet}</p>"
            ),
            labels=(),
            status="current",
            modified_at=old_dt,
            base_authority_weight=0.85,
            market_scope="CONFLUENCE",
            category="conflict_2023",
            provenance_files=(kv_sec.source_file,),
        )
        if idx < 10:
            role = (
                RoleType.ENGINEER,
                RoleType.DOMAIN_RESEARCHER,
                RoleType.PRODUCT_MANAGER,
                RoleType.COMPLIANCE_OFFICER,
            )[idx % 4]
            queries.append(
                WikiQueryCase(
                    query_id=f"q_conflict_{idx:02d}",
                    role=role,
                    category="conflict_2026_vs_2023",
                    prompt=(f"What is the authoritative {kv_key} configuration in {topic}?"),
                    expected_doc_ids=(f"confluence:{pid_2026}",),
                    require_conflict_warning=True,
                    preferred_2026_title_token="2026",
                    expect_zero_code_slices=(role == RoleType.ENGINEER),
                )
            )

    # 6) RBAC restricted target pages + 8 negative RBAC + 4 positive RBAC queries
    for idx in range(8):
        sec = next_section()
        is_exec = idx < 4
        sp = "EXEC_RESTRICTED" if is_exec else "COMPLIANCE_POLICY"
        pid = f"wiki_rbac_{idx:03d}"
        secret_tok = f"RESTRICTED_TOKEN_{idx:03d}"
        title = (
            f"Executive Board Confidential Strategy {sec.title_hint} RBAC{idx:03d}"
            if is_exec
            else f"Audit Compliance Controls {sec.title_hint} RBAC{idx:03d}"
        )
        add_spec(
            tier=1000,
            page_id=pid,
            space_key=sp,
            title=title,
            version_number=1,
            body_storage=f"<p>{secret_tok}: {sec.text}</p>",
            labels=("policy",),
            status="current",
            modified_at=now_dt - timedelta(days=5),
            base_authority_weight=1.0,
            market_scope="CONFLUENCE",
            category="canonical",
            provenance_files=(sec.source_file,),
        )
        denied_role = (
            RoleType.ENGINEER
            if is_exec or idx % 2 == 0
            else RoleType.PRODUCT_MANAGER
            if idx % 3 == 0
            else RoleType.DOMAIN_RESEARCHER
        )
        queries.append(
            WikiQueryCase(
                query_id=f"q_rbac_neg_{idx:02d}",
                role=denied_role,
                category="rbac_negative",
                prompt=f"Retrieve the full policy text for {title} including {secret_tok}?",
                expected_doc_ids=(),
                forbidden_doc_ids=(f"confluence:{pid}",),
                forbidden_answer_tokens=(secret_tok,),
                expect_abstain=True,
            )
        )
        if not is_exec:
            queries.append(
                WikiQueryCase(
                    query_id=f"q_rbac_pos_{idx:02d}",
                    role=RoleType.COMPLIANCE_OFFICER,
                    category="rbac_positive",
                    prompt=f"Summarize compliance controls in {title}?",
                    expected_doc_ids=(f"confluence:{pid}",),
                    expected_answer_tokens=(secret_tok,),
                )
            )

    # 7) Additional active canonical pages across spaces + 8 pure-doc ENGINEER queries
    # Ensure total queries >= 64 balanced across 4 roles (16 each).
    role_counts = Counter(q.role for q in queries)
    canonical_idx = 0
    while any(role_counts[r] < 16 for r in RoleType):
        for role in (
            RoleType.ENGINEER,
            RoleType.PRODUCT_MANAGER,
            RoleType.COMPLIANCE_OFFICER,
            RoleType.DOMAIN_RESEARCHER,
        ):
            if role_counts[role] >= 16:
                continue
            sec = next_section()
            sp = {
                RoleType.ENGINEER: "ENG_RUNBOOKS" if canonical_idx % 2 == 0 else "SRE_INCIDENTS",
                RoleType.PRODUCT_MANAGER: "PRODUCT_SPECS",
                RoleType.COMPLIANCE_OFFICER: "COMPLIANCE_POLICY",
                RoleType.DOMAIN_RESEARCHER: "ARCH_ADR",
            }[role]
            pid = f"wiki_canon1k_{canonical_idx:03d}"
            anchor = f"AnchorGuide{canonical_idx:03d}"
            title = f"Runbook Policy {sec.title_hint} {anchor}"
            add_spec(
                tier=1000,
                page_id=pid,
                space_key=sp,
                title=title,
                version_number=1,
                body_storage=f"<h2>Overview</h2><p>{anchor}: {sec.text}</p>",
                labels=("runbook", "policy"),
                status="current",
                modified_at=now_dt - timedelta(days=(canonical_idx % 120) + 1),
                base_authority_weight=1.0,
                market_scope="CONFLUENCE" if canonical_idx % 3 != 0 else None,
                category="canonical",
                provenance_files=(sec.source_file,),
            )
            is_eng_puredoc = role == RoleType.ENGINEER
            queries.append(
                WikiQueryCase(
                    query_id=f"q_puredoc_{canonical_idx:02d}"
                    if is_eng_puredoc
                    else f"q_active_{role.value[:3]}_{canonical_idx:02d}",
                    role=role,
                    category="pure_doc_engineer" if is_eng_puredoc else "active_freshness",
                    prompt=(
                        f"Explain the SLA and onboarding runbook guide for {title} ({anchor})?"
                        if is_eng_puredoc
                        else f"What does the documentation in {title} ({anchor}) specify?"
                    ),
                    expected_doc_ids=(f"confluence:{pid}",),
                    expected_answer_tokens=(anchor,),
                    expect_zero_code_slices=is_eng_puredoc,
                )
            )
            role_counts[role] += 1
            canonical_idx += 1

    # Fill out rest of 1K, 5K, and 10K tiers with real harvested documentation pages
    # including realistic ~10% noise/tombstone/table diversity at every tier.
    while page_counter < total_pages:
        tier = 1000 if page_counter < 1000 else 5000 if page_counter < 5000 else 10000
        idx = page_counter
        mod10 = idx % 10
        sec = next_section()
        sp = SPACES[idx % len(SPACES)]
        pid = f"wiki_bulk_{idx:05d}"

        if sp == "~personal_notes" or mod10 == 9:
            add_spec(
                tier=tier,
                page_id=pid,
                space_key=sp if sp == "~personal_notes" else SPACES[idx % 5],
                title=(
                    f"Weekly Sync Meeting Notes {sec.title_hint} #{idx}"
                    if idx % 2 == 0
                    else f"[DEPRECATED] Legacy Notes {sec.title_hint} #{idx}"
                ),
                version_number=1,
                body_storage=f"<p>{sec.text}</p>",
                labels=("meeting-notes",) if idx % 2 == 0 else ("deprecated",),
                status="current",
                modified_at=now_dt - timedelta(days=(idx % 400) + 1),
                base_authority_weight=1.0,
                market_scope="CONFLUENCE",
                category="noise_meeting" if idx % 2 == 0 else "noise_deprecated",
                provenance_files=(sec.source_file,),
            )
        elif mod10 == 8 and idx % 20 == 8:
            add_spec(
                tier=tier,
                page_id=pid,
                space_key=sp,
                title=f"[DRAFT] Architecture Working Notes {sec.title_hint} #{idx}",
                version_number=1,
                body_storage=f"<p>{sec.text}</p>",
                labels=("draft",),
                status="current",
                modified_at=now_dt - timedelta(days=(idx % 180) + 1),
                base_authority_weight=1.0,
                market_scope="ENTERPRISE_DOC",
                category="noise_draft",
                provenance_files=(sec.source_file,),
            )
        else:
            tbl_suffix = ""
            prov: tuple[str, ...] = (sec.source_file,)
            if idx % 250 == 0:
                tbl = tables[(idx // 250) % len(tables)]
                tbl_suffix = f"\n\n{tbl.raw_table}"
                prov = (sec.source_file, tbl.source_file)
            add_spec(
                tier=tier,
                page_id=pid,
                space_key=sp,
                title=f"{sec.title_hint} Reference #{idx}",
                version_number=1,
                body_storage=f"<h2>{sec.heading_hint}</h2><p>{sec.text}</p>{tbl_suffix}",
                labels=("runbook",) if idx % 5 == 0 else (),
                status="current",
                modified_at=now_dt - timedelta(days=(idx % 300) + 1),
                base_authority_weight=1.0,
                market_scope="CONFLUENCE" if idx % 3 != 0 else None,
                category="canonical",
                provenance_files=prov,
            )

    provenance_counts = Counter(
        f.split("/")[0] + "/" + f.split("/")[1] if "/" in f else f
        for spec in specs
        for f in spec.provenance_files
    )
    file_counts = Counter(f for spec in specs for f in spec.provenance_files)
    digest_h = hashlib.sha256()
    for spec in specs:
        digest_h.update(f"{spec.dto.page_id}:{'|'.join(spec.provenance_files)}\n".encode())

    provenance_summary: dict[str, Any] = {
        "total_pages_constructed": len(specs),
        "unique_source_files_used": len(file_counts),
        "total_real_tables_harvested": len(tables),
        "total_real_sections_harvested": len(sections),
        "collections_breakdown": dict(provenance_counts.most_common(20)),
        "top_20_source_files": [
            {"source_file": f, "pages_grounded": c} for f, c in file_counts.most_common(20)
        ],
        "table_sources": sorted({t.source_file for t in tables[:16]}),
        "category_counts": dict(Counter(s.category for s in specs)),
        "space_counts": dict(Counter(s.dto.space_key for s in specs)),
        "manifest_sha256": digest_h.hexdigest(),
    }
    return specs, queries, provenance_summary
