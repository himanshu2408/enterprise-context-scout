"""Server side-effect matrix builders, Mermaid synthesis, AST snapping, and spec drift checks."""

from __future__ import annotations

import ast
import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Final

from context_scout.agents.conflict_detector import ConflictDetector
from context_scout.agents.intent_router import (
    is_jira_chunk,
)
from context_scout.ast_engine.side_effect_extractor import SideEffectExtractor
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    JiraIssueRecord,
    SideEffectRecord,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    ModificationIntent,
    SideEffectMatrixCategory,
    SideEffectMatrixItem,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)

_PILLAR5_TO_MATRIX_CATEGORY: Final[dict[str, SideEffectMatrixCategory]] = {
    "db_write": "DB_WRITE",
    "webhook": "HTTP_EGRESS",
    "email": "HTTP_EGRESS",
    "sms": "HTTP_EGRESS",
    "push_notification": "HTTP_EGRESS",
    "pubsub_kafka_event": "QUEUE_PUBLISH",
    "cron_job": "QUEUE_PUBLISH",
    "feature_flag": "ENV_CONTRACT",
}

_SLICE_CONTRACT_SIGNALS: Final[
    tuple[tuple[SideEffectMatrixCategory, re.Pattern[str], str], ...]
] = (
    (
        "AUTH_GUARD",
        re.compile(
            r"\b(require_scope|PrincipalContext|FORCE\s+ROW\s+LEVEL\s+SECURITY|"
            r"ROW\s+LEVEL\s+SECURITY|verify_signed_principal_token|validate_auth_secret|"
            r"Bearer|JWT)\b",
            re.IGNORECASE,
        ),
        "Auth / RLS Policy Gate",
    ),
    (
        "ENV_CONTRACT",
        re.compile(r"\b(os\.environ|getenv|process\.env|SCOUT_[A-Z0-9_]+|VITE_)\b"),
        "Environment & Secret Contract",
    ),
    (
        "DB_WRITE",
        re.compile(
            r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE|"
            r"ALTER\s+TABLE|upsert_|insert_)\b",
            re.IGNORECASE,
        ),
        "PostgreSQL / Persistence",
    ),
    (
        "HTTP_EGRESS",
        re.compile(r"\b(httpx\.|requests\.|urllib\.request|fetch\(|axios\.)\b"),
        "Outbound HTTP / Webhook",
    ),
    (
        "QUEUE_PUBLISH",
        re.compile(r"\b(enqueue|publish\(|kafka|pubsub|redis\.xadd|emit_event)\b", re.IGNORECASE),
        "Event Bus / Job Queue",
    ),
)


def _sanitize_mermaid_node_id(raw: str, fallback_idx: int) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw)
    if not cleaned:
        return f"node_{fallback_idx}"
    return cleaned if cleaned[0].isalpha() else f"n_{cleaned}"


def _sanitize_mermaid_label(raw: str) -> str:
    return re.sub(r'["`<>]', "'", raw).strip()[:48] or "node"


def _build_server_side_effects(
    *,
    code_slices: Sequence[VerbatimCodeSlice],
    files_by_path: Mapping[str, CodeFileRecord],
    side_effect_records: Sequence[SideEffectRecord] = (),
    conflicts: Sequence[str] = (),
    spec_drift_warnings: Sequence[str] = (),
    domain_id: str = "",
    brief_title: str | None = None,
    max_items: int = 24,
) -> list[SideEffectMatrixItem]:
    """Builds server-verified SideEffectMatrixItem rows using SideEffectExtractor + slices."""
    all_warnings = [*conflicts, *spec_drift_warnings]
    warning_blob = "; ".join(all_warnings).lower()
    has_warnings = bool(all_warnings)

    items: list[SideEffectMatrixItem] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    sliced_paths = {s.file_path for s in code_slices}
    collected_records: list[SideEffectRecord] = []
    covered_paths: set[str] = set()

    for se in side_effect_records:
        if not sliced_paths or se.file_path in sliced_paths:
            collected_records.append(se)
            covered_paths.add(se.file_path)

    missing_files = [
        files_by_path[p] for p in sorted(sliced_paths - covered_paths) if p in files_by_path
    ]
    if missing_files:
        extractor = SideEffectExtractor()
        for cf in missing_files:
            try:
                collected_records.extend(extractor.extract_from_code_file(cf))
            except Exception as exc:
                logger.debug(
                    "SideEffectExtractor skipped %s (%s): %s",
                    cf.file_path,
                    type(exc).__name__,
                    exc,
                )

    for se in collected_records:
        if len(items) >= max_items:
            break
        cat: SideEffectMatrixCategory = _PILLAR5_TO_MATRIX_CATEGORY.get(
            se.effect_category, "ENV_CONTRACT"
        )
        sym = se.qualified_symbol or se.file_path
        target = (
            f"{se.effect_category}: {se.target_identifier}"
            if se.target_identifier
            else (se.provider_or_driver or se.effect_category)
        )
        dedup_key = (cat, se.file_path, sym, target)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        matches_drift = has_warnings and (
            sym.lower() in warning_blob
            or se.file_path.lower() in warning_blob
            or (se.target_identifier and se.target_identifier.lower() in warning_blob)
        )
        line_range = (
            f"L{se.start_line}"
            if se.start_line == se.end_line
            else f"L{se.start_line}-L{se.end_line}"
        )
        note = (
            f"Spec drift warning matched against {sym} ({se.target_identifier})"
            if matches_drift
            else (
                se.trigger_condition
                or f"Tree-sitter Pillar-5 {se.effect_category} ({se.provider_or_driver or 'ast'}) "
                f"in {se.file_path}"
            )
        )
        items.append(
            SideEffectMatrixItem(
                side_effect_id=f"se-{se.side_effect_id}",
                effect_type=cat,
                qualified_symbol=sym,
                file_path=se.file_path,
                line_range=line_range,
                target_resource=target,
                spec_status="SPEC_DRIFT_WARNING" if matches_drift else "VERIFIED",
                verification_note=note,
            )
        )

    for sl in code_slices:
        if len(items) >= max_items:
            break
        code = sl.verbatim_code_with_lines or ""
        sym = sl.qualified_symbol or sl.file_path
        for cat, pat, resource_label in _SLICE_CONTRACT_SIGNALS:
            if len(items) >= max_items:
                break
            if not pat.search(code):
                continue
            if any(k[0] == cat and k[1] == sl.file_path and k[2] == sym for k in seen_keys):
                continue
            dedup_key = (cat, sl.file_path, sym, resource_label)
            seen_keys.add(dedup_key)
            matches_drift = has_warnings and (
                sym.lower() in warning_blob or sl.file_path.lower() in warning_blob
            )
            items.append(
                SideEffectMatrixItem(
                    side_effect_id=f"srv-slice-{len(items) + 1}",
                    effect_type=cat,
                    qualified_symbol=sym,
                    file_path=sl.file_path,
                    line_range=f"L{sl.start_line}-L{sl.end_line}",
                    target_resource=resource_label,
                    spec_status="SPEC_DRIFT_WARNING" if matches_drift else "VERIFIED",
                    verification_note=(
                        f"Spec drift detected against {sym}"
                        if matches_drift
                        else f"Server-verified in {sl.file_path} ({sl.modification_intent.value})"
                    ),
                )
            )

    for idx_w, warning in enumerate(all_warnings, start=1):
        if len(items) >= max_items:
            break
        if not warning.strip():
            continue
        sym_lbl = brief_title or domain_id or "spec_vs_code"
        dedup_key = ("ENV_CONTRACT", "spec-vs-code", sym_lbl, warning[:80])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        items.append(
            SideEffectMatrixItem(
                side_effect_id=f"srv-drift-{idx_w}",
                effect_type="ENV_CONTRACT",
                qualified_symbol=sym_lbl,
                file_path="spec-vs-code",
                line_range="N/A",
                target_resource="Documentation vs Implementation",
                spec_status="SPEC_DRIFT_WARNING",
                verification_note=warning,
            )
        )

    return items


def fetch_slice_ast_edges(
    bound_repo: Any,
    principal: Any,
    domain_id: str,
    hydrated_slices: Sequence[VerbatimCodeSlice],
    visible_symbols: Sequence[ASTSymbolRecord],
) -> list[ASTEdgeRecord]:
    """Fetches AST edges scoped to hydrated_slices[:12] symbols via indexed lookup."""
    if hasattr(bound_repo, "list_visible_ast_edges_for_symbols"):
        sl_q = {s.qualified_symbol for s in hydrated_slices[:12] if s.qualified_symbol}
        sl_short = {q.rsplit(".", 1)[-1] for q in sl_q}
        sl_sym_ids = [
            sym.symbol_id
            for sym in visible_symbols
            if sym.qualified_name in sl_q
            or (sym.bare_name and sym.bare_name in sl_short)
            or sym.qualified_name.rsplit(".", 1)[-1] in sl_short
        ]
        return list(bound_repo.list_visible_ast_edges_for_symbols(principal, domain_id, sl_sym_ids))
    return list(bound_repo.list_visible_ast_edges(principal, domain_id))


def _build_architecture_mermaid(
    *,
    code_slices: Sequence[VerbatimCodeSlice],
    citations: Sequence[DocCitationSpan],
    side_effects: Sequence[SideEffectMatrixItem],
    ast_edges: Sequence[ASTEdgeRecord] = (),
    symbols_by_id: Mapping[uuid.UUID, ASTSymbolRecord] | None = None,
) -> str | None:
    """Compiles a server-backed Mermaid flowchart from slices, AST edges, docs, and side effects."""
    if not code_slices and not citations and not side_effects:
        return None

    lines: list[str] = ["flowchart LR"]
    seen_ids: set[str] = set()
    slice_node_ids: list[tuple[str, VerbatimCodeSlice]] = []
    symbol_to_node_id: dict[str, str] = {}
    target_ids: list[str] = []

    for idx, sl in enumerate(code_slices[:12]):
        nid = _sanitize_mermaid_node_id(f"{sl.qualified_symbol}_{idx}", idx)
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        lbl = _sanitize_mermaid_label(sl.qualified_symbol or sl.file_path)
        lines.append(f'  {nid}["{lbl}"]')
        slice_node_ids.append((nid, sl))
        if sl.qualified_symbol:
            symbol_to_node_id.setdefault(sl.qualified_symbol, nid)
            short_sym = sl.qualified_symbol.rsplit(".", 1)[-1]
            symbol_to_node_id.setdefault(short_sym, nid)
        if sl.modification_intent == ModificationIntent.MODIFY_TARGET:
            target_ids.append(nid)

    primary_target_id = (
        target_ids[0] if target_ids else (slice_node_ids[0][0] if slice_node_ids else None)
    )

    emitted_edges: set[tuple[str, str, str]] = set()
    connected_nodes: set[str] = set()
    if primary_target_id:
        connected_nodes.add(primary_target_id)

    if ast_edges and symbols_by_id:
        for edge in ast_edges:
            src_sym = symbols_by_id.get(edge.source_symbol_id)
            if src_sym is None:
                continue
            src_nid = symbol_to_node_id.get(src_sym.qualified_name) or symbol_to_node_id.get(
                src_sym.bare_name or src_sym.qualified_name.rsplit(".", 1)[-1]
            )
            tgt_sym = symbols_by_id.get(edge.target_symbol_id) if edge.target_symbol_id else None
            tgt_q = tgt_sym.qualified_name if tgt_sym is not None else edge.target_qualified_name
            tgt_nid = symbol_to_node_id.get(tgt_q) or symbol_to_node_id.get(
                tgt_q.rsplit(".", 1)[-1]
            )
            if not src_nid or not tgt_nid or src_nid == tgt_nid:
                continue
            elbl = _sanitize_mermaid_label(edge.edge_kind)
            ekey = (src_nid, tgt_nid, elbl)
            if ekey in emitted_edges:
                continue
            emitted_edges.add(ekey)
            connected_nodes.add(src_nid)
            connected_nodes.add(tgt_nid)
            lines.append(f"  {src_nid} -->|{elbl}| {tgt_nid}")

    if primary_target_id:
        for nid, sl in slice_node_ids:
            if nid == primary_target_id or nid in connected_nodes:
                continue
            intent = sl.modification_intent
            if intent in (ModificationIntent.IMPORTED_TYPE, ModificationIntent.REFERENCE_ONLY):
                ekey = (nid, primary_target_id, intent.value)
            elif intent == ModificationIntent.DIRECT_CALLER:
                ekey = (nid, primary_target_id, "calls")
            elif intent == ModificationIntent.TEST_FIXTURE:
                ekey = (nid, primary_target_id, "verifies")
            elif intent == ModificationIntent.MODIFY_TARGET:
                ekey = (primary_target_id, nid, "co-modify")
            else:
                continue
            if ekey not in emitted_edges:
                emitted_edges.add(ekey)
                lines.append(f"  {ekey[0]} -->|{ekey[2]}| {ekey[1]}")

    for idx_c, cite in enumerate(citations[:4]):
        cid = _sanitize_mermaid_node_id(f"doc_{cite.chunk_id}_{idx_c}", len(seen_ids) + idx_c)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        clbl = _sanitize_mermaid_label(cite.doc_title or cite.chunk_id)
        lines.append(f'  {cid}["{clbl}"]')
        if primary_target_id:
            lines.append(f"  {cid} -->|spec| {primary_target_id}")

    for idx_fx, fx in enumerate(side_effects[:4]):
        fx_id = _sanitize_mermaid_node_id(f"fx_{fx.effect_type}_{idx_fx}", len(seen_ids) + idx_fx)
        if fx_id in seen_ids:
            continue
        seen_ids.add(fx_id)
        fxlbl = _sanitize_mermaid_label(f"{fx.effect_type}: {fx.target_resource}")
        lines.append(f'  {fx_id}["{fxlbl}"]')
        origin_id = (
            symbol_to_node_id.get(fx.qualified_symbol)
            or symbol_to_node_id.get(fx.qualified_symbol.rsplit(".", 1)[-1])
            or primary_target_id
        )
        if origin_id:
            lines.append(f"  {origin_id} -->|{fx.effect_type}| {fx_id}")

    return "\n".join(lines)


def _snap_python_ast_pointer_bounds(
    ptr: CodeSlicePointer,
    file_rec: CodeFileRecord,
) -> CodeSlicePointer:
    """Extends stale Python AST symbol bounds to the enclosing AST node when truncated."""
    if file_rec.language != "python" or not ptr.qualified_symbol or not file_rec.raw_content:
        return ptr
    target_name = ptr.qualified_symbol.rsplit(".", 1)[-1]
    if not target_name:
        return ptr
    try:
        tree = ast.parse(file_rec.raw_content)
    except SyntaxError as exc:
        logger.debug(
            "Skipping AST pointer bound snap for %s (%s): %s",
            ptr.file_path,
            type(exc).__name__,
            exc,
        )
        return ptr

    best_node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | None = None
    best_dist = 1_000_000
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == target_name
            and node.end_lineno is not None
        ):
            dist = abs(node.lineno - ptr.start_line)
            if dist <= 60 and dist < best_dist:
                best_dist = dist
                best_node = node

    if (
        best_node is not None
        and best_node.end_lineno is not None
        and (best_node.end_lineno > ptr.end_line or best_node.lineno != ptr.start_line)
    ):
        return ptr.model_copy(
            update={"start_line": best_node.lineno, "end_line": best_node.end_lineno}
        )
    return ptr


_SPEC_BACKTICK_RE: Final[re.Pattern[str]] = re.compile(r"`([A-Za-z_][A-Za-z0-9_./:-]{2,})`")
_SPEC_ENDPOINT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:GET|POST|PUT|PATCH|DELETE)\s+(/[A-Za-z0-9_./{}-]{3,})"
)
_SPEC_MISSING_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "python",
        "typescript",
        "postgres",
        "redis",
        "json",
        "yaml",
        "http",
        "https",
        "true",
        "false",
        "none",
        "null",
        "public",
        "private",
        "default",
        "readme",
    }
)


def _detect_prd_jira_spec_drift(
    *,
    domain_id: str,
    visible_files: Sequence[CodeFileRecord],
    visible_symbols: Sequence[ASTSymbolRecord],
    hydrated_slices: Sequence[VerbatimCodeSlice],
    side_effects: Sequence[SideEffectRecord],
    jira_issues: Sequence[JiraIssueRecord],
    doc_chunks: Sequence[DocChunkRecord],
) -> list[str]:
    """Detects PRD/Jira requirements drifting from live HEAD AST symbols and Pillar 5 effects."""
    warnings: list[str] = []
    detector = ConflictDetector()
    for raw_conflict in detector.detect_code_vs_doc_conflicts(
        list(hydrated_slices), list(doc_chunks)
    ):
        warnings.append(
            raw_conflict
            if raw_conflict.startswith("SPEC_DRIFT_WARNING")
            else f"SPEC_DRIFT_WARNING: {raw_conflict}"
        )

    code_corpus_low = "\n".join(
        [
            *(f.file_path for f in visible_files),
            *(f.raw_content for f in visible_files),
            *(s.qualified_name for s in visible_symbols),
            *(s.signature_skeleton for s in visible_symbols),
            *(slc.verbatim_code_with_lines for slc in hydrated_slices),
            *(se.target_identifier for se in side_effects),
            *(se.qualified_symbol for se in side_effects),
        ]
    ).lower()
    symbol_names_low = {s.qualified_name.lower() for s in visible_symbols} | {
        (s.bare_name or s.qualified_name.rsplit(".", 1)[-1]).lower() for s in visible_symbols
    }
    effect_targets_low = {se.target_identifier.lower() for se in side_effects}

    def _present_in_code(token: str) -> bool:
        tok_low = token.strip().lower()
        if not tok_low or tok_low in _SPEC_MISSING_STOPWORDS:
            return True
        if tok_low in symbol_names_low or tok_low in effect_targets_low:
            return True
        bare = tok_low.rsplit(".", 1)[-1]
        if len(bare) >= 4 and bare in symbol_names_low:
            return True
        return tok_low in code_corpus_low

    def _scan_spec_text(spec_ref: str, text: str) -> None:
        if not text.strip():
            return
        for match in _SPEC_BACKTICK_RE.findall(text):
            candidate = match.strip()
            looks_like_code = (
                "_" in candidate
                or "." in candidate
                or "/" in candidate
                or any(ch.isupper() for ch in candidate[1:])
            )
            if looks_like_code and len(candidate) >= 4 and not _present_in_code(candidate):
                warnings.append(
                    f"SPEC_DRIFT_WARNING ({spec_ref}): Spec references `{candidate}` "
                    f"which is missing from indexed AST/side-effects in '{domain_id}'."
                )
        for endpoint in _SPEC_ENDPOINT_RE.findall(text):
            if not _present_in_code(endpoint):
                warnings.append(
                    f"SPEC_DRIFT_WARNING ({spec_ref}): Spec mandates endpoint '{endpoint}' "
                    f"which was not detected in live AST/Pillar 5 side-effects of '{domain_id}'."
                )

    for issue in jira_issues:
        issue_text = issue.summary or ""
        _scan_spec_text(issue.issue_key, issue_text)
        for mr_ref in issue.linked_mrs:
            if mr_ref and not _present_in_code(mr_ref):
                logger.debug(
                    "Jira %s references external MR '%s' not matched locally",
                    issue.issue_key,
                    mr_ref,
                )

    for chunk in doc_chunks:
        if getattr(chunk, "is_stale", False):
            continue
        title_l = chunk.doc_title.lower()
        uri_l = chunk.source_uri.lower()
        is_spec_chunk = (
            chunk.source_type in {"jira", "spec", "confluence", "enterprise_doc"}
            or "prd" in title_l
            or "spec" in title_l
            or "rfc" in title_l
            or "jira" in uri_l
            or is_jira_chunk(chunk)
        )
        if not is_spec_chunk:
            continue
        meta = dict(getattr(chunk, "metadata_json", {}) or {})
        spec_id = str(
            meta.get("issue_key") or meta.get("ticket_key") or chunk.doc_id or chunk.doc_title
        )
        _scan_spec_text(spec_id, f"{chunk.section_heading}\n{chunk.verbatim_content}")

    return list(dict.fromkeys(warnings))
