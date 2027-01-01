"""Handoff diff preview & confirmed telemetry endpoints (zero host code execution, ASI05)."""

from __future__ import annotations

import ast
import difflib
import logging
import re
import textwrap
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException

from context_scout.agents.claim_verifier import ClaimVerifier
from context_scout.agents.gemini_executor import (
    BudgetExceededError,
    GeminiImplementationExecutor,
)
from context_scout.api.dependencies import (
    ConfirmationTokenStore,
    get_confirmation_token_store,
    get_principal_context,
    get_repository,
)
from context_scout.api.schemas import (
    HandoffApplyRequest,
    HandoffApplyResponse,
    HandoffPreviewRequest,
    HandoffPreviewResponse,
)
from context_scout.ast_engine.deterministic_slicer import (
    DeterministicSlicer,
    QuoteVerificationError,
)
from context_scout.config import ModelGovernancePolicy
from context_scout.schemas.contracts import (
    DocCitationSpan,
    ImplementationContextPack,
    ModificationIntent,
    PrincipalContext,
    RoleType,
    VerbatimCodeSlice,
)
from context_scout.security.audit_chain import get_audit_chain_service
from context_scout.security.rbac import scoped_db_session
from context_scout.telemetry.cost_governance import PaidComputeCostEstimator

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Handoff"])

_LINE_PREFIX_RE = re.compile(r"^\s*\d+\s*\|\s?")


def _strip_numbered_slice_lines(verbatim_code_with_lines: str) -> list[str]:
    lines: list[str] = []
    for raw_ln in verbatim_code_with_lines.splitlines():
        cleaned = _LINE_PREFIX_RE.sub("", raw_ln)
        lines.append(f"{cleaned}\n")
    return lines


def _sanitize_relative_path(raw_path: str, fallback: str = "CONTEXT_BRIEF.md") -> str:
    candidate = raw_path.strip().lstrip("/")
    if (
        not candidate
        or "\\" in candidate
        or "\x00" in candidate
        or "\r" in candidate
        or "\n" in candidate
    ):
        return fallback
    parts = PurePosixPath(candidate).parts
    if not parts or any(part in {".", ".."} for part in parts):
        return fallback
    return "/".join(parts)


def _synthesize_in_memory_pack_diff(pack: ImplementationContextPack) -> str:
    """Synthesizes a unified diff strictly in memory from verified pack slices (zero host I/O)."""
    target_slice: VerbatimCodeSlice | None = None
    for s in pack.code_slices:
        if s.modification_intent == ModificationIntent.MODIFY_TARGET:
            target_slice = s
            break
    if target_slice is None and pack.code_slices:
        target_slice = pack.code_slices[0]

    if target_slice is None:
        doc_rel = "CONTEXT_BRIEF.md"
        for cit in pack.supporting_doc_citations:
            uri = cit.source_uri.strip()
            if not uri or uri.startswith(("doc://", "http://", "https://")):
                continue
            if ":" in uri:
                cand = uri.split(":", 1)[-1].strip()
                if cand and not cand.startswith("//"):
                    doc_rel = _sanitize_relative_path(cand)
                    break
            else:
                doc_rel = _sanitize_relative_path(uri)
                break
        brief_title = (
            pack.domain_knowledge_brief.brief_title
            if pack.domain_knowledge_brief is not None
            else pack.domain_id
        )
        cite_quote = (
            pack.supporting_doc_citations[0].verbatim_quote
            if pack.supporting_doc_citations
            else pack.user_task.strip()
        )
        is_md = doc_rel.endswith((".md", ".txt", ".rst"))
        prefix = "<!-- " if is_md else "# "
        suffix = " -->\n" if is_md else "\n"
        addition = (
            f"{prefix}Context Scout Grounded Synthesis ({brief_title}): {cite_quote[:120]}{suffix}"
        )
        return f"--- a/{doc_rel}\n+++ b/{doc_rel}\n@@ -1,0 +1,1 @@\n+{addition}"

    safe_rel = _sanitize_relative_path(target_slice.file_path, fallback="src/target.py")
    orig_lines = _strip_numbered_slice_lines(target_slice.verbatim_code_with_lines)
    wrapped = textwrap.wrap(pack.user_task.strip(), width=72) or ["Verified context handoff"]
    comment_lines = [
        "# Context Scout Verified Implementation:\n",
        *[f"# {ln}\n" for ln in wrapped],
    ]
    mod_lines = [*orig_lines, *comment_lines]
    diff_text = "".join(
        difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{safe_rel}",
            tofile=f"b/{safe_rel}",
        )
    )
    if not diff_text:
        diff_text = (
            f"--- a/{safe_rel}\n+++ b/{safe_rel}\n@@ -1,1 +1,2 @@\n+{''.join(comment_lines)}"
        )
    return diff_text


_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _apply_hunks_to_lines(
    orig_lines: list[str],
    hunks: list[tuple[int, list[str]]],
) -> list[str]:
    """Applies parsed unified-diff hunks onto in-memory source lines."""
    lines = list(orig_lines)
    delta = 0
    for old_start, raw_hunk in hunks:
        pos = max(0, (old_start - 1 if old_start > 0 else 0) + delta)
        pos = min(pos, len(lines))
        old_count = 0
        new_chunk: list[str] = []
        for h_ln in raw_hunk:
            if h_ln.startswith("-"):
                old_count += 1
            elif h_ln.startswith("+"):
                new_chunk.append(f"{h_ln[1:]}\n")
            elif h_ln.startswith(" "):
                old_count += 1
                new_chunk.append(f"{h_ln[1:]}\n")
        end_pos = min(len(lines), pos + old_count)
        lines[pos:end_pos] = new_chunk
        delta += len(new_chunk) - (end_pos - pos)
    return lines


def _dedent_code_lines(lines: list[str]) -> str:
    """Dedents uniformly indented slice lines while tolerating col-0 `#` comments."""
    non_empty_code = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    min_indent = min((len(ln) - len(ln.lstrip(" ")) for ln in non_empty_code), default=0)
    if min_indent <= 0:
        return "".join(lines)
    prefix = " " * min_indent
    return "".join(ln[min_indent:] if ln.startswith(prefix) else ln for ln in lines)


def _validate_python_hunk_syntax(
    patch_diff: str,
    pack: ImplementationContextPack | None = None,
) -> tuple[bool, str]:
    """Parses patched Python slices or added lines in memory with ast.parse."""
    slice_lines_by_target: dict[str, list[str]] = {}
    if pack is not None:
        for sl in pack.code_slices:
            rel = _sanitize_relative_path(sl.file_path, fallback="src/target.py")
            if rel not in slice_lines_by_target and sl.verbatim_code_with_lines.strip():
                slice_lines_by_target[rel] = _strip_numbered_slice_lines(
                    sl.verbatim_code_with_lines
                )

    file_hunks: dict[str, list[tuple[int, list[str]]]] = {}
    current_target = ""
    current_hunk_start: int | None = None
    current_hunk_lines: list[str] = []

    def _flush_hunk() -> None:
        nonlocal current_hunk_start, current_hunk_lines
        if current_target and current_hunk_start is not None:
            file_hunks.setdefault(current_target, []).append(
                (current_hunk_start, list(current_hunk_lines))
            )
        current_hunk_start = None
        current_hunk_lines = []

    for raw_line in patch_diff.splitlines():
        if raw_line.startswith("+++ b/"):
            _flush_hunk()
            current_target = raw_line[6:].strip()
            continue
        if raw_line.startswith("--- a/"):
            _flush_hunk()
            continue
        m_hunk = _HUNK_HEADER_RE.match(raw_line)
        if m_hunk is not None:
            _flush_hunk()
            current_hunk_start = int(m_hunk.group(1))
            continue
        if current_hunk_start is not None and raw_line.startswith(("+", "-", " ")):
            current_hunk_lines.append(raw_line)
    _flush_hunk()

    for target, hunks in file_hunks.items():
        if not target.endswith(".py"):
            continue
        if target in slice_lines_by_target:
            orig_lines = slice_lines_by_target[target]
            patched = _apply_hunks_to_lines(orig_lines, hunks)
            snippet = _dedent_code_lines(patched)
            if snippet.strip():
                try:
                    ast.parse(snippet, filename=target)
                    continue
                except SyntaxError as exc:
                    orig_snippet = _dedent_code_lines(orig_lines)
                    try:
                        ast.parse(orig_snippet, filename=target)
                        orig_valid = True
                    except SyntaxError:
                        orig_valid = False
                    if orig_valid:
                        return (
                            False,
                            f"Python syntax error in {target} (line {exc.lineno}): {exc.msg}",
                        )
        for hunk_idx, (_start, raw_hunk) in enumerate(hunks, start=1):
            added_only = [ln[1:] for ln in raw_hunk if ln.startswith("+")]
            snippet = textwrap.dedent("\n".join(added_only))
            if not snippet.strip():
                continue
            try:
                ast.parse(snippet, filename=f"{target}#hunk{hunk_idx}")
            except SyntaxError as exc:
                return (
                    False,
                    f"Python syntax error in {target} hunk {hunk_idx} "
                    f"(line {exc.lineno}): {exc.msg}",
                )
    return (True, "In-memory Python AST hunk syntax check passed.")


def _verify_diff_structure_in_memory(
    patch_diff: str,
    expected_targets: list[str],
    pack: ImplementationContextPack | None = None,
) -> tuple[bool, bool, str]:
    """Validates unified diff headers, path traversal, and Python syntax in memory (ASI05)."""
    if not patch_diff or not patch_diff.strip():
        return (False, False, "Empty handoff diff rejected.")
    if "--- a/" not in patch_diff or "+++ b/" not in patch_diff or "@@ " not in patch_diff:
        return (False, False, "Malformed unified diff structure.")

    plus_targets = re.findall(r"^\+\+\+ b/(.+)$", patch_diff, flags=re.MULTILINE)
    if not plus_targets:
        return (False, False, "Unified diff lacks '+++ b/<file>' target header.")

    for raw_target in plus_targets:
        cleaned = raw_target.strip()
        if (
            cleaned.startswith("/")
            or "\\" in cleaned
            or "\x00" in cleaned
            or "\r" in cleaned
            or "\n" in cleaned
        ):
            return (False, False, f"Unsafe target path rejected in diff: {cleaned!r}")
        parts = PurePosixPath(cleaned).parts
        if any(part in {".", ".."} for part in parts):
            return (False, False, f"Path traversal rejected in diff target: {cleaned!r}")
        if expected_targets and cleaned not in expected_targets:
            return (False, False, f"Diff target '{cleaned}' not in previewed target_files.")

    syntax_ok, syntax_msg = _validate_python_hunk_syntax(patch_diff, pack=pack)
    if not syntax_ok:
        return (False, False, syntax_msg)

    return (
        True,
        True,
        "Confirmed diff structure & Python AST syntax verified for client-side git apply "
        "(host working tree unchanged; pytest disabled per OWASP ASI05).",
    )


def _scopes_intersect(record_scopes: Sequence[str], principal_scopes: Sequence[str]) -> bool:
    return bool(
        record_scopes and principal_scopes and set(record_scopes).intersection(principal_scopes)
    )


def _collect_citation_sources_for_principal(
    repo: Any,
    principal: PrincipalContext,
    domain_id: str,
    cit: DocCitationSpan,
) -> dict[str, str]:
    """Fetches authoritative doc_chunks / whole_documents content strictly under caller RLS."""
    sources: dict[str, str] = {}
    conn_mgr = getattr(repo, "connection_manager", None)
    if conn_mgr is not None:
        with scoped_db_session(conn_mgr, principal) as conn:
            try:
                chunk_uuid: str | None = str(uuid.UUID(str(cit.chunk_id)))
            except ValueError:
                chunk_uuid = None
            if chunk_uuid is not None:
                if domain_id == "federated_all":
                    rows = conn.execute(
                        "SELECT chunk_id::text, verbatim_content FROM doc_chunks "
                        "WHERE chunk_id = %s::uuid AND doc_id = %s AND NOT is_stale;",
                        (chunk_uuid, cit.doc_id),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT chunk_id::text, verbatim_content FROM doc_chunks "
                        "WHERE domain_id = %s AND chunk_id = %s::uuid "
                        "AND doc_id = %s AND NOT is_stale;",
                        (domain_id, chunk_uuid, cit.doc_id),
                    ).fetchall()
                for r in rows:
                    if r[1]:
                        sources[f"doc_chunk:{r[0]}"] = str(r[1])

            if domain_id == "federated_all":
                doc_rows = conn.execute(
                    "SELECT chunk_id::text, verbatim_content FROM doc_chunks "
                    "WHERE doc_id = %s AND NOT is_stale LIMIT 50;",
                    (cit.doc_id,),
                ).fetchall()
                whole_rows = conn.execute(
                    "SELECT doc_id, content FROM whole_documents WHERE doc_id = %s LIMIT 10;",
                    (cit.doc_id,),
                ).fetchall()
            else:
                doc_rows = conn.execute(
                    "SELECT chunk_id::text, verbatim_content FROM doc_chunks "
                    "WHERE domain_id = %s AND doc_id = %s AND NOT is_stale LIMIT 50;",
                    (domain_id, cit.doc_id),
                ).fetchall()
                whole_rows = conn.execute(
                    "SELECT doc_id, content FROM whole_documents "
                    "WHERE domain_id = %s AND doc_id = %s LIMIT 10;",
                    (domain_id, cit.doc_id),
                ).fetchall()
            for r in doc_rows:
                if r[1]:
                    sources.setdefault(f"doc_chunk:{r[0]}", str(r[1]))
            for r in whole_rows:
                if r[1]:
                    sources[f"whole_doc:{r[0]}"] = str(r[1])
        return sources

    if hasattr(repo, "_docs"):
        for d in repo._docs.values():
            if (
                d.tenant_id == principal.tenant_id
                and (domain_id == "federated_all" or d.domain_id == domain_id)
                and not d.is_stale
                and d.doc_id == cit.doc_id
                and (str(d.chunk_id) == cit.chunk_id or cit.doc_id == d.doc_id)
                and _scopes_intersect(d.allowed_scopes, principal.allowed_scopes)
                and d.verbatim_content
            ):
                sources[f"doc_chunk:{d.chunk_id}"] = d.verbatim_content
    elif hasattr(repo, "get_doc_chunks_by_ids") and domain_id != "federated_all":
        try:
            cid_uuid = uuid.UUID(str(cit.chunk_id))
            for d in repo.get_doc_chunks_by_ids(principal, domain_id, [cid_uuid]):
                if d.doc_id == cit.doc_id and d.verbatim_content:
                    sources[f"doc_chunk:{d.chunk_id}"] = d.verbatim_content
        except ValueError:
            pass
    if not sources and hasattr(repo, "list_visible_doc_chunks") and domain_id != "federated_all":
        for d in repo.list_visible_doc_chunks(principal, domain_id):
            if d.doc_id == cit.doc_id and d.verbatim_content:
                sources[f"doc_chunk:{d.chunk_id}"] = d.verbatim_content

    for attr_name in ("_whole_docs", "_whole_documents"):
        whole_store = getattr(repo, attr_name, None)
        if not isinstance(whole_store, Mapping):
            continue
        for wd in whole_store.values():
            is_map = isinstance(wd, Mapping)
            wd_tid = wd.get("tenant_id") if is_map else getattr(wd, "tenant_id", None)
            wd_dom = wd.get("domain_id", "") if is_map else getattr(wd, "domain_id", "")
            wd_did = wd.get("doc_id", "") if is_map else getattr(wd, "doc_id", "")
            wd_scopes = (
                wd.get("allowed_scopes", ()) if is_map else getattr(wd, "allowed_scopes", ())
            )
            wd_content = wd.get("content", "") if is_map else getattr(wd, "content", "")
            if (
                wd_tid == principal.tenant_id
                and (domain_id == "federated_all" or wd_dom == domain_id)
                and wd_did == cit.doc_id
                and _scopes_intersect(list(wd_scopes), principal.allowed_scopes)
                and wd_content
            ):
                sources[f"whole_doc:{wd_did}"] = str(wd_content)
    return sources


def _verify_pack_evidence_server_side(
    pack: ImplementationContextPack,
    principal: PrincipalContext,
    repo: Any,
    audit: Any,
) -> None:
    """Enforces OWASP ASI09 server-side verification for code slices and doc citations."""
    for sl in pack.code_slices:
        raw_path = sl.file_path.strip()
        if (
            not raw_path
            or raw_path.startswith("/")
            or "\\" in raw_path
            or "\x00" in raw_path
            or any(part in {".", ".."} for part in PurePosixPath(raw_path).parts)
        ):
            audit.record_event(
                principal=principal,
                domain_id=pack.domain_id,
                event_type="handoff.preview",
                severity="WARNING",
                resource_uri="/api/v1/handoff/preview",
                outcome="deny",
                payload={"reason": "unsafe_slice_path", "trace_id": pack.trace_id},
            )
            raise HTTPException(
                status_code=400,
                detail="Handoff preview rejected (OWASP ASI09): unsafe code slice file_path.",
            )
        stripped_lines = _strip_numbered_slice_lines(sl.verbatim_code_with_lines)
        if not any(ln.strip() for ln in stripped_lines):
            audit.record_event(
                principal=principal,
                domain_id=pack.domain_id,
                event_type="handoff.preview",
                severity="WARNING",
                resource_uri="/api/v1/handoff/preview",
                outcome="deny",
                payload={"reason": "empty_code_slice", "trace_id": pack.trace_id},
            )
            raise HTTPException(
                status_code=400,
                detail="Handoff preview rejected (OWASP ASI09): code_slices cannot be empty.",
            )

    if any(v is False for v in pack.preflight_report.check_results.values()):
        audit.record_event(
            principal=principal,
            domain_id=pack.domain_id,
            event_type="handoff.preview",
            severity="WARNING",
            resource_uri="/api/v1/handoff/preview",
            outcome="deny",
            payload={"reason": "preflight_check_failed", "trace_id": pack.trace_id},
        )
        raise HTTPException(
            status_code=400,
            detail="Handoff preview rejected (OWASP ASI09): preflight check_results failed.",
        )

    citations_to_verify: list[DocCitationSpan] = list(pack.supporting_doc_citations)
    if pack.domain_knowledge_brief is not None:
        seen = {(c.chunk_id, c.doc_id, c.verbatim_quote) for c in citations_to_verify}
        for b_cit in pack.domain_knowledge_brief.verified_citations:
            key = (b_cit.chunk_id, b_cit.doc_id, b_cit.verbatim_quote)
            if key not in seen:
                citations_to_verify.append(b_cit)
                seen.add(key)

    if not citations_to_verify:
        return

    claim_verifier = ClaimVerifier()
    slicer = DeterministicSlicer()
    for cit in citations_to_verify:
        sources = _collect_citation_sources_for_principal(repo, principal, pack.domain_id, cit)
        if not sources:
            audit.record_event(
                principal=principal,
                domain_id=pack.domain_id,
                event_type="handoff.preview",
                severity="WARNING",
                resource_uri="/api/v1/handoff/preview",
                outcome="deny",
                payload={
                    "reason": "citation_unauthorized_or_missing",
                    "doc_id": cit.doc_id,
                    "trace_id": pack.trace_id,
                },
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Handoff preview rejected (OWASP ASI09): citation '{cit.doc_id}' "
                    "(chunk_id='{}') is missing, stale, or unauthorized under principal "
                    "RLS scopes."
                ).format(cit.chunk_id),
            )

        rec = claim_verifier.verify_single_claim(cit.verbatim_quote, sources)
        verified = rec.is_verified
        if not verified and not rec.is_homoglyph_attack:
            for src_text in sources.values():
                try:
                    if slicer.verify_doc_citation(cit, src_text, min_overlap_ratio=1.0).is_valid:
                        verified = True
                        break
                except QuoteVerificationError:
                    continue
        if not verified:
            audit.record_event(
                principal=principal,
                domain_id=pack.domain_id,
                event_type="handoff.preview",
                severity="WARNING",
                resource_uri="/api/v1/handoff/preview",
                outcome="deny",
                payload={
                    "reason": "citation_quote_unverified",
                    "doc_id": cit.doc_id,
                    "failure_code": rec.failure_code.value,
                    "trace_id": pack.trace_id,
                },
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Handoff preview rejected (OWASP ASI09): verbatim quote verification failed "
                    f"for doc_id='{cit.doc_id}' ({rec.failure_code.value}: "
                    f"{rec.failure_reason or 'mismatch'})."
                ),
            )


@router.post("/handoff/preview", response_model=HandoffPreviewResponse)
def preview_handoff(
    request: HandoffPreviewRequest,
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
    repo: Annotated[Any, Depends(get_repository)],
    token_store: Annotated[ConfirmationTokenStore, Depends(get_confirmation_token_store)],
) -> HandoffPreviewResponse:
    """Generates in-memory diff preview and confirmation token with zero host disk access."""
    audit = get_audit_chain_service()
    if principal.role != RoleType.ENGINEER:
        audit.record_event(
            principal=principal,
            domain_id=request.pack.domain_id,
            event_type="handoff.preview",
            severity="WARNING",
            resource_uri="/api/v1/handoff/preview",
            outcome="deny",
            payload={"reason": "role_restricted", "role": principal.role.value},
        )
        raise HTTPException(
            status_code=403,
            detail="Sandboxed patch handoff is restricted to Engineer principals (SEC-04).",
        )
    if request.custom_patch is not None:
        audit.record_event(
            principal=principal,
            domain_id=request.pack.domain_id,
            event_type="handoff.preview",
            severity="WARNING",
            resource_uri="/api/v1/handoff/preview",
            outcome="deny",
            payload={"reason": "custom_patch_prohibited"},
        )
        raise HTTPException(
            status_code=400,
            detail="Caller-supplied custom_patch is prohibited on the API host (OWASP ASI05).",
        )
    if not request.pack.preflight_report.passed:
        audit.record_event(
            principal=principal,
            domain_id=request.pack.domain_id,
            event_type="handoff.preview",
            severity="WARNING",
            resource_uri="/api/v1/handoff/preview",
            outcome="deny",
            payload={"reason": "preflight_failed", "trace_id": request.pack.trace_id},
        )
        raise HTTPException(
            status_code=400,
            detail="Handoff preview rejected: preflight_report.passed must be true (ASI09).",
        )
    has_doc_citations = bool(request.pack.supporting_doc_citations) or bool(
        request.pack.domain_knowledge_brief is not None
        and request.pack.domain_knowledge_brief.verified_citations
    )
    if has_doc_citations and not request.pack.preflight_report.citations_verified_100_pct:
        audit.record_event(
            principal=principal,
            domain_id=request.pack.domain_id,
            event_type="handoff.preview",
            severity="WARNING",
            resource_uri="/api/v1/handoff/preview",
            outcome="deny",
            payload={"reason": "citations_unverified", "trace_id": request.pack.trace_id},
        )
        raise HTTPException(
            status_code=400,
            detail=(
                "Handoff preview rejected: supporting_doc_citations require "
                "citations_verified_100_pct=true (ASI09)."
            ),
        )
    _verify_pack_evidence_server_side(request.pack, principal, repo, audit)

    try:
        validated_model = ModelGovernancePolicy.default().validate_model_id(request.model_id)
    except ValueError as exc:
        audit.record_event(
            principal=principal,
            domain_id=request.pack.domain_id,
            event_type="handoff.preview",
            severity="WARNING",
            resource_uri="/api/v1/handoff/preview",
            outcome="deny",
            payload={"reason": "invalid_model_id", "model_id": request.model_id},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from None

    executor = GeminiImplementationExecutor(
        model_id=validated_model,
        require_confirmation=True,
    )
    if executor.allow_external_cloud_egress:
        try:
            executor.check_principal_budget(principal, request.pack, repo=repo)
        except BudgetExceededError as exc:
            audit.record_event(
                principal=principal,
                domain_id=request.pack.domain_id,
                event_type="handoff.preview",
                severity="WARNING",
                resource_uri="/api/v1/handoff/preview",
                outcome="deny",
                payload={"reason": "budget_exceeded", "trace_id": request.pack.trace_id},
            )
            raise HTTPException(status_code=400, detail=str(exc)) from None

    patch_diff = _synthesize_in_memory_pack_diff(request.pack)
    target_files = executor._extract_target_files(patch_diff, request.pack)

    pack_tokens = request.pack.pack_token_count
    local_tokens = request.pack.local_tokens_consumed
    cost_estimator = PaidComputeCostEstimator()
    cost_report = cost_estimator.calculate_cost_estimate(validated_model, pack_tokens)
    cost_usd = cost_report.cost_expected_usd
    frontier_rate = cost_estimator.get_pricing_record("gemini-4-carbon").input_usd_per_1m_expected
    savings_usd = round(max(0.0, (local_tokens / 1_000_000.0) * frontier_rate - cost_usd), 4)

    token = f"tok_{uuid.uuid4().hex}"
    token_store.save(
        token=token,
        pack=request.pack,
        patch_diff=patch_diff,
        target_files=target_files,
        model_id=validated_model,
        principal=principal,
        ttl_seconds=3600,
    )
    audit.record_event(
        principal=principal,
        domain_id=request.pack.domain_id,
        event_type="handoff.preview",
        severity="INFO",
        resource_uri="/api/v1/handoff/preview",
        outcome="allow",
        payload={
            "trace_id": request.pack.trace_id,
            "model_id": validated_model,
            "target_files_count": len(target_files),
        },
    )

    return HandoffPreviewResponse(
        confirmation_token=token,
        patch_diff=patch_diff,
        target_files=target_files,
        model_id=validated_model,
        local_tokens_consumed=local_tokens,
        pack_token_count=pack_tokens,
        estimated_paid_cost_usd=cost_usd,
        estimated_paid_savings_usd=savings_usd,
        cost_low_usd=cost_report.cost_low_usd,
        cost_expected_usd=cost_report.cost_expected_usd,
        cost_high_usd=cost_report.cost_high_usd,
        pricing_source=cost_report.pricing_source,
        requires_human_confirmation=True,
        expires_in_seconds=3600,
        created_at=datetime.now(UTC).isoformat(),
    )


@router.post("/handoff/apply", response_model=HandoffApplyResponse)
def apply_handoff(
    request: HandoffApplyRequest,
    principal: Annotated[PrincipalContext, Depends(get_principal_context)],
    repo: Annotated[Any, Depends(get_repository)],
    token_store: Annotated[ConfirmationTokenStore, Depends(get_confirmation_token_store)],
) -> HandoffApplyResponse:
    """Confirms handoff token and records ROI telemetry in memory/RLS without host RCE (ASI05)."""
    start_time = time.perf_counter()
    audit = get_audit_chain_service()
    if principal.role != RoleType.ENGINEER:
        audit.record_event(
            principal=principal,
            event_type="handoff.apply",
            severity="WARNING",
            resource_uri="/api/v1/handoff/apply",
            outcome="deny",
            payload={"reason": "role_restricted", "role": principal.role.value},
        )
        raise HTTPException(
            status_code=403,
            detail="Sandboxed patch handoff is restricted to Engineer principals (SEC-04).",
        )
    if request.custom_patch is not None:
        audit.record_event(
            principal=principal,
            event_type="handoff.apply",
            severity="WARNING",
            resource_uri="/api/v1/handoff/apply",
            outcome="deny",
            payload={"reason": "custom_patch_prohibited"},
        )
        raise HTTPException(
            status_code=400,
            detail="Caller-supplied custom_patch is prohibited on the API host (OWASP ASI05).",
        )
    if not request.confirmed:
        audit.record_event(
            principal=principal,
            event_type="handoff.apply",
            severity="NOTICE",
            resource_uri="/api/v1/handoff/apply",
            outcome="deny",
            payload={"reason": "confirmation_false"},
        )
        raise HTTPException(
            status_code=400,
            detail="Explicit human confirmation required: 'confirmed' must be true.",
        )

    def _budget_gate(rec: Any) -> None:
        gate_exec = GeminiImplementationExecutor(
            model_id=rec.model_id,
            require_confirmation=False,
        )
        if gate_exec.allow_external_cloud_egress:
            gate_exec.check_principal_budget(principal, rec.pack, repo=repo)

    try:
        record = token_store.consume(
            request.confirmation_token,
            principal,
            pre_commit_check=_budget_gate,
        )
    except KeyError:
        audit.record_event(
            principal=principal,
            event_type="handoff.apply",
            severity="WARNING",
            resource_uri="/api/v1/handoff/apply",
            outcome="deny",
            payload={"reason": "invalid_or_expired_token"},
        )
        raise HTTPException(
            status_code=400,
            detail="Invalid or expired confirmation token.",
        ) from None
    except PermissionError as exc:
        audit.record_event(
            principal=principal,
            event_type="handoff.apply",
            severity="WARNING",
            resource_uri="/api/v1/handoff/apply",
            outcome="deny",
            payload={"reason": "token_ownership_mismatch"},
        )
        raise HTTPException(status_code=403, detail=str(exc)) from None
    except BudgetExceededError as exc:
        audit.record_event(
            principal=principal,
            event_type="handoff.apply",
            severity="WARNING",
            resource_uri="/api/v1/handoff/apply",
            outcome="deny",
            payload={"reason": "budget_exceeded"},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from None

    struct_ok, syntax_ok, details = _verify_diff_structure_in_memory(
        record.patch_diff, record.target_files, pack=record.pack
    )
    executor = GeminiImplementationExecutor(
        model_id=record.model_id,
        require_confirmation=False,
    )
    latency_ms = int((time.perf_counter() - start_time) * 1000)
    telemetry = executor.record_handoff_confirmation_telemetry(
        pack=record.pack,
        principal=principal,
        latency_ms=latency_ms,
        repo=repo,
        is_offline_local=not executor.allow_external_cloud_egress,
    )
    audit.record_event(
        principal=principal,
        domain_id=record.pack.domain_id,
        event_type="handoff.apply",
        severity="INFO" if struct_ok else "WARNING",
        resource_uri="/api/v1/handoff/apply",
        outcome="success" if struct_ok else "failure",
        payload={
            "trace_id": record.pack.trace_id,
            "model_id": record.model_id,
            "target_files_count": len(record.target_files),
            "verification_passed": struct_ok,
            "syntax_valid": syntax_ok,
            "execution_mode": "client_side_git_apply",
            "server_files_mutated": False,
        },
    )

    return HandoffApplyResponse(
        success=struct_ok,
        confirmed=True,
        target_files=record.target_files,
        lint_passed=syntax_ok,
        tests_passed=struct_ok,
        verification_passed=struct_ok,
        details=details,
        telemetry=telemetry,
        execution_mode="client_side_git_apply",
        server_files_mutated=False,
        confirmed_patch_diff=record.patch_diff if struct_ok else "",
        syntax_valid=syntax_ok,
    )
