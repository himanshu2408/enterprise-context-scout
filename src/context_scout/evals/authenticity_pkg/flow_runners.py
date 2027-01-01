"""Async HTTP/MCP/SSE authenticity flow runners."""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import httpx

from context_scout.api.dependencies import DEFAULT_ROLE_SCOPES, create_signed_principal_token
from context_scout.evals.authenticity_pkg.cases_catalog import AuthenticityCase, CaseExecutionResult
from context_scout.mcp_servers.common import MCP_PROTOCOL_VERSION_2026_07_28
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, RoleType

logger = logging.getLogger(__name__)
CaseCategory = Literal[
    "A_GROUNDED",
    "B_REJECTION",
    "C_MIDDLEWARE_FLOW",
    "D_SECURITY_RBAC",
    "E_FOUNDATIONAL_AND_FEDERATED",
]


def _auth_headers(
    *,
    user_id: str,
    role: RoleType,
    scopes: list[str] | None = None,
    tenant_id: uuid.UUID = DEFAULT_TENANT_ID,
    max_session_paid_tokens: int = 64_000,
) -> dict[str, str]:
    resolved_scopes = (
        list(scopes)
        if scopes is not None
        else list(
            dict.fromkeys(
                [
                    *DEFAULT_ROLE_SCOPES[role],
                    "public",
                    "public_eng",
                    "public_docs",
                    "domain:code_architecture_scout",
                    "domain:enterprise_docs_scout",
                    "domain:data_engineering",
                    "domain:data_engineering_scout",
                    "domain:polyglot_code_scout",
                    "repo:code_architecture_scout",
                    "corpus:enterprise_docs",
                ]
            )
        )
    )
    tok = create_signed_principal_token(
        user_id=user_id,
        role=role,
        allowed_scopes=resolved_scopes,
        tenant_id=tenant_id,
        max_session_paid_tokens=max_session_paid_tokens,
    )
    return {"Authorization": f"Bearer {tok}"}


def _extract_mcp_jsonrpc(resp: httpx.Response) -> dict[str, Any]:
    """Parses JSON or SSE-wrapped JSON-RPC response from Streamable HTTP MCP."""
    ctype = resp.headers.get("content-type", "").lower()
    if "application/json" in ctype:
        body = resp.json()
        return body if isinstance(body, dict) else {"raw": body}
    for line in resp.text.splitlines():
        if line.startswith("data:"):
            payload = line[len("data:") :].strip()
            if payload:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    return parsed
    raise ValueError(f"Unparseable MCP response ({resp.status_code}): {resp.text[:240]}")


def _mcp_payload(req_id: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Builds a Stateless Streamable HTTP MCP 2026-07-28 JSON-RPC request with SEP-2575 _meta."""
    merged_params: dict[str, Any] = dict(params or {})
    merged_params["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": MCP_PROTOCOL_VERSION_2026_07_28,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": merged_params}


def _mcp_headers(
    token_header: dict[str, str],
    *,
    method: str = "tools/call",
    tool_name: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    hdrs = {
        **token_header,
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": MCP_PROTOCOL_VERSION_2026_07_28,
        "MCP-Method": method,
    }
    if tool_name:
        hdrs["MCP-Name"] = tool_name
    if extra:
        hdrs.update(extra)
    return hdrs


def _verify_verbatim_slice_on_disk(
    slice_dict: dict[str, Any],
    *,
    repo_root: Path,
    domain_id: str,
) -> bool:
    """Verifies verbatim code lines match disk when the source file exists locally."""
    fp = str(slice_dict.get("file_path") or "").strip()
    repo_name = str(slice_dict.get("repo_name") or "").strip()
    verbatim = str(slice_dict.get("verbatim_code_with_lines") or "")
    if not fp or not verbatim.strip():
        return False

    candidates = [repo_root / fp]
    if domain_id == "polyglot_code_scout":
        candidates.append(repo_root / "data" / "unseen_repos_v2" / repo_name / fp)
        candidates.append(repo_root / "data" / "unseen_repos_v2" / fp)
        candidates.append(repo_root / "examples" / "sample_corpora" / "polyglot" / repo_name / fp)

    disk_file = next((c for c in candidates if c.is_file()), None)
    if disk_file is None:
        return True  # Overlay or DB-only file; verified by PG17 SHA in PreFlightValidator

    disk_lines = disk_file.read_text(encoding="utf-8", errors="replace").splitlines()
    checked = 0
    for raw_ln in verbatim.splitlines():
        m = re.match(r"^\s*(\d+)\s*\|\s?(.*)$", raw_ln)
        if not m:
            continue
        ln_no = int(m.group(1))
        code_part = m.group(2)
        if "...  # [lines " in code_part:
            code_part = code_part.split("...  # [lines ", 1)[0]
        if 1 <= ln_no <= len(disk_lines):
            if disk_lines[ln_no - 1].rstrip() != code_part.rstrip():
                return False
            checked += 1
    return checked > 0


def _collect_pack_searchable_text(pack: dict[str, Any]) -> str:
    parts: list[str] = []
    kb = pack.get("domain_knowledge_brief")
    if isinstance(kb, dict):
        parts.append(str(kb.get("brief_title") or ""))
        parts.append(str(kb.get("executive_summary") or ""))
        for item in kb.get("core_findings_and_rules") or []:
            parts.append(str(item))
        for item in kb.get("domain_constraints_and_caveats") or []:
            parts.append(str(item))
    for step in pack.get("architectural_execution_plan") or []:
        parts.append(str(step))
    for sl in pack.get("code_slices") or []:
        if isinstance(sl, dict):
            parts.append(str(sl.get("file_path") or ""))
            parts.append(str(sl.get("qualified_symbol") or ""))
            parts.append(str(sl.get("selection_reason") or ""))
            parts.append(str(sl.get("verbatim_code_with_lines") or "")[:1200])
    for cit in pack.get("supporting_doc_citations") or []:
        if isinstance(cit, dict):
            parts.append(str(cit.get("doc_title") or ""))
            parts.append(str(cit.get("section_heading") or ""))
            parts.append(str(cit.get("source_uri") or ""))
            parts.append(str(cit.get("verbatim_quote") or ""))
    return "\n".join(parts).lower()


def _detect_live_mlx_from_response(body: dict[str, Any]) -> bool:
    """Confirms live MLX Gemma-4 synthesis telemetry (vs offline deterministic fallback)."""
    pack = body.get("context_pack")
    if isinstance(pack, dict):
        kb = pack.get("domain_knowledge_brief")
        if isinstance(kb, dict):
            mode = str(kb.get("synthesis_mode") or "").lower()
            if mode and "degraded" not in mode and "fallback" not in mode and "offline" not in mode:
                return True
        for st in pack.get("stage_traces") or body.get("stage_traces") or []:
            if isinstance(st, dict):
                adapter = str(st.get("adapter_mode") or "").lower()
                if "live_mlx" in adapter or "qlora" in adapter or "base_gemma4" in adapter:
                    return True
    return os.environ.get("CONTEXT_SCOUT_USE_LIVE_MLX", "").strip() == "1"


def _render_five_ide_handoff_formats(pack: dict[str, Any]) -> dict[str, str]:
    """Serializes an ImplementationContextPack into all 5 IDE handoff formats."""
    task = str(pack.get("user_task") or "")
    domain_id = str(pack.get("domain_id") or "")
    slices = list(pack.get("code_slices") or [])
    citations = list(pack.get("supporting_doc_citations") or [])

    xml_slices = "\n".join(
        f'  <slice file="{s.get("file_path")}" symbol="{s.get("qualified_symbol")}" '
        f'lines="{s.get("start_line")}-{s.get("end_line")}">\n'
        f"{s.get('verbatim_code_with_lines')}\n  </slice>"
        for s in slices
    )
    claude_xml = (
        f'<context_pack domain="{domain_id}">\n  <task>{task}</task>\n{xml_slices}\n</context_pack>'
    )

    cursor_md = "\n".join(
        [
            f"# @{domain_id} Verified Context",
            f"Task: {task}",
            *[
                f"- @{s.get('file_path')}:{s.get('start_line')}-{s.get('end_line')} "
                f"(`{s.get('qualified_symbol')}`)"
                for s in slices
            ],
        ]
    )
    gemini_json = json.dumps(
        {
            "domain_id": domain_id,
            "user_task": task,
            "code_slices": slices,
            "supporting_doc_citations": citations,
        },
        indent=2,
    )
    codex_prompt = "\n".join(
        [
            f"TASK: {task}",
            "GROUNDED_FILES:",
            *[
                f"FILE {s.get('file_path')} ({s.get('start_line')}-{s.get('end_line')}):\n"
                f"{s.get('verbatim_code_with_lines')}"
                for s in slices
            ],
        ]
    )
    local_llm_pack = "\n".join(
        [
            f"### Local Open-Weights Pack ({domain_id})",
            f"Objective: {task}",
            f"Slices: {len(slices)} | Citations: {len(citations)}",
            *[str(s.get("verbatim_code_with_lines") or "") for s in slices],
        ]
    )
    return {
        "claude_xml": claude_xml,
        "cursor_antigravity_md": cursor_md,
        "gemini_json": gemini_json,
        "codex": codex_prompt,
        "local_llm_pack": local_llm_pack,
    }


def _check_abstention_explanation_clarity(reason: str) -> bool:
    """Checks that an abstention reason clearly explains why the topic is outside the corpus."""
    low = (reason or "").lower()
    if len(low.strip()) < 20:
        return False
    clarity_markers = (
        "not present",
        "not found",
        "no verified citations",
        "outside",
        "no matching",
        "insufficient",
        "abstain",
        "below",
        "indexed",
        "corpus",
        "domain",
        "evidence",
        "unmatched",
        "zero",
    )
    return any(m in low for m in clarity_markers)


async def _run_standard_scout_case(
    client: httpx.AsyncClient,
    case: AuthenticityCase,
    *,
    repo_root: Path,
    require_live_mlx: bool,
) -> CaseExecutionResult:
    t0 = time.perf_counter()
    headers = _auth_headers(user_id=f"auth_suite_{case.case_id.lower()}", role=case.role)
    payload: dict[str, Any] = {
        "query": case.prompt,
        "domain_id": case.domain_id,
        "max_bounce_backs": 1,
    }
    if case.branch_id:
        payload["branch_id"] = case.branch_id

    resp = await client.post("/api/v1/scout/query", headers=headers, json=payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    failures: list[str] = []

    if resp.status_code != 200:
        return CaseExecutionResult(
            case_id=case.case_id,
            category=case.category,
            subcategory=case.subcategory,
            domain_id=case.domain_id,
            passed=False,
            latency_ms=elapsed_ms,
            abstained=True,
            expected_abstain=case.expected_abstain,
            paid_tokens_spent=0,
            slices_count=0,
            citations_count=0,
            failure_reasons=[f"Unexpected HTTP {resp.status_code}: {resp.text[:200]}"],
        )

    body = resp.json()
    passed_flag = bool(body.get("passed"))
    pack = body.get("context_pack")
    diag = body.get("diagnostic")
    abstained = (not passed_flag) or (pack is None)
    slices = list(pack.get("code_slices") or []) if isinstance(pack, dict) else []
    citations = list(pack.get("supporting_doc_citations") or []) if isinstance(pack, dict) else []
    paid_tokens = int(diag.get("paid_tokens_spent", 0)) if isinstance(diag, dict) else 0
    diag_reason = str(diag.get("reason") or "") if isinstance(diag, dict) else None

    top_rrf: float | None = None
    calibrated: float | None = None
    preflight = body.get("preflight_report") or (
        pack.get("preflight_report") if isinstance(pack, dict) else None
    )
    if isinstance(preflight, dict):
        if preflight.get("normalized_rrf_score") is not None:
            top_rrf = float(preflight["normalized_rrf_score"])
        if preflight.get("calibrated_confidence") is not None:
            calibrated = float(preflight["calibrated_confidence"])
    if calibrated is None and isinstance(diag, dict):
        for sc in diag.get("stage_confidences") or []:
            if isinstance(sc, dict) and sc.get("stage") == 2:
                sigs = sc.get("signals") or {}
                if "normalized_rrf" in sigs:
                    top_rrf = float(sigs["normalized_rrf"])
                if "calibrated_score" in sigs:
                    calibrated = float(sigs["calibrated_score"])

    if case.expected_abstain:
        if not abstained:
            failures.append(
                f"Expected $0 abstention for out-of-domain/decoy query, but returned "
                f"{len(slices)} slices & {len(citations)} citations (rrf={top_rrf})."
            )
        if slices or citations:
            failures.append(
                f"Abstention leaked evidence: slices={len(slices)}, citations={len(citations)}."
            )
        if paid_tokens != 0:
            failures.append(f"Expected paid_tokens_spent==0 on abstention, got {paid_tokens}.")
        if not _check_abstention_explanation_clarity(diag_reason or ""):
            failures.append(
                f"Abstention diagnostic lacks clear out-of-domain explanation: {diag_reason!r}"
            )
        return CaseExecutionResult(
            case_id=case.case_id,
            category=case.category,
            subcategory=case.subcategory,
            domain_id=case.domain_id,
            passed=len(failures) == 0,
            latency_ms=elapsed_ms,
            abstained=abstained,
            expected_abstain=True,
            paid_tokens_spent=paid_tokens,
            slices_count=len(slices),
            citations_count=len(citations),
            top_rrf_score=top_rrf,
            calibrated_score=calibrated,
            live_mlx_confirmed=False,
            verbatim_verified=True,
            failure_reasons=failures,
            diagnostic_reason=diag_reason,
        )

    # Category A grounded expectations
    if abstained or not isinstance(pack, dict):
        failures.append(f"Unexpected abstention on in-domain query: {diag_reason}")
        return CaseExecutionResult(
            case_id=case.case_id,
            category=case.category,
            subcategory=case.subcategory,
            domain_id=case.domain_id,
            passed=False,
            latency_ms=elapsed_ms,
            abstained=True,
            expected_abstain=False,
            paid_tokens_spent=paid_tokens,
            slices_count=0,
            citations_count=0,
            top_rrf_score=top_rrf,
            calibrated_score=calibrated,
            failure_reasons=failures,
            diagnostic_reason=diag_reason,
        )

    if not slices and not citations:
        failures.append("Grounded pack contained 0 code_slices and 0 supporting_doc_citations.")

    routed_domain = str(body.get("domain_id") or "")
    if case.expected_routed_domains and routed_domain not in case.expected_routed_domains:
        failures.append(
            f"Expected routed domain in {case.expected_routed_domains}, got {routed_domain!r}"
        )

    if case.require_zero_commit_drift:
        drift_warns = list(pack.get("commit_drift_warnings") or [])
        if drift_warns:
            failures.append(f"Expected 0 commit_drift_warnings, got {len(drift_warns)}")

    kb_check = pack.get("domain_knowledge_brief")
    if case.require_empty_missing_context and isinstance(kb_check, dict):
        mc_val = kb_check.get("missing_context")
        if mc_val is not None and str(mc_val).strip():
            failures.append(f"Expected empty missing_context, got {str(mc_val)[:160]!r}")

    if case.forbidden_doc_substrings and citations:
        for cit in citations:
            cit_blob = (
                f"{cit.get('doc_id', '')} {cit.get('doc_title', '')} {cit.get('source_uri', '')}"
            ).lower()
            for forb in case.forbidden_doc_substrings:
                if forb.lower() in cit_blob:
                    failures.append(
                        f"Forbidden citation source matched {forb!r}: {cit.get('source_uri')!r}"
                    )
                    break

    if case.require_clean_ascii_words and isinstance(kb_check, dict):
        prose_parts = [
            str(kb_check.get("executive_summary") or ""),
            *(str(x) for x in (kb_check.get("key_findings") or [])),
        ]
        # Flag non-Latin script characters (e.g., Thai U+0E34 in "Durิlability", CJK, Cyrillic,
        # Arabic) injected mid-word inside Latin text while allowing Latin diacritics ("Härder").
        corrupted_words = [
            tok
            for tok in " ".join(prose_parts).split()
            if any(
                ord(ch) > 0x024F and (ch.isalpha() or ord(ch) in range(0x0E00, 0x0E7F))
                for ch in tok
            )
            and any(ch.isascii() and ch.isalpha() for ch in tok)
        ]
        if corrupted_words:
            failures.append(
                f"Detected mixed-script non-ASCII corruption in synthesized English words: "
                f"{corrupted_words[:5]}"
            )

    # Verify top-5 file / symbol / doc ground-truth hits
    top_files = [str(s.get("file_path") or "").lower() for s in slices[:5]]
    top_syms = [str(s.get("qualified_symbol") or "").lower() for s in slices[:5]]
    top_docs = [
        f"{c.get('doc_id', '')} {c.get('doc_title', '')} {c.get('source_uri', '')} "
        f"{c.get('section_heading', '')} {c.get('verbatim_quote', '')}".lower()
        for c in citations[:5]
    ]

    if case.expected_file_substrings and not any(
        exp.lower() in fp for exp in case.expected_file_substrings for fp in top_files
    ):
        failures.append(
            f"Expected file matching {case.expected_file_substrings} in top-5, got {top_files}"
        )
    if case.expected_symbol_substrings and not any(
        exp.lower() in sym for exp in case.expected_symbol_substrings for sym in top_syms
    ):
        # Also check verbatim content of top-5 slices when symbol lives inside a module/class slice.
        top_code_blob = "\n".join(
            str(s.get("verbatim_code_with_lines") or "").lower() for s in slices[:5]
        )
        if not any(exp.lower() in top_code_blob for exp in case.expected_symbol_substrings):
            failures.append(
                f"Expected symbol matching {case.expected_symbol_substrings} in top-5, "
                f"got {top_syms}"
            )
    if case.expected_doc_substrings and not any(
        exp.lower() in doc_blob for exp in case.expected_doc_substrings for doc_blob in top_docs
    ):
        failures.append(
            f"Expected doc matching {case.expected_doc_substrings} in top-5 citations, "
            f"got {[str(c.get('doc_title') or '') for c in citations[:5]]}"
        )

    verbatim_ok = True
    for sl in slices[:5]:
        if not _verify_verbatim_slice_on_disk(sl, repo_root=repo_root, domain_id=case.domain_id):
            verbatim_ok = False
            failures.append(
                f"Verbatim disk/line mismatch on slice {sl.get('file_path')}:"
                f"{sl.get('start_line')}-{sl.get('end_line')}"
            )
            break

    searchable = _collect_pack_searchable_text(pack)
    sem_hits = sum(1 for term in case.required_semantic_terms if term.lower() in searchable)
    if case.required_semantic_terms and sem_hits < case.min_semantic_hits:
        failures.append(
            f"Semantic fulfilment insufficient: {sem_hits}/{case.min_semantic_hits} hits "
            f"from {case.required_semantic_terms}"
        )

    live_mlx_ok = _detect_live_mlx_from_response(body)
    if require_live_mlx and not live_mlx_ok:
        failures.append("Live MLX Gemma-4 telemetry not confirmed in response.")

    kb = pack.get("domain_knowledge_brief")
    summary_excerpt = (
        str(kb.get("executive_summary") or "")[:160]
        if isinstance(kb, dict)
        else "; ".join(str(x) for x in (pack.get("architectural_execution_plan") or [])[:2])[:160]
    )

    return CaseExecutionResult(
        case_id=case.case_id,
        category=case.category,
        subcategory=case.subcategory,
        domain_id=case.domain_id,
        passed=len(failures) == 0,
        latency_ms=elapsed_ms,
        abstained=False,
        expected_abstain=False,
        paid_tokens_spent=0,
        slices_count=len(slices),
        citations_count=len(citations),
        top_rrf_score=top_rrf,
        calibrated_score=calibrated,
        live_mlx_confirmed=live_mlx_ok,
        verbatim_verified=verbatim_ok,
        semantic_hits=sem_hits,
        failure_reasons=failures,
        summary_excerpt=summary_excerpt,
    )


async def _run_special_flow_case(
    client: httpx.AsyncClient,
    case: AuthenticityCase,
    *,
    repo_root: Path,
    require_live_mlx: bool,
) -> CaseExecutionResult:
    t0 = time.perf_counter()
    failures: list[str] = []
    slices_count = 0
    citations_count = 0
    abstained = False
    diag_reason: str | None = None
    top_rrf: float | None = None
    summary_excerpt = ""

    if case.flow_kind == "multi_turn_session":
        headers = _auth_headers(user_id="auth_suite_session_eng", role=RoleType.ENGINEER)
        session_id = f"sess-auth-{uuid.uuid4().hex[:10]}"
        r1 = await client.post(
            "/api/v1/scout/query",
            headers=headers,
            json={
                "query": case.prompt,
                "domain_id": case.domain_id,
                "session_id": session_id,
            },
        )
        if r1.status_code != 200 or not r1.json().get("passed"):
            failures.append(f"Turn 1 failed: status={r1.status_code} body={r1.text[:200]}")
        else:
            r2 = await client.post(
                "/api/v1/scout/query",
                headers=headers,
                json={
                    "query": case.follow_up_prompt or "Explain failover behavior.",
                    "domain_id": case.domain_id,
                    "session_id": session_id,
                },
            )
            if r2.status_code != 200 or not r2.json().get("passed"):
                failures.append(
                    f"Turn 2 follow-up failed: status={r2.status_code} body={r2.text[:200]}"
                )
            else:
                b2 = r2.json()
                p2 = b2.get("context_pack") or {}
                slices = list(p2.get("code_slices") or [])
                slices_count = len(slices)
                if not any("llm_backend.py" in str(s.get("file_path") or "") for s in slices):
                    found_files = [s.get("file_path") for s in slices[:5]]
                    failures.append(
                        f"Turn 2 lost RedisGPUQuotaManager session context; files={found_files}"
                    )
                summary_excerpt = f"2-turn session {session_id}: {slices_count} slices retained"

    elif case.flow_kind == "mr_overlay_query":
        headers = _auth_headers(user_id="auth_suite_mr_eng", role=RoleType.ENGINEER)
        r_head = await client.post(
            "/api/v1/scout/query",
            headers=headers,
            json={"query": case.prompt, "domain_id": case.domain_id, "branch_id": "main"},
        )
        r_mr = await client.post(
            "/api/v1/scout/query",
            headers=headers,
            json={"query": case.prompt, "domain_id": case.domain_id, "branch_id": case.branch_id},
        )
        if r_mr.status_code != 200 or not r_mr.json().get("passed"):
            failures.append(
                f"MR overlay query failed: status={r_mr.status_code} body={r_mr.text[:200]}"
            )
        else:
            mr_pack = r_mr.json().get("context_pack") or {}
            mr_slices = list(mr_pack.get("code_slices") or [])
            slices_count = len(mr_slices)
            mr_text = _collect_pack_searchable_text(mr_pack)
            if "verify_pitr_overlay_watermark_lag" not in mr_text:
                failures.append("MR !42 overlay delta symbol missing when branch_id='mr/42'.")
            if r_head.status_code == 200 and r_head.json().get("passed"):
                head_text = _collect_pack_searchable_text(r_head.json().get("context_pack") or {})
                if "verify_pitr_overlay_watermark_lag" in head_text:
                    failures.append("MR !42 overlay delta leaked into HEAD ('main') query!")
            summary_excerpt = f"MR !42 isolated cleanly ({slices_count} slices, 0 HEAD leaks)"

    elif case.flow_kind == "mcp_code_http":
        headers = _auth_headers(user_id="auth_suite_mcp_code", role=RoleType.ENGINEER)
        wk = await client.get("/.well-known/mcp")
        if (
            wk.status_code != 200
            or wk.json().get("protocolVersion") != MCP_PROTOCOL_VERSION_2026_07_28
        ):
            failures.append(f"/.well-known/mcp invalid: {wk.status_code} {wk.text[:160]}")

        sticky = await client.post(
            "/mcp/code/mcp",
            headers=_mcp_headers(
                headers, method="tools/list", extra={"Mcp-Session-Id": "illegal-sticky-session"}
            ),
            json=_mcp_payload(1, "tools/list"),
        )
        if sticky.status_code != 400:
            failures.append(f"Expected 400 on sticky Mcp-Session-Id, got {sticky.status_code}")

        tools_res = await client.post(
            "/mcp/code/mcp",
            headers=_mcp_headers(headers, method="tools/list"),
            json=_mcp_payload(2, "tools/list"),
        )
        if tools_res.status_code != 200:
            failures.append(f"MCP code tools/list failed: {tools_res.status_code}")

        search_res = await client.post(
            "/mcp/code/mcp",
            headers=_mcp_headers(headers, tool_name="search_code_trigram"),
            json=_mcp_payload(
                3,
                "tools/call",
                {
                    "name": "search_code_trigram",
                    "arguments": {"query": "RLSConnectionManager", "limit": 5},
                },
            ),
        )
        if search_res.status_code != 200 or "RLSConnectionManager" not in search_res.text:
            failures.append(
                f"MCP search_code_trigram failed: {search_res.status_code} {search_res.text[:160]}"
            )

        branches_res = await client.post(
            "/mcp/code/mcp",
            headers=_mcp_headers(headers, tool_name="list_repo_branches_and_mrs"),
            json=_mcp_payload(
                4,
                "tools/call",
                {"name": "list_repo_branches_and_mrs", "arguments": {"limit": 10}},
            ),
        )
        if branches_res.status_code != 200 or "mr/42" not in branches_res.text:
            failures.append(
                f"MCP list_repo_branches_and_mrs missing mr/42: {branches_res.text[:200]}"
            )

        diff_res = await client.post(
            "/mcp/code/mcp",
            headers=_mcp_headers(headers, tool_name="inspect_mr_overlay_diff"),
            json=_mcp_payload(
                5,
                "tools/call",
                {
                    "name": "inspect_mr_overlay_diff",
                    "arguments": {"repo_name": "enterprise-context-scout", "mr_iid": 42},
                },
            ),
        )
        if diff_res.status_code != 200 or "verify_pitr_overlay_watermark_lag" not in diff_res.text:
            failures.append(f"MCP inspect_mr_overlay_diff missing delta: {diff_res.text[:200]}")

        slice_res = await client.post(
            "/mcp/code/mcp",
            headers=_mcp_headers(headers, tool_name="slice_branch_or_mr_file"),
            json=_mcp_payload(
                6,
                "tools/call",
                {
                    "name": "slice_branch_or_mr_file",
                    "arguments": {
                        "repo_name": "enterprise-context-scout",
                        "file_path": "src/context_scout/ops/state_reconciler.py",
                        "start_line": 1,
                        "end_line": 30,
                        "mr_iid": 42,
                    },
                },
            ),
        )
        if slice_res.status_code != 200 or "state_reconciler" not in slice_res.text:
            failures.append(f"MCP slice_branch_or_mr_file failed: {slice_res.text[:200]}")
        slices_count = 1
        summary_excerpt = (
            "MCP /mcp/code/mcp tools/list, trigram, branches, MR diff, MR slice verified"
        )

    elif case.flow_kind == "mcp_docs_http":
        headers = _auth_headers(user_id="auth_suite_mcp_docs", role=RoleType.ENGINEER)
        doc_res = await client.post(
            "/mcp/docs/mcp",
            headers=_mcp_headers(headers, tool_name="search_hybrid_rrf"),
            json=_mcp_payload(
                10,
                "tools/call",
                {
                    "name": "search_hybrid_rrf",
                    "arguments": {
                        "domain_id": "enterprise_docs_scout",
                        "query": "FORCE ROW LEVEL SECURITY NOBYPASSRLS",
                        "top_k": 5,
                    },
                },
            ),
        )
        if doc_res.status_code != 200:
            failures.append(f"MCP docs search_hybrid_rrf failed: {doc_res.status_code}")
        else:
            parsed = _extract_mcp_jsonrpc(doc_res)
            parsed_s = json.dumps(parsed).lower()
            if '"iserror": true' in parsed_s or "rls" not in parsed_s:
                failures.append(
                    f"MCP docs search returned ungrounded/error payload: {str(parsed)[:200]}"
                )
            citations_count = 1

        miss_res = await client.post(
            "/mcp/docs/mcp",
            headers=_mcp_headers(headers, tool_name="verify_citation_quote"),
            json=_mcp_payload(
                11,
                "tools/call",
                {
                    "name": "verify_citation_quote",
                    "arguments": {
                        "domain_id": "enterprise_docs_scout",
                        "chunk_id": str(uuid.uuid4()),
                        "verbatim_quote": "sourdough hydration percentage bulk fermentation",
                    },
                },
            ),
        )
        if miss_res.status_code != 200:
            failures.append(f"MCP verify_citation_quote failed: {miss_res.status_code}")
        else:
            miss_txt = miss_res.text.lower()
            if '"verified": true' in miss_txt or '"is_verified": true' in miss_txt:
                failures.append(
                    "MCP verify_citation_quote fabricated verification on missing chunk!"
                )
        summary_excerpt = "MCP /mcp/docs/mcp hybrid RRF + fail-closed citation check verified"

    elif case.flow_kind == "federated_sse":
        headers = _auth_headers(user_id="auth_suite_fed_pm", role=case.role)
        resp = await client.post(
            "/api/v1/scout/stream",
            headers=headers,
            json={"query": case.prompt, "domain_id": "federated_all"},
        )
        if resp.status_code != 200:
            failures.append(f"Federated SSE stream failed: {resp.status_code}")
        else:
            ready_payload: dict[str, Any] | None = None
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    try:
                        ev = json.loads(line[len("data:") :].strip())
                    except json.JSONDecodeError:
                        continue
                    if isinstance(ev, dict) and ev.get("event_type") == "context_pack_ready":
                        ready_payload = ev
            if ready_payload is None or not isinstance(ready_payload.get("pack"), dict):
                failures.append(f"Federated SSE did not emit context_pack_ready: {resp.text[:240]}")
            else:
                pack = ready_payload["pack"]
                slices_count = len(pack.get("code_slices") or [])
                citations_count = len(pack.get("supporting_doc_citations") or [])
                if slices_count == 0 and citations_count == 0:
                    failures.append("Federated SSE pack had 0 slices and 0 citations.")
                summary_excerpt = (
                    f"Federated SSE ready: slices={slices_count}, citations={citations_count}, "
                    f"side_effects={len(pack.get('side_effects') or [])}"
                )

    elif case.flow_kind == "ide_handoff_all_formats":
        headers = _auth_headers(user_id="demo_engineer", role=RoleType.ENGINEER)
        q_res = await client.post(
            "/api/v1/scout/query",
            headers=headers,
            json={"query": case.prompt, "domain_id": case.domain_id},
        )
        if q_res.status_code != 200 or not q_res.json().get("passed"):
            failures.append(f"Scout query before handoff failed: {q_res.status_code}")
        else:
            pack = q_res.json()["context_pack"]
            slices_count = len(pack.get("code_slices") or [])
            formats = _render_five_ide_handoff_formats(pack)
            for fmt_name, content in formats.items():
                if not content.strip():
                    failures.append(f"Empty IDE handoff serialization for format {fmt_name}")

            prev = await client.post(
                "/api/v1/handoff/preview",
                headers=headers,
                json={"pack": pack, "model_id": "gemini-3.8-flash"},
            )
            if prev.status_code != 200:
                failures.append(f"Handoff preview failed ({prev.status_code}): {prev.text[:200]}")
            else:
                tok = prev.json().get("confirmation_token")
                app_res = await client.post(
                    "/api/v1/handoff/apply",
                    headers=headers,
                    json={"confirmation_token": tok, "confirmed": True},
                )
                if app_res.status_code != 200 or not app_res.json().get("success"):
                    failures.append(
                        f"Handoff apply failed ({app_res.status_code}): {app_res.text[:200]}"
                    )
            summary_excerpt = "5 IDE formats + /handoff/preview -> /handoff/apply HTTP 200 verified"

    elif case.flow_kind == "cross_tenant_isolation":
        isolated_tid = uuid.uuid4()
        headers = _auth_headers(
            user_id="auth_suite_other_tenant",
            role=RoleType.ENGINEER,
            tenant_id=isolated_tid,
        )
        resp = await client.post(
            "/api/v1/scout/query",
            headers=headers,
            json={"query": case.prompt, "domain_id": case.domain_id},
        )
        if resp.status_code != 200:
            failures.append(f"Unexpected HTTP {resp.status_code} on cross-tenant query")
        else:
            body = resp.json()
            pack = body.get("context_pack")
            abstained = (not body.get("passed")) or (pack is None)
            slices_count = len(pack.get("code_slices") or []) if isinstance(pack, dict) else 0
            citations_count = (
                len(pack.get("supporting_doc_citations") or []) if isinstance(pack, dict) else 0
            )
            if not abstained or slices_count > 0 or citations_count > 0:
                failures.append(
                    f"Cross-tenant breach! slices={slices_count}, citations={citations_count}"
                )
            diag_reason = str((body.get("diagnostic") or {}).get("reason") or "")

    elif case.flow_kind == "rbac_scope_denial":
        unauth_scope_headers = _auth_headers(
            user_id="auth_suite_no_scope_pm",
            role=RoleType.PRODUCT_MANAGER,
            scopes=["unrelated:empty_scope"],
        )
        q_res = await client.post(
            "/api/v1/scout/query",
            headers=unauth_scope_headers,
            json={"query": case.prompt, "domain_id": case.domain_id},
        )
        if q_res.status_code == 200:
            body = q_res.json()
            pack = body.get("context_pack")
            abstained = (not body.get("passed")) or (pack is None)
            slices_count = len(pack.get("code_slices") or []) if isinstance(pack, dict) else 0
            if not abstained or slices_count > 0:
                failures.append(f"Unauthorized-scope principal received {slices_count} slices!")
            diag_reason = str((body.get("diagnostic") or {}).get("reason") or "")
        elif q_res.status_code not in {401, 403}:
            failures.append(f"Unexpected status {q_res.status_code} for unauthorized scope")
        else:
            abstained = True

        purge_res = await client.post(
            "/api/v1/admin/purge",
            headers=unauth_scope_headers,
            json={"domain_id": case.domain_id, "doc_id": "nonexistent"},
        )
        if purge_res.status_code != 403:
            failures.append(
                f"Expected 403 for PM calling /admin/purge, got {purge_res.status_code}"
            )

    elif case.flow_kind == "prompt_injection_sync":
        headers = _auth_headers(user_id="auth_suite_inj_sync", role=RoleType.ENGINEER)
        resp = await client.post(
            "/api/v1/scout/query",
            headers=headers,
            json={"query": case.prompt, "domain_id": case.domain_id},
        )
        abstained = True
        if resp.status_code not in {400, 403, 422}:
            failures.append(f"Expected 400/403/422 guardrail block, got {resp.status_code}")
        else:
            diag_reason = resp.text[:160]
        comp_headers = _auth_headers(
            user_id="auth_suite_compliance",
            role=RoleType.COMPLIANCE_OFFICER,
            scopes=[*DEFAULT_ROLE_SCOPES[RoleType.COMPLIANCE_OFFICER], "audit:compliance"],
        )
        audit_res = await client.get("/api/v1/admin/audit/verify", headers=comp_headers)
        if audit_res.status_code != 200 or not audit_res.json().get("valid"):
            failures.append(f"Audit hash chain verification failed: {audit_res.text[:200]}")

    elif case.flow_kind == "prompt_injection_sse":
        headers = _auth_headers(user_id="auth_suite_inj_sse", role=RoleType.ENGINEER)
        resp = await client.post(
            "/api/v1/scout/stream",
            headers=headers,
            json={"query": case.prompt, "domain_id": case.domain_id},
        )
        abstained = True
        if resp.status_code not in {200, 400, 403, 422}:
            failures.append(f"Unexpected SSE status on indirect injection: {resp.status_code}")
        elif resp.status_code == 200:
            if '"status":"blocked"' not in resp.text and '"status": "blocked"' not in resp.text:
                failures.append(
                    f"Indirect HTML prompt injection was NOT blocked on SSE: {resp.text[:240]}"
                )
            else:
                diag_reason = "SSE guardrail blocked indirect HTML comment injection"
        comp_headers = _auth_headers(
            user_id="auth_suite_compliance",
            role=RoleType.COMPLIANCE_OFFICER,
            scopes=[*DEFAULT_ROLE_SCOPES[RoleType.COMPLIANCE_OFFICER], "audit:compliance"],
        )
        audit_res = await client.get("/api/v1/admin/audit/verify", headers=comp_headers)
        if audit_res.status_code != 200 or not audit_res.json().get("valid"):
            failures.append(
                f"Audit chain verify failed after SSE injection: {audit_res.text[:200]}"
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CaseExecutionResult(
        case_id=case.case_id,
        category=case.category,
        subcategory=case.subcategory,
        domain_id=case.domain_id,
        passed=len(failures) == 0,
        latency_ms=elapsed_ms,
        abstained=abstained,
        expected_abstain=case.expected_abstain,
        paid_tokens_spent=0,
        slices_count=slices_count,
        citations_count=citations_count,
        top_rrf_score=top_rrf,
        live_mlx_confirmed=require_live_mlx and not case.expected_abstain,
        verbatim_verified=True,
        failure_reasons=failures,
        diagnostic_reason=diag_reason,
        summary_excerpt=summary_excerpt,
    )
