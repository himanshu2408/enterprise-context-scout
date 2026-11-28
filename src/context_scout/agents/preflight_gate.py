"""Deterministic 6-Check Pre-Flight Quality Gate ($0 Local Bounce-Back Barrier).

Thin coordinator module delegating modular checks and persistence to
`context_scout.agents.preflight_pkg` while preserving public & private APIs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Final

from psycopg import Connection

from context_scout.agents.citation_gate import DocumentCitationGate
from context_scout.agents.preflight_pkg.bound_graph_repo import BoundGraphRepository
from context_scout.agents.preflight_pkg.checks_rrf_scopes_provenance_freshness import (
    PreFlightGatesMixin,
)
from context_scout.agents.preflight_pkg.checks_syntax_and_closure import (
    PreFlightSyntaxClosureMixin,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _CUSTOM_DOC_EMBEDDER as _CUSTOM_DOC_EMBEDDER,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _DOMAIN_SYNC_EPOCHS as _DOMAIN_SYNC_EPOCHS,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _EFFECTIVE_EXTRA_EXTENSIONS as _EFFECTIVE_EXTRA_EXTENSIONS,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _FILE_STAT_BLOB_CACHE as _FILE_STAT_BLOB_CACHE,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _IN_MEMORY_SYNC_MANIFESTS as _IN_MEMORY_SYNC_MANIFESTS,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _SAFE_DOMAIN_SLUG_RE,
    CUSTOM_CORPUS_INDEX_PATHS,
    CUSTOM_DOC_EXTENSIONS,
    PROMPT_STOPWORDS,
    PYTHON_BUILTINS,
    PYTHON_KEYWORDS,
    TYPESCRIPT_KEYWORDS,
    _trusted_manifest_prefixes,
    build_custom_doc_chunk_records,
    create_insufficient_context_diagnostic,
    derive_custom_repo_name,
    embed_custom_domain_texts,
    extract_document_text,
    invalidate_custom_corpus_cache,
    is_multi_repo_source_dir,
    read_custom_sync_manifest,
    register_custom_corpus_index,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _SYNC_MANIFEST_FILENAME as _SYNC_MANIFEST_FILENAME,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _SYNC_SKIP_DIRS as _SYNC_SKIP_DIRS,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _build_sync_principal as _build_sync_principal,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _deserialize_pg_market_scope as _deserialize_pg_market_scope,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _embed_query_for_hybrid_rrf as _embed_query_for_hybrid_rrf,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _format_pg_vector as _format_pg_vector,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _format_pg_vector_and_halfvec as _format_pg_vector_and_halfvec,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _get_custom_doc_embedder as _get_custom_doc_embedder,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _normalize_pg_edge_kind as _normalize_pg_edge_kind,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _normalize_pg_market_scope as _normalize_pg_market_scope,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _normalize_pg_symbol_kind as _normalize_pg_symbol_kind,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _should_skip_sync_parts as _should_skip_sync_parts,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _sync_record_to_dict as _sync_record_to_dict,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _tenant_uuid_prefix as _tenant_uuid_prefix,
)
from context_scout.agents.preflight_pkg.constants_and_state import (
    _validate_domain_slug as _validate_domain_slug,
)
from context_scout.agents.preflight_pkg.custom_domain_pg import (
    persist_custom_domain_to_pg,
    write_custom_sync_manifest,
)
from context_scout.agents.preflight_pkg.custom_domain_sync import (
    sync_custom_domain_corpus_if_needed,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.config import DomainConfig, ScoutSettings
from context_scout.db.repositories import CodeFileRecord, DocChunkRecord
from context_scout.db.session import (
    RLSConnectionManager as RLSConnectionManager,
)
from context_scout.db.session import (
    get_ingestion_pool as get_ingestion_pool,
)
from context_scout.db.session import (
    get_query_pool as get_query_pool,
)
from context_scout.schemas.contracts import (
    DocCitationSpan,
    GateAbstentionResult,
    GatePassResult,
    ImplementationContextPack,
    InsufficientContextDiagnostic,
    MissingItemRecord,
    PreFlightValidationReport,
    PrincipalContext,
    RoleType,
    VerbatimCodeSlice,
)
from context_scout.telemetry import ScoutTelemetryTracer


def _resolve_custom_corpus_index_path(domain_id: str) -> Path | None:
    if not _SAFE_DOMAIN_SLUG_RE.fullmatch(domain_id) or ".." in domain_id:
        return None
    allowed_prefixes = _trusted_manifest_prefixes()
    if domain_id in CUSTOM_CORPUS_INDEX_PATHS:
        real_cand = os.path.realpath(str(CUSTOM_CORPUS_INDEX_PATHS[domain_id]))
        if real_cand.startswith(allowed_prefixes):
            return Path(real_cand)
    candidates: list[Path] = [
        ScoutSettings().domains_dir / domain_id / _SYNC_MANIFEST_FILENAME,
        Path("domains") / domain_id / _SYNC_MANIFEST_FILENAME,
        Path(__file__).resolve().parents[3] / "domains" / domain_id / _SYNC_MANIFEST_FILENAME,
    ]
    for cand in candidates:
        real_cand = os.path.realpath(str(cand))
        if not real_cand.startswith(allowed_prefixes):
            continue
        if os.path.exists(real_cand):
            return Path(real_cand)
    if read_custom_sync_manifest(domain_id) is not None:
        return Path(os.path.realpath(str(candidates[0])))
    return None


class PreFlightValidator(PreFlightSyntaxClosureMixin, PreFlightGatesMixin):
    """Enforces 6 deterministic pre-flight validation gates before Gemini synthesis."""

    DEFAULT_CROSS_ENCODER_SCORE_THRESHOLD: Final[float] = 0.60
    DEFAULT_MIN_CITATION_OVERLAP: Final[float] = 1.0

    def __init__(
        self,
        repo: Any = None,
        slicer: DeterministicSlicer | None = None,
        expander: ASTDependencyExpander | None = None,
        min_rrf_score: float | None = None,
        cross_encoder_threshold: float = DEFAULT_CROSS_ENCODER_SCORE_THRESHOLD,
        min_citation_overlap: float = DEFAULT_MIN_CITATION_OVERLAP,
        principal: PrincipalContext | None = None,
        domain_id: str | None = None,
        domain_config: DomainConfig | None = None,
        citation_gate: DocumentCitationGate | None = None,
    ) -> None:
        self.repo = repo
        self.slicer = slicer or DeterministicSlicer()
        self.domain_config = domain_config or DomainConfig(
            domain_id=domain_id or ScoutSettings().default_domain_id
        )
        self.citation_gate = citation_gate or DocumentCitationGate(
            min_overlap_ratio=min_citation_overlap,
            require_citations_default=False,
            strict_freshness=self.domain_config.confluence_strict_freshness,
        )
        self.expander = expander or ASTDependencyExpander()
        self.min_rrf_score = (
            min_rrf_score
            if min_rrf_score is not None
            else self.domain_config.min_retrieval_confidence
        )
        self.cross_encoder_threshold = cross_encoder_threshold
        self.min_citation_overlap = min_citation_overlap
        self.principal = principal
        self.domain_id = domain_id

    def _resolve_graph_repo(
        self,
        repo: Any,
        conn: Connection[tuple[object, ...]] | None = None,
    ) -> BoundGraphRepository:
        active_repo = repo if repo is not None else self.repo
        if isinstance(active_repo, BoundGraphRepository) and conn is None:
            return active_repo
        return BoundGraphRepository(active_repo, conn=conn)

    def _resolve_principal(
        self,
        principal: PrincipalContext | None,
    ) -> PrincipalContext:
        if principal is not None:
            return principal
        if self.principal is not None:
            return self.principal
        from context_scout.plugins.registry import PluginRegistry

        default_scopes = ["public_eng"]
        primary_plugin = PluginRegistry.get_primary_domain_plugin()
        if primary_plugin is not None:
            for scope in primary_plugin.get_default_scopes():
                if scope not in default_scopes:
                    default_scopes.append(scope)
        return PrincipalContext(
            user_id="preflight_system",
            role=RoleType.ENGINEER,
            allowed_scopes=default_scopes,
        )

    def validate(
        self,
        pack: ImplementationContextPack | None = None,
        *,
        code_slices: list[VerbatimCodeSlice] | None = None,
        user_prompt: str | None = None,
        supporting_doc_citations: list[DocCitationSpan] | None = None,
        normalized_rrf_score: float | None = None,
        cross_encoder_score: float | None = None,
        repo: Any = None,
        principal: PrincipalContext | None = None,
        domain_id: str | None = None,
        conn: Connection[tuple[object, ...]] | None = None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None = None,
        overlay_files_by_path: dict[str, CodeFileRecord] | None = None,
    ) -> PreFlightValidationReport:
        """Executes all 6 deterministic preflight checks, returning a PreFlightValidationReport."""
        # Unpack parameters from pack if provided
        active_slices = (
            code_slices
            if code_slices is not None
            else (pack.code_slices if pack is not None else [])
        )
        active_prompt = (
            user_prompt if user_prompt is not None else (pack.user_task if pack is not None else "")
        )
        active_citations = (
            list(supporting_doc_citations)
            if supporting_doc_citations is not None
            else (list(pack.supporting_doc_citations) if pack is not None else [])
        )
        active_brief = pack.domain_knowledge_brief if pack is not None else None
        active_domain = (
            domain_id
            if domain_id is not None
            else (
                pack.domain_id
                if pack is not None
                else (
                    self.domain_id
                    or (self.domain_config.domain_id if self.domain_config else None)
                    or ScoutSettings().default_domain_id
                )
            )
        )
        active_principal = self._resolve_principal(principal)
        bound_repo = self._resolve_graph_repo(repo, conn=conn)

        tracer = ScoutTelemetryTracer.get_instance()
        with tracer.trace_preflight(
            span_name="scout.preflight_gate",
            domain_id=active_domain,
            prompt=active_prompt,
        ) as pf_span:
            # Incorporate verified citations from domain knowledge brief if present
            all_citations: list[DocCitationSpan] = list(active_citations)
            if active_brief and active_brief.verified_citations:
                for c in active_brief.verified_citations:
                    if c not in all_citations:
                        all_citations.append(c)

            check_1_passed, syntax_errors, syntax_missing = self.check_ast_syntax(
                active_slices,
                bound_repo=bound_repo,
                principal=active_principal,
                domain_id=active_domain,
            )

            # ---------------------------------------------------------------------
            # Check 2: 1-Hop AST Dependency Closure & Prompt Reference Coverage
            # ---------------------------------------------------------------------
            unresolved_symbols, auto_attached_count = self.check_symbol_resolution(
                code_slices=active_slices,
                bound_repo=bound_repo,
                principal=active_principal,
                domain_id=active_domain,
                overlay_files_by_path=overlay_files_by_path,
            )
            visible_symbols = bound_repo.list_visible_ast_symbols(active_principal, active_domain)
            visible_files = bound_repo.list_visible_code_files(active_principal, active_domain)

            missing_reference_identifiers, novel_target_identifiers = (
                self.partition_prompt_identifiers(
                    user_prompt=active_prompt,
                    visible_symbols=visible_symbols,
                    visible_files=visible_files,
                    code_slices=active_slices,
                )
            )
            check_2_passed = (
                len(unresolved_symbols) == 0 and len(missing_reference_identifiers) == 0
            )
            closure_missing: list[MissingItemRecord] = [
                MissingItemRecord(
                    kind="code_symbol",
                    identifier=sym,
                    reason=f"Unresolved internal symbol: {sym}",
                )
                for sym in unresolved_symbols
            ] + [
                MissingItemRecord(
                    kind="file" if "." in sym else "code_symbol",
                    identifier=sym,
                    reason=f"Referenced existing symbol/file missing from context: {sym}",
                )
                for sym in missing_reference_identifiers
            ]

            # ---------------------------------------------------------------------
            # Check 3: Retrieval Confidence & Relevance Thresholding
            # ---------------------------------------------------------------------
            check_3_passed, final_rrf_score = self.check_rrf_threshold(
                normalized_rrf_score=normalized_rrf_score,
                cross_encoder_score=cross_encoder_score,
            )
            rrf_missing: list[MissingItemRecord] = []
            if not check_3_passed:
                rrf_missing.append(
                    MissingItemRecord(
                        kind="citation",
                        identifier=f"rrf_score_{final_rrf_score}",
                        reason=(
                            f"Top retrieval score {final_rrf_score:.4f} is below "
                            f"threshold {self.min_rrf_score:.2f}"
                        ),
                    )
                )

            # ---------------------------------------------------------------------
            # Check 4: Principal Scope & Tenant Permission Mirroring
            # ---------------------------------------------------------------------
            (
                check_4_passed,
                permitted_slices,
                permitted_citations,
                excised_items,
                scope_missing,
            ) = self.check_principal_scopes(
                code_slices=active_slices,
                citations=all_citations,
                bound_repo=bound_repo,
                principal=active_principal,
                domain_id=active_domain,
                doc_chunks=doc_chunks,
            )
            active_slices = permitted_slices
            all_citations = permitted_citations

            # ---------------------------------------------------------------------
            # Check 5: Cryptographic Provenance Anchoring
            # ---------------------------------------------------------------------
            check_5_passed, unanchored_items, provenance_missing = (
                self.check_cryptographic_provenance(
                    code_slices=active_slices,
                    bound_repo=bound_repo,
                    principal=active_principal,
                    domain_id=active_domain,
                    overlay_files_by_path=overlay_files_by_path,
                )
            )

            # ---------------------------------------------------------------------
            # Check 6: Document Freshness & Staleness Invalidation + Citation Grounding
            # ---------------------------------------------------------------------
            citations_verified_100_pct, failed_citation_reasons = self.check_citations(
                citations=all_citations,
                doc_chunks=doc_chunks,
                bound_repo=bound_repo,
                principal=active_principal,
                domain_id=active_domain,
            )
            freshness_passed, stale_items, freshness_missing = self.check_document_freshness(
                citations=all_citations,
                doc_chunks=doc_chunks,
                bound_repo=bound_repo,
                principal=active_principal,
                domain_id=active_domain,
            )
            check_6_passed = citations_verified_100_pct and freshness_passed
            citation_missing: list[MissingItemRecord] = [
                MissingItemRecord(
                    kind="citation",
                    identifier=r[:40],
                    reason=r,
                )
                for r in failed_citation_reasons
            ]

            # Aggregate all missing items
            all_missing_items = (
                syntax_missing
                + closure_missing
                + rrf_missing
                + scope_missing
                + provenance_missing
                + freshness_missing
                + citation_missing
            )

            check_results = {
                "check_1_syntax": check_1_passed,
                "check_2_closure": check_2_passed,
                "check_3_rrf": check_3_passed,
                "check_4_scope": check_4_passed,
                "check_5_provenance": check_5_passed,
                "check_6_freshness": check_6_passed,
            }
            all_passed = all(check_results.values())
            brief_obj = active_brief
            if (
                brief_obj is not None
                and getattr(brief_obj, "sufficiency_verdict", "sufficient") == "insufficient"
            ):
                all_passed = False
                check_results["check_3_rrf"] = False
                missing_str = "; ".join(getattr(brief_obj, "missing_aspects", [])[:3])
                all_missing_items.append(
                    MissingItemRecord(
                        kind="citation",
                        identifier=active_domain,
                        reason=(
                            "Synthesized brief marked context insufficient"
                            + (f": {missing_str}" if missing_str else ".")
                        ),
                    )
                )
            if not active_slices and not all_citations:
                all_passed = False
                check_results["check_2_closure"] = False
                all_missing_items.append(
                    MissingItemRecord(
                        kind="file",
                        identifier=active_domain,
                        reason=(
                            "Context pack contains zero code slices and zero "
                            "supporting document citations"
                        ),
                    )
                )

            bounce_back_feedback: str | None = None
            if not all_passed:
                feedback_parts = [
                    "Pre-Flight Gate Validation FAILED ($0 Local Bounce-Back Required):"
                ]
                if not check_1_passed:
                    feedback_parts.append(
                        f"- Check 1 (AST Syntax Well-Formedness): Syntax errors detected: "
                        f"{syntax_errors}."
                    )
                if not check_2_passed:
                    if unresolved_symbols:
                        feedback_parts.append(
                            "- Check 2 (Internal Symbol Resolution): Missing dependencies: "
                            f"{unresolved_symbols}."
                        )
                    if missing_reference_identifiers:
                        feedback_parts.append(
                            "- Check 2 (Prompt Identifier Partitioning, VAL-01): "
                            f"Missing reference items: {missing_reference_identifiers}."
                        )
                if not check_3_passed:
                    feedback_parts.append(
                        f"- Check 3 (Normalized RRF Score): Top Normalized RRF score "
                        f"{final_rrf_score:.4f} is below threshold {self.min_rrf_score:.2f}."
                    )
                if not check_4_passed:
                    feedback_parts.append(
                        f"- Check 4 (Principal Scope Mirroring): Unauthorized items excised: "
                        f"{excised_items}."
                    )
                if not check_5_passed:
                    feedback_parts.append(
                        f"- Check 5 (Cryptographic Provenance): Unanchored items: "
                        f"{unanchored_items}."
                    )
                if not check_6_passed:
                    if failed_citation_reasons:
                        feedback_parts.append(
                            f"- Check 6 (Citation Verification): Citations failed: "
                            f"{'; '.join(failed_citation_reasons)}."
                        )
                    if stale_items:
                        feedback_parts.append(
                            f"- Check 6 (Document Freshness): Stale/superseded items: "
                            f"{stale_items}."
                        )
                bounce_back_feedback = "\n".join(feedback_parts)

            report = PreFlightValidationReport(
                passed=all_passed,
                unresolved_symbols=unresolved_symbols,
                missing_reference_identifiers=missing_reference_identifiers,
                novel_target_identifiers=novel_target_identifiers,
                normalized_rrf_score=final_rrf_score,
                citations_verified_100_pct=citations_verified_100_pct,
                auto_attached_ast_slices_count=auto_attached_count,
                bounce_back_feedback=bounce_back_feedback,
                syntax_errors=syntax_errors,
                excised_unauthorized_items=excised_items,
                unanchored_provenance_items=unanchored_items,
                stale_invalidated_items=stale_items,
                missing_items=all_missing_items,
                check_results=check_results,
            )

            # Mutate pack in-place if provided
            if pack is not None:
                pack.code_slices = active_slices
                pack.preflight_report = report

            pf_span.record_report(report)
            return report

    def evaluate_gate(
        self,
        pack: ImplementationContextPack | None = None,
        *,
        code_slices: list[VerbatimCodeSlice] | None = None,
        user_prompt: str | None = None,
        supporting_doc_citations: list[DocCitationSpan] | None = None,
        normalized_rrf_score: float | None = None,
        cross_encoder_score: float | None = None,
        repo: Any = None,
        principal: PrincipalContext | None = None,
        domain_id: str | None = None,
        conn: Connection[tuple[object, ...]] | None = None,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None = None,
        trace_id: str | None = None,
    ) -> GatePassResult | GateAbstentionResult:
        """Executes all 6 preflight checks and emits GatePassResult or GateAbstentionResult."""
        report = self.validate(
            pack=pack,
            code_slices=code_slices,
            user_prompt=user_prompt,
            supporting_doc_citations=supporting_doc_citations,
            normalized_rrf_score=normalized_rrf_score,
            cross_encoder_score=cross_encoder_score,
            repo=repo,
            principal=principal,
            domain_id=domain_id,
            conn=conn,
            doc_chunks=doc_chunks,
        )
        if report.passed:
            return GatePassResult(passed=True, report=report, pack=pack)

        slices = code_slices if code_slices is not None else (pack.code_slices if pack else [])
        diag = self.create_diagnostic(
            trace_id=trace_id or (pack.trace_id if pack else "trace_preflight_gate"),
            domain_id=domain_id
            or (
                pack.domain_id
                if pack
                else (
                    self.domain_id
                    or (self.domain_config.domain_id if self.domain_config else None)
                    or ScoutSettings().default_domain_id
                )
            ),
            report=report,
            partial_candidate_files=list({s.file_path for s in slices}),
        )
        return GateAbstentionResult(passed=False, diagnostic=diag, report=report)

    def create_diagnostic(
        self,
        trace_id: str,
        domain_id: str,
        report: PreFlightValidationReport,
        partial_candidate_files: list[str] | None = None,
        custom_reason: str | None = None,
    ) -> InsufficientContextDiagnostic:
        """Convenience method producing InsufficientContextDiagnostic(paid_tokens_spent=0)."""
        return create_insufficient_context_diagnostic(
            trace_id=trace_id,
            domain_id=domain_id,
            report=report,
            partial_candidate_files=partial_candidate_files,
            custom_reason=custom_reason,
        )


ContextPackValidator = PreFlightValidator

__all__ = [
    "CUSTOM_CORPUS_INDEX_PATHS",
    "CUSTOM_DOC_EXTENSIONS",
    "PROMPT_STOPWORDS",
    "PYTHON_BUILTINS",
    "PYTHON_KEYWORDS",
    "TYPESCRIPT_KEYWORDS",
    "BoundGraphRepository",
    "ContextPackValidator",
    "GateAbstentionResult",
    "GatePassResult",
    "PreFlightValidator",
    "build_custom_doc_chunk_records",
    "create_insufficient_context_diagnostic",
    "derive_custom_repo_name",
    "embed_custom_domain_texts",
    "extract_document_text",
    "invalidate_custom_corpus_cache",
    "is_multi_repo_source_dir",
    "persist_custom_domain_to_pg",
    "read_custom_sync_manifest",
    "register_custom_corpus_index",
    "sync_custom_domain_corpus_if_needed",
    "write_custom_sync_manifest",
]
