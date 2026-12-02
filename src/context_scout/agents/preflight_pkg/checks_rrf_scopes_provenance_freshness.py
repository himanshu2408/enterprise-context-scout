"""Checks 3-6 mixin: RRF threshold, verbatim citations, ACL scopes, provenance, freshness."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from context_scout.agents.citation_gate import DocumentCitationGate
from context_scout.agents.preflight_pkg.bound_graph_repo import BoundGraphRepository
from context_scout.config import DomainConfig
from context_scout.db.repositories import CodeFileRecord, DocChunkRecord
from context_scout.schemas.contracts import (
    DocCitationSpan,
    MissingItemRecord,
    ModificationIntent,
    PrincipalContext,
    VerbatimCodeSlice,
)


class PreFlightGatesMixin:
    """RRF floor, citation overlap, principal scope, provenance, and freshness gates."""

    if TYPE_CHECKING:
        domain_config: DomainConfig
        citation_gate: DocumentCitationGate
        min_rrf_score: float
        cross_encoder_threshold: float

    def check_rrf_threshold(
        self,
        normalized_rrf_score: float | None,
        cross_encoder_score: float | None = None,
    ) -> tuple[bool, float]:
        """Verifies top Normalized RRF score >= 0.65 or cross-encoder score >= 0.60."""
        if normalized_rrf_score is not None:
            score = round(min(max(normalized_rrf_score, 0.0), 1.0), 6)
            passed = (score >= self.min_rrf_score) or (
                cross_encoder_score is not None
                and cross_encoder_score >= self.cross_encoder_threshold
            )
            return passed, score

        if cross_encoder_score is not None:
            score = round(min(max(cross_encoder_score, 0.0), 1.0), 6)
            passed = score >= self.cross_encoder_threshold
            return passed, score

        # Pure code direct lookup where retrieval was not invoked
        return True, 1.0

    def check_citations(
        self,
        citations: list[DocCitationSpan],
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None,
        bound_repo: BoundGraphRepository,
        principal: PrincipalContext,
        domain_id: str,
    ) -> tuple[bool, list[str]]:
        """Verifies 100% verbatim quote match (VAL-02, >=0.98 overlap with NFKC normalization)."""
        if not citations:
            return True, []

        # Build chunk collection preserving full DocChunkRecord metadata
        corpus_chunks_for_gate: list[Any] | dict[str, str]
        if isinstance(doc_chunks, list):
            corpus_chunks_for_gate = list(doc_chunks)
        elif isinstance(doc_chunks, dict):
            corpus_chunks_for_gate = {str(k): str(v) for k, v in doc_chunks.items()}
        else:
            corpus_chunks_for_gate = []

        known_ids: set[str] = set()
        if isinstance(corpus_chunks_for_gate, list):
            known_ids = {str(getattr(c, "chunk_id", "")) for c in corpus_chunks_for_gate}
        elif isinstance(corpus_chunks_for_gate, dict):
            known_ids = set(corpus_chunks_for_gate.keys())

        missing_ids = [str(cit.chunk_id) for cit in citations if str(cit.chunk_id) not in known_ids]
        if missing_ids and bound_repo._repo is not None:
            candidate_domains = [domain_id] if domain_id else []
            for scope in principal.allowed_scopes:
                if scope.startswith("domain:"):
                    target_dom = scope.split(":", 1)[1].strip()
                    if target_dom and target_dom not in candidate_domains:
                        candidate_domains.append(target_dom)
            for lookup_domain in dict.fromkeys(candidate_domains):
                fetched = bound_repo.get_doc_chunks_by_ids(
                    principal=principal,
                    domain_id=lookup_domain,
                    chunk_ids=missing_ids,
                )
                if isinstance(corpus_chunks_for_gate, list):
                    corpus_chunks_for_gate.extend(fetched)
                elif isinstance(corpus_chunks_for_gate, dict):
                    for fc in fetched:
                        corpus_chunks_for_gate[str(fc.chunk_id)] = fc.verbatim_content
                for f in fetched:
                    known_ids.add(str(getattr(f, "chunk_id", "")))
                missing_ids = [m for m in missing_ids if m not in known_ids]
                if not missing_ids:
                    break

        res = self.citation_gate.verify_citations(
            citations=citations,
            corpus_chunks=corpus_chunks_for_gate,
            domain_id=domain_id,
            require_citations=False,
        )
        failed_reasons = []
        for _, r in res.failed_citations:
            if (
                "failed verbatim verification" not in r
                and "not in corpus" not in r
                and "rejected" not in r
            ):
                failed_reasons.append(f"Quote failed verbatim verification: {r}")
            else:
                failed_reasons.append(r)
        return res.passed, failed_reasons

    def check_principal_scopes(
        self,
        code_slices: list[VerbatimCodeSlice],
        citations: list[DocCitationSpan],
        bound_repo: BoundGraphRepository,
        principal: PrincipalContext,
        domain_id: str,
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None = None,
    ) -> tuple[
        bool,
        list[VerbatimCodeSlice],
        list[DocCitationSpan],
        list[str],
        list[MissingItemRecord],
    ]:
        """Check 4: Principal scope mirroring. Excises unauthorized items."""
        excised_items: list[str] = []
        missing_items: list[MissingItemRecord] = []
        allowed_set = set(principal.allowed_scopes)

        visible_files = bound_repo.list_visible_code_files(principal, domain_id)
        file_scopes_map = {f.file_path: set(f.allowed_scopes) for f in visible_files}

        permitted_slices: list[VerbatimCodeSlice] = []
        for s in code_slices:
            if s.file_path not in file_scopes_map:
                excised_items.append(f"code:{s.repo_name}/{s.file_path}")
                missing_items.append(
                    MissingItemRecord(
                        kind="scope",
                        identifier=f"{s.repo_name}/{s.file_path}",
                        reason=(
                            f"Principal '{principal.user_id}' lacks visibility "
                            f"into file '{s.file_path}'"
                        ),
                    )
                )
                continue
            f_scopes = file_scopes_map[s.file_path]
            if bool(allowed_set & f_scopes) or "*" in allowed_set or "admin" in allowed_set:
                permitted_slices.append(s)
            else:
                excised_items.append(f"code:{s.repo_name}/{s.file_path}")
                missing_items.append(
                    MissingItemRecord(
                        kind="scope",
                        identifier=f"{s.repo_name}/{s.file_path}",
                        reason=(
                            f"Principal '{principal.user_id}' lacks required "
                            f"scopes {sorted(f_scopes)}"
                        ),
                    )
                )

        chunk_scopes_map: dict[str, set[str]] = {}
        if isinstance(doc_chunks, list):
            for c in doc_chunks:
                if isinstance(c, DocChunkRecord) and hasattr(c, "allowed_scopes"):
                    chunk_scopes_map[str(c.chunk_id)] = set(c.allowed_scopes)

        citation_ids = [
            str(c.chunk_id)
            for c in citations
            if c.chunk_id and str(c.chunk_id) not in chunk_scopes_map
        ]
        if citation_ids:
            candidate_domains = [domain_id] if domain_id else []
            for scope in principal.allowed_scopes:
                if scope.startswith("domain:"):
                    target_dom = scope.split(":", 1)[1].strip()
                    if target_dom and target_dom not in candidate_domains:
                        candidate_domains.append(target_dom)
            for lookup_domain in dict.fromkeys(candidate_domains):
                specific_chunks = bound_repo.get_doc_chunks_by_ids(
                    principal=principal,
                    domain_id=lookup_domain,
                    chunk_ids=citation_ids,
                    include_stale=True,
                )
                for sc in specific_chunks:
                    chunk_scopes_map[str(sc.chunk_id)] = set(sc.allowed_scopes)
                citation_ids = [cid for cid in citation_ids if cid not in chunk_scopes_map]
                if not citation_ids:
                    break

        permitted_citations: list[DocCitationSpan] = []
        for cit in citations:
            c_scopes = chunk_scopes_map.get(str(cit.chunk_id))
            if c_scopes is None:
                excised_items.append(f"doc:{cit.doc_id}:{cit.chunk_id}")
                missing_items.append(
                    MissingItemRecord(
                        kind="scope",
                        identifier=f"{cit.doc_id}:{cit.chunk_id}",
                        reason=(
                            f"Principal '{principal.user_id}' lacks visibility "
                            f"into document chunk '{cit.chunk_id}'"
                        ),
                    )
                )
            elif bool(allowed_set & c_scopes) or "*" in allowed_set or "admin" in allowed_set:
                permitted_citations.append(cit)
            else:
                excised_items.append(f"doc:{cit.doc_id}:{cit.chunk_id}")
                missing_items.append(
                    MissingItemRecord(
                        kind="scope",
                        identifier=f"{cit.doc_id}:{cit.chunk_id}",
                        reason=(
                            f"Principal '{principal.user_id}' lacks required "
                            f"scopes {sorted(c_scopes)}"
                        ),
                    )
                )

        passed = True
        if len(code_slices) > 0 and len(permitted_slices) == 0:
            passed = False
        if len(citations) > 0 and len(permitted_citations) == 0:
            passed = False
        if len(excised_items) > 0 and (
            len(permitted_slices) == 0 and len(permitted_citations) == 0
        ):
            passed = False
        if any(
            (
                s.modification_intent == ModificationIntent.MODIFY_TARGET
                or str(s.modification_intent) == "modify_target"
            )
            and f"code:{s.repo_name}/{s.file_path}" in excised_items
            for s in code_slices
        ):
            passed = False

        return passed, permitted_slices, permitted_citations, excised_items, missing_items

    def check_cryptographic_provenance(
        self,
        code_slices: list[VerbatimCodeSlice],
        bound_repo: BoundGraphRepository,
        principal: PrincipalContext,
        domain_id: str,
        overlay_files_by_path: dict[str, CodeFileRecord] | None = None,
    ) -> tuple[bool, list[str], list[MissingItemRecord]]:
        """Check 5: Cryptographic provenance anchor verification."""
        unanchored: list[str] = []
        missing_items: list[MissingItemRecord] = []

        visible_files = bound_repo.list_visible_code_files(principal, domain_id)
        files_by_path = {f.file_path: f for f in visible_files}

        for s in code_slices:
            if (
                not s.git_commit_sha
                or len(s.git_commit_sha) < 7
                or s.git_commit_sha == "placeholder_sha"
            ):
                unanchored.append(f"Invalid commit SHA in {s.file_path}")
                missing_items.append(
                    MissingItemRecord(
                        kind="provenance",
                        identifier=s.file_path,
                        reason="Missing or placeholder git_commit_sha",
                    )
                )
                continue
            if (
                not s.git_blob_sha
                or len(s.git_blob_sha) < 7
                or s.git_blob_sha == "placeholder_blob"
            ):
                unanchored.append(f"Invalid blob SHA in {s.file_path}")
                missing_items.append(
                    MissingItemRecord(
                        kind="provenance",
                        identifier=s.file_path,
                        reason="Missing or placeholder git_blob_sha",
                    )
                )
                continue
            if s.start_line < 1 or s.end_line < s.start_line:
                unanchored.append(
                    f"Invalid line bounds {s.start_line}-{s.end_line} in {s.file_path}"
                )
                missing_items.append(
                    MissingItemRecord(
                        kind="provenance",
                        identifier=s.file_path,
                        reason=f"Invalid line bounds {s.start_line}-{s.end_line}",
                    )
                )
                continue

            f_rec = (
                overlay_files_by_path.get(s.file_path) if overlay_files_by_path else None
            ) or files_by_path.get(s.file_path)
            if f_rec is None:
                unanchored.append(f"Phantom file not found in repository: {s.file_path}")
                missing_items.append(
                    MissingItemRecord(
                        kind="provenance",
                        identifier=s.file_path,
                        reason=f"File not found in repository records: {s.file_path}",
                    )
                )
                continue
            expected_blob_sha = (
                f_rec.git_blob_sha.ljust(7, "0")
                if len(f_rec.git_blob_sha) < 7
                else f_rec.git_blob_sha
            )
            if (
                f_rec.git_blob_sha
                and s.git_blob_sha != f_rec.git_blob_sha
                and s.git_blob_sha != expected_blob_sha
            ):
                unanchored.append(
                    f"Blob SHA mismatch in {s.file_path}: {s.git_blob_sha} vs {f_rec.git_blob_sha}"
                )
                missing_items.append(
                    MissingItemRecord(
                        kind="provenance",
                        identifier=s.file_path,
                        reason=f"Blob SHA mismatch: {s.git_blob_sha} vs {f_rec.git_blob_sha}",
                    )
                )

        return len(unanchored) == 0, unanchored, missing_items

    def check_document_freshness(
        self,
        citations: list[DocCitationSpan],
        doc_chunks: dict[str, str] | list[DocChunkRecord] | None,
        bound_repo: BoundGraphRepository,
        principal: PrincipalContext,
        domain_id: str,
    ) -> tuple[bool, list[str], list[MissingItemRecord]]:
        """Check 6: Document freshness and staleness invalidation."""
        stale_items: list[str] = []
        missing_items: list[MissingItemRecord] = []

        if not citations:
            return True, [], []

        chunks_by_id: dict[str, DocChunkRecord] = {}
        if isinstance(doc_chunks, list):
            for c in doc_chunks:
                if isinstance(c, DocChunkRecord):
                    chunks_by_id[str(c.chunk_id)] = c

        missing_freshness_ids = [
            str(cit.chunk_id)
            for cit in citations
            if cit.chunk_id and str(cit.chunk_id) not in chunks_by_id
        ]
        if missing_freshness_ids:
            for fc in bound_repo.get_doc_chunks_by_ids(
                principal=principal,
                domain_id=domain_id,
                chunk_ids=missing_freshness_ids,
                include_stale=True,
            ):
                chunks_by_id[str(fc.chunk_id)] = fc

        neg_resolutions = set(r.lower() for r in self.domain_config.jira_negative_resolutions)

        for cit in citations:
            chunk = chunks_by_id.get(str(cit.chunk_id))
            if chunk is not None:
                if chunk.is_stale:
                    stale_items.append(f"stale_chunk:{cit.chunk_id}")
                    missing_items.append(
                        MissingItemRecord(
                            kind="freshness",
                            identifier=cit.chunk_id,
                            reason=f"Chunk {cit.chunk_id} marked stale/superseded",
                        )
                    )
                meta = getattr(chunk, "metadata_json", {}) or {}
                res_val = str(meta.get("resolution", "")).strip().lower()
                if res_val and res_val in neg_resolutions:
                    stale_items.append(f"negative_resolution:{cit.chunk_id}:{res_val}")
                    missing_items.append(
                        MissingItemRecord(
                            kind="freshness",
                            identifier=cit.chunk_id,
                            reason=f"Ticket has negative resolution '{res_val}'",
                        )
                    )

        return len(stale_items) == 0, stale_items, missing_items
