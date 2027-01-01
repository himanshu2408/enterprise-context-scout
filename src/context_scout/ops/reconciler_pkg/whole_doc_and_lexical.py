"""Post-PITR reconciliation for whole_documents, doc graph, lexical stats, and BM25s."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.db.repos.in_memory_repo import InMemoryRLSRepository
from context_scout.db.repos.pg_lexical_bm25 import (
    _apply_stats_delta_python_sig,
    canonicalize_scopes,
    sync_lexical_for_chunks,
)
from context_scout.db.repos.types_and_helpers import _parse_market_scope
from context_scout.db.schema import DocChunkRecord
from context_scout.ops.reconciler_pkg.base import _StateReconcilerBase
from context_scout.ops.reconciler_pkg.models import WholeDocAndLexicalDrift
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext
from context_scout.whole_doc.channels import clear_bm25s_channel_cache
from context_scout.whole_doc.ingest import _build_bm25s_index_atomic
from context_scout.whole_doc.sync_bridge import (
    delete_whole_doc_records,
    mirror_chunks_to_whole_docs,
    sync_whole_doc_allowed_scopes,
)

logger = logging.getLogger(__name__)

_DEFAULT_REPO_DOMAINS_DIR = Path(__file__).resolve().parents[4] / "domains"


def _corpus_fingerprint(doc_pairs: Sequence[tuple[str, str]]) -> str:
    payload = json.dumps(
        [[did, sha] for did, sha in sorted(doc_pairs)],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _row_to_doc_chunk(row: Sequence[Any]) -> DocChunkRecord:
    raw_meta = row[10]
    if isinstance(raw_meta, str):
        meta: dict[str, object] = json.loads(raw_meta)
    elif isinstance(raw_meta, dict):
        meta = dict(raw_meta)
    else:
        meta = {}
    raw_scopes = row[11]
    scopes = [str(s) for s in raw_scopes] if isinstance(raw_scopes, (list, tuple)) else []
    pub_date = row[5] if isinstance(row[5], date) else None
    return DocChunkRecord(
        chunk_id=UUID(str(row[0])),
        domain_id=str(row[1]),
        doc_id=str(row[2]),
        doc_title=str(row[3] or ""),
        source_uri=str(row[4] or ""),
        market_scope=_parse_market_scope(row[6]),
        published_date=pub_date,
        authority_weight=float(str(row[7])) if row[7] is not None else 1.0,
        section_heading=str(row[8] or ""),
        contextual_header=str(row[9] or ""),
        verbatim_content=str(row[12] or ""),
        metadata_json=meta,
        allowed_scopes=scopes,
        embedding=[],
        source_type=str(row[13] or "enterprise_doc"),
        version_str=str(row[14] or "1"),
        is_stale=bool(row[15]),
        stale_reason=str(row[16]) if row[16] is not None else None,
        embedding_space_id=str(row[17] or "embeddinggemma-2-768"),
        chunk_ordinal=int(str(row[18])) if row[18] is not None else 0,
        is_low_signal=bool(row[19]),
        tenant_id=UUID(str(row[20])) if row[20] is not None else DEFAULT_TENANT_ID,
    )


class _WholeDocAndLexicalMixin(_StateReconcilerBase):
    """Detects and heals post-PITR drift across whole_documents, doc graph, lexical, & BM25s."""

    def _resolve_safe_bm25s_dir(self, domain_id: str) -> Path | None:
        clean_domain = self._validate_domain_id(domain_id)
        base_real = os.path.realpath(str(self._domains_dir))
        raw_target = os.path.join(base_real, clean_domain, "whole_doc_bm25s")
        target_path = Path(raw_target)
        if target_path.is_symlink():
            raise ValueError(f"Refusing symlinked whole_doc_bm25s directory for '{clean_domain}'.")
        idx_real = os.path.realpath(raw_target)
        if not idx_real.startswith(base_real + os.sep):
            raise ValueError(f"Refusing untrusted whole_doc_bm25s path for '{clean_domain}'.")
        return Path(idx_real)

    def _should_materialize_missing_bm25s(self, domain_id: str) -> bool:
        if self._explicit_domains_dir:
            return True
        if os.path.realpath(str(self._domains_dir)) != os.path.realpath(
            str(_DEFAULT_REPO_DOMAINS_DIR)
        ):
            return True
        return (self._domains_dir / domain_id).is_dir()

    @staticmethod
    def _is_bm25s_index_healthy(
        idx_dir: Path,
        *,
        expected_doc_ids: Sequence[str],
        expected_corpus_sha: str,
    ) -> bool:
        doc_ids_path = idx_dir / "doc_ids.json"
        if not idx_dir.is_dir() or doc_ids_path.is_symlink() or not doc_ids_path.is_file():
            return False
        try:
            raw_ids = json.loads(doc_ids_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(raw_ids, list) or not all(isinstance(x, str) for x in raw_ids):
            return False
        if len(raw_ids) != len(expected_doc_ids) or sorted(raw_ids) != sorted(expected_doc_ids):
            return False

        manifest_path = idx_dir / "corpus_manifest.json"
        if manifest_path.is_symlink():
            return False
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            if (
                not isinstance(manifest, dict)
                or manifest.get("corpus_sha256") != expected_corpus_sha
            ):
                return False

        try:
            import bm25s

            bm25s.BM25.load(str(idx_dir), mmap=True, load_corpus=False)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            logger.debug(
                "BM25s index health check failed for '%s' (%s): %s",
                idx_dir,
                type(exc).__name__,
                exc,
            )
            return False
        return True

    def _reconcile_bm25s_disk(
        self,
        *,
        domain_id: str,
        doc_rows: Sequence[tuple[str, str, str]],
        warnings: list[str],
    ) -> str:
        """Reconciles `<domains_dir>/<domain_id>/whole_doc_bm25s` against authoritative docs."""
        try:
            idx_dir = self._resolve_safe_bm25s_dir(domain_id)
        except ValueError as exc:
            warnings.append(f"Failed rebuilding whole_doc_bm25s ({type(exc).__name__}): {exc}")
            return "none"
        if idx_dir is None:
            return "none"

        ordered = sorted(doc_rows, key=lambda r: r[0])
        pg_doc_ids = [r[0] for r in ordered]
        pg_contents = [r[1] for r in ordered]
        expected_sha = _corpus_fingerprint([(r[0], r[2]) for r in ordered])

        if not pg_doc_ids:
            if idx_dir.exists():
                try:
                    shutil.rmtree(idx_dir)
                    clear_bm25s_channel_cache()
                    return "pruned"
                except OSError as exc:
                    warnings.append(f"Failed pruning whole_doc_bm25s ({type(exc).__name__}): {exc}")
            return "none"

        if idx_dir.exists():
            if self._is_bm25s_index_healthy(
                idx_dir,
                expected_doc_ids=pg_doc_ids,
                expected_corpus_sha=expected_sha,
            ):
                return "none"
        elif not self._should_materialize_missing_bm25s(domain_id):
            return "none"

        try:
            _build_bm25s_index_atomic(
                index_dir=idx_dir,
                doc_ids=pg_doc_ids,
                contents=pg_contents,
            )
            manifest_tmp = idx_dir / ".corpus_manifest.json.tmp"
            manifest_tmp.write_text(
                json.dumps({"corpus_sha256": expected_sha}),
                encoding="utf-8",
            )
            os.replace(manifest_tmp, idx_dir / "corpus_manifest.json")
            clear_bm25s_channel_cache()
            return "rebuilt"
        except Exception as exc:
            warnings.append(f"Failed rebuilding whole_doc_bm25s ({type(exc).__name__}): {exc}")
            return "none"

    def _reconcile_whole_docs_and_lexical_pg(
        self,
        conn: Any,
        *,
        principal: PrincipalContext,
        domain_id: str,
        warnings: list[str],
    ) -> WholeDocAndLexicalDrift:
        """Heals whole_documents, doc_summaries/entities/edges, lexical stats, and bm25s."""
        chunk_rows = conn.execute(
            """
            SELECT chunk_id, domain_id, doc_id, doc_title, source_uri, published_date,
                   market_scope, authority_weight, section_heading, contextual_header,
                   metadata_json, allowed_scopes, verbatim_content, source_type,
                   version_str, is_stale, stale_reason, embedding_space_id,
                   chunk_ordinal, is_low_signal, tenant_id
            FROM doc_chunks
            WHERE domain_id = %s AND NOT is_stale
            ORDER BY doc_id, chunk_ordinal, chunk_id;
            """,
            (domain_id,),
        ).fetchall()
        active_chunks_by_doc: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for r in chunk_rows:
            chk = _row_to_doc_chunk(r)
            active_chunks_by_doc[chk.doc_id].append(chk)

        any_chunk_row = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM doc_chunks WHERE domain_id = %s);",
            (domain_id,),
        ).fetchone()
        has_any_chunks = bool(any_chunk_row and any_chunk_row[0])

        stale_doc_rows = conn.execute(
            "SELECT DISTINCT doc_id FROM doc_chunks WHERE domain_id = %s AND is_stale;",
            (domain_id,),
        ).fetchall()
        stale_only_doc_ids = {
            str(r[0]) for r in stale_doc_rows if str(r[0]) not in active_chunks_by_doc
        }

        deleted_cf_rows = conn.execute(
            "SELECT confluence_page_id FROM confluence_pages WHERE domain_id = %s AND is_deleted;",
            (domain_id,),
        ).fetchall()
        deleted_cf_doc_ids = {f"confluence:{r[0]}" for r in deleted_cf_rows if r[0]}

        wd_rows = conn.execute(
            """
            SELECT doc_id, content, content_sha256, allowed_scopes
            FROM whole_documents
            WHERE domain_id = %s
            ORDER BY doc_id;
            """,
            (domain_id,),
        ).fetchall()
        whole_docs_by_id: dict[str, tuple[str, str, list[str]]] = {
            str(r[0]): (
                str(r[1] or ""),
                str(r[2] or ""),
                [str(s) for s in r[3]] if isinstance(r[3], (list, tuple)) else [],
            )
            for r in wd_rows
        }

        # 1. Heal whole_documents vs doc_chunks
        to_prune: list[str] = []
        for wd_id in whole_docs_by_id:
            if (
                wd_id in deleted_cf_doc_ids
                or wd_id in stale_only_doc_ids
                or (has_any_chunks and wd_id not in active_chunks_by_doc)
            ):
                to_prune.append(wd_id)
        whole_docs_pruned = delete_whole_doc_records(conn, domain_id, to_prune) if to_prune else 0

        chunks_to_mirror: list[DocChunkRecord] = []
        mirrored_doc_ids: set[str] = set()
        for did, doc_chunks in active_chunks_by_doc.items():
            if did in deleted_cf_doc_ids:
                continue
            existing_wd = whole_docs_by_id.get(did)
            if existing_wd is None or not existing_wd[0].strip():
                chunks_to_mirror.extend(doc_chunks)
                mirrored_doc_ids.add(did)
        whole_docs_mirrored = (
            mirror_chunks_to_whole_docs(conn, chunks_to_mirror, tenant_id=principal.tenant_id)
            if chunks_to_mirror
            else 0
        )

        whole_docs_acl_synced = 0
        for did, doc_chunks in active_chunks_by_doc.items():
            if did in deleted_cf_doc_ids or did in mirrored_doc_ids or did not in whole_docs_by_id:
                continue
            expected_scopes = sorted(
                dict.fromkeys(
                    s.strip() for c in doc_chunks for s in c.allowed_scopes if s and s.strip()
                )
            )
            if set(whole_docs_by_id[did][2]) != set(expected_scopes):
                whole_docs_acl_synced += sync_whole_doc_allowed_scopes(
                    conn, domain_id, did, expected_scopes
                )

        # Refresh whole_documents state after repair
        wd_rows_after = conn.execute(
            """
            SELECT doc_id, content, content_sha256, allowed_scopes
            FROM whole_documents
            WHERE domain_id = %s
            ORDER BY doc_id;
            """,
            (domain_id,),
        ).fetchall()
        auth_scopes: dict[str, list[str]] = {}
        for did, doc_chunks in active_chunks_by_doc.items():
            if did not in deleted_cf_doc_ids:
                auth_scopes[did] = sorted(
                    dict.fromkeys(
                        s.strip() for c in doc_chunks for s in c.allowed_scopes if s and s.strip()
                    )
                )
        for r in wd_rows_after:
            did = str(r[0])
            if did not in auth_scopes and did not in deleted_cf_doc_ids:
                raw_sc = [str(s).strip() for s in (r[3] or []) if str(s).strip()]
                auth_scopes[did] = sorted(dict.fromkeys(raw_sc))

        # 2. Heal doc_summaries, doc_entities, doc_edges (orphans + ACL drift)
        doc_graph_orphans_deleted = 0
        doc_graph_acls_synced = 0

        sum_rows = conn.execute(
            "SELECT id, doc_id, acl_allow_principals FROM doc_summaries WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
        orphan_sum_ids = [UUID(str(r[0])) for r in sum_rows if str(r[1]) not in auth_scopes]
        if orphan_sum_ids:
            cur = conn.execute(
                "DELETE FROM doc_summaries WHERE domain_id = %s AND id = ANY(%s::uuid[]);",
                (domain_id, orphan_sum_ids),
            )
            doc_graph_orphans_deleted += max(int(cur.rowcount or 0), 0)
        for r in sum_rows:
            sid, did = UUID(str(r[0])), str(r[1])
            if did not in auth_scopes:
                continue
            cur_acl = [str(s) for s in r[2]] if isinstance(r[2], (list, tuple)) else []
            exp_acl = auth_scopes[did]
            if not exp_acl:
                cur = conn.execute(
                    "DELETE FROM doc_summaries WHERE domain_id = %s AND id = %s;",
                    (domain_id, sid),
                )
                doc_graph_orphans_deleted += max(int(cur.rowcount or 0), 0)
            elif set(cur_acl) != set(exp_acl):
                cur = conn.execute(
                    "UPDATE doc_summaries SET acl_allow_principals = %s "
                    "WHERE domain_id = %s AND id = %s;",
                    (exp_acl, domain_id, sid),
                )
                doc_graph_acls_synced += max(int(cur.rowcount or 0), 0)

        ent_rows = conn.execute(
            "SELECT doc_id, entity_norm, acl_allow_principals "
            "FROM doc_entities WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
        orphan_ent_dids = sorted({str(r[0]) for r in ent_rows if str(r[0]) not in auth_scopes})
        if orphan_ent_dids:
            cur = conn.execute(
                "DELETE FROM doc_entities WHERE domain_id = %s AND doc_id = ANY(%s::text[]);",
                (domain_id, orphan_ent_dids),
            )
            doc_graph_orphans_deleted += max(int(cur.rowcount or 0), 0)
        for r in ent_rows:
            did, enorm = str(r[0]), str(r[1])
            if did not in auth_scopes:
                continue
            cur_acl = [str(s) for s in r[2]] if isinstance(r[2], (list, tuple)) else []
            exp_acl = auth_scopes[did]
            if not exp_acl:
                cur = conn.execute(
                    "DELETE FROM doc_entities WHERE domain_id = %s "
                    "AND doc_id = %s AND entity_norm = %s;",
                    (domain_id, did, enorm),
                )
                doc_graph_orphans_deleted += max(int(cur.rowcount or 0), 0)
            elif set(cur_acl) != set(exp_acl):
                cur = conn.execute(
                    "UPDATE doc_entities SET acl_allow_principals = %s "
                    "WHERE domain_id = %s AND doc_id = %s AND entity_norm = %s;",
                    (exp_acl, domain_id, did, enorm),
                )
                doc_graph_acls_synced += max(int(cur.rowcount or 0), 0)

        edge_rows = conn.execute(
            "SELECT src_doc_id, dst_doc_id, edge_kind, acl_allow_principals "
            "FROM doc_edges WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
        for r in edge_rows:
            src_did, dst_did, ekind = str(r[0]), str(r[1]), str(r[2])
            cur_acl = [str(s) for s in r[3]] if isinstance(r[3], (list, tuple)) else []
            if src_did not in auth_scopes or dst_did not in auth_scopes:
                cur = conn.execute(
                    "DELETE FROM doc_edges WHERE domain_id = %s "
                    "AND src_doc_id = %s AND dst_doc_id = %s AND edge_kind = %s;",
                    (domain_id, src_did, dst_did, ekind),
                )
                doc_graph_orphans_deleted += max(int(cur.rowcount or 0), 0)
                continue
            exp_edge_acl = sorted(set(auth_scopes[src_did]) & set(auth_scopes[dst_did]))
            if not exp_edge_acl:
                cur = conn.execute(
                    "DELETE FROM doc_edges WHERE domain_id = %s "
                    "AND src_doc_id = %s AND dst_doc_id = %s AND edge_kind = %s;",
                    (domain_id, src_did, dst_did, ekind),
                )
                doc_graph_orphans_deleted += max(int(cur.rowcount or 0), 0)
            elif set(cur_acl) != set(exp_edge_acl):
                cur = conn.execute(
                    "UPDATE doc_edges SET acl_allow_principals = %s "
                    "WHERE domain_id = %s AND src_doc_id = %s AND dst_doc_id = %s "
                    "AND edge_kind = %s;",
                    (exp_edge_acl, domain_id, src_did, dst_did, ekind),
                )
                doc_graph_acls_synced += max(int(cur.rowcount or 0), 0)

        # 3. Heal doc_chunk_lexical, doc_term_stats, doc_corpus_stats
        lexical_rows_repaired = 0
        cur_orphan_lex = conn.execute(
            """
            DELETE FROM doc_chunk_lexical dcl
            WHERE dcl.domain_id = %s
              AND NOT EXISTS (
                  SELECT 1 FROM doc_chunks dc
                  WHERE dc.chunk_id = dcl.chunk_id AND dc.domain_id = dcl.domain_id
              );
            """,
            (domain_id,),
        )
        lexical_rows_repaired += max(int(cur_orphan_lex.rowcount or 0), 0)

        missing_lex_rows = conn.execute(
            """
            SELECT dc.chunk_id, dc.domain_id, dc.doc_id, dc.doc_title, dc.source_uri,
                   dc.published_date, dc.market_scope, dc.authority_weight,
                   dc.section_heading, dc.contextual_header, dc.metadata_json,
                   dc.allowed_scopes, dc.verbatim_content, dc.source_type,
                   dc.version_str, dc.is_stale, dc.stale_reason, dc.embedding_space_id,
                   dc.chunk_ordinal, dc.is_low_signal, dc.tenant_id
            FROM doc_chunks dc
            WHERE dc.domain_id = %s
              AND NOT EXISTS (
                  SELECT 1 FROM doc_chunk_lexical dcl
                  WHERE dcl.chunk_id = dc.chunk_id AND dcl.domain_id = dc.domain_id
              );
            """,
            (domain_id,),
        ).fetchall()
        if missing_lex_rows:
            missing_records = [_row_to_doc_chunk(r) for r in missing_lex_rows]
            for start in range(0, len(missing_records), 500):
                lexical_rows_repaired += sync_lexical_for_chunks(
                    conn,
                    missing_records[start : start + 500],
                    update_stats=False,
                )

        cur_sync_lex = conn.execute(
            """
            UPDATE doc_chunk_lexical dcl
            SET is_stale = dc.is_stale,
                is_low_signal = dc.is_low_signal,
                authority_weight = dc.authority_weight,
                allowed_scopes = dc.allowed_scopes
            FROM doc_chunks dc
            WHERE dcl.chunk_id = dc.chunk_id
              AND dcl.domain_id = dc.domain_id
              AND dcl.domain_id = %s
              AND (
                  dcl.is_stale IS DISTINCT FROM dc.is_stale
                  OR dcl.is_low_signal IS DISTINCT FROM dc.is_low_signal
                  OR dcl.authority_weight IS DISTINCT FROM dc.authority_weight
                  OR dcl.allowed_scopes IS DISTINCT FROM dc.allowed_scopes
              );
            """,
            (domain_id,),
        )
        lexical_rows_repaired += max(int(cur_sync_lex.rowcount or 0), 0)

        bad_stats_row = conn.execute(
            """
            SELECT (
                (SELECT COUNT(*) FROM doc_term_stats WHERE domain_id = %s AND doc_freq <= 0)
                + (SELECT COUNT(*) FROM doc_corpus_stats WHERE domain_id = %s AND chunk_count <= 0)
            );
            """,
            (domain_id, domain_id),
        ).fetchone()
        has_invalid_stats = bool(bad_stats_row and int(str(bad_stats_row[0])) > 0)

        eligible_lex_rows = conn.execute(
            """
            SELECT chunk_id, allowed_scopes, title_token_count, body_token_count,
                   ARRAY(
                       SELECT DISTINCT lex FROM (
                           SELECT ub.lexeme AS lex
                           FROM unnest(body_fts) AS ub(lexeme, positions, weights)
                           UNION ALL
                           SELECT ut.lexeme AS lex
                           FROM unnest(title_fts) AS ut(lexeme, positions, weights)
                       ) t
                   ) AS terms
            FROM doc_chunk_lexical
            WHERE domain_id = %s
              AND NOT is_stale
              AND NOT is_low_signal
              AND authority_weight > 0.0
            ORDER BY chunk_id;
            """,
            (domain_id,),
        ).fetchall()
        expected_corp: dict[str, tuple[int, int, int]] = {}
        expected_terms: dict[tuple[str, str], int] = {}
        eligible_cids: list[UUID] = []
        for row in eligible_lex_rows:
            eligible_cids.append(UUID(str(row[0])))
            raw_sc = [str(s) for s in row[1]] if isinstance(row[1], (list, tuple)) else []
            sig, _ = canonicalize_scopes(raw_sc)
            t_tok = int(str(row[2] or 0))
            b_tok = int(str(row[3] or 0))
            terms = [str(t) for t in row[4]] if isinstance(row[4], (list, tuple)) else []
            prev_c = expected_corp.get(sig)
            if prev_c is None:
                expected_corp[sig] = (1, t_tok, b_tok)
            else:
                expected_corp[sig] = (prev_c[0] + 1, prev_c[1] + t_tok, prev_c[2] + b_tok)
            for term in terms:
                expected_terms[(sig, term)] = expected_terms.get((sig, term), 0) + 1

        actual_corp_rows = conn.execute(
            "SELECT scope_signature, chunk_count, total_title_tokens, total_body_tokens "
            "FROM doc_corpus_stats WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
        actual_corp: dict[str, tuple[int, int, int]] = {
            str(r[0]): (int(str(r[1] or 0)), int(str(r[2] or 0)), int(str(r[3] or 0)))
            for r in actual_corp_rows
        }
        actual_term_rows = conn.execute(
            "SELECT scope_signature, term, doc_freq FROM doc_term_stats WHERE domain_id = %s;",
            (domain_id,),
        ).fetchall()
        actual_terms: dict[tuple[str, str], int] = {
            (str(r[0]), str(r[1])): int(str(r[2] or 0)) for r in actual_term_rows
        }

        has_corpus_diff = actual_corp != expected_corp
        has_term_diff = actual_terms != expected_terms

        lexical_stats_rebuilt = False
        if lexical_rows_repaired > 0 or has_invalid_stats or has_corpus_diff or has_term_diff:
            conn.execute("DELETE FROM doc_term_stats WHERE domain_id = %s;", (domain_id,))
            conn.execute("DELETE FROM doc_corpus_stats WHERE domain_id = %s;", (domain_id,))
            for start in range(0, len(eligible_cids), 500):
                _apply_stats_delta_python_sig(
                    conn,
                    eligible_cids[start : start + 500],
                    sign=1,
                )
            lexical_stats_rebuilt = True

        # 4. Reconcile on-disk whole_doc_bm25s against authoritative PG whole_documents
        disk_doc_rows = [(str(r[0]), str(r[1] or ""), str(r[2] or "")) for r in wd_rows_after]
        bm25s_action = self._reconcile_bm25s_disk(
            domain_id=domain_id,
            doc_rows=disk_doc_rows,
            warnings=warnings,
        )

        return WholeDocAndLexicalDrift(
            whole_docs_mirrored=whole_docs_mirrored,
            whole_docs_pruned=whole_docs_pruned,
            whole_docs_acl_synced=whole_docs_acl_synced,
            doc_graph_orphans_deleted=doc_graph_orphans_deleted,
            doc_graph_acls_synced=doc_graph_acls_synced,
            lexical_rows_repaired=lexical_rows_repaired,
            lexical_stats_rebuilt=lexical_stats_rebuilt,
            bm25s_action=bm25s_action,
        )

    def _reconcile_whole_docs_bm25s_inmemory(
        self,
        *,
        principal: PrincipalContext,
        domain_id: str,
        warnings: list[str],
    ) -> WholeDocAndLexicalDrift:
        """Reconciles on-disk whole_doc_bm25s when using InMemoryRLSRepository."""
        mem_repo = self.repository
        assert isinstance(mem_repo, InMemoryRLSRepository)
        chunks = [
            c for c in mem_repo.list_visible_doc_chunks(principal, domain_id) if not c.is_stale
        ]
        grouped: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for chk in chunks:
            grouped[chk.doc_id].append(chk)
        doc_rows: list[tuple[str, str, str]] = []
        for did, grp in sorted(grouped.items()):
            ordered = sorted(grp, key=lambda c: (c.chunk_ordinal, str(c.chunk_id)))
            body = "\n\n".join(c.verbatim_content for c in ordered if c.verbatim_content).strip()
            if body:
                doc_rows.append((did, body, hashlib.sha256(body.encode("utf-8")).hexdigest()))
        bm25s_action = self._reconcile_bm25s_disk(
            domain_id=domain_id,
            doc_rows=doc_rows,
            warnings=warnings,
        )
        return WholeDocAndLexicalDrift(bm25s_action=bm25s_action)


__all__ = ["_WholeDocAndLexicalMixin"]
