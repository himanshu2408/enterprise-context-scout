"""Permanent Wave 2b regression tests: lexical purge, 5 DELETE sites, admin/CLI purge, & ASI09."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import socketserver
import threading
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from tests.fixtures.pg_isolation import (
    cleanup_pg_tenants_and_eval_domains,
    create_ephemeral_pg_domain,
    make_ephemeral_pg_domain_id,
)

from context_scout.agents.preflight_pkg.custom_domain_pg import persist_custom_domain_to_pg
from context_scout.api.dependencies import create_signed_principal_token
from context_scout.api.main import app
from context_scout.cli import cmd_seed_demo
from context_scout.cli import main as cli_main
from context_scout.config import ScoutSettings
from context_scout.db.repos.pg_lexical_bm25 import sync_lexical_for_chunks
from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import (
    CodeFileRecord,
    DocChunkRecord,
    RepositoryRecord,
)
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.ingestion.repo_wiki_builder import RepoWikiBuilder
from context_scout.plugins.connectors.confluence import (
    ConfluenceConnectorPlugin,
    ConfluencePageDTO,
)
from context_scout.retrieval.embedder import LocalSemanticEmbedder
from context_scout.schemas.contracts import (
    AuthorityRules,
    DocCitationSpan,
    DocumentScope,
    DomainPackManifest,
    ImplementationContextPack,
    PreFlightValidationReport,
    PrincipalContext,
    RoleType,
)
from context_scout.security.permission_mirror import (
    CachedPermissionMirrorService,
    EnterpriseIdentityProfile,
    GitLabProjectMembership,
    GitLabRole,
)
from context_scout.storage.object_store import GCSObjectStore, build_tenant_domain_key
from context_scout.whole_doc.ingest import ingest_whole_docs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_doc_chunk(
    *,
    tenant_id: UUID,
    domain_id: str,
    doc_id: str,
    content: str,
    title: str = "Doc Title",
    source_type: str = "enterprise_doc",
    scopes: list[str] | None = None,
    is_stale: bool = False,
    is_low_signal: bool = False,
    version_str: str = "1",
    chunk_ordinal: int = 0,
) -> DocChunkRecord:
    vec = [1.0 / (768.0**0.5)] * 768
    return DocChunkRecord(
        chunk_id=uuid4(),
        tenant_id=tenant_id,
        domain_id=domain_id,
        doc_id=doc_id,
        doc_title=title,
        source_uri=f"doc://{domain_id}/{doc_id}",
        market_scope=DocumentScope.ENTERPRISE_DOC,
        published_date=date(2026, 11, 18),
        authority_weight=1.0,
        section_heading="Section",
        contextual_header=title,
        verbatim_content=content,
        metadata_json={},
        allowed_scopes=scopes or ["public_eng"],
        embedding=vec,
        source_type=source_type,
        version_str=version_str,
        is_stale=is_stale,
        is_low_signal=is_low_signal,
        chunk_ordinal=chunk_ordinal,
    )


def _assert_zero_lexical_orphans(
    conn: psycopg.Connection[tuple[object, ...]],
    domain_id: str,
) -> None:
    orphan_lex = conn.execute(
        """
        SELECT COUNT(*)
        FROM doc_chunk_lexical dcl
        LEFT JOIN doc_chunks dc ON dc.chunk_id = dcl.chunk_id
        WHERE dcl.domain_id = %s AND dc.chunk_id IS NULL;
        """,
        (domain_id,),
    ).fetchone()
    assert orphan_lex == (0,), f"Orphan doc_chunk_lexical rows in {domain_id}: {orphan_lex}"

    zero_df = conn.execute(
        """
        SELECT COUNT(*)
        FROM doc_term_stats
        WHERE domain_id = %s AND doc_freq <= 0;
        """,
        (domain_id,),
    ).fetchone()
    assert zero_df == (0,), f"Non-positive doc_term_stats rows in {domain_id}: {zero_df}"


class _RESP2SetHandler(socketserver.StreamRequestHandler):
    server: _LoopbackRESP2SetServer

    def _read_cmd(self) -> list[str] | None:
        first = self.rfile.readline()
        if not first:
            return None
        if not first.startswith(b"*"):
            parts = first.decode("utf-8", errors="replace").strip().split()
            return parts or None
        count = int(first[1:].strip())
        args: list[str] = []
        for _ in range(count):
            llen = self.rfile.readline()
            if not llen.startswith(b"$"):
                return None
            blen = int(llen[1:].strip())
            payload = self.rfile.read(blen)
            _ = self.rfile.read(2)
            args.append(payload.decode("utf-8"))
        return args

    def handle(self) -> None:
        try:
            while True:
                cmd = self._read_cmd()
                if cmd is None:
                    break
                self.wfile.write(self.server.execute_command(cmd))
                self.wfile.flush()
        except OSError:
            return


class _LoopbackRESP2SetServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._kv: dict[str, str] = {}
        self._sets: dict[str, set[str]] = {}
        super().__init__(("127.0.0.1", 0), _RESP2SetHandler)
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    @property
    def redis_url(self) -> str:
        return f"redis://127.0.0.1:{int(self.server_address[1])}/0"

    @staticmethod
    def _encode_bulk(val: str | None) -> bytes:
        if val is None:
            return b"$-1\r\n"
        raw = val.encode("utf-8")
        return f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n"

    @staticmethod
    def _glob_to_regex(pattern: str) -> re.Pattern[str]:
        out: list[str] = ["^"]
        i = 0
        n = len(pattern)
        while i < n:
            ch = pattern[i]
            if ch == "\\" and i + 1 < n:
                out.append(re.escape(pattern[i + 1]))
                i += 2
            elif ch == "*":
                out.append(".*")
                i += 1
            elif ch == "?":
                out.append(".")
                i += 1
            elif ch == "[":
                j = i + 1
                if j < n and pattern[j] == "]":
                    j += 1
                while j < n and pattern[j] != "]":
                    j += 1
                if j >= n:
                    out.append(re.escape(ch))
                    i += 1
                else:
                    out.append(pattern[i : j + 1])
                    i = j + 1
            else:
                out.append(re.escape(ch))
                i += 1
        out.append("$")
        return re.compile("".join(out))

    def execute_command(self, cmd: list[str]) -> bytes:
        op = cmd[0].upper()
        with self._lock:
            if op == "PING":
                return b"+PONG\r\n"
            if op in {"AUTH", "SELECT"}:
                return b"+OK\r\n"
            if op == "GET" and len(cmd) >= 2:
                return self._encode_bulk(self._kv.get(cmd[1]))
            if op == "SET" and len(cmd) >= 3:
                self._kv[cmd[1]] = cmd[2]
                return b"+OK\r\n"
            if op == "SETEX" and len(cmd) >= 4:
                self._kv[cmd[1]] = cmd[3]
                return b"+OK\r\n"
            if op == "EXPIRE" and len(cmd) >= 3:
                exists = cmd[1] in self._kv or cmd[1] in self._sets
                return b":1\r\n" if exists else b":0\r\n"
            if op == "DEL":
                deleted = 0
                for k in cmd[1:]:
                    if self._kv.pop(k, None) is not None:
                        deleted += 1
                    if self._sets.pop(k, None) is not None:
                        deleted += 1
                return f":{deleted}\r\n".encode("ascii")
            if op == "SADD" and len(cmd) >= 3:
                bucket = self._sets.setdefault(cmd[1], set())
                before = len(bucket)
                for m in cmd[2:]:
                    bucket.add(m)
                return f":{len(bucket) - before}\r\n".encode("ascii")
            if op == "SREM" and len(cmd) >= 3:
                rem_bucket = self._sets.get(cmd[1])
                if not rem_bucket:
                    return b":0\r\n"
                removed = 0
                for m in cmd[2:]:
                    if m in rem_bucket:
                        rem_bucket.discard(m)
                        removed += 1
                return f":{removed}\r\n".encode("ascii")
            if op == "SMEMBERS" and len(cmd) >= 2:
                members = sorted(self._sets.get(cmd[1], set()))
                parts = [f"*{len(members)}\r\n".encode("ascii")]
                parts.extend(self._encode_bulk(m) for m in members)
                return b"".join(parts)
            if op == "KEYS":
                rx = self._glob_to_regex(cmd[1] if len(cmd) >= 2 else "*")
                matched = sorted(k for k in (set(self._kv) | set(self._sets)) if rx.match(k))
                parts = [f"*{len(matched)}\r\n".encode("ascii")]
                parts.extend(self._encode_bulk(k) for k in matched)
                return b"".join(parts)
            if op == "SCAN":
                pat = "*"
                for idx, tok in enumerate(cmd[1:], start=1):
                    if tok.upper() == "MATCH" and idx + 1 < len(cmd):
                        pat = cmd[idx + 1]
                rx = self._glob_to_regex(pat)
                matched = sorted(k for k in (set(self._kv) | set(self._sets)) if rx.match(k))
                parts = [b"*2\r\n", self._encode_bulk("0"), f"*{len(matched)}\r\n".encode("ascii")]
                parts.extend(self._encode_bulk(k) for k in matched)
                return b"".join(parts)
            return b"-ERR unsupported\r\n"

    def close_server(self) -> None:
        with contextlib.suppress(OSError):
            self.shutdown()
            self.server_close()


class _LoopbackGCSServer:
    """Minimal loopback HTTP GCS JSON v1 emulator for admin/CLI purge tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.objects: dict[tuple[str, str], tuple[bytes, dict[str, Any]]] = {}
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                clen = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(clen) if clen > 0 else b""
                rest = parsed.path[len("/upload/storage/v1/b/") :]
                bucket = unquote(rest.split("/o", 1)[0])
                ctype = self.headers.get("Content-Type", "")
                boundary = ctype.split("boundary=", 1)[-1].strip()
                parts = raw.split(f"--{boundary}".encode("ascii"))
                data_parts: list[bytes] = []
                for part in parts[1:]:
                    stripped = part.lstrip(b"\r\n")
                    if not stripped.startswith(b"Content-Type:") or b"\r\n\r\n" not in stripped:
                        continue
                    _hdr, body_raw = stripped.split(b"\r\n\r\n", 1)
                    if body_raw.endswith(b"\r\n"):
                        body_raw = body_raw[:-2]
                    data_parts.append(body_raw)
                meta_obj: dict[str, Any] = (
                    json.loads(data_parts[0].decode("utf-8")) if data_parts else {}
                )
                data_bytes = data_parts[1] if len(data_parts) > 1 else b""
                qs = parse_qs(parsed.query)
                obj_name = str(meta_obj.get("name") or (qs.get("name") or [""])[0])
                with outer._lock:
                    outer.objects[(bucket, obj_name)] = (data_bytes, meta_obj)
                self._send(200, json.dumps(meta_obj).encode("utf-8"))

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                rest = parsed.path[len("/storage/v1/b/") :]
                if "/o/" in rest:
                    bkt_enc, key_enc = rest.split("/o/", 1)
                    bkt, key = unquote(bkt_enc), unquote(key_enc)
                    with outer._lock:
                        entry = outer.objects.get((bkt, key))
                    if entry is None:
                        self._send(404, b'{"error":"not_found"}')
                        return
                    data_bytes, meta_obj = entry
                    if (qs.get("alt") or [""])[0] == "media":
                        self._send(200, data_bytes, "application/octet-stream")
                    else:
                        self._send(200, json.dumps(meta_obj).encode("utf-8"))
                    return
                bkt = unquote(rest[:-2])
                prefix = (qs.get("prefix") or [""])[0]
                with outer._lock:
                    names = sorted(
                        k for (b, k) in outer.objects if b == bkt and k.startswith(prefix)
                    )
                self._send(200, json.dumps({"items": [{"name": n} for n in names]}).encode("utf-8"))

            def do_DELETE(self) -> None:
                parsed = urlparse(self.path)
                rest = parsed.path[len("/storage/v1/b/") :]
                bkt_enc, key_enc = rest.split("/o/", 1)
                bkt, key = unquote(bkt_enc), unquote(key_enc)
                with outer._lock:
                    removed = outer.objects.pop((bkt, key), None)
                self._send(204 if removed is not None else 404, b"")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{int(self._httpd.server_address[1])}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.mark.postgres
def test_lexical_stats_decrement_and_hard_delete_zero_freq_on_stale_low_signal_purge(
    ephemeral_pg_domain: str,
) -> None:
    """Purging/deleting stale or low-signal chunks decrements & hard-deletes doc_term_stats."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    pg_repo = PostgresRLSRepository()
    principal = PrincipalContext(
        user_id="lex_low_sig_tester",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng", "system:connector_ingest"],
    )

    c_low = _make_doc_chunk(
        tenant_id=principal.tenant_id,
        domain_id=ephemeral_pg_domain,
        doc_id="doc-low-sig",
        content="Unique low signal token lowsigunique9911 appears here.",
        title="LowSig",
        is_low_signal=False,
    )
    c_stale = _make_doc_chunk(
        tenant_id=principal.tenant_id,
        domain_id=ephemeral_pg_domain,
        doc_id="doc-stale-purge",
        content="Unique stale token staleunique8822 appears here.",
        title="StaleDoc",
        is_stale=False,
    )

    with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
        pg_repo.insert_doc_chunks_batch(conn, [c_low, c_stale])
        for term in ("lowsigunique9911", "staleunique8822"):
            assert conn.execute(
                "SELECT doc_freq FROM doc_term_stats WHERE domain_id = %s AND term = %s;",
                (ephemeral_pg_domain, term),
            ).fetchone() == (1,)

        # Transition c_low -> is_low_signal=True via sync_lexical_for_chunks, then purge
        c_low_flagged = _make_doc_chunk(
            tenant_id=principal.tenant_id,
            domain_id=ephemeral_pg_domain,
            doc_id="doc-low-sig",
            content="Unique low signal token lowsigunique9911 appears here.",
            title="LowSig",
            is_low_signal=True,
        )
        # Preserve same chunk_id so upsert updates existing row
        c_low_flagged = DocChunkRecord(
            **{
                **c_low.__dict__,
                "is_low_signal": True,
            }
        )
        sync_lexical_for_chunks(conn, [c_low_flagged], update_stats=True)

        # Also simulate stale row still having stats contribution before purge
        conn.execute(
            "UPDATE doc_chunk_lexical SET is_stale = TRUE WHERE chunk_id = %s;",
            (c_stale.chunk_id,),
        )

        pg_repo.purge_domain_artifacts(conn, ephemeral_pg_domain, doc_id="doc-low-sig")
        pg_repo.purge_domain_artifacts(conn, ephemeral_pg_domain, doc_id="doc-stale-purge")

        _assert_zero_lexical_orphans(conn, ephemeral_pg_domain)
        for term in ("lowsigunique9911", "staleunique8822"):
            cnt = conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats WHERE domain_id = %s AND term = %s;",
                (ephemeral_pg_domain, term),
            ).fetchone()
            assert cnt == (0,), f"Expected {term} deleted from doc_term_stats, got {cnt}"


@pytest.mark.postgres
def test_all_five_direct_doc_chunk_delete_paths_leave_zero_lexical_residue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 5 direct DELETE FROM doc_chunks sites clean doc_chunk_lexical & doc_term_stats."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    pg_repo = PostgresRLSRepository()
    tenant_id = uuid4()
    dom_conf = make_ephemeral_pg_domain_id("w2b_del_conf")
    dom_wiki = make_ephemeral_pg_domain_id("w2b_del_wiki")
    dom_cust = make_ephemeral_pg_domain_id("w2b_del_cust")
    dom_ing = make_ephemeral_pg_domain_id("w2b_del_ing")

    principal = PrincipalContext(
        user_id="del_sites_tester",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public", "public_eng", "public_docs", "system:connector_ingest"],
        tenant_id=tenant_id,
    )

    try:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            for d in (dom_conf, dom_wiki, dom_cust, dom_ing):
                create_ephemeral_pg_domain(admin_conn, domain_id=d, tenant_id=tenant_id)

        # 1. confluence.py: same-version DELETE FROM doc_chunks
        now = datetime(2026, 11, 18, 12, 0, tzinfo=UTC)
        cf_plugin = ConfluenceConnectorPlugin()
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            cf_plugin.sync_space_to_repository(
                domain_id=dom_conf,
                space_key="ENG",
                repository=pg_repo,
                conn=conn,
                principal=principal,
                current_pages=[
                    ConfluencePageDTO(
                        page_id="cf-samever",
                        space_key="ENG",
                        title="Confluence Same Version",
                        version_number=1,
                        author_username="eng",
                        source_url="https://mock.atlassian.net/wiki/spaces/ENG/pages/cf-samever",
                        body_storage="<p>Old unique token confluoldterm7711 in version one.</p>",
                        created_at=now,
                        last_modified_at=now,
                    )
                ],
                space_allowed_scopes=["public_eng"],
            )
            cf_plugin.sync_space_to_repository(
                domain_id=dom_conf,
                space_key="ENG",
                repository=pg_repo,
                conn=conn,
                principal=principal,
                current_pages=[
                    ConfluencePageDTO(
                        page_id="cf-samever",
                        space_key="ENG",
                        title="Confluence Same Version",
                        version_number=1,
                        author_username="eng",
                        source_url="https://mock.atlassian.net/wiki/spaces/ENG/pages/cf-samever",
                        body_storage="<p>New unique token conflunewterm7722 in version one.</p>",
                        created_at=now,
                        last_modified_at=now,
                    )
                ],
                space_allowed_scopes=["public_eng"],
            )
            _assert_zero_lexical_orphans(conn, dom_conf)
            assert conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats "
                "WHERE domain_id = %s AND term = 'confluoldterm7711';",
                (dom_conf,),
            ).fetchone() == (0,)

        # 2. repo_wiki_builder.py: same-commit DELETE FROM doc_chunks
        wiki_builder = RepoWikiBuilder()
        repo_id = uuid4()
        sha = "a" * 40
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.insert_repository(
                conn,
                RepositoryRecord(
                    repo_id=repo_id,
                    domain_id=dom_wiki,
                    repo_name="acme/wiki-del",
                    source_type="github",
                    remote_url="https://github.local/acme/wiki-del",
                    default_branch="main",
                    allowed_scopes=["public_eng"],
                    head_commit_sha=sha,
                    tenant_id=tenant_id,
                ),
            )
            cf_v1 = CodeFileRecord(
                file_id=uuid4(),
                domain_id=dom_wiki,
                repo_name="acme/wiki-del",
                file_path="src/oldwikiuniquemod99.py",
                git_commit_sha=sha,
                git_blob_sha="1" * 40,
                language="python",
                allowed_scopes=["public_eng"],
                raw_content="def old_wiki_fn(): return 1\n",
                line_count=1,
                repo_id=repo_id,
                tenant_id=tenant_id,
            )
            wiki_builder.sync_repo_wiki_to_repository(
                domain_id=dom_wiki,
                repo_name="acme/wiki-del",
                repository=pg_repo,
                conn=conn,
                code_files=[cf_v1],
                symbols=[],
                edges=[],
                side_effects=[],
                commit_sha=sha,
                tenant_id=tenant_id,
            )
            cf_v2 = CodeFileRecord(
                file_id=uuid4(),
                domain_id=dom_wiki,
                repo_name="acme/wiki-del",
                file_path="src/newwikimod.py",
                git_commit_sha=sha,
                git_blob_sha="2" * 40,
                language="python",
                allowed_scopes=["public_eng"],
                raw_content="def new_wiki_fn(): return 2\n",
                line_count=1,
                repo_id=repo_id,
                tenant_id=tenant_id,
            )
            wiki_builder.sync_repo_wiki_to_repository(
                domain_id=dom_wiki,
                repo_name="acme/wiki-del",
                repository=pg_repo,
                conn=conn,
                code_files=[cf_v2],
                symbols=[],
                edges=[],
                side_effects=[],
                commit_sha=sha,
                tenant_id=tenant_id,
            )
            _assert_zero_lexical_orphans(conn, dom_wiki)
            assert conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats "
                "WHERE domain_id = %s AND term = 'oldwikiuniquemod99';",
                (dom_wiki,),
            ).fetchone() == (0,)

        # 3. custom_domain_pg.py: deleted_doc_ids and reset_domain_rows=True
        c_cust_1 = _make_doc_chunk(
            tenant_id=tenant_id,
            domain_id=dom_cust,
            doc_id="cust-1",
            content="Custom domain old term custdelterm111.",
        )
        c_cust_2 = _make_doc_chunk(
            tenant_id=tenant_id,
            domain_id=dom_cust,
            doc_id="cust-2",
            content="Custom domain reset term custresetterm222.",
        )
        persist_custom_domain_to_pg(
            domain_id=dom_cust,
            display_name="Custom Del Test",
            kind="document",
            manifest_config={},
            code_files=[],
            ast_symbols=[],
            ast_edges=[],
            doc_chunks=[c_cust_1, c_cust_2],
            tenant_id=tenant_id,
        )
        persist_custom_domain_to_pg(
            domain_id=dom_cust,
            display_name="Custom Del Test",
            kind="document",
            manifest_config={},
            code_files=[],
            ast_symbols=[],
            ast_edges=[],
            doc_chunks=[],
            deleted_doc_ids=[c_cust_1.chunk_id],
            tenant_id=tenant_id,
        )
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            _assert_zero_lexical_orphans(conn, dom_cust)
            assert conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats "
                "WHERE domain_id = %s AND term = 'custdelterm111';",
                (dom_cust,),
            ).fetchone() == (0,)
        persist_custom_domain_to_pg(
            domain_id=dom_cust,
            display_name="Custom Del Test",
            kind="document",
            manifest_config={},
            code_files=[],
            ast_symbols=[],
            ast_edges=[],
            doc_chunks=[],
            reset_domain_rows=True,
            tenant_id=tenant_id,
        )
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            _assert_zero_lexical_orphans(conn, dom_cust)
            assert conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats "
                "WHERE domain_id = %s AND term = 'custresetterm222';",
                (dom_cust,),
            ).fetchone() == (0,)

        # 4. whole_doc/ingest.py: replace_domain=True DELETE FROM doc_chunks
        docs_dir = tmp_path / "ingest_docs"
        docs_dir.mkdir(parents=True)
        doc_file = docs_dir / "policy.md"
        doc_file.write_text(
            "# Policy\n\nIngest old unique term ingestoldterm333.\n",
            encoding="utf-8",
        )
        embedder = LocalSemanticEmbedder()
        ingest_whole_docs(
            docs_dir,
            domain_id=dom_ing,
            tenant_id=tenant_id,
            allowed_scopes=["public_docs"],
            skip_migrations=True,
            write_chunks=True,
            settings=settings,
            embedder_override=embedder,
        )
        doc_file.write_text(
            "# Policy\n\nIngest replacement unique term ingestnewterm444.\n",
            encoding="utf-8",
        )
        ingest_whole_docs(
            docs_dir,
            domain_id=dom_ing,
            tenant_id=tenant_id,
            allowed_scopes=["public_docs"],
            replace_domain=True,
            skip_migrations=True,
            write_chunks=True,
            settings=settings,
            embedder_override=embedder,
        )
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            _assert_zero_lexical_orphans(conn, dom_ing)
            assert conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats "
                "WHERE domain_id = %s AND term = 'ingestoldterm333';",
                (dom_ing,),
            ).fetchone() == (0,)

        # 5. cli.py cmd_seed_demo: DELETE FROM doc_chunks under isolated tenant_id
        mini_repo = tmp_path / "mini_repo"
        (mini_repo / "src" / "context_scout").mkdir(parents=True)
        (mini_repo / "src" / "context_scout" / "__init__.py").write_text(
            '__version__ = "1.3.0"\n', encoding="utf-8"
        )
        (mini_repo / "src" / "context_scout" / "config.py").write_text(
            "class DomainConfig:\n    pass\n", encoding="utf-8"
        )
        (mini_repo / "README.md").write_text(
            "# Mini Seed Repo\n\nReplacement doc content for seed demo.\n", encoding="utf-8"
        )
        tmp_domains = mini_repo / "domains"
        shutil.copytree(
            REPO_ROOT / "domains",
            tmp_domains,
            ignore=shutil.ignore_patterns("*.safetensors", "sync_manifest.json"),
        )
        monkeypatch.setattr(
            "context_scout.cli.get_embedding_provider",
            lambda **_kwargs: embedder,
        )
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            pg_repo.upsert_domain_pack(
                conn,
                DomainPackManifest(
                    domain_id="code_architecture_scout",
                    display_name="Code Architecture Scout",
                    base_model_id=settings.primary_model_id,
                    lora_adapter_id="gemma4_26b_code_scout",
                    lora_adapter_path="domains/code_architecture_scout/adapters/gemma4_26b_code_scout",
                    mcp_read_tools_allowed=["code_repo_mcp:search_code"],
                    authority_rules=AuthorityRules(primary_truth_source="code"),
                    output_contract="ImplementationContextPack",
                ),
                tenant_id=tenant_id,
            )
            seed_orphan_chk = _make_doc_chunk(
                tenant_id=tenant_id,
                domain_id="code_architecture_scout",
                doc_id="seed-stale-doc",
                content="Seed demo orphan lexical term seeddemoorphanterm555.",
            )
            pg_repo.insert_doc_chunk(conn, seed_orphan_chk)

        cmd_seed_demo(
            repo_root=mini_repo,
            domains_dir=tmp_domains,
            tenant_id=tenant_id,
            skip_migrations=True,
            quick=True,
            settings=settings,
        )
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            _assert_zero_lexical_orphans(conn, "code_architecture_scout")
            assert conn.execute(
                "SELECT COUNT(*) FROM doc_term_stats "
                "WHERE domain_id = 'code_architecture_scout' "
                "AND term = 'seeddemoorphanterm555';",
            ).fetchone() == (0,)
    finally:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(
                admin_conn,
                tenant_ids=[tenant_id],
                domain_ids=[dom_conf, dom_wiki, dom_cust, dom_ing],
            )


@pytest.mark.postgres
def test_admin_purge_route_and_cli_ops_purge_wire_object_store_and_redis_cache(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """/api/v1/admin/purge and CLI ops purge delete GCS objects and evict cross-pod Redis ACLs."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    pg_repo = PostgresRLSRepository()
    tenant_id = uuid4()
    dom_id = make_ephemeral_pg_domain_id("w2b_admin_cli_purge")

    # Warm cached repository singleton BEFORE setting SCOUT_GCS_BUCKET to guard against stale
    # repo.settings masking runtime object-store or Redis configuration in shared processes.
    from context_scout.api.dependencies import get_repository, reset_shared_repository

    reset_shared_repository()
    _ = get_repository()

    resp2_srv = _LoopbackRESP2SetServer()
    gcs_srv = _LoopbackGCSServer()
    bucket_name = "scout-w2b-purge-bucket"
    monkeypatch.setenv("SCOUT_REDIS_URL", resp2_srv.redis_url)
    monkeypatch.setenv("SCOUT_GCS_BUCKET", bucket_name)
    monkeypatch.setenv("SCOUT_GCS_EMULATOR_HOST", gcs_srv.base_url)

    gcs_store = GCSObjectStore(bucket=bucket_name, emulator_host=gcs_srv.base_url)
    pod_a_cache = CachedPermissionMirrorService(ttl_seconds=60, redis_url=resp2_srv.redis_url)

    ingest_principal = PrincipalContext(
        user_id="w2b_purge_ingest",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng", "audit:compliance", "system:connector_ingest"],
        tenant_id=tenant_id,
    )

    try:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            create_ephemeral_pg_domain(admin_conn, domain_id=dom_id, tenant_id=tenant_id)

        repo_1 = "acme/admin-leaked"
        repo_2 = "acme/cli-leaked"
        with mgr.scoped_transaction(ingest_principal, enable_hnsw_iterative_scan=False) as conn:
            for rname in (repo_1, repo_2):
                rid = uuid4()
                pg_repo.insert_repository(
                    conn,
                    RepositoryRecord(
                        repo_id=rid,
                        domain_id=dom_id,
                        repo_name=rname,
                        source_type="github",
                        remote_url=f"https://github.local/{rname}",
                        default_branch="main",
                        allowed_scopes=["public_eng"],
                        head_commit_sha="a" * 40,
                        tenant_id=tenant_id,
                    ),
                )
                pg_repo.insert_code_file(
                    conn,
                    CodeFileRecord(
                        file_id=uuid4(),
                        domain_id=dom_id,
                        repo_name=rname,
                        file_path="src/secret.py",
                        git_commit_sha="a" * 40,
                        git_blob_sha="b" * 40,
                        language="python",
                        allowed_scopes=["public_eng"],
                        raw_content="SECRET = 'leaked'\n",
                        line_count=1,
                        repo_id=rid,
                        tenant_id=tenant_id,
                    ),
                )

        obj_key_1 = build_tenant_domain_key(tenant_id, dom_id, f"repos/{repo_1}/raw/secret.txt")
        obj_key_2 = build_tenant_domain_key(tenant_id, dom_id, f"repos/{repo_2}/raw/secret.txt")
        gcs_store.put_bytes(obj_key_1, b"secret-1", expected_tenant_id=tenant_id)
        gcs_store.put_bytes(obj_key_2, b"secret-2", expected_tenant_id=tenant_id)

        # Pod A caches unrelated dev user holding access to repo_1 & repo_2
        pod_a_cache.get_user_scopes(
            EnterpriseIdentityProfile(
                user_id="cached_victim_dev",
                tenant_id=tenant_id,
                gitlab_memberships=[
                    GitLabProjectMembership(project_path=repo_1, role=GitLabRole.REPORTER),
                    GitLabProjectMembership(project_path=repo_2, role=GitLabRole.REPORTER),
                ],
            )
        )
        victim_redis_key = pod_a_cache._cache_key("cached_victim_dev", tenant_id)
        assert "PONG" in resp2_srv.execute_command(["PING"]).decode("utf-8")
        assert resp2_srv._kv.get(victim_redis_key) is not None

        # 1. /api/v1/admin/purge deletes GCS object AND evicts Pod A's cached victim_dev in Redis
        comp_tok = create_signed_principal_token(
            user_id="compliance_admin_actor",
            role=RoleType.COMPLIANCE_OFFICER,
            allowed_scopes=["public_eng", "audit:compliance", "admin:purge"],
            tenant_id=tenant_id,
        )
        res = TestClient(app, headers={"Authorization": f"Bearer {comp_tok}"}).post(
            "/api/v1/admin/purge",
            json={"domain_id": dom_id, "repo_name": repo_1},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["residue_found"] == 0
        assert body["permission_cache_invalidated"] is True
        assert obj_key_1 in body["object_store_deleted"]
        assert not gcs_store.exists(obj_key_1, expected_tenant_id=tenant_id)
        assert resp2_srv._kv.get(victim_redis_key) is None

        # 2. Re-populate Redis cache and verify CLI `ops purge` wires object_store & cache
        pod_a_cache.get_user_scopes(
            EnterpriseIdentityProfile(
                user_id="cached_victim_dev",
                tenant_id=tenant_id,
                gitlab_memberships=[
                    GitLabProjectMembership(project_path=repo_2, role=GitLabRole.REPORTER),
                ],
            ),
            force_refresh=True,
        )
        assert resp2_srv._kv.get(victim_redis_key) is not None

        _ = capsys.readouterr()
        rc = cli_main(
            [
                "ops",
                "purge",
                "--domain-id",
                dom_id,
                "--tenant-id",
                str(tenant_id),
                "--repo-name",
                repo_2,
                "--allowed-scope",
                "public_eng",
                "--allowed-scope",
                "audit:compliance",
            ]
        )
        assert rc == 0
        cli_out = json.loads(capsys.readouterr().out)
        assert cli_out["residue_found"] == 0
        assert cli_out["permission_cache_invalidated"] is True
        assert obj_key_2 in cli_out["object_store_deleted"]
        assert not gcs_store.exists(obj_key_2, expected_tenant_id=tenant_id)
        assert resp2_srv._kv.get(victim_redis_key) is None
    finally:
        reset_shared_repository()
        gcs_srv.close()
        resp2_srv.close_server()
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(
                admin_conn,
                tenant_ids=[tenant_id],
                domain_ids=[dom_id],
            )


@pytest.mark.postgres
def test_handoff_preview_pg17_whole_documents_asi09_verification() -> None:
    """ASI09: preview_handoff verifies citations against PG17 whole_documents (--no-chunks)."""
    settings = ScoutSettings()
    mgr = RLSConnectionManager(settings.db_app_url, use_pool=False, pool_role=PoolRole.INGESTION)
    tenant_id = uuid4()
    dom_id = make_ephemeral_pg_domain_id("w2b_handoff_wd")

    ingest_principal = PrincipalContext(
        user_id="handoff_wd_ingest",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng", "exec_only", "system:connector_ingest"],
        tenant_id=tenant_id,
    )

    try:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            create_ephemeral_pg_domain(admin_conn, domain_id=dom_id, tenant_id=tenant_id)

        with mgr.scoped_transaction(ingest_principal, enable_hnsw_iterative_scan=False) as conn:
            for did, title, content, scopes in (
                (
                    "wd-pub-1",
                    "Public Whole Doc",
                    "Whole document policy states TLS 1.3 is mandatory for all endpoints.",
                    ["public_eng"],
                ),
                (
                    "wd-exec-1",
                    "Restricted Whole Doc",
                    "Executive secret whole document key material must stay isolated.",
                    ["exec_only"],
                ),
            ):
                sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
                conn.execute(
                    """
                    INSERT INTO whole_documents (
                        tenant_id, domain_id, doc_id, source_type, doc_title, date_hint,
                        content, merged_row_count, content_sha256, doc_len_tokens, allowed_scopes
                    ) VALUES (%s, %s, %s, 'enterprise_doc', %s, '2026-11-18', %s, 1, %s, %s, %s);
                    """,
                    (tenant_id, dom_id, did, title, content, sha, len(content.split()), scopes),
                )

        eng_tok = create_signed_principal_token(
            user_id="handoff_wd_eng",
            role=RoleType.ENGINEER,
            allowed_scopes=["public_eng"],
            tenant_id=tenant_id,
        )
        client = TestClient(app, headers={"Authorization": f"Bearer {eng_tok}"})

        def _make_pack(doc_id: str, quote: str) -> dict[str, Any]:
            pack = ImplementationContextPack(
                trace_id=f"tr_{uuid4().hex[:8]}",
                domain_id=dom_id,
                user_task="Document TLS policy",
                architectural_execution_plan=["Cite whole document policy"],
                code_slices=[],
                supporting_doc_citations=[
                    DocCitationSpan(
                        chunk_id=f"wd:{doc_id}",
                        doc_id=doc_id,
                        doc_title="Whole Doc",
                        source_uri=f"doc://{dom_id}/{doc_id}",
                        section_heading="Policy",
                        verbatim_quote=quote,
                    )
                ],
                preflight_report=PreFlightValidationReport(
                    passed=True,
                    normalized_rrf_score=0.90,
                    citations_verified_100_pct=True,
                ),
                local_tokens_consumed=500,
                pack_token_count=150,
            )
            return pack.model_dump(mode="json")

        # 1. Verified quote from accessible whole_documents -> 200 + CONTEXT_BRIEF.md
        ok_res = client.post(
            "/api/v1/handoff/preview",
            json={
                "pack": _make_pack("wd-pub-1", "TLS 1.3 is mandatory for all endpoints."),
                "model_id": "gemini-3.8-flash",
            },
        )
        assert ok_res.status_code == 200, ok_res.text
        assert ok_res.json()["target_files"] == ["CONTEXT_BRIEF.md"]
        assert "--- a/CONTEXT_BRIEF.md" in ok_res.json()["patch_diff"]

        # 2. Forged quote -> 400
        forged_res = client.post(
            "/api/v1/handoff/preview",
            json={
                "pack": _make_pack("wd-pub-1", "TLS 1.0 is permitted everywhere."),
                "model_id": "gemini-3.8-flash",
            },
        )
        assert forged_res.status_code == 400

        # 3. Unauthorized whole_documents row -> 400
        unauth_res = client.post(
            "/api/v1/handoff/preview",
            json={
                "pack": _make_pack(
                    "wd-exec-1",
                    "Executive secret whole document key material must stay isolated.",
                ),
                "model_id": "gemini-3.8-flash",
            },
        )
        assert unauth_res.status_code == 400
    finally:
        with psycopg.connect(settings.db_admin_url) as admin_conn:
            cleanup_pg_tenants_and_eval_domains(
                admin_conn,
                tenant_ids=[tenant_id],
                domain_ids=[dom_id],
            )


def test_in_memory_single_file_commit_blob_purge_preserves_derived_wiki() -> None:
    """ECS-310: InMemory single-file/commit/blob purge preserves repo_wiki:* chunks."""
    from context_scout.db.repositories import InMemoryRLSRepository

    mem_repo = InMemoryRLSRepository()
    tenant_id = uuid4()
    dom = "eval_ecs310_mem_wiki"
    repo_name = "acme/mem-wiki"
    principal = PrincipalContext(
        user_id="ecs310_responder",
        role=RoleType.COMPLIANCE_OFFICER,
        allowed_scopes=["public_eng"],
        tenant_id=tenant_id,
    )
    repo_id = uuid4()
    mem_repo.insert_repository(
        principal,
        RepositoryRecord(
            repo_id=repo_id,
            domain_id=dom,
            repo_name=repo_name,
            source_type="github",
            remote_url=f"https://github.local/{repo_name}",
            default_branch="main",
            allowed_scopes=["public_eng"],
            head_commit_sha="3" * 40,
            tenant_id=tenant_id,
        ),
    )
    c1, c2, c3 = "1" * 40, "2" * 40, "3" * 40
    b1, b2, b3 = "a" * 40, "b" * 40, "c" * 40
    for idx, (fpath, csha, bsha) in enumerate(
        (("src/a.py", c1, b1), ("src/b.py", c2, b2), ("src/c.py", c3, b3)),
        start=1,
    ):
        mem_repo.insert_code_file(
            principal,
            CodeFileRecord(
                file_id=uuid4(),
                domain_id=dom,
                repo_name=repo_name,
                file_path=fpath,
                git_commit_sha=csha,
                git_blob_sha=bsha,
                language="python",
                allowed_scopes=["public_eng"],
                raw_content=f"def f_{idx}(): return {idx}\n",
                line_count=1,
                repo_id=repo_id,
                tenant_id=tenant_id,
            ),
        )
    wiki_chunk = _make_doc_chunk(
        tenant_id=tenant_id,
        domain_id=dom,
        doc_id=f"repo_wiki:{repo_name}:overview",
        content="Derived repo wiki overview in memory.",
        source_type="repo_wiki",
    )
    mem_repo.insert_doc_chunk(principal, wiki_chunk)

    # 1. Single-file purge with include_derived_wiki=True preserves wiki
    mem_repo.purge_domain_artifacts(
        principal,
        dom,
        repo_name=repo_name,
        file_path="src/a.py",
        include_derived_wiki=True,
    )
    assert [f.file_path for f in mem_repo.list_visible_code_files(principal, dom)] == [
        "src/b.py",
        "src/c.py",
    ]
    assert wiki_chunk.chunk_id in mem_repo._docs

    # 2. Single-commit purge with include_derived_wiki=True preserves wiki
    mem_repo.purge_domain_artifacts(
        principal,
        dom,
        commit_sha=c2,
        include_derived_wiki=True,
    )
    assert [f.file_path for f in mem_repo.list_visible_code_files(principal, dom)] == ["src/c.py"]
    assert wiki_chunk.chunk_id in mem_repo._docs

    # 3. Single-blob purge with include_derived_wiki=True preserves wiki
    mem_repo.purge_domain_artifacts(
        principal,
        dom,
        blob_sha=b3,
        include_derived_wiki=True,
    )
    assert mem_repo.list_visible_code_files(principal, dom) == []
    assert wiki_chunk.chunk_id in mem_repo._docs

    # 4. Whole-repo purge removes derived wiki
    mem_repo.purge_domain_artifacts(
        principal,
        dom,
        repo_name=repo_name,
        include_derived_wiki=True,
    )
    assert wiki_chunk.chunk_id not in mem_repo._docs


def test_bm25s_channel_search_caps_k_to_corpus_size_without_acl_filter(tmp_path: Path) -> None:
    """ECS-311: BM25sLexicalChannel.search(allowed_doc_ids=None, top_k=10) caps k safely."""
    from context_scout.whole_doc.channels import BM25sLexicalChannel, clear_bm25s_channel_cache
    from context_scout.whole_doc.ingest import _build_bm25s_index_atomic

    idx_dir = tmp_path / "whole_doc_bm25s"
    _build_bm25s_index_atomic(
        index_dir=idx_dir,
        doc_ids=["doc-1", "doc-2"],
        contents=[
            "Alpha architecture guide for token rotation.",
            "Beta deployment guide for PostgreSQL 17.",
        ],
    )
    clear_bm25s_channel_cache()

    chan = BM25sLexicalChannel(index_dir=idx_dir, require_acl_filter=False)
    hits = chan.search(
        "alpha rotation",
        tenant_id=str(uuid4()),
        principal_scopes=["public"],
        top_k=10,
        allowed_doc_ids=None,
    )
    assert len(hits) <= 2
    assert "doc-1" in hits
