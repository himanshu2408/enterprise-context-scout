"""Shared constants, PG normalization helpers, embedder state, and manifest readers."""

from __future__ import annotations

import builtins
import datetime
import json
import keyword
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast
from uuid import UUID

from context_scout.config import ScoutSettings
from context_scout.db.repositories import (
    DocChunkRecord,
    DomainSyncManifestRecord,
    PostgresRLSRepository,
)
from context_scout.db.session import get_query_pool
from context_scout.ingestion.doc_parser import (
    DocumentChunk,
    chunk_custom_domain_document,
    extract_sgml_docbook_text,
    strip_mdx_boilerplate,
)
from context_scout.schemas.contracts import (
    DEFAULT_TENANT_ID,
    DocumentScope,
    InsufficientContextDiagnostic,
    PreFlightValidationReport,
    PrincipalContext,
    RoleType,
)
from context_scout.storage.object_store import build_tenant_domain_key, get_artifact_object_store

if TYPE_CHECKING:
    from context_scout.retrieval.embedder import LocalSemanticEmbedder

logger = logging.getLogger(__name__)


def _pf_override(name: str, default: Any) -> Any:
    """Resolves monkeypatchable collaborators through `context_scout.agents.preflight_gate`."""
    mod = sys.modules.get("context_scout.agents.preflight_gate")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _resolve_custom_corpus_index_path(domain_id: str) -> Path | None:
    """Resolves custom corpus index path, honoring monkeypatches on preflight_gate."""
    mod = sys.modules.get("context_scout.agents.preflight_gate")
    if mod is not None and hasattr(mod, "_resolve_custom_corpus_index_path"):
        return cast(Path | None, mod._resolve_custom_corpus_index_path(domain_id))
    if not _SAFE_DOMAIN_SLUG_RE.fullmatch(domain_id) or ".." in domain_id:
        return None
    allowed_prefixes = _trusted_manifest_prefixes()
    if domain_id in CUSTOM_CORPUS_INDEX_PATHS:
        real_mapped = os.path.realpath(str(CUSTOM_CORPUS_INDEX_PATHS[domain_id]))
        if real_mapped.startswith(allowed_prefixes):
            mapped = Path(real_mapped)
            if mapped.exists():
                return mapped
    rel_cand = Path(ScoutSettings().domains_dir) / domain_id / _SYNC_MANIFEST_FILENAME
    real_rel = os.path.realpath(str(rel_cand))
    if real_rel.startswith(allowed_prefixes):
        rel_path_resolved = Path(real_rel)
        if rel_path_resolved.exists():
            return rel_path_resolved
    repo_domains = Path(__file__).resolve().parents[4] / "domains"
    cand = repo_domains / domain_id / _SYNC_MANIFEST_FILENAME
    real_cand = os.path.realpath(str(cand))
    if real_cand.startswith(allowed_prefixes):
        cand_resolved = Path(real_cand)
        if cand_resolved.exists():
            return cand_resolved
    return None


PYTHON_KEYWORDS: Final[set[str]] = set(keyword.kwlist)
PYTHON_BUILTINS: Final[set[str]] = set(dir(builtins)) | {
    "WinError",
    "WindowsError",
}

TYPESCRIPT_KEYWORDS: Final[set[str]] = {
    "abstract",
    "any",
    "as",
    "asserts",
    "async",
    "await",
    "boolean",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "constructor",
    "continue",
    "debugger",
    "declare",
    "default",
    "delete",
    "do",
    "else",
    "enum",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "from",
    "function",
    "get",
    "if",
    "implements",
    "import",
    "in",
    "infer",
    "instanceof",
    "interface",
    "is",
    "keyof",
    "let",
    "module",
    "namespace",
    "never",
    "new",
    "null",
    "number",
    "object",
    "of",
    "package",
    "private",
    "protected",
    "public",
    "readonly",
    "require",
    "return",
    "set",
    "static",
    "string",
    "super",
    "switch",
    "symbol",
    "this",
    "throw",
    "true",
    "try",
    "type",
    "typeof",
    "undefined",
    "unique",
    "unknown",
    "var",
    "void",
    "while",
    "with",
    "yield",
}

PROMPT_STOPWORDS: Final[set[str]] = {
    "implement",
    "implementation",
    "implementing",
    "create",
    "creating",
    "created",
    "refactor",
    "refactoring",
    "refactored",
    "add",
    "adding",
    "added",
    "modify",
    "modifying",
    "modified",
    "update",
    "updating",
    "updated",
    "fix",
    "fixing",
    "fixed",
    "build",
    "building",
    "built",
    "remove",
    "removing",
    "removed",
    "delete",
    "deleting",
    "deleted",
    "change",
    "changing",
    "changed",
    "ensure",
    "ensuring",
    "ensured",
    "verify",
    "verifying",
    "verified",
    "inspect",
    "inspecting",
    "inspected",
    "locate",
    "locating",
    "located",
    "trace",
    "tracing",
    "traced",
    "explain",
    "explaining",
    "explained",
    "dependency",
    "dependencies",
    "caller",
    "callers",
    "signature",
    "signatures",
    "work",
    "works",
    "working",
    "ast",
    "hop",
    "test",
    "tests",
    "testing",
    "tested",
    "function",
    "functions",
    "method",
    "methods",
    "class",
    "classes",
    "module",
    "modules",
    "package",
    "packages",
    "file",
    "files",
    "code",
    "slice",
    "slices",
    "symbol",
    "symbols",
    "target",
    "targets",
    "reference",
    "references",
    "existing",
    "novel",
    "pack",
    "packs",
    "scout",
    "context",
    "check",
    "checks",
    "checking",
    "checked",
    "error",
    "errors",
    "using",
    "used",
    "use",
    "from",
    "with",
    "into",
    "onto",
    "about",
    "between",
    "before",
    "after",
    "under",
    "above",
    "please",
    "should",
    "would",
    "could",
    "must",
    "will",
    "can",
    "then",
    "when",
    "where",
    "which",
    "that",
    "this",
    "these",
    "those",
    "have",
    "has",
    "had",
    "having",
    "does",
    "did",
    "doing",
    "make",
    "made",
    "making",
    "need",
    "needed",
    "want",
    "wanted",
    "write",
    "writing",
    "written",
    "read",
    "reading",
    "run",
    "running",
    "also",
    "only",
    "just",
    "both",
    "either",
    "neither",
    "all",
    "any",
    "some",
    "none",
    "each",
    "every",
    "more",
    "most",
    "other",
    "another",
    "such",
    "than",
    "like",
    "same",
    "different",
    "new",
    "now",
    "here",
    "there",
    "well",
    "call",
    "calls",
    "called",
    "calling",
    "help",
    "show",
    "give",
    "provide",
    "provided",
    "including",
    "include",
    "sql",
    "kms",
    "postgresql",
    "postgres",
    "redis",
    "kafka",
    "mysql",
    "grpc",
    "http",
    "https",
    "rest",
    "api",
    "json",
    "yaml",
    "xml",
    "jwt",
    "oauth",
    "oidc",
    "iam",
    "gcp",
    "aws",
    "azure",
    "docker",
    "k8s",
    "kubernetes",
    "terraform",
    "linux",
    "cloud",
    "private",
    "cluster",
    "encryption",
    "domainknowledgebrief",
    "implementationcontextpack",
    "strategybrief",
    "brief",
}

CUSTOM_CORPUS_INDEX_PATHS: dict[str, Path] = {}
_IN_MEMORY_SYNC_MANIFESTS: dict[tuple[UUID, str], dict[str, Any]] = {}
_SYNC_MANIFEST_LOCK = threading.Lock()
_FILE_STAT_BLOB_CACHE: dict[Path, tuple[int, int, str]] = {}
_DOMAIN_SYNC_EPOCHS: dict[tuple[UUID, str], int] = {}
_QUERY_EMBEDDER_LOCK = threading.Lock()
_SHARED_QUERY_EMBEDDER: Any = None


def _embed_query_for_hybrid_rrf(query_text: str) -> list[float]:
    """Computes a 768-dim query embedding using a cached LocalSemanticEmbedder."""
    global _SHARED_QUERY_EMBEDDER
    with _QUERY_EMBEDDER_LOCK:
        if _SHARED_QUERY_EMBEDDER is None:
            from context_scout.retrieval.embedder import LocalSemanticEmbedder

            _SHARED_QUERY_EMBEDDER = LocalSemanticEmbedder()
        embedder = _SHARED_QUERY_EMBEDDER
    vec: list[float] = embedder.embed_text(query_text)
    return vec


_SYNC_MANIFEST_FILENAME: Final[str] = "sync_manifest.json"
_PG_STORAGE_BACKEND: Final[str] = "postgresql_17_rls"

_PG_ALLOWED_SYMBOL_KINDS: Final[frozenset[str]] = frozenset(
    {
        "function",
        "class",
        "method",
        "interface",
        "type_alias",
        "hook",
        "slice",
        "selector",
        "reducer",
        "story",
        "tf_resource",
        "tf_module",
        "gcp_resource",
        "component",
        "system",
        "team",
        "service",
        "module",
        "api",
        "domain",
    }
)
_PG_ALLOWED_EDGE_KINDS: Final[frozenset[str]] = frozenset(
    {
        "CALLS",
        "IMPORTS",
        "USES_TYPE",
        "INHERITS",
        "TESTED_BY",
        "PROVISIONED_BY",
        "DISPATCHES",
        "SELECTS",
        "DOCUMENTS_COMPONENT",
        "OWNED_BY_TEAM",
        "PART_OF_SYSTEM",
        "PUBLISHES_EVENT",
        "SUBSCRIBES_EVENT",
        "READS_TABLE",
        "WRITES_TABLE",
        "RENDERS_TEMPLATE",
        "IMPLEMENTS_SPEC",
        "IMPLEMENTS_ISSUE",
        "BINDS_SERVICE_ACCOUNT",
        "ACCESSES_SECRET",
    }
)
_PG_EDGE_REMAP: Final[dict[str, str]] = {
    "REGISTERS": "PROVISIONED_BY",
}
_DOCUMENT_SCOPE_VALUES: Final[frozenset[str]] = frozenset(m.value for m in DocumentScope)
_PG_ALLOWED_MARKET_SCOPES: Final[frozenset[str]] = frozenset(
    {*_DOCUMENT_SCOPE_VALUES, "ENTERPRISE_DOC", "CONFLUENCE", "JIRA"}
)
_EFFECTIVE_EXTRA_EXTENSIONS: Final[dict[str, str]] = {".cs": "csharp"}

_SYNC_SKIP_DIRS: Final[set[str]] = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "manifests",
}

CUSTOM_DOC_EXTENSIONS: Final[tuple[str, ...]] = (
    ".md",
    ".mdx",
    ".txt",
    ".tex",
    ".pdf",
    ".docx",
    ".pptx",
    ".rst",
    ".adoc",
    ".sgml",
    ".json",
    ".csv",
    ".html",
    ".htm",
    ".sql",
    ".tf",
    ".thrift",
)

_CUSTOM_DOC_EMBEDDER: LocalSemanticEmbedder | None = None


def _get_custom_doc_embedder() -> LocalSemanticEmbedder:
    global _CUSTOM_DOC_EMBEDDER
    if _CUSTOM_DOC_EMBEDDER is None:
        from context_scout.retrieval.embedder import LocalSemanticEmbedder

        _CUSTOM_DOC_EMBEDDER = LocalSemanticEmbedder(allow_deterministic_fallback=False)
    return _CUSTOM_DOC_EMBEDDER


def embed_custom_domain_texts(
    texts: list[str],
    batch_size: int = 64,
) -> list[list[float]]:
    """Embeds custom-domain chunks via LocalSemanticEmbedder."""
    if not texts:
        return []
    embedder = _pf_override("_get_custom_doc_embedder", _get_custom_doc_embedder)()
    return cast(
        list[list[float]], embedder.embed_batch(texts, is_query=False, batch_size=batch_size)
    )


def build_custom_doc_chunk_records(
    *,
    domain_id: str,
    file_entries: list[tuple[Path, str, str, bytes, str]],
    batch_size: int = 64,
    tenant_id: UUID = DEFAULT_TENANT_ID,
) -> list[DocChunkRecord]:
    """Chunks multi-format custom documents (400-800 tokens) and embeds them in batches.

    Each entry in `file_entries` is `(disk_path, rel_path, extracted_text, raw_bytes, blob_sha)`.
    """
    parsed_chunks: list[DocumentChunk] = []
    embed_inputs: list[str] = []

    for disk_p, rel_p, text, raw_bytes, blob_sha in file_entries:
        if not text.strip():
            continue
        chunks = chunk_custom_domain_document(
            file_path=disk_p,
            text=text,
            raw_bytes=raw_bytes,
            domain_id=domain_id,
            rel_path=rel_p,
            blob_sha=blob_sha,
            tenant_id=tenant_id,
        )
        for chk in chunks:
            parsed_chunks.append(chk)
            embed_inputs.append(
                f"{chk.doc_title}\n{chk.section_heading}\n{chk.verbatim_content[:1200]}"
            )

    if not parsed_chunks:
        return []

    embedder = _pf_override("_get_custom_doc_embedder", _get_custom_doc_embedder)()
    vectors = cast(
        list[list[float]],
        embedder.embed_batch(embed_inputs, is_query=False, batch_size=batch_size),
    )
    from context_scout.retrieval.embedder import derive_embedding_space_id

    emb_model_id = str(getattr(embedder, "model_id", "") or "google/embeddinggemma-2")
    emb_dims = int(getattr(embedder, "dimensions", 0) or len(vectors[0]))
    space_id = derive_embedding_space_id(emb_model_id, emb_dims)
    records: list[DocChunkRecord] = []
    default_scopes = [
        "public",
        "public_eng",
        "public_docs",
        "docs_restricted",
        f"domain:{domain_id}",
    ]
    for chk, vec in zip(parsed_chunks, vectors, strict=True):
        records.append(
            DocChunkRecord(
                chunk_id=chk.chunk_id,
                domain_id=domain_id,
                doc_id=chk.doc_id,
                doc_title=chk.doc_title,
                source_uri=chk.source_uri,
                market_scope="ENTERPRISE_DOC",
                published_date=datetime.date(2026, 1, 1),
                authority_weight=1.0,
                section_heading=chk.section_heading,
                contextual_header=f"{chk.doc_title} — {chk.section_heading}",
                verbatim_content=chk.verbatim_content,
                metadata_json=dict(chk.metadata_json),
                allowed_scopes=list(default_scopes),
                embedding=vec,
                embedding_space_id=space_id,
                tenant_id=tenant_id,
            )
        )
    return records


def extract_document_text(file_path: Path) -> str:
    """Extracts UTF-8 text from supported markdown, Office/Docling, PDF, and text formats."""
    suffix = file_path.suffix.lower()
    raw_bytes = file_path.read_bytes()
    if suffix in (".pdf", ".docx", ".pptx", ".html", ".htm"):
        try:
            from context_scout.ingestion.docling_extractor import get_doc_extractor

            extracted = get_doc_extractor().extract(raw_bytes, filename=file_path.name)
            if extracted.markdown_text.strip():
                return extracted.markdown_text
        except Exception as exc:
            logger.debug(
                "DocExtractorSPI fallback for %s (%s): %s",
                file_path,
                type(exc).__name__,
                exc,
            )
        if suffix in (".docx", ".pptx"):
            return ""
    if b"\x00" in raw_bytes[:8192] and suffix != ".pdf":
        return ""
    decoded = raw_bytes.decode("utf-8", errors="replace").replace("\x00", "")
    if suffix == ".sgml" and "<" in decoded and ">" in decoded:
        return extract_sgml_docbook_text(decoded)
    if suffix == ".mdx":
        return strip_mdx_boilerplate(decoded)
    return decoded


def _should_skip_sync_parts(rel_parts: tuple[str, ...], is_multi_repo: bool) -> bool:
    for idx, part in enumerate(rel_parts):
        if part in _SYNC_SKIP_DIRS:
            return True
        if part == "build":
            if is_multi_repo and idx == 0:
                continue
            if idx > 0 and rel_parts[idx - 1] == "src":
                continue
            return True
    return False


_SAFE_DOMAIN_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _validate_domain_slug(domain_id: str) -> str:
    """Validates domain_id is a strict alphanumeric/underscore/hyphen slug without traversal."""
    if (
        not _SAFE_DOMAIN_SLUG_RE.fullmatch(domain_id)
        or ".." in domain_id
        or "/" in domain_id
        or "\\" in domain_id
    ):
        raise ValueError(f"Invalid domain_id slug: {domain_id!r}")
    return domain_id


def _trusted_manifest_prefixes() -> tuple[str, ...]:
    """Returns canonical realpath directory prefixes permitted for domain manifest I/O."""
    import tempfile

    raw_roots = (
        str(ScoutSettings().domains_dir),
        str(Path("domains")),
        str(Path(__file__).resolve().parents[4] / "domains"),
        tempfile.gettempdir(),
        "/tmp",
    )
    prefixes: list[str] = []
    for root in raw_roots:
        real_root = os.path.realpath(root)
        with_sep = real_root if real_root.endswith(os.sep) else real_root + os.sep
        if with_sep not in prefixes:
            prefixes.append(with_sep)
    return tuple(prefixes)


def register_custom_corpus_index(domain_id: str, index_path: Path) -> None:
    """Registers a custom domain sync_manifest.json path for runtime resolution."""
    safe_domain = _validate_domain_slug(domain_id)
    allowed_prefixes = _trusted_manifest_prefixes()
    real_index = os.path.realpath(str(index_path))
    if not real_index.startswith(allowed_prefixes):
        raise ValueError(f"Refusing untrusted corpus index path: {index_path}")
    resolved = Path(real_index)
    parent_real = os.path.dirname(real_index)
    if resolved.name != _SYNC_MANIFEST_FILENAME and os.path.exists(parent_real):
        real_candidate = os.path.realpath(os.path.join(parent_real, _SYNC_MANIFEST_FILENAME))
        if not real_candidate.startswith(allowed_prefixes):
            raise ValueError(f"Refusing untrusted sync manifest path: {index_path}")
        if os.path.exists(real_candidate) or resolved.name == "corpus_index.json":
            resolved = Path(real_candidate)
    CUSTOM_CORPUS_INDEX_PATHS[safe_domain] = resolved


def invalidate_custom_corpus_cache(
    domain_id: str | None = None,
    *,
    tenant_id: UUID | None = None,
) -> None:
    """Clears file stat SHA cache and bumps domain epoch (corpora live in PostgreSQL 17)."""
    _FILE_STAT_BLOB_CACHE.clear()
    if domain_id is None:
        for k in list(_DOMAIN_SYNC_EPOCHS):
            if tenant_id is None or k[0] == tenant_id:
                _DOMAIN_SYNC_EPOCHS[k] = _DOMAIN_SYNC_EPOCHS.get(k, 0) + 1
    elif tenant_id is not None:
        key = (tenant_id, domain_id)
        _DOMAIN_SYNC_EPOCHS[key] = _DOMAIN_SYNC_EPOCHS.get(key, 0) + 1
    else:
        matched = [k for k in _DOMAIN_SYNC_EPOCHS if k[1] == domain_id]
        if not matched:
            matched = [(DEFAULT_TENANT_ID, domain_id)]
        for k in matched:
            _DOMAIN_SYNC_EPOCHS[k] = _DOMAIN_SYNC_EPOCHS.get(k, 0) + 1


def is_multi_repo_source_dir(source_dir: Path) -> bool:
    """Returns True when source_dir is a parent directory containing sub-repositories."""
    if not source_dir.exists() or not source_dir.is_dir():
        return False
    if (source_dir / ".git").exists():
        return False
    for child in source_dir.iterdir():
        if not child.is_dir():
            continue
        if (
            (child / ".git").exists()
            or (child / "pyproject.toml").exists()
            or (child / "package.json").exists()
            or (child / "go.mod").exists()
            or (child / "Cargo.toml").exists()
            or any(child.glob("*.csproj"))
            or any(child.glob("*.tf"))
        ):
            return True
    return False


def derive_custom_repo_name(file_path: Path, source_dir: Path, domain_id: str) -> str:
    """Derives repository name for a file inside single-repo or multi-repo source_dir."""
    if is_multi_repo_source_dir(source_dir):
        try:
            rel_parts = file_path.relative_to(source_dir).parts
            if len(rel_parts) >= 2:
                return rel_parts[0]
        except Exception as exc:
            logger.debug(
                "Unable to derive repo name for %s (%s): %s",
                file_path,
                type(exc).__name__,
                exc,
            )
    return domain_id


def _format_pg_vector(embedding: list[float], fallback_text: str = "") -> str:
    from context_scout.db.repositories import _format_db_vector_and_halfvec

    vec = embedding
    if not vec:
        vec = embed_custom_domain_texts([fallback_text or "symbol"])[0]
    vec_lit, _ = _format_db_vector_and_halfvec(vec)
    return vec_lit


def _format_pg_vector_and_halfvec(
    embedding: list[float], fallback_text: str = ""
) -> tuple[str, str]:
    from context_scout.db.repositories import _format_db_vector_and_halfvec

    vec = embedding
    if not vec:
        vec = embed_custom_domain_texts([fallback_text or "symbol"])[0]
    return _format_db_vector_and_halfvec(vec)


def _normalize_pg_symbol_kind(kind: str) -> str:
    return kind if kind in _PG_ALLOWED_SYMBOL_KINDS else "function"


def _normalize_pg_edge_kind(kind: str) -> str | None:
    if kind in _PG_ALLOWED_EDGE_KINDS:
        return kind
    return _PG_EDGE_REMAP.get(kind)


def _normalize_pg_market_scope(scope: DocumentScope | str | None) -> str | None:
    if scope is None:
        return "ENTERPRISE_DOC"
    val = scope.value if hasattr(scope, "value") else str(scope)
    if val in _PG_ALLOWED_MARKET_SCOPES:
        return val
    return "ENTERPRISE_DOC"


def _deserialize_pg_market_scope(raw_scope: object) -> DocumentScope | str | None:
    if raw_scope is None:
        return None
    text = str(raw_scope)
    if text in _DOCUMENT_SCOPE_VALUES:
        return DocumentScope(text)
    return text


def _tenant_uuid_prefix(domain_id: str, tenant_id: UUID) -> str:
    return domain_id if tenant_id == DEFAULT_TENANT_ID else f"{tenant_id}:{domain_id}"


def _build_sync_principal(
    domain_id: str,
    extra_scopes: list[str] | None = None,
    *,
    tenant_id: UUID = DEFAULT_TENANT_ID,
) -> PrincipalContext:
    scopes = [
        "public",
        "public_eng",
        "public_docs",
        "docs_restricted",
        f"domain:{domain_id}",
        f"repo:{domain_id}",
    ]
    for sc in extra_scopes or []:
        if sc and sc not in scopes:
            scopes.append(sc)
    return PrincipalContext(
        user_id="custom_domain_sync",
        role=RoleType.ENGINEER,
        allowed_scopes=scopes,
        tenant_id=tenant_id,
    )


def _sync_record_to_dict(record: DomainSyncManifestRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tenant_id": str(record.tenant_id),
        "domain_id": record.domain_id,
        "kind": record.kind,
        "source_dir": record.source_dir,
        "synced_at": (record.synced_at or datetime.datetime.now(datetime.UTC)).isoformat(),
        "repo_commit_shas": dict(record.repo_commit_shas),
        "code_files_indexed": record.code_files_indexed,
        "ast_symbols_indexed": record.ast_symbols_indexed,
        "ast_edges_indexed": record.ast_edges_indexed,
        "doc_chunks_indexed": record.doc_chunks_indexed,
        "storage_backend": _PG_STORAGE_BACKEND,
    }
    if record.empty_doc_shas:
        payload["empty_doc_shas"] = dict(sorted(record.empty_doc_shas.items()))
    if record.s3_manifest_uri:
        payload["s3_manifest_uri"] = record.s3_manifest_uri
    if record.manifest_sha256:
        payload["manifest_sha256"] = record.manifest_sha256
    return payload


def read_custom_sync_manifest(
    domain_id: str,
    principal: PrincipalContext | None = None,
) -> dict[str, Any] | None:
    """Reads sync manifest metadata from PG17 domain_sync_manifests or ArtifactObjectStore."""
    if not _SAFE_DOMAIN_SLUG_RE.fullmatch(domain_id) or ".." in domain_id:
        return None
    sync_principal = principal or _build_sync_principal(domain_id)
    tenant_id = sync_principal.tenant_id
    settings = ScoutSettings()

    try:
        mgr = _pf_override("get_query_pool", get_query_pool)(settings)
        repo_helper = PostgresRLSRepository()
        with mgr.scoped_transaction(sync_principal, enable_hnsw_iterative_scan=False) as conn:
            rec = repo_helper.get_domain_sync_manifest(conn, domain_id)
        if rec is not None:
            return _sync_record_to_dict(rec)
    except Exception as exc:
        logger.debug(
            "PG17 domain_sync_manifests read fallback for '%s' (%s): %s",
            domain_id,
            type(exc).__name__,
            exc,
        )

    try:
        store = get_artifact_object_store(settings)
        obj_key = build_tenant_domain_key(tenant_id, domain_id, _SYNC_MANIFEST_FILENAME)
        if store.exists(obj_key, expected_tenant_id=tenant_id):
            raw = json.loads(store.get_bytes(obj_key, expected_tenant_id=tenant_id).decode("utf-8"))
            if isinstance(raw, dict):
                return raw
    except Exception as exc:
        logger.debug(
            "Object store sync manifest read fallback for '%s' (%s): %s",
            domain_id,
            type(exc).__name__,
            exc,
        )

    with _SYNC_MANIFEST_LOCK:
        cached = _IN_MEMORY_SYNC_MANIFESTS.get((tenant_id, domain_id))
        return dict(cached) if cached is not None else None


def create_insufficient_context_diagnostic(
    trace_id: str,
    domain_id: str,
    report: PreFlightValidationReport,
    partial_candidate_files: list[str] | None = None,
    custom_reason: str | None = None,
) -> InsufficientContextDiagnostic:
    """Terminal exit payload returned when local bounce-back still fails Pre-Flight."""
    missing: list[str] = []
    for sym in report.unresolved_symbols:
        if sym not in missing:
            missing.append(sym)
    for sym in report.missing_reference_identifiers:
        if sym not in missing:
            missing.append(sym)
    for item in report.missing_items:
        if item.identifier not in missing:
            missing.append(item.identifier)

    reason = (
        custom_reason
        or report.bounce_back_feedback
        or "Deterministic pre-flight quality check failed"
    )
    files = partial_candidate_files or []

    failure_check: str | None = None
    for k, v in report.check_results.items():
        if not v:
            failure_check = k
            break

    return InsufficientContextDiagnostic(
        trace_id=trace_id,
        domain_id=domain_id,
        reason=reason,
        missing_symbols=missing,
        partial_candidate_files=files,
        missing_items=list(report.missing_items),
        failure_check=failure_check,
        paid_tokens_spent=0,
    )
