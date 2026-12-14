"""Isolated benchmark bulk loader with target-DB guardrails & content-addressed disk cache."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlparse
from uuid import UUID

import numpy as np

from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext


class BenchTargetGuardError(RuntimeError):
    """Raised when benchmark bulk ingestion targets the daily-driver DB or tenant."""


def _extract_db_name(db_url: str) -> str:
    parsed = urlparse(db_url)
    return parsed.path.lstrip("/").split("?")[0].strip()


def validate_isolated_bench_target(
    *,
    db_url: str,
    tenant_id: UUID,
    domain_id: str,
    allow_ephemeral_test_domain: bool = False,
) -> None:
    """Fails closed if a bulk benchmark attempts to write into default context_scout DB/tenant."""
    db_name = _extract_db_name(db_url)
    if tenant_id == DEFAULT_TENANT_ID:
        raise BenchTargetGuardError(
            "Refusing benchmark bulk ingest against DEFAULT_TENANT_ID; use a dedicated tenant UUID."
        )
    if db_name == "context_scout":
        if allow_ephemeral_test_domain and domain_id.startswith("eval_bench_"):
            return
        raise BenchTargetGuardError(
            "Refusing benchmark bulk ingest into default 'context_scout' database; "
            "configure dedicated 'context_scout_bench' (port 54330)."
        )


class DiskEmbeddingCache:
    """Content-addressed SHA-256 float16 disk cache for resumable bulk embeddings."""

    def __init__(self, *, cache_dir: Path, dim: int) -> None:
        self.cache_dir = cache_dir
        self.dim = dim
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _entry_path(self, key_hex: str) -> Path:
        return self.cache_dir / key_hex[:2] / f"{key_hex}.f16"

    LEGACY_EMBEDDING_SPACE_ID = "embeddinggemma-2-768"

    @staticmethod
    def chunk_text_key(chunk: DocChunkRecord, *, formatted_text: str | None = None) -> str:
        is_legacy = (
            formatted_text is None
            and chunk.embedding_space_id == DiskEmbeddingCache.LEGACY_EMBEDDING_SPACE_ID
        )
        if is_legacy:
            payload = (
                f"{chunk.embedding_space_id}\n{chunk.contextual_header}\n{chunk.verbatim_content}"
            )
        elif formatted_text is not None:
            payload = f"{chunk.embedding_space_id}\n{formatted_text}"
        else:
            payload = (
                f"{chunk.embedding_space_id}\n{chunk.doc_title}\n"
                f"{chunk.contextual_header}\n{chunk.verbatim_content}"
            )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_vec(self, key_hex: str) -> list[float] | None:
        fp = self._entry_path(key_hex)
        if not fp.is_file():
            return None
        raw = fp.read_bytes()
        expected_bytes = self.dim * 2
        if len(raw) != expected_bytes:
            return None
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        return [float(x) for x in arr.tolist()]

    def _write_vec(self, key_hex: str, vec: Sequence[float]) -> None:
        fp = self._entry_path(key_hex)
        fp.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(vec, dtype=np.float16)
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected dim={self.dim}, got shape={arr.shape}")
        fp.write_bytes(struct.pack(f"<{self.dim}e", *arr.tolist()))

    def embed_with_cache(
        self,
        chunks: Sequence[DocChunkRecord],
        *,
        embed_fn: Callable[[list[str]], list[list[float]]],
        batch_size: int = 128,
        format_text_fn: Callable[[DocChunkRecord], str] | None = None,
    ) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(chunks)
        missing_indices: list[int] = []
        missing_keys: list[str] = []
        missing_texts: list[str] = []

        for idx, ch in enumerate(chunks):
            formatted = format_text_fn(ch) if format_text_fn is not None else None
            key = self.chunk_text_key(ch, formatted_text=formatted)
            cached = self._read_vec(key)
            if cached is not None:
                results[idx] = cached
                self.hits += 1
            else:
                self.misses += 1
                missing_indices.append(idx)
                missing_keys.append(key)
                missing_texts.append(
                    formatted
                    if formatted is not None
                    else f"{ch.contextual_header}\n{ch.verbatim_content}"
                )

        for start in range(0, len(missing_texts), max(1, batch_size)):
            end = start + max(1, batch_size)
            batch_vecs = embed_fn(missing_texts[start:end])
            for offset, vec in enumerate(batch_vecs):
                pos = start + offset
                orig_idx = missing_indices[pos]
                key = missing_keys[pos]
                self._write_vec(key, vec)
                results[orig_idx] = list(vec)

        return [r if r is not None else [] for r in results]


def bulk_ingest_chunks_isolated(
    *,
    db_url: str,
    tenant_id: UUID,
    domain_id: str,
    chunks: Sequence[DocChunkRecord],
    principal: PrincipalContext,
    batch_size: int = 1000,
    allow_ephemeral_test_domain: bool = False,
) -> int:
    """Ingests chunks into an isolated benchmark DB/tenant via COPY staging under FORCE RLS."""
    validate_isolated_bench_target(
        db_url=db_url,
        tenant_id=tenant_id,
        domain_id=domain_id,
        allow_ephemeral_test_domain=allow_ephemeral_test_domain,
    )
    if principal.tenant_id != tenant_id:
        raise BenchTargetGuardError("principal.tenant_id must match target tenant_id")

    mgr = RLSConnectionManager(db_url, use_pool=False, pool_role=PoolRole.INGESTION)
    pg_repo = PostgresRLSRepository()
    total_inserted = 0
    step = max(1, int(batch_size))
    chunk_list = list(chunks)
    for start in range(0, len(chunk_list), step):
        batch = chunk_list[start : start + step]
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            total_inserted += pg_repo.upsert_doc_chunks_copy_batch(conn, batch)
    return total_inserted
