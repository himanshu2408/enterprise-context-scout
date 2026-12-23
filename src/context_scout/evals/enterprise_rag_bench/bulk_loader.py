"""Isolated benchmark bulk loader with guardrails & sharded .npy + SQLite embedding cache."""

from __future__ import annotations

import hashlib
import inspect
import sqlite3
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

import numpy as np

from context_scout.db.repositories import PostgresRLSRepository
from context_scout.db.schema import DocChunkRecord
from context_scout.db.session import PoolRole, RLSConnectionManager
from context_scout.retrieval.embedder import format_embeddinggemma_titled_document
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext

CHECKPOINT_INTERVAL_DOCS = 25_000
DEFAULT_SHARD_CAPACITY = 50_000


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


def format_chunk_title_with_section(chunk: DocChunkRecord) -> str:
    """Formats `doc_title + section_heading` for titled dense embedding & lexical FTS."""
    title = " ".join(str(chunk.doc_title or "").split()).strip()
    section = " ".join(str(chunk.section_heading or "").split()).strip()
    if title and section and section.lower() not in {"main", "overview", title.lower()}:
        return f"{title} | {section}"
    return title or section


def format_chunk_for_embedding(chunk: DocChunkRecord) -> str:
    """Default chunk embedding text prepending doc_title + section_heading for non-legacy spaces."""
    if chunk.embedding_space_id == DiskEmbeddingCache.LEGACY_EMBEDDING_SPACE_ID:
        return f"{chunk.contextual_header}\n{chunk.verbatim_content}"
    full_title = format_chunk_title_with_section(chunk)
    body = (
        chunk.verbatim_content
        if chunk.contextual_header in chunk.verbatim_content
        else f"{chunk.contextual_header}\n{chunk.verbatim_content}"
    )
    if "embeddinggemma" in chunk.embedding_space_id.lower():
        return format_embeddinggemma_titled_document(full_title, body)
    if full_title:
        return f"Title: {full_title}\n{body}"
    return body


class DiskEmbeddingCache:
    """Sharded float16 .npy + SQLite index disk cache with legacy .f16 read compatibility."""

    LEGACY_EMBEDDING_SPACE_ID = "embeddinggemma-2-768"

    def __init__(
        self,
        *,
        cache_dir: Path,
        dim: int,
        shard_capacity: int = DEFAULT_SHARD_CAPACITY,
    ) -> None:
        self.cache_dir = cache_dir
        self.dim = dim
        self.shard_capacity = max(1, int(shard_capacity))
        self.shards_dir = self.cache_dir / "shards"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "index.sqlite3"
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vec_index (
                    key_hex TEXT PRIMARY KEY,
                    shard_id INTEGER NOT NULL,
                    row_idx INTEGER NOT NULL,
                    dim INTEGER NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS shard_meta (
                    shard_id INTEGER PRIMARY KEY,
                    row_count INTEGER NOT NULL,
                    dim INTEGER NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingest_checkpoints (
                    checkpoint_key TEXT PRIMARY KEY,
                    docs_done INTEGER NOT NULL,
                    chunks_done INTEGER NOT NULL,
                    last_doc_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _legacy_entry_path(self, key_hex: str) -> Path:
        return self.cache_dir / key_hex[:2] / f"{key_hex}.f16"

    def _shard_path(self, shard_id: int) -> Path:
        return self.shards_dir / f"shard_{shard_id:05d}.npy"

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
                f"{chunk.embedding_space_id}\n{chunk.doc_title}\n{chunk.section_heading}\n"
                f"{chunk.contextual_header}\n{chunk.verbatim_content}"
            )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_legacy_vec(self, key_hex: str) -> list[float] | None:
        fp = self._legacy_entry_path(key_hex)
        if not fp.is_file():
            return None
        raw = fp.read_bytes()
        if len(raw) != self.dim * 2:
            return None
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        return [float(x) for x in arr.tolist()]

    def _read_vec(self, key_hex: str) -> list[float] | None:
        return self._read_vecs_bulk([key_hex]).get(key_hex)

    def _read_vecs_bulk(self, keys: Sequence[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        unique_keys = list(dict.fromkeys(keys))
        found_meta: dict[int, list[tuple[str, int]]] = defaultdict(list)
        with self._lock, self._connect() as conn:
            for start in range(0, len(unique_keys), 900):
                batch_keys = unique_keys[start : start + 900]
                placeholders = ",".join("?" for _ in batch_keys)
                rows = conn.execute(
                    f"SELECT key_hex, shard_id, row_idx, dim FROM vec_index "
                    f"WHERE key_hex IN ({placeholders});",
                    batch_keys,
                ).fetchall()
                for k_hex, shard_id, row_idx, dim_val in rows:
                    if int(dim_val) == self.dim:
                        found_meta[int(shard_id)].append((str(k_hex), int(row_idx)))

        out: dict[str, list[float]] = {}
        for shard_id, items in found_meta.items():
            sp = self._shard_path(shard_id)
            if not sp.is_file():
                continue
            mmap_arr = np.load(sp, mmap_mode="r")
            row_indices = [r_idx for _, r_idx in items]
            sliced = np.asarray(mmap_arr[row_indices], dtype=np.float32)
            for (k_hex, _), vec_row in zip(items, sliced, strict=True):
                out[k_hex] = [float(x) for x in vec_row.tolist()]

        # Backward-compatible read fallback for legacy .f16 per-chunk cache files.
        for k_hex in unique_keys:
            if k_hex not in out:
                leg = self._read_legacy_vec(k_hex)
                if leg is not None:
                    out[k_hex] = leg
        return out

    def _write_vecs_bulk(self, entries: Sequence[tuple[str, Sequence[float]]]) -> None:
        if not entries:
            return
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(shard_id), -1) FROM shard_meta;").fetchone()
            next_shard_id = (int(row[0]) + 1) if row else 0
            index_rows: list[tuple[str, int, int, int]] = []
            shard_rows: list[tuple[int, int, int]] = []

            for start in range(0, len(entries), self.shard_capacity):
                slice_entries = entries[start : start + self.shard_capacity]
                arr = np.asarray([vec for _, vec in slice_entries], dtype=np.float16)
                if arr.ndim != 2 or arr.shape[1] != self.dim:
                    raise ValueError(f"Expected shape (N, {self.dim}), got shape={arr.shape}")
                sp = self._shard_path(next_shard_id)
                tmp_sp = sp.with_suffix(".tmp.npy")
                with tmp_sp.open("wb") as fh:
                    np.save(fh, arr, allow_pickle=False)
                tmp_sp.replace(sp)
                for row_idx, (k_hex, _) in enumerate(slice_entries):
                    index_rows.append((k_hex, next_shard_id, row_idx, self.dim))
                shard_rows.append((next_shard_id, len(slice_entries), self.dim))
                next_shard_id += 1

            conn.executemany(
                "INSERT OR REPLACE INTO vec_index (key_hex, shard_id, row_idx, dim) "
                "VALUES (?, ?, ?, ?);",
                index_rows,
            )
            conn.executemany(
                "INSERT OR REPLACE INTO shard_meta (shard_id, row_count, dim) VALUES (?, ?, ?);",
                shard_rows,
            )
            conn.commit()

    def _write_vec(self, key_hex: str, vec: Sequence[float]) -> None:
        self._write_vecs_bulk([(key_hex, vec)])

    def save_ingest_checkpoint(
        self,
        checkpoint_key: str,
        *,
        docs_done: int,
        chunks_done: int,
        last_doc_id: str,
    ) -> None:
        """Persists a resumable ingest checkpoint (invoked every 25,000 docs)."""
        now_iso = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingest_checkpoints (
                    checkpoint_key, docs_done, chunks_done, last_doc_id, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (checkpoint_key) DO UPDATE SET
                    docs_done = EXCLUDED.docs_done,
                    chunks_done = EXCLUDED.chunks_done,
                    last_doc_id = EXCLUDED.last_doc_id,
                    updated_at = EXCLUDED.updated_at;
                """,
                (checkpoint_key, int(docs_done), int(chunks_done), last_doc_id, now_iso),
            )
            conn.commit()

    def load_ingest_checkpoint(self, checkpoint_key: str) -> dict[str, Any] | None:
        """Loads the latest ingest checkpoint for checkpoint_key, or None."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT docs_done, chunks_done, last_doc_id, updated_at "
                "FROM ingest_checkpoints WHERE checkpoint_key = ?;",
                (checkpoint_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "checkpoint_key": checkpoint_key,
            "docs_done": int(row[0]),
            "chunks_done": int(row[1]),
            "last_doc_id": str(row[2]),
            "updated_at": str(row[3]),
        }

    def embed_with_cache(
        self,
        chunks: Sequence[DocChunkRecord],
        *,
        embed_fn: Callable[..., list[list[float]]],
        batch_size: int = 128,
        format_text_fn: Callable[[DocChunkRecord], str] | None = None,
    ) -> list[list[float]]:
        if not chunks:
            return []

        keys: list[str] = []
        raw_texts: list[str] = []
        raw_titles: list[str | None] = []
        for ch in chunks:
            formatted = format_text_fn(ch) if format_text_fn is not None else None
            keys.append(self.chunk_text_key(ch, formatted_text=formatted))
            raw_texts.append(formatted if formatted is not None else format_chunk_for_embedding(ch))
            raw_titles.append(format_chunk_title_with_section(ch) or None)

        cached_map = self._read_vecs_bulk(keys)
        results: list[list[float] | None] = [None] * len(chunks)
        missing_indices: list[int] = []
        missing_keys: list[str] = []
        missing_texts: list[str] = []
        missing_titles: list[str | None] = []
        pending_dup: dict[str, list[int]] = defaultdict(list)

        for idx, (key, txt, title) in enumerate(zip(keys, raw_texts, raw_titles, strict=True)):
            cached = cached_map.get(key)
            if cached is not None:
                results[idx] = cached
                self.hits += 1
            elif key in pending_dup:
                self.hits += 1
                pending_dup[key].append(idx)
            else:
                self.misses += 1
                pending_dup[key] = [idx]
                missing_indices.append(idx)
                missing_keys.append(key)
                missing_texts.append(txt)
                missing_titles.append(title)

        accepts_doc_titles = "doc_titles" in inspect.signature(embed_fn).parameters
        step = max(1, batch_size)
        new_entries: list[tuple[str, Sequence[float]]] = []
        for start in range(0, len(missing_texts), step):
            end = start + step
            batch_texts = missing_texts[start:end]
            if accepts_doc_titles:
                batch_vecs = embed_fn(batch_texts, doc_titles=missing_titles[start:end])
            else:
                batch_vecs = embed_fn(batch_texts)
            for offset, vec in enumerate(batch_vecs):
                pos = start + offset
                key = missing_keys[pos]
                vec_list = list(vec)
                new_entries.append((key, vec_list))
                for orig_idx in pending_dup[key]:
                    results[orig_idx] = list(vec_list)

        if new_entries:
            self._write_vecs_bulk(new_entries)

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
    checkpoint_cache: DiskEmbeddingCache | None = None,
    checkpoint_key: str | None = None,
    checkpoint_interval_docs: int = CHECKPOINT_INTERVAL_DOCS,
    defer_lexical_stats: bool = False,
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
    seen_docs: set[str] = set()
    next_ckpt = checkpoint_interval_docs
    t0 = time.perf_counter()

    for start in range(0, len(chunk_list), step):
        batch = chunk_list[start : start + step]
        with mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            total_inserted += pg_repo.upsert_doc_chunks_copy_batch(
                conn, batch, defer_lexical_stats=defer_lexical_stats
            )
        for ch in batch:
            seen_docs.add(ch.doc_id)
        if checkpoint_cache is not None and checkpoint_key and len(seen_docs) >= next_ckpt:
            checkpoint_cache.save_ingest_checkpoint(
                checkpoint_key,
                docs_done=len(seen_docs),
                chunks_done=total_inserted,
                last_doc_id=batch[-1].doc_id,
            )
            next_ckpt += checkpoint_interval_docs
            _ = time.perf_counter() - t0

    if checkpoint_cache is not None and checkpoint_key and chunk_list:
        checkpoint_cache.save_ingest_checkpoint(
            checkpoint_key,
            docs_done=len(seen_docs),
            chunks_done=total_inserted,
            last_doc_id=chunk_list[-1].doc_id,
        )
    return total_inserted
