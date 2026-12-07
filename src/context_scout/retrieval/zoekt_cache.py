"""Thread-safe LRU cache for in-process LocalTrigramZoektIndex instances."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from uuid import UUID

from context_scout.db.schema import CodeFileRecord
from context_scout.retrieval.zoekt.local_trigram_index import LocalTrigramZoektIndex

_DEFAULT_ZOEKT_CACHE_MAXSIZE = 16
_CACHE_LOCK = threading.RLock()

_FingerprintEntry = tuple[
    UUID,
    str,
    str,
    str,
    str,
    tuple[str, ...],
    str,
    float,
    bool,
    bool,
]
_CacheKey = tuple[UUID, str, frozenset[_FingerprintEntry]]
_ZOEKT_LRU_CACHE: OrderedDict[_CacheKey, LocalTrigramZoektIndex] = OrderedDict()


def _content_fingerprint(file_rec: CodeFileRecord) -> str:
    sha = (file_rec.git_blob_sha or "").strip()
    if sha:
        return f"sha:{sha}"
    digest = hashlib.blake2b(
        file_rec.raw_content.encode("utf-8", errors="surrogatepass"),
        digest_size=16,
    ).hexdigest()
    return f"blake2b:{digest}"


def build_zoekt_cache_key(
    tenant_id: UUID,
    domain_id: str,
    visible_files: Sequence[CodeFileRecord],
) -> _CacheKey:
    """Builds an ACL- and content-safe cache key across visible code files."""
    entries = frozenset(
        (
            f_rec.tenant_id,
            f_rec.domain_id,
            f_rec.repo_name,
            f_rec.file_path,
            _content_fingerprint(f_rec),
            tuple(sorted(s.strip() for s in f_rec.allowed_scopes if s and s.strip())),
            f_rec.language,
            float(f_rec.ranking_weight),
            bool(f_rec.is_generated),
            bool(f_rec.is_vendored),
        )
        for f_rec in visible_files
    )
    return (tenant_id, domain_id, entries)


def get_or_build_zoekt_index(
    tenant_id: UUID,
    domain_id: str,
    visible_files: Sequence[CodeFileRecord],
    *,
    maxsize: int = _DEFAULT_ZOEKT_CACHE_MAXSIZE,
) -> LocalTrigramZoektIndex:
    """Returns a cached LocalTrigramZoektIndex or indexes visible_files on cache miss."""
    key = build_zoekt_cache_key(tenant_id, domain_id, visible_files)
    with _CACHE_LOCK:
        cached = _ZOEKT_LRU_CACHE.get(key)
        if cached is not None:
            _ZOEKT_LRU_CACHE.move_to_end(key)
            return cached

    index = LocalTrigramZoektIndex()
    for f_rec in visible_files:
        index.index_file(
            tenant_id=f_rec.tenant_id,
            domain_id=f_rec.domain_id,
            repo_name=f_rec.repo_name,
            file_path=f_rec.file_path,
            content=f_rec.raw_content,
            allowed_scopes=f_rec.allowed_scopes,
            language=f_rec.language,
            ranking_weight=f_rec.ranking_weight,
            is_generated=f_rec.is_generated,
            is_vendored=f_rec.is_vendored,
            checksum=f_rec.git_blob_sha,
        )

    bounded_max = max(1, int(maxsize))
    with _CACHE_LOCK:
        existing = _ZOEKT_LRU_CACHE.get(key)
        if existing is not None:
            _ZOEKT_LRU_CACHE.move_to_end(key)
            return existing
        _ZOEKT_LRU_CACHE[key] = index
        while len(_ZOEKT_LRU_CACHE) > bounded_max:
            _ZOEKT_LRU_CACHE.popitem(last=False)
    return index


def clear_zoekt_index_cache() -> None:
    """Clears all cached LocalTrigramZoektIndex instances."""
    with _CACHE_LOCK:
        _ZOEKT_LRU_CACHE.clear()
