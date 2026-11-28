"""Git Blob-SHA Merkle incremental indexer with Tree-Sitter AST extraction and RLS persistence."""

from __future__ import annotations

from context_scout.ingestion.merkle_pkg.blob_differ import (
    _COMMIT_TREE_CACHE,
    _COMMIT_TREE_CACHE_MAX_ENTRIES,
    _DIFF_TREE_CACHE,
    _DIFF_TREE_CACHE_MAX_ENTRIES,
    _SYMBOL_EMBEDDING_CACHE,
    _SYMBOL_EMBEDDING_CACHE_MAX_ENTRIES,
    _WT_BLOB_CACHE,
    _WT_BLOB_CACHE_MAX_ENTRIES,
    CODE_EXTENSIONS,
    LANG_MAP,
    SKIP_BINARY_EXTENSIONS,
    MerkleBlobDiff,
    MerkleSyncStats,
    _lru_get,
    _lru_set,
    _resolve_commit_sha,
    _resolve_git_executable,
    compute_git_blob_sha,
)
from context_scout.ingestion.merkle_pkg.indexer import (
    _TRACKED_IN_MEMORY_REPOS,
    GitMerkleIndexer,
    sync_tracked_in_memory_repos,
)

__all__ = [
    "CODE_EXTENSIONS",
    "LANG_MAP",
    "SKIP_BINARY_EXTENSIONS",
    "_COMMIT_TREE_CACHE",
    "_COMMIT_TREE_CACHE_MAX_ENTRIES",
    "_DIFF_TREE_CACHE",
    "_DIFF_TREE_CACHE_MAX_ENTRIES",
    "_SYMBOL_EMBEDDING_CACHE",
    "_SYMBOL_EMBEDDING_CACHE_MAX_ENTRIES",
    "_TRACKED_IN_MEMORY_REPOS",
    "_WT_BLOB_CACHE",
    "_WT_BLOB_CACHE_MAX_ENTRIES",
    "GitMerkleIndexer",
    "MerkleBlobDiff",
    "MerkleSyncStats",
    "_lru_get",
    "_lru_set",
    "_resolve_commit_sha",
    "_resolve_git_executable",
    "compute_git_blob_sha",
    "sync_tracked_in_memory_repos",
]
