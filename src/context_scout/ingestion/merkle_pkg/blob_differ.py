"""Git blob-SHA constants, bounded LRU caches, and Merkle tree diffing."""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
import stat
import subprocess
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _resolve_git_executable() -> str:
    """Resolves direct git binary once (bypasses macOS /usr/bin/git xcrun double-spawn)."""
    git_path = shutil.which("git") or "git"
    if sys.platform == "darwin" and git_path == "/usr/bin/git":
        try:
            proc = subprocess.run(
                ["xcrun", "-f", "git"],
                capture_output=True,
                text=True,
                check=False,
                timeout=2.0,
            )
            candidate = proc.stdout.strip()
            if proc.returncode == 0 and candidate and Path(candidate).is_file():
                return candidate
        except Exception as exc:
            logger.debug(
                "xcrun direct git resolution fallback (%s): %s",
                type(exc).__name__,
                exc,
            )
    return git_path


CODE_EXTENSIONS: Final[set[str]] = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".sql",
    ".yaml",
    ".yml",
    ".tf",
    ".go",
    ".rs",
    ".java",
}


def compute_git_blob_sha(raw_bytes: bytes) -> str:
    """Computes the exact 40-hex Git blob SHA-1 for arbitrary file bytes."""
    header = f"blob {len(raw_bytes)}\x00".encode("ascii")
    return hashlib.sha1(header + raw_bytes).hexdigest()


LANG_MAP: Final[dict[str, str]] = {
    ".py": "python",
    ".tsx": "tsx",
    ".ts": "typescript",
    ".jsx": "jsx",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".tf": "terraform",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
}

_K = TypeVar("_K")
_V = TypeVar("_V")

_SYMBOL_EMBEDDING_CACHE_MAX_ENTRIES: Final[int] = 16_384
_COMMIT_TREE_CACHE_MAX_ENTRIES: Final[int] = 128
_DIFF_TREE_CACHE_MAX_ENTRIES: Final[int] = 256
_WT_BLOB_CACHE_MAX_ENTRIES: Final[int] = 8_192


def _lru_get(cache: OrderedDict[_K, _V], key: _K) -> _V | None:
    """Returns cached value and promotes key to most-recently-used."""
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _lru_set(cache: OrderedDict[_K, _V], key: _K, value: _V, max_entries: int) -> None:
    """Inserts/updates key in bounded OrderedDict and evicts least-recently-used entries."""
    if max_entries <= 0:
        return
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > max_entries:
        cache.popitem(last=False)


_SYMBOL_EMBEDDING_CACHE: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

SKIP_BINARY_EXTENSIONS: Final[set[str]] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".bmp",
    ".pdf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".gguf",
    ".npz",
    ".npy",
    ".whl",
    ".tar",
    ".gz",
    ".zip",
    ".7z",
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
}

_COMMIT_TREE_CACHE: OrderedDict[tuple[str, str], dict[str, str]] = OrderedDict()
_DIFF_TREE_CACHE: OrderedDict[tuple[str, str, str, bool], MerkleBlobDiff] = OrderedDict()
_WT_BLOB_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()


@dataclass(frozen=True)
class MerkleBlobDiff:
    """Commit-to-commit tree diff partitioned by file operation (F08)."""

    added: dict[str, str]
    modified: dict[str, tuple[str, str]]
    deleted: dict[str, str]
    renamed: list[tuple[str, str, str, str]]


class MerkleSyncStats(BaseModel):
    """Statistics emitted by Merkle incremental synchronization."""

    total_files_scanned: int
    unchanged_files_skipped: int
    new_files_indexed: int
    modified_files_reindexed: int
    deleted_files_removed: int
    total_symbols_stored: int
    total_edges_stored: int
    duration_ms: float
    commit_sha: str
    cache_hit: bool


def _resolve_commit_sha(repo_dir: Path, ref: str = "HEAD") -> str:
    """Fast resolution of commit SHA from .git directory with subprocess fallback."""
    git_dir = repo_dir / ".git"
    if git_dir.is_dir():
        try:
            if ref == "HEAD":
                head_file = git_dir / "HEAD"
                if head_file.is_file():
                    content = head_file.read_text().strip()
                    if not content.startswith("ref:"):
                        is_hex = all(c in "0123456789abcdefABCDEF" for c in content)
                        if len(content) == 40 and is_hex:
                            return content
                    else:
                        ref_path = content.split(":", 1)[1].strip()
                        target_file = git_dir / ref_path
                        if target_file.is_file():
                            ref_sha = target_file.read_text().strip()
                            if len(ref_sha) == 40:
                                return ref_sha
                        packed = git_dir / "packed-refs"
                        if packed.is_file():
                            for line in packed.read_text().splitlines():
                                if line.endswith(" " + ref_path):
                                    cand = line.split()[0]
                                    if len(cand) == 40:
                                        return cand
        except Exception as exc:
            logger.debug(
                "Direct .git ref lookup failed for %s (%s): %s; falling back to git rev-parse",
                ref,
                type(exc).__name__,
                exc,
            )

    rev_cmd = subprocess.run(
        [_resolve_git_executable(), "--no-optional-locks", "-C", str(repo_dir), "rev-parse", ref],
        capture_output=True,
        text=True,
        check=True,
        close_fds=(os.name != "posix"),
    )
    return rev_cmd.stdout.strip()


class _MerkleTreeDifferMixin:
    """Git tree enumeration, working-tree dirty overlay hashing, and commit-to-commit diffing."""

    EMPTY_TREE_SHA: Final[str] = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    include_working_tree: bool

    @staticmethod
    def _is_indexable_text_path(file_path: str) -> bool:
        suffix = Path(file_path).suffix.lower()
        return suffix not in SKIP_BINARY_EXTENSIONS

    def get_git_tree(
        self,
        repo_dir: Path,
        ref: str = "HEAD",
        include_working_tree: bool | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Extracts current commit SHA and mapping of {file_path: blob_sha} via git ls-tree."""
        commit_sha = _resolve_commit_sha(repo_dir, ref)
        cache_key = (str(repo_dir.resolve()), commit_sha)
        cached_base = _lru_get(_COMMIT_TREE_CACHE, cache_key)
        if cached_base is not None:
            tree: dict[str, str] = dict(cached_base)
        else:
            ls_cmd = subprocess.run(
                [
                    _resolve_git_executable(),
                    "--no-optional-locks",
                    "-C",
                    str(repo_dir),
                    "ls-tree",
                    "-r",
                    ref,
                ],
                capture_output=True,
                text=True,
                check=True,
                close_fds=(os.name != "posix"),
            )

            tree = {}
            for line in ls_cmd.stdout.strip().splitlines():
                if not line:
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                meta, file_path = parts
                if not self._is_indexable_text_path(file_path):
                    continue
                meta_parts = meta.split()
                if len(meta_parts) >= 3:
                    blob_sha = meta_parts[2]
                    tree[file_path] = blob_sha
            _lru_set(
                _COMMIT_TREE_CACHE,
                cache_key,
                dict(tree),
                _COMMIT_TREE_CACHE_MAX_ENTRIES,
            )

        overlay_wt = (
            self.include_working_tree if include_working_tree is None else include_working_tree
        )
        if overlay_wt and ref == "HEAD":
            st_cmd = subprocess.run(
                [
                    _resolve_git_executable(),
                    "--no-optional-locks",
                    "-C",
                    str(repo_dir),
                    "status",
                    "--porcelain",
                    "-unormal",
                ],
                capture_output=True,
                text=True,
                check=False,
                close_fds=(os.name != "posix"),
            )
            if st_cmd.returncode == 0 and st_cmd.stdout.strip():
                dirty_mutations: list[str] = []
                for raw_ln in st_cmd.stdout.splitlines():
                    if len(raw_ln) < 4:
                        continue
                    xy = raw_ln[:2]
                    rel_part = raw_ln[3:].strip().strip('"')
                    if " -> " in rel_part:
                        old_rel, new_rel = rel_part.split(" -> ", 1)
                        old_rel = old_rel.strip().strip('"')
                        new_rel = new_rel.strip().strip('"')
                        tree.pop(old_rel, None)
                        dirty_mutations.append(f"D:{old_rel}")
                        rel_part = new_rel
                    if not self._is_indexable_text_path(rel_part):
                        continue
                    disk_f = repo_dir / rel_part
                    if "D" in xy:
                        if rel_part in tree:
                            tree.pop(rel_part, None)
                            dirty_mutations.append(f"D:{rel_part}")
                        continue
                    try:
                        st_res = disk_f.stat()
                    except OSError:
                        if rel_part in tree:
                            tree.pop(rel_part, None)
                            dirty_mutations.append(f"D:{rel_part}")
                        continue
                    if stat.S_ISREG(st_res.st_mode):
                        try:
                            wt_key = (str(disk_f), st_res.st_mtime_ns, st_res.st_size)
                            wt_blob = _lru_get(_WT_BLOB_CACHE, wt_key)
                            if wt_blob is None:
                                wt_blob = compute_git_blob_sha(disk_f.read_bytes())
                                _lru_set(
                                    _WT_BLOB_CACHE,
                                    wt_key,
                                    wt_blob,
                                    _WT_BLOB_CACHE_MAX_ENTRIES,
                                )
                            if tree.get(rel_part) != wt_blob:
                                tree[rel_part] = wt_blob
                                dirty_mutations.append(f"M:{rel_part}:{wt_blob}")
                        except Exception as exc:
                            logger.warning(
                                "Failed to hash working-tree file %s (%s): %s",
                                rel_part,
                                type(exc).__name__,
                                exc,
                            )
                if dirty_mutations:
                    wt_digest = hashlib.sha1(
                        "|".join(sorted(dirty_mutations)).encode("utf-8")
                    ).hexdigest()
                    commit_sha = f"{commit_sha[:32]}dddd{wt_digest[:4]}"

        return commit_sha, tree

    def diff_merkle_tree(
        self, current: dict[str, str], existing: dict[str, str]
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Partitions repository files into (unchanged, new, modified, deleted)."""
        unchanged = {p for p, s in current.items() if p in existing and existing[p] == s}
        new = set(current.keys()) - set(existing.keys())
        modified = {p for p, s in current.items() if p in existing and existing[p] != s}
        deleted = set(existing.keys()) - set(current.keys())
        return unchanged, new, modified, deleted

    def diff_commit_blobs(
        self,
        repo_dir: Path,
        before_sha: str,
        after_sha: str,
        *,
        detect_renames: bool = False,
        use_cache: bool = True,
    ) -> MerkleBlobDiff:
        """Diffs commit trees using git diff-tree -r --raw in <25ms (F08)."""
        effective_before = (
            self.EMPTY_TREE_SHA
            if not before_sha or before_sha == "0" * 40 or before_sha.strip() == ""
            else before_sha
        )
        is_immutable_sha = (
            len(effective_before) == 40
            and len(after_sha) == 40
            and all(c in "0123456789abcdefABCDEF" for c in effective_before)
            and all(c in "0123456789abcdefABCDEF" for c in after_sha)
        )
        diff_cache_key = (
            str(repo_dir.resolve()),
            effective_before,
            after_sha,
            detect_renames,
        )
        if use_cache and is_immutable_sha:
            cached_diff = _lru_get(_DIFF_TREE_CACHE, diff_cache_key)
            if cached_diff is not None:
                return cached_diff

        cmd = [
            _resolve_git_executable(),
            "--no-optional-locks",
            "-C",
            str(repo_dir),
            "diff-tree",
            "-r",
        ]
        if detect_renames:
            cmd.append("-M")
        cmd.extend(["--raw", effective_before, after_sha])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            close_fds=(os.name != "posix"),
        )

        added: dict[str, str] = {}
        modified: dict[str, tuple[str, str]] = {}
        deleted: dict[str, str] = {}
        renamed: list[tuple[str, str, str, str]] = []

        for line in proc.stdout.splitlines():
            if not line.startswith(":"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            meta = parts[0]
            file_path = parts[1]
            meta_tokens = meta[1:].split()
            if len(meta_tokens) < 5:
                continue
            old_blob = meta_tokens[2]
            new_blob = meta_tokens[3]
            status = meta_tokens[4]

            if not self._is_indexable_text_path(file_path):
                continue

            if status == "A":
                added[file_path] = new_blob
            elif status == "M":
                modified[file_path] = (old_blob, new_blob)
            elif status == "D":
                deleted[file_path] = old_blob
            elif status.startswith("R"):
                old_path = file_path
                new_path = parts[2] if len(parts) > 2 else file_path
                renamed.append((old_path, new_path, old_blob, new_blob))

        result = MerkleBlobDiff(added=added, modified=modified, deleted=deleted, renamed=renamed)
        if use_cache and is_immutable_sha:
            _lru_set(
                _DIFF_TREE_CACHE,
                diff_cache_key,
                result,
                _DIFF_TREE_CACHE_MAX_ENTRIES,
            )
        return result
