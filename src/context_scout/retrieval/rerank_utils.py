"""Shared GPU mutual-exclusion lock & reranker formatting/max-length utilities (ECS-279)."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

from context_scout.retrieval import stage1_rerank_config as _s1

DEFAULT_STAGE1_MAX_LENGTH = _s1.DEFAULT_STAGE1_MAX_LENGTH
build_cross_encoder_config_kwargs = _s1.build_cross_encoder_config_kwargs
build_cross_encoder_model_kwargs = _s1.build_cross_encoder_model_kwargs
resolve_stage1_reranker_config = _s1.resolve_stage1_reranker_config
logger = logging.getLogger(__name__)
DEFAULT_GPU_LOCK_PATH: Final[str] = "/tmp/context_scout_gpu.lock"
DEFAULT_RERANKER_MAX_LENGTH: Final[int] = 512
QWEN3_ASSISTANT_THINK_SUFFIX: Final[str] = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class GPUContentionError(RuntimeError):
    """Raised when the process mutual exclusion lock cannot be acquired within timeout (HW-01)."""


class GPUMutualExclusionLock:
    """Process-level mutual exclusion lock for Apple Silicon Unified Memory GPU (HW-01)."""

    def __init__(
        self,
        lock_path: Path | str = DEFAULT_GPU_LOCK_PATH,
        timeout_seconds: float = 30.0,
        poll_interval: float = 0.2,
        non_blocking: bool = False,
    ) -> None:
        self.lock_path, self.timeout_seconds = Path(lock_path), timeout_seconds
        self.poll_interval, self.non_blocking = poll_interval, non_blocking
        self._fd: int | None = None
        self._is_locked: bool = False

    def acquire(self, non_blocking: bool | None = None) -> None:
        eff_non_blocking = self.non_blocking if non_blocking is None else non_blocking
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o666)
        if eff_non_blocking:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError):
                os.close(fd)
                raise GPUContentionError(
                    f"HW-01 GPU lock contention: non-blocking acquisition failed for "
                    f"{self.lock_path}. Another QLoRA training or local inference is active."
                ) from None
            self._fd, self._is_locked = fd, True
            logger.debug("Acquired non-blocking GPU mutual exclusion lock at %s", self.lock_path)
            return

        start_time = time.monotonic()
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd, self._is_locked = fd, True
                logger.debug("Acquired GPU mutual exclusion lock at %s", self.lock_path)
                return
            except (BlockingIOError, OSError):
                if time.monotonic() - start_time >= self.timeout_seconds:
                    os.close(fd)
                    raise GPUContentionError(
                        f"HW-01 GPU lock contention: could not acquire {self.lock_path} "
                        f"within {self.timeout_seconds:.1f}s. "
                        "Another QLoRA training or local inference process is active."
                    ) from None
                time.sleep(self.poll_interval)

    def release(self) -> None:
        if self._fd is not None and self._is_locked:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd, self._is_locked = None, False
            logger.debug("Released GPU mutual exclusion lock at %s", self.lock_path)

    def is_locked(self) -> bool:
        return self._is_locked

    def __enter__(self) -> GPUMutualExclusionLock:
        self.acquire()
        return self

    def __exit__(self, *_a: Any) -> None:
        self.release()


def is_gpu_device_name(device: object) -> bool:
    """Returns True when device string represents an MPS or CUDA hardware accelerator."""
    return str(device or "").strip().lower().startswith(("mps", "cuda"))


@contextlib.contextmanager
def gpu_lock_for_device(
    device: object, *, timeout_seconds: float = 120.0, poll_interval: float = 0.01
) -> Iterator[None]:
    """Acquires GPUMutualExclusionLock only on GPU devices; no-op on CPU or mocks."""
    if not is_gpu_device_name(device):
        yield
        return
    with GPUMutualExclusionLock(timeout_seconds=timeout_seconds, poll_interval=poll_interval):
        yield


def resolve_reranker_max_length(
    spec_max_length: int, requested_max_length: int | None = None
) -> int:
    """Resolves CrossEncoder max_length (default 512, overridable via arg or env)."""
    raw = requested_max_length
    if raw is None:
        env_v = os.environ.get("SCOUT_RERANKER_MAX_LENGTH", "").strip()
        raw = int(env_v) if env_v.isdigit() else None
    eff = DEFAULT_RERANKER_MAX_LENGTH if raw is None else int(raw)
    return max(64, min(eff, int(spec_max_length)))


def format_reranker_pair(
    query: str, document: str, *, is_qwen3: bool, instruction: str | None = None
) -> tuple[str, str]:
    """Formats (query, doc) pair, adding Qwen3-Reranker chat & assistant-think suffix."""
    if not is_qwen3:
        return query, document
    inst = (instruction or "").strip()
    q_part = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        f"<|im_end|>\n<|im_start|>user\n<Instruct>: {inst}\n<Query>: {query}"
    )
    return q_part, f"<Document>: {document}<|im_end|>\n{QWEN3_ASSISTANT_THINK_SUFFIX}"
