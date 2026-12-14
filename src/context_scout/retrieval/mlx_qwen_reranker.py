"""Native 4-Bit MLX Qwen3-Reranker causal logit scorer & 2-stage cascade (ECS-301)."""

from __future__ import annotations

import importlib.util
import json
import math
import platform
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, cast

from context_scout.agents.mlx_process_cache import get_helper_mlx_cache
from context_scout.config import ModelGovernancePolicy
from context_scout.retrieval import rerank_utils as ru
from context_scout.retrieval import reranker as rr
from context_scout.retrieval import stage1_rerank_config as _s1

_encode_no_special, _resolve_token_id, _score_tuples_via = (
    _s1.encode_no_special,
    _s1.resolve_token_id,
    _s1.score_tuples_via,
)

DEFAULT_MLX_QWEN3_RERANKER_MODEL: Final[str] = "mlx-community/Qwen3-Reranker-0.6B-4bit"
DEFAULT_STAGE2_TOP_N: Final[int] = 36
DEFAULT_STAGE2_MAX_LENGTH: Final[int] = 1024
DEFAULT_STAGE2_BLEND_WEIGHT: Final[float] = 0.65
DEFAULT_LOCKED_WINNER_STAGE2_MODEL: Final[str | None] = None
_CACHE_CAP: Final[int] = 256 * 1024 * 1024


def is_apple_silicon_mlx_available() -> bool:
    """Returns True on Apple Silicon macOS when mlx and mlx_lm are importable."""
    ok_plat = platform.system() == "Darwin" and platform.machine() == "arm64"
    return ok_plat and all(importlib.util.find_spec(m) is not None for m in ("mlx", "mlx_lm"))


class _BaseRerankMixin:
    def score_pair_tuples(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        raise NotImplementedError

    def score_pairs(self, query: str, documents: Sequence[str]) -> list[float]:
        return self.score_pair_tuples([(query, str(d)) for d in documents])

    def rerank(
        self,
        query: str,
        candidates: Sequence[rr.RerankCandidate],
        *,
        top_k: int | None = None,
        glossary: rr.DomainGlossary | None = None,
    ) -> list[rr.RerankResult]:
        if not candidates:
            return []
        docs = [f"{c.title}\n{c.text}".strip() if c.title else c.text for c in candidates]
        sc = self.score_pairs(
            glossary.expand_query(query).expanded_query if glossary else query, docs
        )
        if (loc := getattr(self, "_stage1_local", None)) is not None:
            s1 = getattr(loc, "last_s1", None) or ()
            loc.last_stage1_scores = (
                {c.candidate_id: float(v) for c, v in zip(candidates, s1, strict=True)}
                if len(s1) == len(candidates)
                else {}
            )
        return rr._finalize_rerank_results(query, candidates, sc, top_k=top_k, glossary=glossary)


class MLXQwen3CausalRerankerProvider(_BaseRerankMixin):
    """4-bit Apple Silicon MLX Qwen3-Reranker scoring P('yes') vs P('no') in one forward pass."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MLX_QWEN3_RERANKER_MODEL,
        max_length: int = DEFAULT_STAGE2_MAX_LENGTH,
        batch_size: int = 8,
        instruction: str | None = None,
        local_weights_dir: str | Path | None = None,
    ) -> None:
        self._spec = rr.resolve_reranker_model_spec(model_id)
        if self._spec.family != "Qwen3-Reranker":
            raise ValueError(f"Expected Qwen3-Reranker model, got {model_id!r}.")
        self._model_id = model_id.strip()
        self._max_length = ru.resolve_reranker_max_length(self._spec.max_length, max_length)
        self._batch_size = max(1, min(int(batch_size), 32))
        self._instruction = (
            instruction or self._spec.default_instruction or rr.DEFAULT_QWEN3_RERANKER_INSTRUCTION
        ).strip()
        self._local_weights_dir = Path(local_weights_dir) if local_weights_dir else None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider_name(self) -> str:
        return "mlx"

    def _get_model(self) -> tuple[Any, Any]:
        if self._local_weights_dir is None:
            return get_helper_mlx_cache().get_or_load(self._model_id)
        wdir = self._local_weights_dir
        if not wdir.is_dir():
            raise FileNotFoundError(f"Local MLX reranker weights dir not found: {wdir}")
        cfg_p = wdir / "config.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        files = [p.name for p in wdir.iterdir() if p.is_file()]
        ModelGovernancePolicy.default().validate_weights_safety(
            files, trust_remote_code=False, config_payload=cfg
        )
        return get_helper_mlx_cache().get_or_load(str(wdir.resolve()))

    def _encode_pair(self, tok: Any, q: str, doc: str, cache: dict[str, list[int]]) -> list[int]:
        if q not in cache:
            qp, _ = ru.format_reranker_pair(q, "", is_qwen3=True, instruction=self._instruction)
            cache[q] = _encode_no_special(tok, f"{qp}\n<Document>: ")
        s_ids = cache.setdefault(
            "__suffix__", _encode_no_special(tok, f"<|im_end|>\n{ru.QWEN3_ASSISTANT_THINK_SUFFIX}")
        )
        eff_p = cache[q][: max(1, self._max_length - len(s_ids))]
        budget = max(0, self._max_length - len(eff_p) - len(s_ids))
        return [*eff_p, *_encode_no_special(tok, doc)[:budget], *s_ids]

    def score_pair_tuples(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        items = [(str(q), str(d)) for q, d in pairs]
        if not items:
            return []
        import mlx.core as mx

        with ru.GPUMutualExclusionLock(timeout_seconds=120.0, poll_interval=0.01):
            model, tok = self._get_model()
            yes_id, no_id = _resolve_token_id(tok, "yes"), _resolve_token_id(tok, "no")
            raw_pad = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)
            pad_id = int(raw_pad) if isinstance(raw_pad, int) and raw_pad >= 0 else 0
            p_cache: dict[str, list[int]] = {}
            encoded = sorted(
                ((i, self._encode_pair(tok, q, d, p_cache)) for i, (q, d) in enumerate(items)),
                key=lambda e: len(e[1]),
            )
            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(_CACHE_CAP)
            out_scores = [0.0] * len(items)
            for start in range(0, len(encoded), self._batch_size):
                batch = encoded[start : start + self._batch_size]
                max_len = min(self._max_length, ((max(len(s) for _, s in batch) + 63) // 64) * 64)
                padded = [seq + [pad_id] * (max_len - len(seq)) for _, seq in batch]
                inp = mx.array(padded, dtype=mx.int32)
                b_idx = mx.arange(len(batch), dtype=mx.int32)
                last_pos = mx.array([len(s) - 1 for _, s in batch], dtype=mx.int32)
                if hasattr(model, "model") and hasattr(model, "args"):
                    last_h = model.model(inp)[b_idx, last_pos, :]
                    last_l = (
                        model.model.embed_tokens.as_linear(last_h)
                        if getattr(model.args, "tie_word_embeddings", False)
                        else model.lm_head(last_h)
                    )
                else:
                    last_l = model(inp)[b_idx, last_pos, :]
                pair_l = mx.stack([last_l[:, no_id], last_l[:, yes_id]], axis=-1).astype(mx.float32)
                probs = mx.exp((pair_l - mx.logsumexp(pair_l, axis=-1, keepdims=True))[:, 1])
                mx.eval(probs)
                prob_list = cast(list[float], probs.tolist())
                for (orig_idx, _), raw_p in zip(batch, prob_list, strict=True):
                    p_val = float(raw_p)
                    if not math.isfinite(p_val):
                        raise ValueError(f"Non-finite MLX Qwen3-Reranker probability: {raw_p!r}")
                    out_scores[orig_idx] = round(max(0.0, min(1.0, p_val)), 6)
            if getattr(mx, "get_cache_memory", lambda: 0)() > _CACHE_CAP:
                getattr(mx, "clear_cache", lambda: None)()
            return out_scores


class TwoStageCascadeRerankerProvider(_BaseRerankMixin):
    """2-stage reranker: Stage-1 CrossEncoder (1024 tok) -> Stage-2 MLX Qwen3 (top-36, 1024 tok)."""

    def __init__(
        self,
        *,
        stage1: rr.RerankerProviderSPI,
        stage2: rr.RerankerProviderSPI,
        stage2_top_n: int = DEFAULT_STAGE2_TOP_N,
        stage2_weight: float = DEFAULT_STAGE2_BLEND_WEIGHT,
    ) -> None:
        self.stage1, self.stage2 = stage1, stage2
        self.stage2_top_n = max(1, int(stage2_top_n))
        self.stage2_weight = max(0.0, min(1.0, float(stage2_weight)))
        self._stage1_local = threading.local()

    def get_last_stage1_scores(self) -> dict[str, float] | None:
        """Returns thread-local {candidate_id: stage1_score} from the most recent rerank() call."""
        raw = getattr(self._stage1_local, "last_stage1_scores", None)
        return dict(raw) if isinstance(raw, dict) else None

    @property
    def model_id(self) -> str:
        return f"{self.stage1.model_id}+{self.stage2.model_id}"

    @property
    def provider_name(self) -> str:
        return "mlx-cascade"

    def _merge_group(
        self, g_idx: Sequence[int], s1: Sequence[float], s2: dict[int, float]
    ) -> dict[int, float]:
        w2, w1 = self.stage2_weight, 1.0 - self.stage2_weight
        top_g = sorted(g_idx, key=lambda i: (-s1[i], i))[: self.stage2_top_n]
        top_set = set(top_g)
        out = {i: round(max(0.0, min(1.0, w2 * s2[i] + w1 * float(s1[i]))), 6) for i in top_g}
        tail = [i for i in g_idx if i not in top_set]
        if tail and out:
            tail_cap = max(0.0, min(out.values()) - 1e-4)
            denom = max(max(float(s1[i]) for i in tail), 1e-6)
            for i in tail:
                out[i] = round(min(float(s1[i]), tail_cap * (float(s1[i]) / denom)), 6)
        return out

    def score_pair_tuples(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        items = [(str(q), str(d)) for q, d in pairs]
        if not items:
            self._stage1_local.last_s1 = []
            return []
        s1 = _score_tuples_via(self.stage1, items)
        self._stage1_local.last_s1 = list(s1)
        groups: dict[str, list[int]] = {}
        for idx, (q, _) in enumerate(items):
            groups.setdefault(q, []).append(idx)
        top_n = self.stage2_top_n
        sel = [i for g in groups.values() for i in sorted(g, key=lambda x: (-s1[x], x))[:top_n]]
        s2_by_idx = dict(
            zip(sel, _score_tuples_via(self.stage2, [items[i] for i in sel]), strict=True)
        )
        out = [0.0] * len(items)
        for g in groups.values():
            for idx, sc in self._merge_group(g, s1, s2_by_idx).items():
                out[idx] = sc
        return out
