"""Equal-weight logit rerank cascade (P3.5 B1_deep_logit) with zero duplicate calls."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Final

import httpx

from context_scout.whole_doc.contracts import CandidateRef, RerankBackend

DEFAULT_LOGIT_EPS: Final[float] = 1e-6
Q06_4BIT_OLS_SLOPE: Final[float] = 0.934011
Q06_4BIT_OLS_INTERCEPT: Final[float] = -0.505369


def logit(p: float, eps: float = DEFAULT_LOGIT_EPS) -> float:
    """Computes clipped log-odds logit(p) = log(clip(p, eps, 1-eps) / (1 - clip(p, eps, 1-eps)))."""
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def sigmoid(x: float) -> float:
    """Numerically stable logistic inverse of logit."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def calibrate_q06_bf16_to_4bit_prob(
    prob_bf16: float,
    *,
    slope: float = Q06_4BIT_OLS_SLOPE,
    intercept: float = Q06_4BIT_OLS_INTERCEPT,
    eps: float = DEFAULT_LOGIT_EPS,
) -> float:
    """Maps L4 bf16 Qwen3-Reranker-0.6B probability onto the MLX 4-bit logit scale."""
    return sigmoid(slope * logit(prob_bf16, eps=eps) + intercept)


def rank_logit_cascade(
    pool: Mapping[str, Sequence[str]],
    score_maps: Sequence[Mapping[str, Mapping[str, float]]],
    *,
    top_k: int = 250,
    max_out: int = 250,
    eps: float = DEFAULT_LOGIT_EPS,
    preserve_tail_after_k: int | None = None,
    prior_logits: Mapping[str, Mapping[str, float]] | None = None,
    prior_weight: float = 0.0,
) -> dict[str, list[str]]:
    """Equal-weight logit cascade tiered strictly by model coverage descending.

    Tie-break uses base_docs position (`idx_map[did]`), preserving upstream stage order
    and preventing unscored tail docs from sorting alphabetically by doc_id.
    When `preserve_tail_after_k` is set, keeps the reranked top-K head and fills the
    remaining tail strictly in upstream `base_docs` (RRF) order so low-precision stage-1
    scores cannot demote high-RRF recall-tail documents out of top-100.
    """
    n_models = len(score_maps)
    eff_prior_w = max(0.0, float(prior_weight))
    out: dict[str, list[str]] = {}
    for qid, base_docs in pool.items():
        dedup_head: list[str] = []
        seen_head: set[str] = set()
        for d in base_docs:
            ds = str(d)
            if ds not in seen_head:
                dedup_head.append(ds)
                seen_head.add(ds)
            if len(dedup_head) >= top_k:
                break
        idx_map = {d: i for i, d in enumerate(dedup_head)}
        q_priors = prior_logits.get(qid, {}) if prior_logits is not None else {}

        def _key(
            did: str,
            q: str = qid,
            im: dict[str, int] = idx_map,
            qp: Mapping[str, float] = q_priors,
        ) -> tuple[int, float, int]:
            vals = [m[q][did] for m in score_maps if did in m.get(q, {})]
            if not vals:
                return (n_models + 1, 0.0, im[did])
            mean_l = sum(logit(v, eps=eps) for v in vals) / len(vals)
            if eff_prior_w > 0.0 and did in qp:
                mean_l = mean_l + eff_prior_w * float(qp[did])
            return (n_models - len(vals), -mean_l, im[did])

        ranked_head = sorted(dedup_head, key=_key)
        if preserve_tail_after_k is not None and preserve_tail_after_k >= 0:
            keep = ranked_head[:preserve_tail_after_k]
            keep_set = set(keep)
            tail = [str(d) for d in dict.fromkeys(str(x) for x in base_docs) if d not in keep_set]
            out[qid] = (keep + tail)[:max_out]
            continue
        seen = set(ranked_head)
        tail = [str(d) for d in base_docs if str(d) not in seen]
        out[qid] = (ranked_head + tail)[:max_out]
    return out


class OpenAICompatibleRerankBackend:
    """HTTP client for vLLM/SGLang/TEI rerank endpoints; fails closed on any error."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must be non-empty")
        self._base_url = cleaned_url
        self._model_id = model_id.strip()
        self._api_key = api_key
        self._timeout_s = max(1.0, float(timeout_s))

    @property
    def model_id(self) -> str:
        return self._model_id

    def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
        if not docs:
            return {}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self._model_id,
            "query": query,
            "documents": [text for _did, text in docs],
        }
        resp = httpx.post(
            f"{self._base_url}/v1/rerank",
            json=payload,
            headers=headers,
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results")
        if not isinstance(results, list):
            raise RuntimeError(f"Malformed rerank response from {self._model_id}")
        out: dict[str, float] = {}
        for item in results:
            idx = int(item["index"])
            if 0 <= idx < len(docs):
                score = float(item["relevance_score"])
                if not math.isfinite(score):
                    raise RuntimeError(f"Non-finite rerank score from {self._model_id}")
                out[docs[idx][0]] = min(max(score, 0.0), 1.0)
        return out


class MLXQwenRerankBackend:
    """Thin adapter around MLXQwen3CausalRerankerProvider for Apple Silicon mlx-lm parity."""

    def __init__(self, *, model_id: str, max_length: int = 8192, batch_size: int = 4) -> None:
        from context_scout.retrieval.mlx_qwen_reranker import MLXQwen3CausalRerankerProvider

        self._model_id = model_id.strip()
        self._provider = MLXQwen3CausalRerankerProvider(
            model_id=self._model_id,
            max_length=max_length,
            batch_size=batch_size,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    def score_pairs(self, query: str, docs: list[tuple[str, str]]) -> dict[str, float]:
        if not docs:
            return {}
        scores = self._provider.score_pairs(query, [text for _did, text in docs])
        if len(scores) != len(docs):
            raise RuntimeError(
                f"Expected {len(docs)} scores from {self._model_id}, got {len(scores)}"
            )
        return {
            did: min(max(float(sc), 0.0), 1.0) for (did, _txt), sc in zip(docs, scores, strict=True)
        }


class LogitCascadeReranker:
    """Runs the 3-stage B1_deep_logit cascade with thread-safe bounded LRU memoization."""

    def __init__(
        self,
        *,
        stage1_scorers: Sequence[RerankBackend],
        stage2_scorer: RerankBackend | None = None,
        stage3_scorer: RerankBackend | None = None,
        stage1_top_k: int = 250,
        stage2_top_k: int = 40,
        stage3_top_k: int = 25,
        eps: float = DEFAULT_LOGIT_EPS,
        preserve_tail_after_k: int | None = 25,
        max_cache_size: int = 16_384,
        rrf_prior_weight: float = 0.0,
    ) -> None:
        if not stage1_scorers:
            raise ValueError("At least one stage-1 scorer is required")
        if not math.isfinite(rrf_prior_weight) or rrf_prior_weight < 0.0:
            raise ValueError("rrf_prior_weight must be a finite non-negative float")
        self._stage1 = list(stage1_scorers)
        self._stage2 = stage2_scorer
        self._stage3 = stage3_scorer
        self._s1_k = max(1, int(stage1_top_k))
        self._s2_k = max(1, int(stage2_top_k))
        self._s3_k = max(1, int(stage3_top_k))
        self._eps = eps
        self._preserve_tail_after_k = preserve_tail_after_k
        self._max_cache_size = max(1, int(max_cache_size))
        self._rrf_prior_weight = float(rrf_prior_weight)
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, str], float] = OrderedDict()

    def _score_cached(
        self,
        scorer: RerankBackend,
        query: str,
        doc_ids: Sequence[str],
        doc_texts: Mapping[str, str],
    ) -> dict[str, float]:
        q_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        result: dict[str, float] = {}
        missing: list[tuple[str, str]] = []
        seen: set[str] = set()
        with self._cache_lock:
            for did in doc_ids:
                if did in seen:
                    continue
                seen.add(did)
                ckey = (scorer.model_id, q_hash, did)
                if ckey in self._cache:
                    self._cache.move_to_end(ckey)
                    result[did] = self._cache[ckey]
                elif did in doc_texts:
                    missing.append((did, doc_texts[did]))
        if missing:
            fresh = scorer.score_pairs(query, missing)
            with self._cache_lock:
                for did, _txt in missing:
                    if did not in fresh:
                        continue
                    val = float(fresh[did])
                    ckey = (scorer.model_id, q_hash, did)
                    self._cache[ckey] = val
                    self._cache.move_to_end(ckey)
                    while len(self._cache) > self._max_cache_size:
                        self._cache.popitem(last=False)
                    result[did] = val
        return result

    def rerank(
        self,
        query: str,
        pool_doc_ids: Sequence[str],
        doc_texts: Mapping[str, str],
        *,
        doc_sources: Mapping[str, str] | None = None,
        prior_scores: Mapping[str, float] | None = None,
    ) -> list[CandidateRef]:
        if not pool_doc_ids:
            return []
        dedup_pool: list[str] = []
        seen_pool: set[str] = set()
        for d in pool_doc_ids:
            ds = str(d)
            if ds not in seen_pool:
                dedup_pool.append(ds)
                seen_pool.add(ds)
            if len(dedup_pool) >= self._s1_k:
                break

        prior_logit_map: dict[str, float] = {}
        if self._rrf_prior_weight > 0.0:
            n_pool = len(dedup_pool)
            for idx, did in enumerate(dedup_pool):
                p_prior = (
                    float(prior_scores[did])
                    if (prior_scores is not None and did in prior_scores)
                    else ((n_pool - idx) / (n_pool + 1.0))
                )
                prior_logit_map[did] = logit(p_prior, eps=self._eps)
        prior_arg = {"q": prior_logit_map} if prior_logit_map else None

        s1_maps = [self._score_cached(sc, query, dedup_pool, doc_texts) for sc in self._stage1]
        active_maps: list[dict[str, float]] = list(s1_maps)
        ordered = rank_logit_cascade(
            {"q": dedup_pool},
            [{"q": m} for m in active_maps],
            top_k=len(dedup_pool),
            max_out=len(dedup_pool),
            eps=self._eps,
            prior_logits=prior_arg,
            prior_weight=self._rrf_prior_weight,
        )["q"]

        s2_map: dict[str, float] = {}
        if self._stage2 is not None:
            s2_map = self._score_cached(self._stage2, query, ordered[: self._s2_k], doc_texts)
            active_maps.append(s2_map)
            ordered = rank_logit_cascade(
                {"q": ordered},
                [{"q": m} for m in active_maps],
                top_k=len(ordered),
                max_out=len(ordered),
                eps=self._eps,
                prior_logits=prior_arg,
                prior_weight=self._rrf_prior_weight,
            )["q"]

        s3_map: dict[str, float] = {}
        if self._stage3 is not None:
            s3_map = self._score_cached(self._stage3, query, ordered[: self._s3_k], doc_texts)
            active_maps.append(s3_map)
            ordered = rank_logit_cascade(
                {"q": ordered},
                [{"q": m} for m in active_maps],
                top_k=len(ordered),
                max_out=len(ordered),
                eps=self._eps,
                prior_logits=prior_arg,
                prior_weight=self._rrf_prior_weight,
            )["q"]

        if self._preserve_tail_after_k is not None and self._preserve_tail_after_k >= 0:
            keep = ordered[: self._preserve_tail_after_k]
            keep_set = set(keep)
            ordered = keep + [d for d in dedup_pool if d not in keep_set]

        s06_map = s1_maps[0] if len(s1_maps) >= 1 else {}
        sbge_map = s1_maps[1] if len(s1_maps) >= 2 else {}
        out: list[CandidateRef] = []
        for rank, did in enumerate(ordered, start=1):
            vals = [m[did] for m in active_maps if did in m]
            if vals:
                l_val = sum(logit(v, eps=self._eps) for v in vals) / len(vals)
                if self._rrf_prior_weight > 0.0 and did in prior_logit_map:
                    l_val += self._rrf_prior_weight * prior_logit_map[did]
                mean_l: float | None = l_val
            else:
                mean_l = None
            out.append(
                CandidateRef(
                    doc_id=did,
                    rank=rank,
                    source_type=doc_sources.get(did, "") if doc_sources else "",
                    model_coverage=len(vals),
                    logit_score=round(mean_l, 6) if mean_l is not None else None,
                    score_06b=s06_map.get(did),
                    score_bge=sbge_map.get(did),
                    score_4b=s2_map.get(did),
                    score_8b=s3_map.get(did),
                )
            )
        return out
