"""Length-sorted Layer B micro-batch runner, nonce determinism, and checkpoint validation."""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

from context_scout.agents.workflow_pkg.mlx_batch_inference import (
    BatchHookState,
    BatchSynthesisItem,
    _SynthesisPromptCaptured,
    batch_hook_context,
)
from context_scout.agents.workflow_pkg.mlx_synthesis_telemetry import (
    get_mlx_synthesis_telemetry,
    reset_mlx_synthesis_telemetry,
    set_mlx_synthesis_telemetry,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    CachedLayerAEntry,
    build_layer_b_telemetry_fields,
    extract_layer_b_pack_result,
    normalize_lora_adapter_path,
    resolve_multi_doc_mode,
    resolve_prompt_fed_doc_ids,
    resolve_retriever_doc_scores,
    run_bench_workflow_query,
    score_fact_grounding,
)
from context_scout.schemas.contracts import PrincipalContext

logger = logging.getLogger(__name__)
_NONCE_PATCH_TARGET = (
    "context_scout.agents.workflow_pkg.doc_brief_synthesizer.generate_untrusted_nonce"
)


@dataclass(frozen=True)
class MicrobatchQuerySpec:
    """Normalized query item passed to run_bench_workflow_microbatch."""

    query_id: str
    prompt: str
    cached_entry: CachedLayerAEntry | None
    payload: Any = None


def compute_layer_b_config_fingerprint(
    *,
    model_id: str,
    lora_path: str,
    scale: str,
    layer_a_cache_tag: str | None,
) -> str:
    """Computes short SHA-256 config fingerprint guarding Layer B JSONL resume safety."""
    norm_lora, lora_enabled = normalize_lora_adapter_path(lora_path)
    schema_version = "lora_legacy_v1" if lora_enabled else "wire_v2"
    payload = json.dumps(
        {
            "schema_version": schema_version,
            "model_id": str(model_id or "").strip(),
            "lora_path": norm_lora,
            "scale": str(scale or "").strip(),
            "layer_a_cache_tag": layer_a_cache_tag or "",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_and_validate_layer_b_checkpoint(
    checkpoint_path: Path,
    *,
    expected_fingerprint: str,
    lora_enabled: bool,
) -> list[dict[str, Any]]:
    """Loads existing JSONL checkpoint rows and fails closed on config fingerprint mismatch."""
    if not checkpoint_path.is_file():
        return []
    rows = [
        json.loads(line)
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        row_fp = row.get("config_fingerprint")
        if row_fp is not None:
            if str(row_fp) != expected_fingerprint:
                raise ValueError(
                    f"Checkpoint {checkpoint_path.name} has incompatible config_fingerprint "
                    f"{row_fp!r} (expected {expected_fingerprint!r}); pass a fresh --run-tag."
                )
        elif not lora_enabled:
            raise ValueError(
                f"Checkpoint {checkpoint_path.name} has rows without config_fingerprint "
                "under wire_v2; pass a fresh --run-tag."
            )
    return rows


def build_erb_layer_b_row(
    *,
    question: Any,
    res: Any,
    cached_entry: CachedLayerAEntry | None,
    local_client: Any,
    config_fingerprint: str,
) -> dict[str, Any]:
    """Scores and formats one EnterpriseRAG-Bench Layer B result row with telemetry."""
    telem_fields = build_layer_b_telemetry_fields(
        cached_entry=cached_entry,
        fallback_model_id=getattr(local_client, "model_id", None),
        config_fingerprint=config_fingerprint,
    )
    doc_scores = resolve_retriever_doc_scores(
        res, cached_entry=cached_entry, local_client=local_client
    )
    md_mode = resolve_multi_doc_mode(res, cached_entry=cached_entry, user_prompt=question.query)
    fed_docs = resolve_prompt_fed_doc_ids(
        cached_entry,
        multi_doc_mode=md_mode,
        model_id=getattr(local_client, "model_id", None),
    )
    abstained, ans_text, cited_doc_ids, synthesis_mode = extract_layer_b_pack_result(
        res,
        retriever_doc_scores=doc_scores,
        prompt_fed_doc_ids=fed_docs,
        multi_doc_mode=md_mode,
        include_caveats=False,
    )
    if question.expected_abstain:
        correct = 1 if abstained else 0
        completeness = 1.0 if abstained else 0.0
    else:
        facts = question.answer_facts or (question.gold_answer,)
        matched = sum(1 for f in facts if score_fact_grounding(f, ans_text))
        completeness = round(matched / max(1, len(facts)), 4)
        correct = 1 if (not abstained and completeness >= 0.5) else 0
    return {
        "query_id": question.query_id,
        "category": question.category,
        "abstained": abstained,
        "expected_abstain": question.expected_abstain,
        "answer_correct": correct,
        "completeness": completeness,
        "synthesis_mode": synthesis_mode,
        "cited_doc_ids": cited_doc_ids,
        "answer": ans_text,
        "answer_excerpt": ans_text[:2000],
        **telem_fields,
    }


def resolve_layer_b_batch_size(batch_size: int | None = None) -> int:
    """Resolves micro-batch size from explicit argument or SCOUT_LAYER_B_BATCH_SIZE (default 6)."""
    if batch_size is not None:
        return max(1, int(batch_size))
    raw = os.environ.get("SCOUT_LAYER_B_BATCH_SIZE", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            logger.debug("Invalid SCOUT_LAYER_B_BATCH_SIZE=%r; defaulting to 6", raw)
    return 6


class _WindowMemoizedRepo:
    """Window-scoped repo wrapper memoizing fetch_full_documents_by_ids across Pass 1 & 2."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._cache: dict[tuple[Any, ...], dict[str, list[Any]]] = {}
        fn = getattr(inner, "fetch_full_documents_by_ids", None)
        try:
            sig = inspect.signature(fn) if fn is not None else None
            self._accepts_anchors = bool(
                sig is not None
                and (
                    "anchor_ordinals_by_doc" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            )
        except (TypeError, ValueError):
            self._accepts_anchors = False

    def clear_cache(self) -> None:
        self._cache.clear()

    def fetch_full_documents_by_ids(
        self,
        principal: Any,
        domain_id: str,
        doc_ids: Sequence[str],
        *,
        max_chunks_per_doc: int = 24,
        include_stale: bool = False,
        anchor_ordinals_by_doc: Mapping[str, Sequence[int]] | None = None,
    ) -> dict[str, list[Any]]:
        anchor_key = (
            tuple(
                (str(k), tuple(int(x) for x in v))
                for k, v in sorted(anchor_ordinals_by_doc.items())
            )
            if anchor_ordinals_by_doc
            else ()
        )
        key = (
            getattr(principal, "tenant_id", None),
            tuple(getattr(principal, "allowed_scopes", ()) or ()),
            str(domain_id),
            tuple(str(d) for d in doc_ids),
            int(max_chunks_per_doc),
            bool(include_stale),
            anchor_key,
        )
        if key in self._cache:
            return {k: list(v) for k, v in self._cache[key].items()}
        kwargs: dict[str, Any] = {
            "max_chunks_per_doc": max_chunks_per_doc,
            "include_stale": include_stale,
        }
        if self._accepts_anchors and anchor_ordinals_by_doc is not None:
            kwargs["anchor_ordinals_by_doc"] = anchor_ordinals_by_doc
        raw = self._inner.fetch_full_documents_by_ids(principal, domain_id, doc_ids, **kwargs)
        cached = {str(k): list(v) for k, v in raw.items()}
        self._cache[key] = cached
        return {k: list(v) for k, v in cached.items()}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _supports_live_microbatch(workflow: Any, eff_batch_size: int) -> bool:
    client = getattr(workflow, "local_client", None)
    return bool(
        eff_batch_size > 1
        and client is not None
        and getattr(client, "use_live_mlx", False) is True
        and getattr(client, "completion_fixture", None) is None
        and callable(getattr(client, "complete_in_process_mlx_batch", None))
    )


def run_bench_workflow_microbatch(
    workflow: Any,
    *,
    queries: Sequence[MicrobatchQuerySpec],
    principal: PrincipalContext,
    domain_id: str,
    on_result: Callable[[MicrobatchQuerySpec, Any], None],
    run_query_fn: Callable[..., Any] = run_bench_workflow_query,
    batch_size: int | None = None,
    prefill_batch_size: int = 2,
) -> None:
    """Runs Layer B queries using W=3*B length-sorted micro-batches or sequential fallback."""
    if not queries:
        return

    eff_batch = resolve_layer_b_batch_size(batch_size)
    if not _supports_live_microbatch(workflow, eff_batch):
        for spec in queries:
            reset_mlx_synthesis_telemetry()
            res = run_query_fn(
                workflow,
                user_prompt=spec.prompt,
                principal=principal,
                domain_id=domain_id,
                cached_entry=spec.cached_entry,
            )
            on_result(spec, res)
        return

    window_size = max(eff_batch, eff_batch * 3)
    for win_start in range(0, len(queries), window_size):
        window = list(queries[win_start : win_start + window_size])
        nonces = [secrets.token_hex(16) for _ in window]
        direct_results: dict[int, tuple[Any, dict[str, Any]]] = {}
        captured_items: list[tuple[int, _SynthesisPromptCaptured]] = []

        orig_repo = getattr(workflow, "repo", None)
        wrapped_repo: _WindowMemoizedRepo | None = None
        if (
            orig_repo is not None
            and callable(getattr(orig_repo, "fetch_full_documents_by_ids", None))
            and type(orig_repo).__name__ != "MagicMock"
        ):
            wrapped_repo = _WindowMemoizedRepo(orig_repo)
            workflow.repo = wrapped_repo

        try:
            for idx, spec in enumerate(window):
                reset_mlx_synthesis_telemetry()
                if spec.cached_entry is None:
                    res = run_query_fn(
                        workflow,
                        user_prompt=spec.prompt,
                        principal=principal,
                        domain_id=domain_id,
                        cached_entry=None,
                    )
                    direct_results[idx] = (res, get_mlx_synthesis_telemetry())
                    continue
                try:
                    with (
                        patch(_NONCE_PATCH_TARGET, return_value=nonces[idx]),
                        batch_hook_context(BatchHookState(mode="capture")),
                    ):
                        res = run_query_fn(
                            workflow,
                            user_prompt=spec.prompt,
                            principal=principal,
                            domain_id=domain_id,
                            cached_entry=spec.cached_entry,
                        )
                    direct_results[idx] = (res, get_mlx_synthesis_telemetry())
                except _SynthesisPromptCaptured as captured_exc:
                    captured_items.append((idx, captured_exc))

            batch_outputs: dict[int, tuple[_SynthesisPromptCaptured, BatchSynthesisItem]] = {}
            if captured_items:
                sorted_caps = sorted(
                    captured_items, key=lambda pair: (len(pair[1].prompt), pair[0])
                )
                for sl_start in range(0, len(sorted_caps), eff_batch):
                    chunk = sorted_caps[sl_start : sl_start + eff_batch]
                    max_tok = max(pair[1].max_tokens for pair in chunk)
                    outputs = workflow.local_client.complete_in_process_mlx_batch(
                        [pair[1].prompt for pair in chunk],
                        domain_id=domain_id,
                        principal=principal,
                        max_tokens=max_tok,
                        prefill_batch_size=prefill_batch_size,
                        completion_batch_size=eff_batch,
                    )
                    if len(outputs) != len(chunk):
                        raise RuntimeError(
                            f"MLX batch returned {len(outputs)} outputs for {len(chunk)} prompts"
                        )
                    for (orig_idx, cap_item), item in zip(chunk, outputs, strict=True):
                        batch_outputs[orig_idx] = (cap_item, item)

            for idx, spec in enumerate(window):
                if idx in direct_results:
                    direct_res, direct_telem = direct_results[idx]
                    set_mlx_synthesis_telemetry(direct_telem)
                    on_result(spec, direct_res)
                else:
                    cap_item, item = batch_outputs[idx]
                    reset_mlx_synthesis_telemetry()
                    replay_state = BatchHookState(
                        mode="replay",
                        expected_prompt_sha256=cap_item.prompt_sha256,
                        precomputed_text=item.text,
                        precomputed_telemetry=item.telemetry,
                    )
                    with (
                        patch(_NONCE_PATCH_TARGET, return_value=nonces[idx]),
                        batch_hook_context(replay_state),
                    ):
                        res = run_query_fn(
                            workflow,
                            user_prompt=spec.prompt,
                            principal=principal,
                            domain_id=domain_id,
                            cached_entry=spec.cached_entry,
                        )
                    on_result(spec, res)
        finally:
            if wrapped_repo is not None:
                wrapped_repo.clear_cache()
                workflow.repo = orig_repo
