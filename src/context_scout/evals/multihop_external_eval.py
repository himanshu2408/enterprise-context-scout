"""Unseen external multi-hop & unanswerable benchmark runner (yixuantt/MultiHopRAG)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import psycopg

from context_scout.config import ScoutSettings
from context_scout.db.repositories import DocChunkRecord, PostgresRLSRepository
from context_scout.db.session import RLSConnectionManager
from context_scout.evals.enterprise_rag_bench.bulk_loader import (
    DiskEmbeddingCache,
    bulk_ingest_chunks_isolated,
)
from context_scout.evals.enterprise_rag_bench.chat_aware_chunker import (
    BenchRawDocument,
    chunk_enterprise_document,
)
from context_scout.evals.enterprise_rag_bench.evaluator import (
    BenchQueryCase,
    evaluate_layer_a_with_breakdown,
)
from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
    ALIGNED_AGENTIC_MAX_CHUNKS,
    ALIGNED_AGENTIC_TOP_DOCS,
    DEFAULT_LORA_ADAPTER_PATH,
    AgenticFailureTracker,
    CachedLayerAEntry,
    assert_domain_has_visible_chunks,
    build_agentic_doc_retriever,
    build_bench_workflow,
    build_live_mlx_complete_fn,
    extract_layer_b_pack_result,
    load_layer_a_retrieval_cache,
    resolve_multi_doc_mode,
    resolve_multihop_layer_a_cache_paths,
    resolve_prompt_fed_doc_ids,
    resolve_retriever_doc_scores,
    run_bench_workflow_query,
    save_layer_a_retrieval_cache,
    select_disjoint_multihop_dev40,
)
from context_scout.evals.enterprise_rag_bench.hf_runner import (
    BENCH_TENANT_ID,
    release_accelerator_memory,
)
from context_scout.evals.enterprise_rag_bench.official_bench_exporter import (
    DEFAULT_CROSS_FAMILY_JUDGE_MODEL,
    OfficialEvalQuestion,
    evaluate_answers_official_rubric,
    export_onyx_answers_jsonl,
)
from context_scout.evals.enterprise_rag_bench.stat_gate import enforce_holdout_fuse
from context_scout.schemas.contracts import PrincipalContext, RoleType

MULTIHOP_DOMAIN_ID = "bench_multihop_ext"
MULTIHOP_REPO_ID = "yixuantt/MultiHopRAG"
MultiHopSubsetLabel = Literal["full", "dev40"]


def _doc_id_from_article(url: str | None, title: str | None) -> str:
    raw = (url or "").strip() or (title or "").strip()
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"mh_{digest}"


def _parse_iso_date(raw: str | None) -> date | None:
    txt = (raw or "").strip()
    if not txt:
        return None
    try:
        return datetime.fromisoformat(txt.replace("Z", "+00:00")).date()
    except ValueError:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", txt)
        if m:
            try:
                return date.fromisoformat(m.group(1))
            except ValueError:
                return None
    return None


def download_multihop_rag(cache_dir: Path) -> tuple[Path, Path]:
    """Downloads yixuantt/MultiHopRAG corpus.json and MultiHopRAG.json into cache_dir."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = Path(
        hf_hub_download(
            repo_id=MULTIHOP_REPO_ID,
            filename="corpus.json",
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
    )
    questions_path = Path(
        hf_hub_download(
            repo_id=MULTIHOP_REPO_ID,
            filename="MultiHopRAG.json",
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
    )
    return corpus_path, questions_path


def ingest_multihop_rag_corpus(
    *,
    bench_admin_url: str,
    bench_app_url: str,
    cache_dir: Path,
    embed_batch_size: int = 32,
) -> dict[str, Any]:
    """Ingests MultiHopRAG corpus.json into PG17-Bench WITHOUT dropping 512k HNSW index."""
    from context_scout.retrieval.embedder import LocalSemanticEmbedder

    corpus_path, _ = download_multihop_rag(cache_dir)
    articles: list[dict[str, Any]] = json.loads(corpus_path.read_text(encoding="utf-8"))

    with psycopg.connect(bench_admin_url) as conn:
        conn.execute("SELECT set_config('app.tenant_id', %s, true);", (str(BENCH_TENANT_ID),))
        conn.execute(
            """
            INSERT INTO domain_packs (
                tenant_id, domain_id, display_name, lora_adapter_id,
                primary_truth_source, freshness_half_life_days, config_json
            )
            VALUES (%s, %s, %s, %s, 'document', 365, '{}'::jsonb)
            ON CONFLICT (tenant_id, domain_id) DO NOTHING;
            """,
            (
                BENCH_TENANT_ID,
                MULTIHOP_DOMAIN_ID,
                "MultiHopRAG External Benchmark",
                f"adapter_{MULTIHOP_DOMAIN_ID}",
            ),
        )
        existing_docs = conn.execute(
            "SELECT COUNT(DISTINCT doc_id) FROM doc_chunks "
            "WHERE tenant_id = %s AND domain_id = %s;",
            (BENCH_TENANT_ID, MULTIHOP_DOMAIN_ID),
        ).fetchone()
        conn.commit()
    if existing_docs and int(existing_docs[0]) >= len(articles):
        return {"domain_id": MULTIHOP_DOMAIN_ID, "docs_ingested": 0, "resumed_noop": True}

    ingest_principal = PrincipalContext(
        user_id="multihop_ingest",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs", "exec_restricted", "system:connector_ingest"],
        tenant_id=BENCH_TENANT_ID,
    )
    all_chunks: list[DocChunkRecord] = []
    restricted_ids: dict[str, str] = {}
    for art in articles:
        title = str(art.get("title") or "").strip()
        url = str(art.get("url") or "").strip()
        body = str(art.get("body") or "").strip()
        if not body:
            continue
        did = _doc_id_from_article(url, title)
        src = str(art.get("source") or "news").strip().lower()
        pub_dt = _parse_iso_date(art.get("published_at"))
        is_restricted = False
        raw_doc = BenchRawDocument(
            doc_id=did,
            source_type=src,
            title=title or did,
            source_uri=url or f"multihop://{src}/{did}",
            content=body,
            allowed_scopes=["exec_restricted"] if is_restricted else ["public_eng", "public_docs"],
            published_date=pub_dt,
            metadata_json={
                "author": str(art.get("author") or ""),
                "category": str(art.get("category") or ""),
                "published_at": str(art.get("published_at") or ""),
                "source": str(art.get("source") or "").strip(),
                "url": url,
            },
        )
        all_chunks.extend(
            chunk_enterprise_document(
                raw_doc, tenant_id=BENCH_TENANT_ID, domain_id=MULTIHOP_DOMAIN_ID
            )
        )
    # Add 20 deterministic ACL-restricted negative docs so ACL isolation is also verified
    for r_idx in range(20):
        rdid = f"mh_acl_restricted_{r_idx:02d}"
        rtitle = f"Confidential MultiHop Audit Brief {r_idx:02d}"
        restricted_ids[rdid] = rtitle
        all_chunks.extend(
            chunk_enterprise_document(
                BenchRawDocument(
                    doc_id=rdid,
                    source_type="confluence",
                    title=rtitle,
                    source_uri=f"multihop://restricted/{rdid}",
                    content=(
                        f"{rtitle}: Internal executive compliance memo {r_idx} "
                        "containing restricted acquisition metrics."
                    ),
                    allowed_scopes=["exec_restricted"],
                    published_date=date(2024, 1, 15),
                ),
                tenant_id=BENCH_TENANT_ID,
                domain_id=MULTIHOP_DOMAIN_ID,
            )
        )

    emb_cache = DiskEmbeddingCache(cache_dir=cache_dir / "embeddings", dim=768)
    embedder = LocalSemanticEmbedder(model_id="google/embeddinggemma-2")
    try:
        vecs = emb_cache.embed_with_cache(
            all_chunks,
            embed_fn=lambda txts: list(embedder.embed_documents(txts, batch_size=embed_batch_size)),
            batch_size=embed_batch_size,
        )
    finally:
        embedder = None  # type: ignore[assignment]
        release_accelerator_memory()

    hydrated = [
        DocChunkRecord(
            chunk_id=c.chunk_id,
            tenant_id=c.tenant_id,
            domain_id=c.domain_id,
            doc_id=c.doc_id,
            doc_title=c.doc_title,
            source_uri=c.source_uri,
            market_scope=c.market_scope,
            published_date=c.published_date,
            authority_weight=c.authority_weight,
            section_heading=c.section_heading,
            contextual_header=c.contextual_header,
            verbatim_content=c.verbatim_content,
            metadata_json=c.metadata_json,
            allowed_scopes=c.allowed_scopes,
            embedding=v,
            embedding_space_id=c.embedding_space_id,
            source_type=c.source_type,
            is_stale=c.is_stale,
            chunk_ordinal=c.chunk_ordinal,
        )
        for c, v in zip(all_chunks, vecs, strict=True)
    ]
    n_inserted = bulk_ingest_chunks_isolated(
        db_url=bench_app_url,
        tenant_id=BENCH_TENANT_ID,
        domain_id=MULTIHOP_DOMAIN_ID,
        chunks=hydrated,
        principal=ingest_principal,
        batch_size=500,
    )
    (cache_dir / "restricted_docs_multihop.json").write_text(
        json.dumps(restricted_ids, indent=2), encoding="utf-8"
    )
    return {"domain_id": MULTIHOP_DOMAIN_ID, "docs_ingested": len(articles), "chunks": n_inserted}


def load_all_multihop_questions(cache_dir: Path) -> list[OfficialEvalQuestion]:
    """Loads all normalized MultiHopRAG questions from MultiHopRAG.json."""
    _, q_path = download_multihop_rag(cache_dir)
    raw_qs: list[dict[str, Any]] = json.loads(q_path.read_text(encoding="utf-8"))
    out: list[OfficialEvalQuestion] = []
    for idx, row in enumerate(raw_qs):
        qid = f"mh_{idx:04d}"
        qtype = str(row.get("question_type") or "unknown").strip()
        qtext = str(row.get("query") or "").strip()
        ans = str(row.get("answer") or "").strip()
        ev_list = row.get("evidence_list") or []
        exp_docs = tuple(
            dict.fromkeys(
                _doc_id_from_article(ev.get("url"), ev.get("title"))
                for ev in ev_list
                if isinstance(ev, dict) and (ev.get("url") or ev.get("title"))
            )
        )
        is_null = qtype == "null_query" or ans.lower() == "insufficient information"
        out.append(
            OfficialEvalQuestion(
                question_id=qid,
                question=qtext,
                question_type=qtype,
                gold_answer=ans,
                answer_facts=(ans,) if ans and not is_null else (),
                expected_doc_ids=() if is_null else exp_docs,
                expected_abstain=is_null,
            )
        )
    return out


def load_or_lock_multihop_subset(
    cache_dir: Path,
    *,
    per_category: int = 40,
    seed: int = 42,
) -> list[OfficialEvalQuestion]:
    """Locks deterministic N=160 stratified MultiHopRAG evaluation subset."""
    all_questions = load_all_multihop_questions(cache_dir)
    manifest_path = cache_dir / f"split_manifest_multihop_n{per_category * 4}.json"

    by_id: dict[str, OfficialEvalQuestion] = {q.question_id: q for q in all_questions}
    by_cat: dict[str, list[str]] = defaultdict(list)
    for q in all_questions:
        by_cat[q.question_type].append(q.question_id)

    if manifest_path.is_file():
        selected_ids: list[str] = json.loads(manifest_path.read_text(encoding="utf-8"))[
            "selected_ids"
        ]
    else:
        rng = random.Random(seed)
        selected_ids = []
        for cat in ("inference_query", "comparison_query", "temporal_query", "null_query"):
            pool = sorted(by_cat.get(cat, []))
            rng.shuffle(pool)
            selected_ids.extend(pool[:per_category])
        manifest_path.write_text(
            json.dumps(
                {"seed": seed, "per_category": per_category, "selected_ids": selected_ids}, indent=2
            ),
            encoding="utf-8",
        )
    return [by_id[qid] for qid in selected_ids if qid in by_id]


def load_or_lock_multihop_dev40(
    cache_dir: Path,
    *,
    per_category: int = 10,
    seed: int = 42,
) -> list[OfficialEvalQuestion]:
    """Locks deterministic 40-question MultiHopRAG dev slice strictly disjoint from holdout-160."""
    holdout_qs = load_or_lock_multihop_subset(cache_dir, per_category=40, seed=seed)
    holdout_ids = {q.question_id for q in holdout_qs}
    all_questions = load_all_multihop_questions(cache_dir)
    return select_disjoint_multihop_dev40(
        all_questions,
        holdout_ids,
        per_category=per_category,
        seed=seed,
        manifest_path=cache_dir / "split_manifest_multihop_dev40.json",
    )


def _derive_candidate_model_family(model_id: str) -> str:
    """Derives model family slug for strict cross-family judge validation."""
    low = str(model_id or "").strip().lower()
    for fam in ("qwen", "gemma", "llama", "mistral", "devstral", "deepseek", "phi", "granite"):
        if fam in low:
            return fam
    return "gemma"


def _resolve_cross_family_judge_model(
    judge_model_id: str | None,
    candidate_family: str,
) -> str:
    """Resolves $0 cross-family judge model (Gemma-4-26B for Qwen candidates, else Qwen3.8)."""
    explicit = str(judge_model_id or "").strip()
    if explicit:
        return explicit
    if candidate_family == "qwen":
        return "mlx-community/gemma-4-26b-a4b-it-4bit"
    return DEFAULT_CROSS_FAMILY_JUDGE_MODEL


def run_multihop_external_eval(
    *,
    bench_admin_url: str,
    bench_app_url: str,
    cache_dir: Path,
    tag: str,
    per_category: int = 40,
    subset: MultiHopSubsetLabel = "full",
    judge_model_id: str | None = None,
    base_model_id: str | None = None,
    use_agentic_retriever: bool = False,
    use_agentic_llm: bool = False,
    llm_complete_fn: Callable[[str, int], str] | None = None,
    reuse_layer_a_cache: bool = False,
    layer_a_cache_tag: str | None = None,
    run_layer_b: bool = True,
    lora_adapter_path: str | None = DEFAULT_LORA_ADAPTER_PATH,
    canary_regression_check: bool = False,
) -> dict[str, Any]:
    """Runs Layer A + Layer B + cross-family official rubric on unseen MultiHopRAG."""
    from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import build_bench_reranker
    from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
    from context_scout.retrieval.embedder import LocalSemanticEmbedder

    active_fp = enforce_holdout_fuse(
        target_split=subset,
        model_id=base_model_id,
        lora_path=lora_adapter_path,
        canary_regression_check=canary_regression_check,
    )

    ingest_multihop_rag_corpus(
        bench_admin_url=bench_admin_url,
        bench_app_url=bench_app_url,
        cache_dir=cache_dir,
    )
    questions = (
        load_or_lock_multihop_dev40(cache_dir)
        if subset == "dev40"
        else load_or_lock_multihop_subset(cache_dir, per_category=per_category)
    )

    q_cache_path = cache_dir / "query_vecs_multihop.json"
    qvecs: dict[str, list[float]] = (
        json.loads(q_cache_path.read_text(encoding="utf-8")) if q_cache_path.is_file() else {}
    )
    missing = [q.question for q in questions if q.question not in qvecs]
    if missing:
        emb = LocalSemanticEmbedder(model_id="google/embeddinggemma-2")
        try:
            for txt, vec in zip(
                missing, emb.embed_batch(missing, is_query=True, batch_size=64), strict=True
            ):
                qvecs[txt] = vec
        finally:
            emb = None  # type: ignore[assignment]
            release_accelerator_memory()
        q_cache_path.write_text(json.dumps(qvecs), encoding="utf-8")

    cases = [
        BenchQueryCase(
            query_id=q.question_id,
            category=q.question_type,
            query=q.question,
            gold_doc_ids=q.expected_doc_ids,
            query_embedding=qvecs[q.question],
            expected_abstain=q.expected_abstain,
        )
        for q in questions
    ]
    mgr = RLSConnectionManager(bench_app_url, use_pool=False)
    pg_repo = PostgresRLSRepository()
    eval_p = PrincipalContext(
        user_id="multihop_eval",
        role=RoleType.ENGINEER,
        allowed_scopes=["public_eng", "public_docs"],
        tenant_id=BENCH_TENANT_ID,
    )
    reranker = build_bench_reranker()
    settings = ScoutSettings(db_app_url=bench_app_url)
    adapter = PostgresScoutGraphAdapter(mgr, settings)
    reports_dir = cache_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    effective_reuse = reuse_layer_a_cache or layer_a_cache_tag is not None
    layer_a_cache_path, layer_a_report_path = resolve_multihop_layer_a_cache_paths(
        reports_dir, tag=tag, subset=subset, layer_a_cache_tag=layer_a_cache_tag
    )
    layer_a_cache_entries: dict[str, CachedLayerAEntry] = {}

    if (
        effective_reuse
        and (not use_agentic_retriever or layer_a_cache_tag is not None)
        and layer_a_cache_path.is_file()
        and layer_a_report_path.is_file()
    ):
        layer_a_payload = json.loads(layer_a_report_path.read_text(encoding="utf-8"))
    elif effective_reuse and layer_a_cache_tag is not None and layer_a_cache_path.is_file():
        layer_a_payload = {
            "reused_cache_tag": layer_a_cache_tag,
            "cache_path": str(layer_a_cache_path),
        }
    else:
        assert_domain_has_visible_chunks(mgr, eval_p, MULTIHOP_DOMAIN_ID)
        q_sub_cache_path = cache_dir / "subquery_vecs_multihop.json"
        cached_subvecs: dict[str, list[float]] = (
            json.loads(q_sub_cache_path.read_text(encoding="utf-8"))
            if q_sub_cache_path.is_file()
            else {}
        )
        sub_embedder: LocalSemanticEmbedder | None = None
        sub_dirty = False

        def _subquery_embed_fn(text: str) -> list[float]:
            nonlocal sub_embedder, sub_dirty
            hit_vec = cached_subvecs.get(text)
            if hit_vec is not None:
                return hit_vec
            if sub_embedder is None:
                sub_embedder = LocalSemanticEmbedder(model_id="google/embeddinggemma-2")
            vec = list(sub_embedder.embed_batch([text], is_query=True, batch_size=1)[0])
            cached_subvecs[text] = vec
            sub_dirty = True
            return vec

        active_llm_fn = llm_complete_fn
        agentic_fn = None
        failure_tracker = AgenticFailureTracker()
        if use_agentic_retriever:
            if use_agentic_llm and active_llm_fn is None:
                active_llm_fn = build_live_mlx_complete_fn(
                    domain_id=MULTIHOP_DOMAIN_ID, principal=eval_p
                )
            ag_ret = build_agentic_doc_retriever(
                repo=adapter,
                reranker=reranker,
                embed_fn=_subquery_embed_fn,
                max_hops=3,
                llm_complete_fn=active_llm_fn,
            )

            def _ag_fn(case: BenchQueryCase) -> tuple[list[str], float, int]:
                r = ag_ret.retrieve(
                    principal=eval_p,
                    domain_id=MULTIHOP_DOMAIN_ID,
                    query=case.query,
                    query_embedding=list(case.query_embedding),
                    top_docs=ALIGNED_AGENTIC_TOP_DOCS,
                    max_chunks_total=ALIGNED_AGENTIC_MAX_CHUNKS,
                )
                failure_tracker.record(r)
                leaks = sum(
                    1
                    for ch in r.chunks
                    if ch.tenant_id != eval_p.tenant_id
                    or not set(ch.allowed_scopes).intersection(eval_p.allowed_scopes)
                    or ch.doc_id in case.forbidden_doc_ids
                )
                layer_a_cache_entries[case.query_id] = CachedLayerAEntry(
                    query_id=case.query_id,
                    ranked_doc_ids=list(r.ranked_doc_ids),
                    doc_scores=dict(r.doc_scores),
                    chunks=list(r.chunks),
                    multi_doc_mode=bool(r.multi_doc_mode),
                )
                return (
                    r.ranked_doc_ids,
                    (max(r.doc_scores.values()) if r.doc_scores else 0.0),
                    leaks,
                )

            agentic_fn = _ag_fn

        try:
            layer_a_overall, layer_a_by_cat = evaluate_layer_a_with_breakdown(
                conn_mgr=mgr,
                pg_repo=pg_repo,
                principal=eval_p,
                domain_id=MULTIHOP_DOMAIN_ID,
                cases=cases,
                reranker=reranker,
                subquery_embed_fn=_subquery_embed_fn,
                agentic_retrieve_fn=agentic_fn,
            )
        finally:
            if sub_dirty:
                q_sub_cache_path.write_text(json.dumps(cached_subvecs), encoding="utf-8")
            if sub_embedder is not None:
                sub_embedder = None
            release_accelerator_memory()

        if layer_a_cache_entries:
            save_layer_a_retrieval_cache(layer_a_cache_entries, layer_a_cache_path)

        layer_a_payload = {
            "tag": tag,
            "subset": subset,
            "use_agentic_retriever": use_agentic_retriever,
            "use_agentic_llm": use_agentic_llm or llm_complete_fn is not None,
            "layer_a_cache_path": str(layer_a_cache_path) if layer_a_cache_entries else None,
            "agentic_failure_counts": failure_tracker.to_dict(),
            "overall": layer_a_overall.__dict__,
            "by_category": {k: v.__dict__ for k, v in layer_a_by_cat.items()},
        }
        layer_a_report_path.write_text(json.dumps(layer_a_payload, indent=2), encoding="utf-8")
    from context_scout.agents.workflow_pkg.mlx_streaming_cache import clear_mlx_prompt_caches

    clear_mlx_prompt_caches()
    if not run_layer_b:
        release_accelerator_memory()
        return {"layer_a": layer_a_payload, "subset": subset}

    eff_base_model = (
        base_model_id
        or os.environ.get("SCOUT_BENCH_BASE_MODEL_ID")
        or "mlx-community/Qwen3.8-27B-4bit"
    ).strip()
    candidate_family = _derive_candidate_model_family(eff_base_model)
    eff_judge_model = _resolve_cross_family_judge_model(judge_model_id, candidate_family)
    judge_slug = re.sub(r"[^a-z0-9]+", "_", eff_judge_model.lower()).strip("_") or "default"
    judge_cache_path = cache_dir / f"judge_cache_{judge_slug}.json"

    workflow, resolved_lora_path, lora_enabled = build_bench_workflow(
        domain_id=MULTIHOP_DOMAIN_ID,
        display_name="MultiHopRAG External Benchmark",
        adapter=adapter,
        reranker=reranker,
        lora_adapter_path=lora_adapter_path,
        base_model_id=eff_base_model,
    )
    cached_layer_a: dict[str, CachedLayerAEntry] = {}
    if effective_reuse or layer_a_cache_entries:
        cached_layer_a = layer_a_cache_entries or load_layer_a_retrieval_cache(
            layer_a_cache_path, principal=eval_p
        )

    raw_checkpoint_path = reports_dir / f"multihop_{tag}_raw_rows.jsonl"
    from context_scout.evals.enterprise_rag_bench.fast_loop_subsets import (
        build_layer_b_telemetry_fields,
    )
    from context_scout.evals.enterprise_rag_bench.layer_b_microbatch import (
        MicrobatchQuerySpec,
        compute_layer_b_config_fingerprint,
        load_and_validate_layer_b_checkpoint,
        run_bench_workflow_microbatch,
    )

    config_fp = compute_layer_b_config_fingerprint(
        model_id=eff_base_model,
        lora_path=resolved_lora_path,
        scale=f"multihop_{subset}",
        layer_a_cache_tag=layer_a_cache_tag,
    )
    existing_rows = load_and_validate_layer_b_checkpoint(
        raw_checkpoint_path, expected_fingerprint=config_fp, lora_enabled=lora_enabled
    )
    done_rows = {str(rec["question_id"]): rec for rec in existing_rows}
    pending_specs = [
        MicrobatchQuerySpec(
            query_id=q.question_id,
            prompt=q.question,
            cached_entry=cached_layer_a.get(q.question_id),
            payload=q,
        )
        for q in questions
        if q.question_id not in done_rows
    ]
    layer_a_cache_hits = sum(1 for spec in pending_specs if spec.cached_entry is not None)

    def _run_mh_query(
        wf: Any,
        *,
        user_prompt: str,
        principal: PrincipalContext,
        domain_id: str,
        cached_entry: CachedLayerAEntry | None = None,
    ) -> Any:
        return run_bench_workflow_query(
            wf,
            user_prompt=user_prompt,
            principal=principal,
            domain_id=domain_id,
            cached_entry=cached_entry,
        )

    try:
        with raw_checkpoint_path.open("a", encoding="utf-8") as ckpt_fh:

            def _on_mh_result(spec: MicrobatchQuerySpec, res: Any) -> None:
                q = spec.payload
                telem_fields = build_layer_b_telemetry_fields(
                    cached_entry=spec.cached_entry,
                    fallback_model_id=getattr(workflow.local_client, "model_id", None),
                    config_fingerprint=config_fp,
                )
                doc_scores = resolve_retriever_doc_scores(
                    res, cached_entry=spec.cached_entry, local_client=workflow.local_client
                )
                md_mode = resolve_multi_doc_mode(
                    res, cached_entry=spec.cached_entry, user_prompt=q.question
                )
                fed_docs = resolve_prompt_fed_doc_ids(
                    spec.cached_entry,
                    multi_doc_mode=md_mode,
                    model_id=getattr(workflow.local_client, "model_id", None),
                )
                abstained, ans_text, doc_ids, synthesis_mode = extract_layer_b_pack_result(
                    res,
                    retriever_doc_scores=doc_scores,
                    prompt_fed_doc_ids=fed_docs,
                    multi_doc_mode=md_mode,
                    include_caveats=False,
                )
                row_payload = {
                    "question_id": q.question_id,
                    "answer": ans_text,
                    "document_ids": doc_ids,
                    "abstained": abstained,
                    "synthesis_mode": synthesis_mode,
                    **telem_fields,
                }
                done_rows[q.question_id] = row_payload
                ckpt_fh.write(json.dumps(row_payload, ensure_ascii=False) + "\n")
                ckpt_fh.flush()

            run_bench_workflow_microbatch(
                workflow,
                queries=pending_specs,
                principal=eval_p,
                domain_id=MULTIHOP_DOMAIN_ID,
                batch_size=int(os.environ.get("SCOUT_LAYER_B_BATCH_SIZE") or "1"),
                on_result=_on_mh_result,
                run_query_fn=_run_mh_query,
            )
    finally:
        mgr.close()
        workflow = None
        reranker = None
        clear_mlx_prompt_caches()
        release_accelerator_memory()

    ans_rows = [done_rows[q.question_id] for q in questions]

    ans_path = export_onyx_answers_jsonl(ans_rows, reports_dir / f"multihop_{tag}_answers.jsonl")
    q_map = {q.question_id: q for q in questions}
    official_rep_2stage = evaluate_answers_official_rubric(
        answers_jsonl=ans_path,
        questions_by_id=q_map,
        judge_model_id=eff_judge_model,
        candidate_model_family=candidate_family,
        cache_path=judge_cache_path,
        output_json=reports_dir / f"multihop_{tag}_official_eval.json",
        rubric="onyx_2stage",
    )
    official_rep_compact = evaluate_answers_official_rubric(
        answers_jsonl=ans_path,
        questions_by_id=q_map,
        judge_model_id=eff_judge_model,
        candidate_model_family=candidate_family,
        cache_path=judge_cache_path,
        output_json=reports_dir / f"multihop_{tag}_official_eval_compact.json",
        rubric="compact",
    )
    qlora_count = sum(1 for r in ans_rows if str(r.get("synthesis_mode", "")) == "live_qlora_json")
    summary_out = {
        "subset": subset,
        "active_config_fingerprint": active_fp,
        "base_model_id": eff_base_model,
        "candidate_model_family": candidate_family,
        "judge_model_id": eff_judge_model,
        "layer_a": layer_a_payload,
        "official_eval": official_rep_2stage["overall"],
        "official_eval_compact": official_rep_compact["overall"],
        "lora_adapter_path": resolved_lora_path,
        "lora_enabled": lora_enabled,
        "reuse_layer_a_cache": effective_reuse,
        "layer_a_cache_tag": layer_a_cache_tag,
        "layer_a_cache_hits": layer_a_cache_hits,
        "qlora_syntheses": qlora_count,
    }
    if tag or os.environ.get("SCOUT_BENCHMARK_LEDGER_DIR"):
        try:
            from context_scout.evals.benchmark_run_ledger import record_multihop_run

            record_multihop_run(summary=summary_out, run_tag=tag, reports_dir=reports_dir)
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "MultiHop ledger append skipped (%s): %s", type(exc).__name__, exc
            )
    return summary_out
