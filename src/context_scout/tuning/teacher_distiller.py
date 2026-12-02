"""Teacher-Student Distillation Pipeline with Deterministic Rejection Sampling & Flywheel."""

from __future__ import annotations

import json
import logging
import os
import random
from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml

from context_scout.agents.preflight_gate import PreFlightValidator
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.config import ModelGovernancePolicy, ScoutSettings
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.db.session import get_ingestion_pool
from context_scout.mcp_servers.common import PostgresScoutGraphAdapter
from context_scout.plugins.registry import PluginRegistry
from context_scout.schemas.contracts import DEFAULT_TENANT_ID, PrincipalContext, RoleType
from context_scout.security.pre_index_scrubber import PreIndexScrubber
from context_scout.tuning.distiller_pkg.code_distiller import _CodeDistillerMixin
from context_scout.tuning.distiller_pkg.doc_distiller import (
    _DocDistillerMixin,
    mutate_research_example_counterfactually,
)
from context_scout.tuning.distiller_pkg.dpo_miner import (
    DPOPairCollector,
    GitMRJiraDiffMiner,
    IetfRfcDocument,
    IetfRfcObsoletesMiner,
)
from context_scout.tuning.distiller_pkg.models_and_splits import (
    CODE_EVAL_MODULE_PREFIXES,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TRAIN_RATIO,
    FALLBACK_LOCAL_TEACHER,
    MAX_BOUNCE_BACK_RATIO,
    MIN_BOUNCE_BACK_RATIO,
    TARGET_BOUNCE_BACK_RATIO,
    BestOfNStats,
    DistillationStats,
    DistillationV2Report,
    SelfPlayTaskSpec,
    SyntheticCanary,
    build_general_replay_buffer,
    generate_synthetic_canaries,
    inject_canaries_into_train_context,
    partition_dpo_by_split_ids,
    partition_repo_time_disjoint_80_10_10,
    repair_and_constrain_code_pointers_json,
    scrub_dpo_record,
    scrub_trajectory_messages,
)
from context_scout.tuning.distiller_pkg.quality_and_io import _QualityAndIOMixin
from context_scout.tuning.distiller_pkg.self_play_engine import BestOfNSelfPlayEngine
from context_scout.tuning.specialization_compiler import SpecializationCompiler

logger = logging.getLogger(__name__)


class TeacherDistiller(_CodeDistillerMixin, _DocDistillerMixin, _QualityAndIOMixin):
    """Teacher-Student Distillation engine for Gemma 4 QLoRA adapter training."""

    def __init__(
        self,
        settings: ScoutSettings | None = None,
        teacher_model_id: str | None = None,
        api_key: str | None = None,
        min_bounce_back_ratio: float = MIN_BOUNCE_BACK_RATIO,
        max_bounce_back_ratio: float = MAX_BOUNCE_BACK_RATIO,
        train_split_ratio: float = DEFAULT_TRAIN_RATIO,
        random_seed: int = 42,
        code_domain_id: str | None = None,
        research_domain_id: str | None = None,
        use_local_mlx_teacher: bool = False,
        local_mlx_model_id: str | None = None,
        *,
        domains_dir: Path | None = None,
        tenant_id: UUID = DEFAULT_TENANT_ID,
        in_memory_repo: InMemoryRLSRepository | None = None,
        scrubber: PreIndexScrubber | None = None,
        hydrate_twin_on_init: bool = True,
    ) -> None:
        self.settings = settings or ScoutSettings()
        raw_model = teacher_model_id or self.settings.teacher_model_id or DEFAULT_TEACHER_MODEL
        self.teacher_model_id = ModelGovernancePolicy.default().validate_model_id(raw_model)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.use_local_mlx_teacher = use_local_mlx_teacher
        self.local_mlx_model_id = local_mlx_model_id or "mlx-community/gemma-4-26b-a4b-it-4bit"
        self._mlx_teacher_model: Any = None
        self._mlx_teacher_tokenizer: Any = None
        self.min_bounce_back_ratio = min_bounce_back_ratio
        self.max_bounce_back_ratio = max_bounce_back_ratio
        self.train_split_ratio = train_split_ratio
        self.random_seed = random_seed
        self._rng = random.Random(random_seed)
        self.tenant_id = tenant_id
        self.in_memory_repo = in_memory_repo
        self.scrubber = scrubber or PreIndexScrubber(use_gitleaks_cli=True)

        default_root = Path(__file__).resolve().parents[3]
        self.workspace_root = (
            domains_dir.resolve().parent if domains_dir is not None else default_root
        )
        self.domains_dir = (domains_dir or (default_root / "domains")).resolve()
        self.compiler = SpecializationCompiler(
            workspace_root=self.workspace_root,
            domains_dir=self.domains_dir,
        )

        plugin = PluginRegistry.get_primary_domain_plugin()
        role_ids = plugin.get_role_domain_ids() if plugin is not None else {}
        self.code_domain_id = code_domain_id or role_ids.get(
            "code", self.settings.default_domain_id
        )
        self.research_domain_id = research_domain_id or role_ids.get(
            "research", self.settings.default_domain_id
        )

        code_ceiling = self.resolve_ceiling_principal(self.code_domain_id)
        research_ceiling = self.resolve_ceiling_principal(self.research_domain_id)
        twin_scopes = sorted(
            set(code_ceiling.allowed_scopes)
            | set(research_ceiling.allowed_scopes)
            | {"public", "public_eng", "public_docs", "GLOBAL", "ENTERPRISE_DOC"}
        )

        self.conn_mgr = get_ingestion_pool(self.settings)
        self.graph_adapter = PostgresScoutGraphAdapter(self.conn_mgr, self.settings)
        self._pg_repo = PostgresRLSRepository()
        self.slicer = DeterministicSlicer()
        self._cached_in_mem_repo: InMemoryRLSRepository | None = in_memory_repo

        self.system_principal = PrincipalContext(
            user_id="distiller_ceiling_principal",
            role=RoleType.ENGINEER,
            allowed_scopes=twin_scopes,
            tenant_id=self.tenant_id,
        )
        if hydrate_twin_on_init:
            self.validator = PreFlightValidator(
                repo=self.get_in_memory_twin_repo(),
                principal=self.system_principal,
            )
        else:
            self.validator = PreFlightValidator(
                repo=in_memory_repo or InMemoryRLSRepository(),
                principal=self.system_principal,
            )

    def resolve_ceiling_principal(self, domain_id: str) -> PrincipalContext:
        """Resolves an RLS PrincipalContext strictly bounded by ``training_scope_ceiling``."""
        spec_path = self.domains_dir / domain_id / "specialization.yaml"
        scopes: list[str] = []
        if spec_path.is_file():
            manifest = self.compiler.load_manifest(spec_path)
            scopes = list(manifest.training_scope_ceiling)
            if not scopes and not manifest.lora_policy.enabled:
                dom_path = self.domains_dir / domain_id / "domain.yaml"
                if dom_path.is_file():
                    dom_raw = yaml.safe_load(dom_path.read_text(encoding="utf-8")) or {}
                    if isinstance(dom_raw, Mapping):
                        scopes = [
                            str(s).strip()
                            for s in (dom_raw.get("default_scopes") or ())
                            if str(s).strip()
                        ]
        else:
            dom_path = self.domains_dir / domain_id / "domain.yaml"
            if dom_path.is_file():
                try:
                    dom_raw = yaml.safe_load(dom_path.read_text(encoding="utf-8")) or {}
                    if isinstance(dom_raw, Mapping):
                        scopes = [
                            str(s).strip()
                            for s in (dom_raw.get("default_scopes") or ())
                            if str(s).strip()
                        ]
                except yaml.YAMLError as exc:
                    raise ValueError(
                        f"Invalid domain.yaml for '{domain_id}' during ceiling resolution: {exc}"
                    ) from exc
            if not scopes:
                dom_plugin = PluginRegistry.get_domain_plugin(domain_id)
                if dom_plugin is not None:
                    scopes = [s.strip() for s in dom_plugin.get_default_scopes() if s.strip()]

        if not scopes:
            raise ValueError(
                f"Cannot resolve non-empty training_scope_ceiling for domain '{domain_id}'"
            )

        return PrincipalContext(
            user_id="distiller_ceiling_principal",
            role=RoleType.ENGINEER,
            allowed_scopes=scopes,
            tenant_id=self.tenant_id,
        )

    def get_in_memory_twin_repo(self) -> InMemoryRLSRepository:
        """Returns in-memory repository twin hydrated from live PostgreSQL 17 under RLS."""
        if self.in_memory_repo is not None:
            return self.in_memory_repo
        if self._cached_in_mem_repo is None:
            repo = InMemoryRLSRepository()
            for f in self.get_all_code_files(self.code_domain_id):
                repo.insert_code_file(self.system_principal, f)
            for s in self.get_all_ast_symbols(self.code_domain_id):
                repo.insert_ast_symbol(self.system_principal, s)
            for e in self.get_all_ast_edges(self.code_domain_id):
                repo.insert_ast_edge(self.system_principal, e)
            for c in self.get_all_doc_chunks(self.research_domain_id):
                repo.insert_doc_chunk(self.system_principal, c)
            self._cached_in_mem_repo = repo
        return self._cached_in_mem_repo

    def get_all_code_files(self, domain_id: str | None = None) -> list[CodeFileRecord]:
        """Loads visible code files strictly bounded by ``training_scope_ceiling`` under RLS."""
        target_domain = domain_id or self.code_domain_id
        principal = self.resolve_ceiling_principal(target_domain)
        ceiling = set(principal.allowed_scopes)
        if self.in_memory_repo is not None:
            rows = self.in_memory_repo.list_visible_code_files(principal, target_domain)
        else:
            rows = self.graph_adapter.list_visible_code_files(principal, target_domain)
        return [r for r in rows if set(r.allowed_scopes).intersection(ceiling)]

    def get_all_ast_symbols(self, domain_id: str | None = None) -> list[ASTSymbolRecord]:
        """Loads visible AST symbols strictly bounded by ``training_scope_ceiling`` under RLS."""
        target_domain = domain_id or self.code_domain_id
        principal = self.resolve_ceiling_principal(target_domain)
        ceiling = set(principal.allowed_scopes)
        if self.in_memory_repo is not None:
            rows = self.in_memory_repo.list_visible_ast_symbols(principal, target_domain)
        else:
            rows = self.graph_adapter.list_visible_ast_symbols(principal, target_domain)
        return [r for r in rows if set(r.allowed_scopes).intersection(ceiling)]

    def get_all_ast_edges(self, domain_id: str | None = None) -> list[ASTEdgeRecord]:
        """Loads visible AST edges strictly bounded by ``training_scope_ceiling`` under RLS."""
        target_domain = domain_id or self.code_domain_id
        principal = self.resolve_ceiling_principal(target_domain)
        ceiling = set(principal.allowed_scopes)
        if self.in_memory_repo is not None:
            rows = self.in_memory_repo.list_visible_ast_edges(principal, target_domain)
        else:
            rows = self.graph_adapter.list_visible_ast_edges(principal, target_domain)
        return [r for r in rows if set(r.allowed_scopes).intersection(ceiling)]

    def iter_doc_chunks_streaming(
        self,
        domain_id: str | None = None,
        *,
        market_scope: Any | None = None,
        max_chunks_per_doc: int = 5,
        batch_size: int = 500,
        principal: PrincipalContext | None = None,
    ) -> Iterator[DocChunkRecord]:
        """Keyset-streams doc chunks ordered by (doc_id, chunk_ordinal, chunk_id) under RLS."""
        target_domain = domain_id or self.research_domain_id
        eff_principal = principal or self.resolve_ceiling_principal(target_domain)
        ceiling = set(eff_principal.allowed_scopes)
        if self.in_memory_repo is not None:
            mem_rows = self.in_memory_repo.list_visible_doc_chunks(eff_principal, target_domain)
            if market_scope is not None:
                ms_val = market_scope.value if hasattr(market_scope, "value") else str(market_scope)
                mem_rows = [r for r in mem_rows if str(r.market_scope) == ms_val]
            per_doc: dict[str, int] = {}
            for r in sorted(mem_rows, key=lambda x: (x.doc_id, x.chunk_ordinal, str(x.chunk_id))):
                if not set(r.allowed_scopes).intersection(ceiling):
                    continue
                cnt = per_doc.get(r.doc_id, 0)
                if cnt < max_chunks_per_doc:
                    per_doc[r.doc_id] = cnt + 1
                    yield r
            return

        scope_filter = ""
        base_params: list[object] = [target_domain]
        if market_scope is not None:
            scope_filter = "AND market_scope = %s"
            base_params.append(
                market_scope.value if hasattr(market_scope, "value") else str(market_scope)
            )
        safe_batch = max(1, min(5000, int(batch_size)))
        cursor_doc_id = ""
        cursor_ordinal = -1
        cursor_chunk_id = UUID("00000000-0000-0000-0000-000000000000")
        per_doc_counts: dict[str, int] = {}

        while True:
            query = f"""
                SELECT chunk_id, domain_id, doc_id, doc_title, source_uri,
                       market_scope, published_date, authority_weight,
                       section_heading, contextual_header, verbatim_content,
                       metadata_json, allowed_scopes, source_type, chunk_ordinal
                FROM doc_chunks
                WHERE domain_id = %s {scope_filter}
                  AND (doc_id, chunk_ordinal, chunk_id) > (%s, %s, %s)
                ORDER BY doc_id, chunk_ordinal, chunk_id
                LIMIT %s;
            """
            params = [*base_params, cursor_doc_id, cursor_ordinal, cursor_chunk_id, safe_batch]
            with self.conn_mgr.scoped_transaction(
                eff_principal, enable_hnsw_iterative_scan=False
            ) as conn:
                rows = conn.execute(query, tuple(params)).fetchall()
            if not rows:
                break
            for db_row in rows:
                cursor_chunk_id = UUID(str(db_row[0]))
                cursor_doc_id = str(db_row[2])
                cursor_ordinal = int(str(db_row[14]))
                scopes_raw = db_row[12]
                scopes_list = (
                    [str(s) for s in scopes_raw] if isinstance(scopes_raw, (list, tuple)) else []
                )
                if not set(scopes_list).intersection(ceiling):
                    continue
                cnt = per_doc_counts.get(cursor_doc_id, 0)
                if cnt >= max_chunks_per_doc:
                    continue
                per_doc_counts[cursor_doc_id] = cnt + 1
                raw_pub = db_row[6]
                if isinstance(raw_pub, date):
                    pub_date: date | None = raw_pub
                elif raw_pub is not None:
                    pub_date = date.fromisoformat(str(raw_pub))
                else:
                    pub_date = None
                yield DocChunkRecord(
                    chunk_id=cursor_chunk_id,
                    domain_id=str(db_row[1]),
                    doc_id=cursor_doc_id,
                    doc_title=str(db_row[3]),
                    source_uri=str(db_row[4]),
                    market_scope=str(db_row[5]),
                    published_date=pub_date,
                    authority_weight=float(str(db_row[7])),
                    section_heading=str(db_row[8]),
                    contextual_header=str(db_row[9]),
                    verbatim_content=str(db_row[10]),
                    metadata_json=db_row[11] if isinstance(db_row[11], dict) else {},
                    allowed_scopes=scopes_list,
                    embedding=[],
                    tenant_id=eff_principal.tenant_id,
                    source_type=str(db_row[13]),
                    chunk_ordinal=cursor_ordinal,
                )
            if len(rows) < safe_batch:
                break

    def get_all_doc_chunks(
        self,
        domain_id: str | None = None,
        market_scope: Any | None = None,
        max_chunks_per_doc: int = 5,
    ) -> list[DocChunkRecord]:
        """Loads doc chunks strictly bounded by ``training_scope_ceiling`` via RLS."""
        return list(
            self.iter_doc_chunks_streaming(
                domain_id=domain_id,
                market_scope=market_scope,
                max_chunks_per_doc=max_chunks_per_doc,
            )
        )

    def distill_domain(
        self,
        domain_id: str,
        num_samples: int = 120,
        force_offline: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Dispatches distillation to code or research pipeline based on domain plugin/role."""
        plugin = PluginRegistry.get_domain_plugin(domain_id)
        is_research = (
            plugin.is_research_domain(domain_id)
            if plugin is not None
            else domain_id == self.research_domain_id
        )
        if is_research:
            return self.distill_research_domain(
                domain_id=domain_id,
                num_samples=num_samples,
                force_offline=force_offline,
            )
        return self.distill_code_domain(
            domain_id=domain_id,
            num_samples=num_samples,
            force_offline=force_offline,
        )

    def __getattr__(self, name: str) -> Any:
        """Dynamically dispatches `distill_<domain_id>` calls to `distill_domain`."""
        if name.startswith("distill_"):
            target_domain = name.removeprefix("distill_")

            def _dispatch(
                num_samples: int = 120,
                force_offline: bool = False,
            ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                return self.distill_domain(
                    domain_id=target_domain,
                    num_samples=num_samples,
                    force_offline=force_offline,
                )

            return _dispatch
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def distill_all_and_save(
        self,
        target_dir: Path | str | None = None,
        num_samples_per_domain: int = 120,
    ) -> dict[str, dict[str, int]]:
        """Distills code and research domains and writes 3-way disjoint JSONL splits."""
        base_dir = Path(target_dir).resolve() if target_dir else Path.cwd()
        domains_dir = base_dir / "domains"

        results_summary: dict[str, dict[str, int]] = {}

        code_train, code_holdout = self.distill_code_domain(
            domain_id=self.code_domain_id, num_samples=num_samples_per_domain
        )
        code_valid, code_eval = self._split_holdout_into_valid_and_eval(
            code_holdout, is_research=False
        )
        code_tuning_dir = domains_dir / self.code_domain_id / "tuning"
        code_tuning_dir.mkdir(parents=True, exist_ok=True)
        self._write_jsonl(code_tuning_dir / "train.jsonl", code_train)
        self._write_jsonl(code_tuning_dir / "valid.jsonl", code_valid)
        self._write_jsonl(code_tuning_dir / "eval.jsonl", code_eval)

        results_summary[self.code_domain_id] = {
            "train": len(code_train),
            "valid": len(code_valid),
            "eval": len(code_eval),
            "total": len(code_train) + len(code_valid) + len(code_eval),
        }

        research_train, research_holdout = self.distill_research_domain(
            domain_id=self.research_domain_id, num_samples=num_samples_per_domain
        )
        research_valid, research_eval = self._split_holdout_into_valid_and_eval(
            research_holdout, is_research=True
        )
        research_tuning_dir = domains_dir / self.research_domain_id / "tuning"
        research_tuning_dir.mkdir(parents=True, exist_ok=True)
        self._write_jsonl(research_tuning_dir / "train.jsonl", research_train)
        self._write_jsonl(research_tuning_dir / "valid.jsonl", research_valid)
        self._write_jsonl(research_tuning_dir / "eval.jsonl", research_eval)

        results_summary[self.research_domain_id] = {
            "train": len(research_train),
            "valid": len(research_valid),
            "eval": len(research_eval),
            "total": len(research_train) + len(research_valid) + len(research_eval),
        }

        return results_summary


__all__ = [
    "CODE_EVAL_MODULE_PREFIXES",
    "DEFAULT_TEACHER_MODEL",
    "DEFAULT_TRAIN_RATIO",
    "FALLBACK_LOCAL_TEACHER",
    "MAX_BOUNCE_BACK_RATIO",
    "MIN_BOUNCE_BACK_RATIO",
    "TARGET_BOUNCE_BACK_RATIO",
    "BestOfNSelfPlayEngine",
    "BestOfNStats",
    "DPOPairCollector",
    "DistillationStats",
    "DistillationV2Report",
    "GitMRJiraDiffMiner",
    "IetfRfcDocument",
    "IetfRfcObsoletesMiner",
    "SelfPlayTaskSpec",
    "SyntheticCanary",
    "TeacherDistiller",
    "build_general_replay_buffer",
    "generate_synthetic_canaries",
    "inject_canaries_into_train_context",
    "mutate_research_example_counterfactually",
    "partition_dpo_by_split_ids",
    "partition_repo_time_disjoint_80_10_10",
    "repair_and_constrain_code_pointers_json",
    "scrub_dpo_record",
    "scrub_trajectory_messages",
]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    distiller = TeacherDistiller()
    summary = distiller.distill_all_and_save()
    print(f"Distillation summary: {json.dumps(summary, indent=2)}")
