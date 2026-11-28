"""Dataset persistence, 3-way SHA-256 leakage verification, and v2 distillation pipeline."""

from __future__ import annotations

import hashlib
import json
import logging
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.agents.llm_backend import LLMBackendSPI
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    InMemoryRLSRepository,
    PostgresRLSRepository,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.schemas.contracts import PrincipalContext
from context_scout.security.pre_index_scrubber import PreIndexScrubber
from context_scout.tuning.distiller_pkg.dpo_miner import DPOPairCollector, GitMRJiraDiffMiner
from context_scout.tuning.distiller_pkg.models_and_splits import (
    MAX_BOUNCE_BACK_RATIO,
    MIN_BOUNCE_BACK_RATIO,
    DistillationV2Report,
    SelfPlayTaskSpec,
    build_general_replay_buffer,
    extract_item_identifiers,
    generate_synthetic_canaries,
    inject_canaries_into_train_context,
    partition_dpo_by_split_ids,
    partition_repo_time_disjoint_80_10_10,
    scrub_trajectory_messages,
)
from context_scout.tuning.distiller_pkg.self_play_engine import BestOfNSelfPlayEngine
from context_scout.tuning.specialization_compiler import (
    CompiledSpecialization,
    SpecializationArchetype,
    SpecializationCompiler,
    SpecializationManifest,
)

logger = logging.getLogger(__name__)


class _QualityAndIOMixin:
    """JSONL serialization, zero-leakage verification, and v2 3-source distillation pipeline."""

    tenant_id: UUID
    random_seed: int
    _rng: random.Random
    domains_dir: Path
    compiler: SpecializationCompiler
    conn_mgr: Any
    _pg_repo: PostgresRLSRepository
    in_memory_repo: InMemoryRLSRepository | None
    scrubber: PreIndexScrubber

    def resolve_ceiling_principal(self, domain_id: str) -> PrincipalContext:
        raise NotImplementedError

    def get_all_code_files(self, domain_id: str | None = None) -> list[CodeFileRecord]:
        raise NotImplementedError

    def get_all_ast_symbols(self, domain_id: str | None = None) -> list[ASTSymbolRecord]:
        raise NotImplementedError

    def get_all_ast_edges(self, domain_id: str | None = None) -> list[ASTEdgeRecord]:
        raise NotImplementedError

    def get_all_doc_chunks(
        self,
        domain_id: str | None = None,
        market_scope: Any | None = None,
        max_chunks_per_doc: int = 5,
    ) -> list[DocChunkRecord]:
        raise NotImplementedError

    @staticmethod
    def _extract_item_identifiers(item: dict[str, Any], *, is_research: bool) -> list[str]:
        return extract_item_identifiers(item, is_research=is_research)

    @classmethod
    def _split_holdout_into_valid_and_eval(
        cls,
        holdout_items: list[dict[str, Any]],
        *,
        is_research: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Partitions held-out items into disjoint valid and eval splits by identifier group."""
        if not holdout_items:
            return [], []
        if len(holdout_items) == 1:
            return list(holdout_items), []

        n = len(holdout_items)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        id_owner: dict[str, int] = {}
        for idx, item in enumerate(holdout_items):
            ids = cls._extract_item_identifiers(item, is_research=is_research)
            for ident in ids:
                if ident in id_owner:
                    _union(idx, id_owner[ident])
                else:
                    id_owner[ident] = idx

        groups: dict[int, list[dict[str, Any]]] = {}
        for idx, item in enumerate(holdout_items):
            groups.setdefault(_find(idx), []).append(item)

        if len(groups) >= 2:
            sorted_groups = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            valid_split: list[dict[str, Any]] = []
            eval_split: list[dict[str, Any]] = []
            for _key, items in sorted_groups:
                if len(valid_split) <= len(eval_split):
                    valid_split.extend(items)
                else:
                    eval_split.extend(items)
            return valid_split, eval_split

        return list(holdout_items), []

    @staticmethod
    def _write_jsonl(file_path: Path, items: list[dict[str, Any]]) -> None:
        """Writes items as UTF-8 JSON lines."""
        with open(file_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    @staticmethod
    def verify_dataset_file(file_path: Path | str) -> dict[str, Any]:
        """Validates JSON lines syntax and reports sample counts and bounce-back ratios."""
        p = Path(file_path).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Dataset file not found: {p}")

        total_lines = 0
        bounce_back_count = 0
        single_turn_count = 0

        with open(p, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Line {line_no} in {p} is invalid JSON: {e}") from e

                if "messages" not in obj or not isinstance(obj["messages"], list):
                    raise ValueError(f"Line {line_no} in {p} missing 'messages' list")

                msgs = obj["messages"]
                if len(msgs) == 4:
                    bounce_back_count += 1
                elif len(msgs) == 2:
                    single_turn_count += 1
                total_lines += 1

        ratio = bounce_back_count / max(1, total_lines)
        return {
            "path": str(p),
            "total_samples": total_lines,
            "single_turn_count": single_turn_count,
            "bounce_back_count": bounce_back_count,
            "bounce_back_ratio": round(ratio, 4),
            "is_ratio_valid": MIN_BOUNCE_BACK_RATIO <= ratio <= MAX_BOUNCE_BACK_RATIO,
        }

    @staticmethod
    def verify_zero_leakage(
        train_path: Path | str,
        valid_path: Path | str,
        eval_path: Path | str | None = None,
        domain_id: str | None = None,
    ) -> bool:
        """Verifies zero data leakage and SHA-256 disjointness across train/valid/eval splits."""
        p_train = Path(train_path)
        p_valid = Path(valid_path)
        p_eval = Path(eval_path) if eval_path is not None else p_valid.parent / "eval.jsonl"
        plugin = PluginRegistry.get_domain_plugin(domain_id) if domain_id else None
        is_research = bool(
            plugin is not None and domain_id and plugin.is_research_domain(domain_id)
        )

        def extract_identifiers(p: Path) -> set[str]:
            identifiers: set[str] = set()
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    identifiers.update(extract_item_identifiers(item, is_research=is_research))
            return identifiers

        split_paths: list[tuple[str, Path]] = [("train", p_train), ("valid", p_valid)]
        if p_eval.is_file() and p_eval.stat().st_size > 0:
            split_paths.append(("eval", p_eval))

        seen_hashes: dict[str, str] = {}
        for split_name, path in split_paths:
            if path.is_file() and path.stat().st_size > 0:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen_hashes:
                    logger.error(
                        "Split collision detected: %s (%s) == %s (%s)",
                        split_name,
                        path,
                        seen_hashes[digest],
                        digest[:12],
                    )
                    return False
                seen_hashes[digest] = split_name

        split_ids = {split_name: extract_identifiers(path) for split_name, path in split_paths}
        split_names = [name for name, _ in split_paths]
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                left, right = split_names[i], split_names[j]
                overlap = split_ids[left].intersection(split_ids[right])
                if overlap:
                    logger.error(
                        "Data leakage detected between %s and %s: overlapping IDs %s",
                        left,
                        right,
                        overlap,
                    )
                    return False
        return True

    def distill_specialization_v2(
        self,
        specialization: CompiledSpecialization | SpecializationManifest | Path | str,
        *,
        output_dir: Path | str | None = None,
        num_samples: int = 80,
        best_of_n: int = 8,
        llm_backend: LLMBackendSPI | None = None,
        require_live_teacher: bool = False,
        ui_feedback_events: Sequence[Mapping[str, Any]] = (),
        custom_tasks: Sequence[SelfPlayTaskSpec] = (),
        canary_count: int = 10,
        replay_ratio: float | None = None,
    ) -> DistillationV2Report:
        """Executes M4-02 3-source local distillation under ceiling-bounded Forced RLS."""
        if isinstance(specialization, CompiledSpecialization):
            compiled = specialization
        else:
            compiled = self.compiler.compile(specialization)

        domain_id = compiled.domain_id
        ceiling_principal = self.resolve_ceiling_principal(domain_id)
        ceiling_set = set(ceiling_principal.allowed_scopes)
        effective_replay = (
            float(replay_ratio)
            if replay_ratio is not None
            else float(compiled.manifest.lora_policy.general_replay_ratio)
        )

        code_files = self.get_all_code_files(domain_id)
        ast_symbols = self.get_all_ast_symbols(domain_id)
        ast_edges = self.get_all_ast_edges(domain_id)
        doc_chunks = self.get_all_doc_chunks(domain_id, max_chunks_per_doc=8)

        for cf in code_files:
            assert set(cf.allowed_scopes).intersection(ceiling_set)
        for dc in doc_chunks:
            assert set(dc.allowed_scopes).intersection(ceiling_set)

        miner = GitMRJiraDiffMiner(
            conn_mgr=self.conn_mgr,
            pg_repo=self._pg_repo,
            in_memory_repo=self.in_memory_repo,
        )
        mined_tasks = miner.mine_tasks(
            domain_id=domain_id,
            principal=ceiling_principal,
            compiled=compiled,
            code_files=code_files,
            ast_symbols=ast_symbols,
            doc_chunks=doc_chunks,
        )

        engine = BestOfNSelfPlayEngine(
            compiled=compiled,
            llm_backend=llm_backend,
            n=best_of_n,
            require_live_teacher=require_live_teacher,
            seed=self.random_seed,
        )
        corpus_tasks = engine.build_tasks_from_corpus(
            code_files=code_files,
            ast_symbols=ast_symbols,
            ast_edges=ast_edges,
            doc_chunks=doc_chunks,
            max_tasks=max(12, num_samples),
        )
        all_tasks: list[SelfPlayTaskSpec] = [*custom_tasks, *mined_tasks, *corpus_tasks]
        if not all_tasks:
            raise RuntimeError(
                f"Zero authorized corpus/history tasks found for domain '{domain_id}' "
                f"under training_scope_ceiling={list(ceiling_principal.allowed_scopes)}"
            )

        self_play_sft, self_play_dpo, sp_stats = engine.run_self_play(
            all_tasks[: max(12, num_samples)],
            code_files=code_files,
            ast_symbols=ast_symbols,
            doc_chunks=doc_chunks,
        )

        scrubbed_count = 0
        scrubbed_sft: list[dict[str, Any]] = []
        for item in self_play_sft:
            msgs_scrubbed, n_scrub = scrub_trajectory_messages(item["messages"], self.scrubber)
            scrubbed_count += n_scrub
            new_item = dict(item)
            new_item["messages"] = msgs_scrubbed
            scrubbed_sft.append(new_item)

        dpo_collector = DPOPairCollector(
            conn_mgr=self.conn_mgr,
            in_memory_repo=self.in_memory_repo,
            scrubber=self.scrubber,
        )
        dpo_pairs, dpo_scrubbed = dpo_collector.collect_all(
            domain_id=domain_id,
            principal=ceiling_principal,
            compiled=compiled,
            self_play_dpo=self_play_dpo,
            ui_feedback_events=ui_feedback_events,
            code_files=code_files,
            ast_symbols=ast_symbols,
            doc_chunks=doc_chunks,
        )
        scrubbed_count += dpo_scrubbed

        is_research = compiled.archetype == SpecializationArchetype.EXTRACTIVE_SYNTHESIS
        domain_train, valid_items, eval_items = partition_repo_time_disjoint_80_10_10(
            scrubbed_sft,
            is_research=is_research,
        )

        valid_ids = {
            ident
            for item in valid_items
            for ident in self._extract_item_identifiers(item, is_research=is_research)
        }
        eval_ids = {
            ident
            for item in eval_items
            for ident in self._extract_item_identifiers(item, is_research=is_research)
        }
        dpo_train, dpo_valid, dpo_eval = partition_dpo_by_split_ids(
            dpo_pairs,
            valid_ids=valid_ids,
            eval_ids=eval_ids,
        )

        canaries = generate_synthetic_canaries(
            domain_id=domain_id,
            seed=self.random_seed,
            count=canary_count,
        )
        canaries_planted = inject_canaries_into_train_context(domain_train, canaries)

        replay_items: list[dict[str, Any]] = []
        if effective_replay > 0.0 and domain_train:
            replay_target = max(
                1,
                round(len(domain_train) * effective_replay / max(1e-6, 1.0 - effective_replay)),
            )
            replay_items = build_general_replay_buffer(
                count=replay_target,
                compiled=compiled,
                seed=self.random_seed,
            )

        train_items = list(domain_train) + list(replay_items)
        self._rng.shuffle(train_items)

        target_tuning_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (self.domains_dir / domain_id / "tuning")
        )
        target_tuning_dir.mkdir(parents=True, exist_ok=True)

        train_path = target_tuning_dir / "train.jsonl"
        valid_path = target_tuning_dir / "valid.jsonl"
        eval_path = target_tuning_dir / "eval.jsonl"
        dpo_train_path = target_tuning_dir / "dpo_train.jsonl"
        dpo_valid_path = target_tuning_dir / "dpo_valid.jsonl"
        dpo_eval_path = target_tuning_dir / "dpo_eval.jsonl"
        canaries_path = target_tuning_dir / "canaries.json"
        manifest_out_path = target_tuning_dir / "distillation_v2_manifest.json"

        self._write_jsonl(train_path, train_items)
        self._write_jsonl(valid_path, valid_items)
        self._write_jsonl(eval_path, eval_items)
        self._write_jsonl(dpo_train_path, dpo_train)
        self._write_jsonl(dpo_valid_path, dpo_valid)
        self._write_jsonl(dpo_eval_path, dpo_eval)

        canaries_path.write_text(
            json.dumps([c.to_dict() for c in canaries], indent=2),
            encoding="utf-8",
        )

        zero_leakage_ok = self.verify_zero_leakage(
            train_path,
            valid_path,
            eval_path=eval_path,
            domain_id=domain_id,
        )
        if not zero_leakage_ok:
            raise RuntimeError(
                f"Distillation v2 split leakage/collision detected for domain '{domain_id}'"
            )

        replay_ratio_actual = round(len(replay_items) / max(1, len(train_items)), 4)
        split_sha256s = {
            "train": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "valid": hashlib.sha256(valid_path.read_bytes()).hexdigest(),
            "eval": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        }

        report_payload = {
            "domain_id": domain_id,
            "archetype": compiled.archetype.value,
            "tenant_id": str(self.tenant_id),
            "training_scope_ceiling": list(compiled.training_scope_ceiling),
            "train_samples": len(train_items),
            "domain_train_samples": len(domain_train),
            "replay_samples": len(replay_items),
            "replay_ratio": replay_ratio_actual,
            "valid_samples": len(valid_items),
            "eval_samples": len(eval_items),
            "dpo_train_samples": len(dpo_train),
            "dpo_valid_samples": len(dpo_valid),
            "dpo_eval_samples": len(dpo_eval),
            "self_play_candidates_evaluated": sp_stats.candidates_evaluated,
            "self_play_pass_rate": sp_stats.pass_rate,
            "bounce_back_count": sp_stats.bounce_back_count,
            "mined_history_tasks": len(mined_tasks),
            "scrubbed_findings_count": len(range(max(0, scrubbed_count))),
            "canaries_planted": len(range(max(0, canaries_planted))),
            "split_sha256s": split_sha256s,
            "zero_leakage_verified": zero_leakage_ok,
        }
        manifest_out_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

        return DistillationV2Report(
            domain_id=domain_id,
            archetype=compiled.archetype.value,
            tenant_id=self.tenant_id,
            training_scope_ceiling=tuple(compiled.training_scope_ceiling),
            train_path=train_path,
            valid_path=valid_path,
            eval_path=eval_path,
            dpo_train_path=dpo_train_path,
            dpo_valid_path=dpo_valid_path,
            dpo_eval_path=dpo_eval_path,
            canaries_path=canaries_path,
            manifest_path=manifest_out_path,
            train_samples=len(train_items),
            domain_train_samples=len(domain_train),
            replay_samples=len(replay_items),
            replay_ratio=replay_ratio_actual,
            valid_samples=len(valid_items),
            eval_samples=len(eval_items),
            dpo_train_samples=len(dpo_train),
            dpo_valid_samples=len(dpo_valid),
            dpo_eval_samples=len(dpo_eval),
            mined_history_tasks=len(mined_tasks),
            self_play_candidates_evaluated=sp_stats.candidates_evaluated,
            bounce_back_count=sp_stats.bounce_back_count,
            scrubbed_findings_count=scrubbed_count,
            canaries_planted=canaries_planted,
            split_sha256s=split_sha256s,
            zero_leakage_verified=zero_leakage_ok,
        )
