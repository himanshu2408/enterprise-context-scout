"""Code-domain distillation mixin: telemetry flywheel, holdout partition, and pointer synthesis."""

from __future__ import annotations

import json
import logging
import random
import uuid
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from context_scout.agents.preflight_gate import PreFlightValidator
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    InMemoryRLSRepository,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    ContextMissEvent,
    ModificationIntent,
    PrincipalContext,
)
from context_scout.tuning.distiller_pkg.models_and_splits import (
    CODE_EVAL_MODULE_PREFIXES,
    TARGET_BOUNCE_BACK_RATIO,
    canonical_file_stem,
    code_module_group,
)

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class _CodeDistillerMixin:
    """Telemetry-flywheel and AST-localization dataset generation for code domains."""

    code_domain_id: str
    api_key: str | None
    teacher_model_id: str
    in_memory_repo: InMemoryRLSRepository | None
    conn_mgr: Any
    _rng: random.Random
    train_split_ratio: float
    slicer: DeterministicSlicer
    validator: PreFlightValidator

    def resolve_ceiling_principal(self, domain_id: str) -> PrincipalContext:
        raise NotImplementedError

    def get_all_code_files(self, domain_id: str | None = None) -> list[CodeFileRecord]:
        raise NotImplementedError

    def get_all_ast_symbols(self, domain_id: str | None = None) -> list[ASTSymbolRecord]:
        raise NotImplementedError

    def get_all_ast_edges(self, domain_id: str | None = None) -> list[ASTEdgeRecord]:
        raise NotImplementedError

    def get_execution_telemetry_misses(
        self, domain_id: str | None = None
    ) -> list[ContextMissEvent]:
        """Ingests ContextMissEvent entries from PostgreSQL execution_telemetry under RLS."""
        target_domain = domain_id or self.code_domain_id
        principal = self.resolve_ceiling_principal(target_domain)
        miss_events: list[ContextMissEvent] = []
        if self.in_memory_repo is not None:
            for rec in self.in_memory_repo._telemetry.values():
                if rec.tenant_id == principal.tenant_id and rec.domain_id == target_domain:
                    for item in rec.missing_context_requests:
                        if isinstance(item, dict):
                            miss_events.append(
                                ContextMissEvent(
                                    trace_id=str(rec.trace_id),
                                    domain_id=rec.domain_id,
                                    missing_symbol=str(
                                        item.get("missing_symbol", "unknown_symbol")
                                    ),
                                    reason=str(item.get("reason", "Required by execution")),
                                    resolved_file_path=item.get("file_hint"),
                                    resolved_lines=None,
                                    timestamp=rec.created_at.isoformat()
                                    if rec.created_at
                                    else datetime.now(UTC).isoformat(),
                                    resolution_strategy="qlora_flywheel_telemetry",
                                )
                            )
            return miss_events

        with self.conn_mgr.scoped_transaction(principal, enable_hnsw_iterative_scan=False) as conn:
            cur = conn.execute(
                """
                SELECT trace_id, domain_id, missing_context_requests, created_at
                FROM execution_telemetry
                WHERE domain_id = %s
                  AND missing_context_requests IS NOT NULL
                  AND missing_context_requests != '[]'::jsonb
                ORDER BY created_at DESC;
                """,
                (target_domain,),
            )
            for row in cur.fetchall():
                t_id = str(row[0])
                d_id = str(row[1])
                reqs_json = row[2]
                created = (
                    row[3].isoformat()
                    if hasattr(row[3], "isoformat")
                    else datetime.now(UTC).isoformat()
                )
                if isinstance(reqs_json, list):
                    for item in reqs_json:
                        if isinstance(item, dict):
                            miss_events.append(
                                ContextMissEvent(
                                    trace_id=t_id,
                                    domain_id=d_id,
                                    missing_symbol=item.get("missing_symbol", "unknown_symbol"),
                                    reason=item.get("reason", "Required by execution"),
                                    resolved_file_path=item.get("file_hint"),
                                    resolved_lines=None,
                                    timestamp=created,
                                    resolution_strategy="qlora_flywheel_telemetry",
                                )
                            )
        return miss_events

    def generate_seed_telemetry_misses_if_empty(
        self,
        symbols: list[ASTSymbolRecord],
        edges: list[ASTEdgeRecord],
        files_by_id: dict[UUID, CodeFileRecord],
        count: int = 15,
        domain_id: str | None = None,
    ) -> list[ContextMissEvent]:
        """Generates realistic synthetic seed ContextMissEvents if telemetry has 0 miss events."""
        target_domain = domain_id or self.code_domain_id
        plugin = PluginRegistry.get_domain_plugin(target_domain)
        fallback_file = (
            str(plugin.get_tuning_specs().get("fallback_symbol_file", "src/default.py"))
            if plugin is not None
            else "src/default.py"
        )
        seed_misses: list[ContextMissEvent] = []
        dependency_edges = [e for e in edges if e.edge_kind in ("IMPORTS", "CALLS", "USES_TYPE")]

        if not dependency_edges and symbols:
            for sym in symbols[:count]:
                f_rec = files_by_id.get(sym.file_id)
                seed_misses.append(
                    ContextMissEvent(
                        trace_id=str(uuid.uuid4()),
                        domain_id=target_domain,
                        missing_symbol=sym.qualified_name,
                        reason=f"Missing symbol {sym.qualified_name} needed for AST closure",
                        resolved_file_path=f_rec.file_path if f_rec else "src/default.py",
                        resolved_lines=f"{sym.start_line}-{sym.end_line}",
                        timestamp=datetime.now(UTC).isoformat(),
                        resolution_strategy="synthetic_flywheel_seed",
                    )
                )
            return seed_misses

        symbols_by_qname = {s.qualified_name: s for s in symbols}
        sample_edges = self._rng.sample(dependency_edges, min(count, len(dependency_edges)))
        for edge in sample_edges:
            s_rec = symbols_by_qname.get(edge.target_qualified_name)
            f_path = fallback_file
            lines_str = "1-100"
            if s_rec is not None:
                f_rec = files_by_id.get(s_rec.file_id)
                if f_rec:
                    f_path = f_rec.file_path
                lines_str = f"{s_rec.start_line}-{s_rec.end_line}"

            seed_misses.append(
                ContextMissEvent(
                    trace_id=str(uuid.uuid4()),
                    domain_id=target_domain,
                    missing_symbol=edge.target_qualified_name,
                    reason=(
                        f"Edge dependency ({edge.edge_kind}) required for compiler-complete pack"
                    ),
                    resolved_file_path=f_path,
                    resolved_lines=lines_str,
                    timestamp=datetime.now(UTC).isoformat(),
                    resolution_strategy="ast_closure_flywheel_seed",
                )
            )
        return seed_misses

    def _call_gemini_teacher_code(
        self, prompt: str, candidates: list[CodeSlicePointer]
    ) -> list[CodeSlicePointer] | None:
        """Invokes gemini-3.8-flash Teacher if API key is present."""
        _ = candidates
        if not self.api_key or genai is None or genai_types is None:
            return None
        try:
            client = genai.Client(api_key=self.api_key)
            system_instruction = (
                "You are an expert compiler-grade code scout teacher. Localize the exact "
                "minimal AST code slices required to fulfill the user task. "
                "Return only a valid JSON array of CodeSlicePointer objects with keys: "
                "repo_name, file_path, start_line, end_line, qualified_symbol, "
                "selection_reason, modification_intent. Never emit raw code."
            )
            response = client.models.generate_content(
                model=self.teacher_model_id,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            if response and response.text:
                parsed = json.loads(response.text)
                if isinstance(parsed, list):
                    return [CodeSlicePointer.model_validate(item) for item in parsed]
        except Exception as e:
            logger.warning("Gemini Teacher invocation failed (%s); using deterministic fallback", e)
        return None

    def distill_code_domain(
        self,
        domain_id: str | None = None,
        num_samples: int = 120,
        force_offline: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Generates train and valid datasets for a code scout domain."""
        _ = force_offline
        target_domain = domain_id or self.code_domain_id
        code_files = self.get_all_code_files(target_domain)
        ast_symbols = self.get_all_ast_symbols(target_domain)
        ast_edges = self.get_all_ast_edges(target_domain)
        files_by_id = {f.file_id: f for f in code_files}

        valid_symbols = [
            s
            for s in ast_symbols
            if s.file_id in files_by_id and files_by_id[s.file_id].file_path.endswith(".py")
        ]
        if not valid_symbols:
            raise RuntimeError("Zero valid Python AST symbols found in database")

        eval_symbols = [
            s
            for s in valid_symbols
            if any(
                files_by_id[s.file_id].file_path.startswith(p) for p in CODE_EVAL_MODULE_PREFIXES
            )
        ]
        eval_stems = {
            stem
            for s in eval_symbols
            if (
                stem := self._canonical_file_stem(
                    files_by_id[s.file_id].file_path,
                    repo_name=files_by_id[s.file_id].repo_name,
                )
            )
            is not None
        }
        train_symbols = [
            s
            for s in valid_symbols
            if not any(
                files_by_id[s.file_id].file_path.startswith(p) for p in CODE_EVAL_MODULE_PREFIXES
            )
            and self._canonical_file_stem(
                files_by_id[s.file_id].file_path,
                repo_name=files_by_id[s.file_id].repo_name,
            )
            not in eval_stems
        ]

        valid_target_count = max(1, round(num_samples * (1.0 - self.train_split_ratio)))
        train_target_count = num_samples - valid_target_count

        valid_bounce_target = round(valid_target_count * TARGET_BOUNCE_BACK_RATIO)
        train_bounce_target = round(train_target_count * TARGET_BOUNCE_BACK_RATIO)

        telemetry_misses = self.get_execution_telemetry_misses(target_domain)
        if not telemetry_misses:
            telemetry_misses = self.generate_seed_telemetry_misses_if_empty(
                train_symbols,
                ast_edges,
                files_by_id,
                count=15,
                domain_id=target_domain,
            )

        train_examples = self._generate_code_split(
            pool_symbols=train_symbols,
            all_edges=ast_edges,
            files_by_id=files_by_id,
            target_count=train_target_count,
            target_bounce_backs=train_bounce_target,
            flywheel_misses=telemetry_misses,
            domain_id=target_domain,
        )

        valid_examples = self._generate_code_split(
            pool_symbols=eval_symbols,
            all_edges=ast_edges,
            files_by_id=files_by_id,
            target_count=valid_target_count,
            target_bounce_backs=valid_bounce_target,
            flywheel_misses=None,
            domain_id=target_domain,
            isolate_module_groups=True,
        )

        logger.info(
            "Code scout distillation complete (%s): %d train, %d valid",
            target_domain,
            len(train_examples),
            len(valid_examples),
        )
        return train_examples, valid_examples

    @staticmethod
    def _code_module_group(file_path: str) -> str:
        return code_module_group(file_path)

    @staticmethod
    def _canonical_file_stem(file_path: str, repo_name: str = "") -> str | None:
        return canonical_file_stem(file_path, repo_name=repo_name)

    def _generate_code_split(
        self,
        pool_symbols: list[ASTSymbolRecord],
        all_edges: list[ASTEdgeRecord],
        files_by_id: dict[UUID, CodeFileRecord],
        target_count: int,
        target_bounce_backs: int,
        flywheel_misses: list[ContextMissEvent] | None = None,
        domain_id: str | None = None,
        isolate_module_groups: bool = False,
    ) -> list[dict[str, Any]]:
        target_domain = domain_id or self.code_domain_id
        split_examples: list[dict[str, Any]] = []
        symbols_by_id = {s.symbol_id: s for s in pool_symbols}
        symbols_by_qname = {s.qualified_name: s for s in pool_symbols}
        symbols_by_short = {s.qualified_name.split(".")[-1]: s for s in pool_symbols}

        if flywheel_misses:
            for miss_event in flywheel_misses:
                if len(split_examples) >= target_count - target_bounce_backs:
                    break
                sym = symbols_by_qname.get(miss_event.missing_symbol) or symbols_by_short.get(
                    miss_event.missing_symbol.split(".")[-1]
                )
                if sym is not None:
                    f_rec = files_by_id[sym.file_id]
                    if f_rec.line_count < 1 or sym.start_line > f_rec.line_count:
                        continue
                    effective_end = min(sym.end_line, f_rec.line_count)
                    if effective_end < sym.start_line:
                        continue
                    val_prompt = (
                        f"Resolve missing compiler dependency `{sym.qualified_name}` needed for "
                        f"{miss_event.reason}. Locate the exact AST code slice in the repository."
                    )
                    prompt = (
                        f"{val_prompt}\n"
                        f"Retrieved AST Candidate: [repo={f_rec.repo_name} | "
                        f"file={f_rec.file_path} | symbol={sym.qualified_name} | "
                        f"lines={sym.start_line}-{effective_end} | intent=reference_only]"
                    )
                    ptr = CodeSlicePointer(
                        repo_name=f_rec.repo_name,
                        file_path=f_rec.file_path,
                        start_line=sym.start_line,
                        end_line=effective_end,
                        qualified_symbol=sym.qualified_name,
                        selection_reason=f"Flywheel resolved miss: {miss_event.reason}",
                        modification_intent=ModificationIntent.REFERENCE_ONLY,
                    )
                    v_slice = self.slicer.slice_pointer(ptr, f_rec)
                    rep = self.validator.validate(
                        code_slices=[v_slice],
                        user_prompt=val_prompt,
                        domain_id=target_domain,
                        normalized_rrf_score=0.90,
                    )
                    if rep.passed:
                        split_examples.append(
                            {
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {
                                        "role": "assistant",
                                        "content": json.dumps([ptr.model_dump()], indent=2),
                                    },
                                ]
                            }
                        )

        edge_pairs: list[tuple[ASTSymbolRecord, ASTSymbolRecord]] = []
        for edge in all_edges:
            src_sym = symbols_by_id.get(edge.source_symbol_id)
            tgt_sym = symbols_by_qname.get(edge.target_qualified_name) or symbols_by_short.get(
                edge.target_qualified_name.split(".")[-1]
            )
            if (
                src_sym is not None
                and tgt_sym is not None
                and src_sym.symbol_id != tgt_sym.symbol_id
                and (
                    not isolate_module_groups
                    or self._code_module_group(files_by_id[src_sym.file_id].file_path)
                    == self._code_module_group(files_by_id[tgt_sym.file_id].file_path)
                )
            ):
                edge_pairs.append((src_sym, tgt_sym))

        if len(edge_pairs) < target_bounce_backs and len(pool_symbols) >= 2:
            shuffled_p = list(pool_symbols)
            self._rng.shuffle(shuffled_p)
            if isolate_module_groups:
                by_mod: dict[str, list[ASTSymbolRecord]] = {}
                for s_item in shuffled_p:
                    mod_grp = self._code_module_group(files_by_id[s_item.file_id].file_path)
                    by_mod.setdefault(mod_grp, []).append(s_item)
                for mod_syms in by_mod.values():
                    for i in range(len(mod_syms) - 1):
                        if len(edge_pairs) >= target_bounce_backs:
                            break
                        edge_pairs.append((mod_syms[i], mod_syms[i + 1]))
            else:
                for i in range(len(shuffled_p) - 1):
                    if len(edge_pairs) >= target_bounce_backs:
                        break
                    edge_pairs.append((shuffled_p[i], shuffled_p[i + 1]))

        bounce_back_count = 0
        pair_idx = 0

        while bounce_back_count < target_bounce_backs and pair_idx < len(edge_pairs):
            src_sym, dep_sym = edge_pairs[pair_idx]
            pair_idx += 1
            f_src = files_by_id[src_sym.file_id]
            f_dep = files_by_id[dep_sym.file_id]

            if f_src.line_count < 1 or src_sym.start_line > f_src.line_count:
                continue
            src_end = min(src_sym.end_line, f_src.line_count)
            if src_end < src_sym.start_line:
                continue

            if f_dep.line_count < 1 or dep_sym.start_line > f_dep.line_count:
                continue
            dep_end = min(dep_sym.end_line, f_dep.line_count)
            if dep_end < dep_sym.start_line:
                continue

            clean_src = src_sym.qualified_name.split(".")[-1]
            clean_dep = dep_sym.qualified_name.split(".")[-1]

            val_user_prompt = (
                f"Refactor `{clean_src}` to integrate dependency `{clean_dep}` in "
                f"`{f_src.file_path}` and `{f_dep.file_path}`."
            )
            user_prompt = (
                f"{val_user_prompt}\n"
                f"Retrieved AST Candidate 1: [repo={f_src.repo_name} | file={f_src.file_path} | "
                f"symbol={src_sym.qualified_name} | lines={src_sym.start_line}-{src_end} "
                f"| intent=modify_target]\n"
                f"Retrieved AST Candidate 2: [repo={f_dep.repo_name} | file={f_dep.file_path} | "
                f"symbol={dep_sym.qualified_name} | lines={dep_sym.start_line}-{dep_end} "
                f"| intent=imported_type]"
            )
            ptr_src = CodeSlicePointer(
                repo_name=f_src.repo_name,
                file_path=f_src.file_path,
                start_line=src_sym.start_line,
                end_line=src_end,
                qualified_symbol=src_sym.qualified_name,
                selection_reason=f"Target primary symbol {clean_src}",
                modification_intent=ModificationIntent.MODIFY_TARGET,
            )
            ptr_dep = CodeSlicePointer(
                repo_name=f_dep.repo_name,
                file_path=f_dep.file_path,
                start_line=dep_sym.start_line,
                end_line=dep_end,
                qualified_symbol=dep_sym.qualified_name,
                selection_reason=f"Resolved internal dependency {clean_dep}",
                modification_intent=ModificationIntent.IMPORTED_TYPE,
            )

            v_slice_src = self.slicer.slice_pointer(ptr_src, f_src)
            fail_report = self.validator.validate(
                code_slices=[v_slice_src],
                user_prompt=val_user_prompt,
                domain_id=target_domain,
                normalized_rrf_score=0.88,
            )
            base_feedback = fail_report.bounce_back_feedback or (
                "Pre-Flight Gate Validation FAILED ($0 Local Bounce-Back Required):\n"
                f"- Check 1 (Internal Symbol Resolution): Missing internal dependencies: "
                f"['{dep_sym.qualified_name}']. "
                "Please retrieve or auto-expand these symbols before "
                "invoking paid execution."
            )
            feedback = (
                f"{base_feedback}\n"
                f"Retrieved Missing AST Candidate: [repo={f_dep.repo_name} | "
                f"file={f_dep.file_path} | symbol={dep_sym.qualified_name} | "
                f"lines={dep_sym.start_line}-{dep_sym.end_line} | intent=imported_type]"
            )

            v_slice_dep = self.slicer.slice_pointer(ptr_dep, f_dep)
            pass_report = self.validator.validate(
                code_slices=[v_slice_src, v_slice_dep],
                user_prompt=val_user_prompt,
                domain_id=target_domain,
                normalized_rrf_score=0.88,
            )
            if pass_report.passed:
                split_examples.append(
                    {
                        "messages": [
                            {"role": "user", "content": user_prompt},
                            {
                                "role": "assistant",
                                "content": json.dumps([ptr_src.model_dump()], indent=2),
                            },
                            {"role": "user", "content": feedback},
                            {
                                "role": "assistant",
                                "content": json.dumps(
                                    [ptr_src.model_dump(), ptr_dep.model_dump()], indent=2
                                ),
                            },
                        ]
                    }
                )
                bounce_back_count += 1

        pool_shuffled = list(pool_symbols)
        self._rng.shuffle(pool_shuffled)
        if isolate_module_groups and len(pool_shuffled) >= 2:
            mod_buckets: dict[str, list[ASTSymbolRecord]] = {}
            for s_item in pool_shuffled:
                mod_grp = self._code_module_group(files_by_id[s_item.file_id].file_path)
                mod_buckets.setdefault(mod_grp, []).append(s_item)
            if len(mod_buckets) >= 2:
                interleaved: list[ASTSymbolRecord] = []
                bucket_lists = list(mod_buckets.values())
                max_b = max(len(b) for b in bucket_lists)
                for b_i in range(max_b):
                    for b_list in bucket_lists:
                        if b_i < len(b_list):
                            interleaved.append(b_list[b_i])
                pool_shuffled = interleaved
        sym_idx = 0
        max_attempts = max(100, target_count * 20)
        attempts = 0

        while len(split_examples) < target_count and pool_shuffled and attempts < max_attempts:
            attempts += 1
            sym = pool_shuffled[sym_idx % len(pool_shuffled)]
            sym_idx += 1
            f_rec = files_by_id[sym.file_id]
            if f_rec.line_count < 1 or sym.start_line > f_rec.line_count:
                continue
            effective_end = min(sym.end_line, f_rec.line_count)
            if effective_end < sym.start_line:
                continue
            short_name = sym.qualified_name.split(".")[-1]
            val_prompt = (
                f"Localize the AST code slice for `{short_name}` in `{f_rec.file_path}` "
                "to review implementation logic and performance."
            )
            prompt = (
                f"{val_prompt}\n"
                f"Retrieved AST Candidate: [repo={f_rec.repo_name} | "
                f"file={f_rec.file_path} | symbol={sym.qualified_name} | "
                f"lines={sym.start_line}-{effective_end} | intent=modify_target]"
            )
            ptr = CodeSlicePointer(
                repo_name=f_rec.repo_name,
                file_path=f_rec.file_path,
                start_line=sym.start_line,
                end_line=effective_end,
                qualified_symbol=sym.qualified_name,
                selection_reason=f"Identified symbol {short_name} for requested inspection",
                modification_intent=ModificationIntent.MODIFY_TARGET,
            )
            v_slice = self.slicer.slice_pointer(ptr, f_rec)
            pass_report = self.validator.validate(
                code_slices=[v_slice],
                user_prompt=val_prompt,
                domain_id=target_domain,
                normalized_rrf_score=0.88,
            )
            if pass_report.passed:
                split_examples.append(
                    {
                        "messages": [
                            {"role": "user", "content": prompt},
                            {
                                "role": "assistant",
                                "content": json.dumps([ptr.model_dump()], indent=2),
                            },
                        ]
                    }
                )

        return split_examples
