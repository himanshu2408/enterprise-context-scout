"""Bounded 2-hop AST dependency closure engine enforcing SEC-03 and completeness-first defaults."""

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Final, Protocol
from uuid import UUID

from context_scout.ast_engine.models import ASTExpansionCandidate, ASTExpansionResult
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTNeighborhoodRecord,
    ASTSymbolRecord,
    CodeFileRecord,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    ModificationIntent,
    PrincipalContext,
)

logger = logging.getLogger(__name__)


class ScoutGraphRepository(Protocol):
    """Protocol for graph repositories supporting visible symbol, file, and edge queries."""

    def list_visible_code_files(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[CodeFileRecord]: ...

    def list_visible_ast_symbols(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTSymbolRecord]: ...

    def list_visible_ast_edges(
        self, principal: PrincipalContext, domain_id: str
    ) -> list[ASTEdgeRecord]: ...

    def traverse_1hop_neighborhood(
        self,
        principal: PrincipalContext,
        domain_id: str,
        focus_symbol_id: UUID | str,
        max_direct_callers: int = 3,
    ) -> list[ASTNeighborhoodRecord]: ...


@dataclass(frozen=True)
class ContextCompletenessConfig:
    """Configuration for completeness-first AST closure and ContextPack sizing."""

    max_direct_callers_per_symbol: int = 8
    max_expansion_token_budget: int = 10_000
    max_pack_token_budget: int = 18_000
    skeletonize_class_line_threshold: int = 450
    enable_two_hop_type_closure: bool = True


class ASTDependencyExpander:
    """Bounded 2-hop AST dependency closure engine enforcing SEC-03."""

    MAX_DIRECT_CALLERS_PER_SYMBOL: Final[int] = 8
    MAX_EXPANSION_TOKEN_BUDGET: Final[int] = 10_000

    def __init__(
        self,
        max_direct_callers: int | None = None,
        max_expansion_token_budget: int | None = None,
        completeness_config: ContextCompletenessConfig | None = None,
    ) -> None:
        self.completeness_config = completeness_config or ContextCompletenessConfig()
        self.max_direct_callers = (
            max_direct_callers
            if max_direct_callers is not None
            else self.completeness_config.max_direct_callers_per_symbol
        )
        self.max_expansion_token_budget = (
            max_expansion_token_budget
            if max_expansion_token_budget is not None
            else self.completeness_config.max_expansion_token_budget
        )

    def estimate_tokens(self, text: str) -> int:
        """Deterministic integer token estimation using subword-adjusted regex chunks."""
        if not text:
            return 0
        tokens = re.findall(r"\w+|[^\w\s]", text)
        bpe_estimate = sum(max(1, (len(t) + 3) // 4) for t in tokens)
        return max(1, bpe_estimate)

    def expand_1hop(
        self,
        focus_symbol: ASTSymbolRecord,
        repo: ScoutGraphRepository,
        principal: PrincipalContext,
        domain_id: str,
    ) -> ASTExpansionResult:
        """Performs bounded 1-hop AST closure under RLS and SEC-03 token budget."""
        if hasattr(repo, "traverse_1hop_neighborhood"):
            try:
                neighbors = repo.traverse_1hop_neighborhood(
                    principal, domain_id, focus_symbol.symbol_id, self.max_direct_callers
                )
                if neighbors:
                    return self._build_result_from_neighbors(focus_symbol, neighbors)
            except Exception as exc:
                logger.warning(
                    "1-hop neighborhood CTE failed (%s): %s; using in-memory closure",
                    type(exc).__name__,
                    exc,
                )

        visible_symbols = {
            s.symbol_id: s for s in repo.list_visible_ast_symbols(principal, domain_id)
        }
        visible_files = {f.file_id: f for f in repo.list_visible_code_files(principal, domain_id)}
        if hasattr(repo, "list_visible_ast_edges_for_symbols"):
            edge_sym_ids = [focus_symbol.symbol_id]
            if focus_symbol.symbol_kind == "class":
                cls_prefix = f"{focus_symbol.qualified_name}."
                edge_sym_ids.extend(
                    s.symbol_id
                    for s in visible_symbols.values()
                    if s.file_id == focus_symbol.file_id and s.qualified_name.startswith(cls_prefix)
                )
            visible_edges = repo.list_visible_ast_edges_for_symbols(
                principal, domain_id, edge_sym_ids, include_target_matches=True
            )
        else:
            visible_edges = repo.list_visible_ast_edges(principal, domain_id)
        focus_file_rec = visible_files.get(focus_symbol.file_id)
        focus_repo_name = focus_file_rec.repo_name if focus_file_rec is not None else None

        def _resolve_symbol_scoped(
            edge_target_id: UUID | None,
            edge_target_qual: str,
            *,
            allow_cross_repo: bool = False,
            edge_target_repo_qual: str | None = None,
        ) -> ASTSymbolRecord | None:
            if edge_target_id and edge_target_id in visible_symbols:
                cand_direct = visible_symbols[edge_target_id]
                cand_f = visible_files.get(cand_direct.file_id)
                if (
                    allow_cross_repo
                    or focus_repo_name is None
                    or cand_f is None
                    or cand_f.repo_name == focus_repo_name
                ):
                    return cand_direct
            if allow_cross_repo:
                if edge_target_repo_qual:
                    for s in visible_symbols.values():
                        sf = visible_files.get(s.file_id)
                        rqid = s.repo_qualified_id or (
                            f"{sf.repo_name}::{s.qualified_name}" if sf else s.qualified_name
                        )
                        if rqid == edge_target_repo_qual:
                            return s
                for s in visible_symbols.values():
                    if s.qualified_name == edge_target_qual:
                        return s
            rel_suffix = edge_target_qual.lstrip(".")
            target_clean = edge_target_qual.split(".")[-1]
            # Pass 1: Same file
            for s in visible_symbols.values():
                if s.file_id == focus_symbol.file_id and (
                    s.qualified_name == rel_suffix
                    or s.qualified_name.endswith("." + rel_suffix)
                    or s.qualified_name.split(".")[-1] == target_clean
                ):
                    return s
            # Pass 2: Same repository (qualified suffix match first, then short name)
            if focus_repo_name is not None:
                for s in visible_symbols.values():
                    sf = visible_files.get(s.file_id)
                    if (
                        sf is not None
                        and sf.repo_name == focus_repo_name
                        and (
                            s.qualified_name == rel_suffix
                            or s.qualified_name.endswith("." + rel_suffix)
                        )
                    ):
                        return s
                for s in visible_symbols.values():
                    sf = visible_files.get(s.file_id)
                    if (
                        sf is not None
                        and sf.repo_name == focus_repo_name
                        and (
                            s.qualified_name == edge_target_qual
                            or s.qualified_name.split(".")[-1] == target_clean
                        )
                    ):
                        return s
                return None
            # Fallback when focus_repo_name is unknown
            for s in visible_symbols.values():
                if s.qualified_name == rel_suffix or s.qualified_name.endswith("." + rel_suffix):
                    return s
            for s in visible_symbols.values():
                if (
                    s.qualified_name == edge_target_qual
                    or s.qualified_name.split(".")[-1] == target_clean
                ):
                    return s
            return None

        # 1. Collect Tier 1: Imported Types & Internal Calls (USES_TYPE, IMPORTS, CALLS)
        family_ids: set[UUID] = {focus_symbol.symbol_id}
        family_qnames: set[str] = {focus_symbol.qualified_name}
        if focus_symbol.symbol_kind == "class":
            prefix = f"{focus_symbol.qualified_name}."
            for sym in visible_symbols.values():
                if sym.file_id == focus_symbol.file_id and sym.qualified_name.startswith(prefix):
                    family_ids.add(sym.symbol_id)
                    family_qnames.add(sym.qualified_name)

        type_candidates: list[ASTExpansionCandidate] = []
        seen_type_sym_ids: set[UUID] = set(family_ids)

        def _append_type_candidate(
            target_sym: ASTSymbolRecord,
            edge_kind: str,
            depth: int = 1,
        ) -> None:
            if target_sym.symbol_id in seen_type_sym_ids:
                return
            if target_sym.file_id not in visible_files:
                return
            seen_type_sym_ids.add(target_sym.symbol_id)
            f_rec = visible_files[target_sym.file_id]
            end_l = target_sym.end_line
            span_lines = target_sym.end_line - target_sym.start_line
            if (
                self.max_expansion_token_budget <= 2000
                and (
                    edge_kind in ("IMPORTS", "INHERITS")
                    or (edge_kind == "USES_TYPE" and focus_symbol.symbol_kind == "type_alias")
                )
                and span_lines > 30
            ) or (
                span_lines > 80
                and (edge_kind == "IMPORTS" or (depth >= 2 and edge_kind == "INHERITS"))
            ):
                end_l = min(target_sym.end_line, target_sym.start_line + 24)
            s_lines = f_rec.raw_content.splitlines()[target_sym.start_line - 1 : end_l]
            est = self.estimate_tokens("\n".join(s_lines))
            type_candidates.append(
                ASTExpansionCandidate(
                    symbol=target_sym,
                    edge_kind=edge_kind,
                    intent=ModificationIntent.IMPORTED_TYPE,
                    start_line=target_sym.start_line,
                    end_line=end_l,
                    estimated_tokens=est,
                    file_path=f_rec.file_path,
                    diversity_key=f_rec.file_path,
                )
            )

        hop1_type_syms: list[ASTSymbolRecord] = []
        _outward_dep_kinds = (
            "USES_TYPE",
            "IMPORTS",
            "INHERITS",
            "PROVISIONED_BY",
            "DISPATCHES",
            "SELECTS",
            "DOCUMENTS_COMPONENT",
            "OWNED_BY_TEAM",
            "PART_OF_SYSTEM",
            "PUBLISHES_EVENT",
            "SUBSCRIBES_EVENT",
            "READS_TABLE",
            "WRITES_TABLE",
            "RENDERS_TEMPLATE",
            "IMPLEMENTS_SPEC",
            "IMPLEMENTS_ISSUE",
            "BINDS_SERVICE_ACCOUNT",
            "ACCESSES_SECRET",
        )
        for edge in visible_edges:
            if edge.source_symbol_id in family_ids and (
                edge.edge_kind in _outward_dep_kinds
                or (edge.edge_kind == "CALLS" and edge.target_symbol_id is not None)
            ):
                target_sym = _resolve_symbol_scoped(
                    edge.target_symbol_id,
                    edge.target_qualified_name,
                    allow_cross_repo=edge.is_cross_repo,
                    edge_target_repo_qual=edge.target_repo_qualified_id,
                )
                if target_sym and target_sym.file_id in visible_files:
                    if (
                        edge.edge_kind == "CALLS"
                        and not edge.is_cross_repo
                        and target_sym.file_id != focus_symbol.file_id
                    ):
                        continue
                    _append_type_candidate(target_sym, edge.edge_kind)
                    if (
                        edge.edge_kind in ("USES_TYPE", "INHERITS", "IMPORTS")
                        and not edge.is_cross_repo
                    ):
                        hop1_type_syms.append(target_sym)

        # 1b. Transitive 2-hop schema/type/inheritance closure within the same repository
        # (e.g. SQL POLICY -> TABLE -> FK TABLE, Function -> DTO -> BaseDTO across files,
        # or Class -> ParentClass -> GrandparentInterface)
        if self.completeness_config.enable_two_hop_type_closure:
            for h1_sym in hop1_type_syms:
                for edge in visible_edges:
                    if edge.source_symbol_id == h1_sym.symbol_id and edge.edge_kind in (
                        "USES_TYPE",
                        "INHERITS",
                        "IMPORTS",
                    ):
                        h2_sym = _resolve_symbol_scoped(
                            edge.target_symbol_id, edge.target_qualified_name
                        )
                        if h2_sym is not None and h2_sym.file_id in visible_files:
                            h2_file = visible_files[h2_sym.file_id]
                            same_repo = (
                                focus_repo_name is None or h2_file.repo_name == focus_repo_name
                            )
                            is_valid_2hop = (
                                h2_sym.file_id == focus_symbol.file_id
                                or edge.edge_kind == "INHERITS"
                                or (
                                    h1_sym.symbol_kind
                                    in ("class", "interface", "type_alias", "function")
                                    and h2_sym.symbol_kind
                                    in (
                                        "class",
                                        "interface",
                                        "type_alias",
                                        "constant",
                                        "variable",
                                    )
                                )
                            )
                            if same_repo and is_valid_2hop:
                                _append_type_candidate(h2_sym, edge.edge_kind, depth=2)

        # 1c. Same-file body-referenced types, classes, tables, constants, and helper functions
        # (catches snake_case state vars: cancel_scope -> CancelScope, _task_states -> TaskState)
        if focus_file_rec is not None:
            focus_lines = focus_file_rec.raw_content.splitlines()[
                max(0, focus_symbol.start_line - 1) : focus_symbol.end_line
            ]
            focus_body_text = "\n".join(focus_lines)
            focus_body_lower = focus_body_text.lower()
            same_file_syms = [
                s
                for s in visible_symbols.values()
                if s.file_id == focus_symbol.file_id
                and s.symbol_id != focus_symbol.symbol_id
                and s.symbol_kind
                in ("class", "interface", "type_alias", "function", "constant", "variable")
            ]
            for sf_sym in sorted(same_file_syms, key=lambda x: x.start_line):
                short_n = sf_sym.qualified_name.split(".")[-1]
                if len(short_n) < 3:
                    continue
                snake_n = re.sub(r"(?<!^)(?=[A-Z])", "_", short_n).lower()
                sym_span = sf_sym.end_line - sf_sym.start_line + 1
                exact_body_match = bool(re.search(rf"\b{re.escape(short_n)}\b", focus_body_text))
                is_referenced_in_body = exact_body_match or (
                    sf_sym.symbol_kind in ("class", "interface", "type_alias")
                    and len(snake_n) >= 4
                    and snake_n in focus_body_lower
                )
                is_compact_same_file_schema = (
                    sf_sym.symbol_kind in ("class", "interface", "type_alias")
                    and focus_file_rec.line_count <= 80
                    and sym_span <= 30
                )
                if is_referenced_in_body or is_compact_same_file_schema:
                    _append_type_candidate(sf_sym, "USES_TYPE")

        # Deterministic sort for type candidates (same-file USES_TYPE first)
        type_candidates.sort(
            key=lambda c: (
                0
                if (
                    c.symbol.file_id == focus_symbol.file_id
                    and c.edge_kind in ("USES_TYPE", "INHERITS")
                )
                else 1,
                0 if c.edge_kind in ("USES_TYPE", "IMPORTS", "INHERITS") else 1,
                c.file_path,
                c.start_line,
                c.symbol.qualified_name,
            )
        )

        # 2. Collect Tier 2: Direct Callers & Cross-Repo Dependents
        focus_rqid = focus_symbol.repo_qualified_id or (
            f"{focus_repo_name}::{focus_symbol.qualified_name}"
            if focus_repo_name
            else focus_symbol.qualified_name
        )
        _incoming_cross_kinds = (
            "CALLS",
            "USES_TYPE",
            "PROVISIONED_BY",
            "DOCUMENTS_COMPONENT",
            "PUBLISHES_EVENT",
            "SUBSCRIBES_EVENT",
            "READS_TABLE",
            "WRITES_TABLE",
            "RENDERS_TEMPLATE",
            "IMPLEMENTS_SPEC",
            "IMPLEMENTS_ISSUE",
            "BINDS_SERVICE_ACCOUNT",
            "ACCESSES_SECRET",
        )
        family_short_names = {
            qn.split(".")[-1] for qn in family_qnames if not qn.endswith(".__init__")
        }
        caller_edges = [
            e
            for e in visible_edges
            if e.source_symbol_id not in family_ids
            and (
                e.edge_kind == "CALLS" or (e.is_cross_repo and e.edge_kind in _incoming_cross_kinds)
            )
            and (
                e.target_symbol_id in family_ids
                or (e.target_repo_qualified_id and e.target_repo_qualified_id == focus_rqid)
                or e.target_qualified_name in family_qnames
                or (
                    not e.is_cross_repo
                    and e.target_qualified_name.split(".")[-1] in family_short_names
                )
            )
        ]

        raw_caller_candidates: list[ASTExpansionCandidate] = []
        for edge in caller_edges:
            caller_sym = visible_symbols.get(edge.source_symbol_id)
            if caller_sym and caller_sym.file_id in visible_files:
                f_rec = visible_files[caller_sym.file_id]
                if (
                    not edge.is_cross_repo
                    and focus_repo_name is not None
                    and f_rec.repo_name != focus_repo_name
                ):
                    continue
                if (caller_sym.end_line - caller_sym.start_line) <= 35:
                    start_l = caller_sym.start_line
                    end_l = caller_sym.end_line
                else:
                    call_line = self._find_call_site_line(
                        f_rec.raw_content, caller_sym, focus_symbol.qualified_name
                    )
                    start_l = max(caller_sym.start_line, call_line - 5)
                    end_l = min(caller_sym.end_line, call_line + 5)
                snippet_lines = f_rec.raw_content.splitlines()[start_l - 1 : end_l]
                est = self.estimate_tokens("\n".join(snippet_lines))
                raw_caller_candidates.append(
                    ASTExpansionCandidate(
                        symbol=caller_sym,
                        edge_kind=edge.edge_kind,
                        intent=ModificationIntent.DIRECT_CALLER,
                        start_line=start_l,
                        end_line=end_l,
                        estimated_tokens=est,
                        file_path=f_rec.file_path,
                        diversity_key=f_rec.file_path,
                    )
                )

        focus_file_path = (
            visible_files[focus_symbol.file_id].file_path
            if focus_symbol.file_id in visible_files
            else ""
        )
        selected_callers = self._select_diverse_callers(
            raw_caller_candidates,
            limit=self.max_direct_callers,
            focus_file_path=focus_file_path,
        )

        # 3. Collect Tier 3: Associated Test Fixture (TESTED_BY edge or naming convention)
        test_candidate = self._resolve_test_fixture(
            focus_symbol=focus_symbol,
            visible_edges=visible_edges,
            visible_symbols=visible_symbols,
            visible_files=visible_files,
        )

        # 4. Budget Accumulation & Cutoff Logic (enforcing MAX_EXPANSION_TOKEN_BUDGET)
        # Interleaves primary types with at least 1 direct caller so a long type list
        # never starves call-site contract visibility to zero when modifying signatures.
        accumulated_tokens = 0
        budget_exhausted = False
        dropped_count = 0

        type_slices: list[CodeSlicePointer] = []
        caller_slices: list[CodeSlicePointer] = []
        test_slices: list[CodeSlicePointer] = []

        all_candidates_ordered: list[tuple[ASTExpansionCandidate, list[CodeSlicePointer]]] = []
        primary_types = [(c, type_slices) for c in type_candidates[:2]]
        secondary_types = [(c, type_slices) for c in type_candidates[2:]]
        primary_caller = [(c, caller_slices) for c in selected_callers[:1]]
        secondary_callers = [(c, caller_slices) for c in selected_callers[1:]]
        all_candidates_ordered.extend(primary_types)
        all_candidates_ordered.extend(primary_caller)
        all_candidates_ordered.extend(secondary_types)
        all_candidates_ordered.extend(secondary_callers)
        if test_candidate:
            all_candidates_ordered.append((test_candidate, test_slices))

        for cand, target_list in all_candidates_ordered:
            if accumulated_tokens + cand.estimated_tokens <= self.max_expansion_token_budget:
                target_list.append(
                    CodeSlicePointer(
                        repo_name=visible_files[cand.symbol.file_id].repo_name,
                        file_path=cand.file_path,
                        start_line=cand.start_line,
                        end_line=cand.end_line,
                        qualified_symbol=cand.symbol.qualified_name,
                        selection_reason=(
                            f"1-hop {cand.edge_kind} dependency for {focus_symbol.qualified_name}"
                        ),
                        modification_intent=cand.intent,
                    )
                )
                accumulated_tokens += cand.estimated_tokens
            else:
                budget_exhausted = True
                dropped_count += 1

        return ASTExpansionResult(
            focus_symbol=focus_symbol,
            imported_type_slices=type_slices,
            caller_slices=caller_slices,
            test_fixture_slices=test_slices,
            total_expansion_tokens=accumulated_tokens,
            budget_exhausted=budget_exhausted,
            dropped_candidates_count=dropped_count,
        )

    def _build_result_from_neighbors(
        self,
        focus_symbol: ASTSymbolRecord,
        neighbors: list[ASTNeighborhoodRecord],
    ) -> ASTExpansionResult:
        type_candidates: list[ASTExpansionCandidate] = []
        raw_caller_candidates: list[ASTExpansionCandidate] = []
        test_candidates: list[ASTExpansionCandidate] = []

        for rec in neighbors:
            if not self.completeness_config.enable_two_hop_type_closure and rec.depth > 1:
                continue
            if rec.intent_role == "test_fixture" or rec.edge_kind == "TESTED_BY":
                start_l = rec.symbol.start_line
                end_l = (
                    min(rec.symbol.end_line, rec.symbol.start_line + 35)
                    if self.max_expansion_token_budget <= 2000
                    else rec.symbol.end_line
                )
                snippet_lines = rec.file.raw_content.splitlines()[start_l - 1 : end_l]
                est = self.estimate_tokens("\n".join(snippet_lines))
                test_candidates.append(
                    ASTExpansionCandidate(
                        symbol=rec.symbol,
                        edge_kind="TESTED_BY",
                        intent=ModificationIntent.TEST_FIXTURE,
                        start_line=start_l,
                        end_line=end_l,
                        estimated_tokens=est,
                        file_path=rec.file.file_path,
                        diversity_key=rec.file.file_path,
                    )
                )
            elif rec.intent_role == "imported_type":
                end_l = rec.symbol.end_line
                span_lines = rec.symbol.end_line - rec.symbol.start_line
                if (
                    self.max_expansion_token_budget <= 2000
                    and (
                        rec.edge_kind in ("IMPORTS", "INHERITS")
                        or (
                            rec.edge_kind == "USES_TYPE"
                            and focus_symbol.symbol_kind == "type_alias"
                        )
                    )
                    and span_lines > 30
                ) or (
                    span_lines > 80
                    and (
                        rec.edge_kind == "IMPORTS"
                        or (rec.depth >= 2 and rec.edge_kind == "INHERITS")
                    )
                ):
                    end_l = min(rec.symbol.end_line, rec.symbol.start_line + 24)
                s_lines = rec.file.raw_content.splitlines()[rec.symbol.start_line - 1 : end_l]
                est = self.estimate_tokens("\n".join(s_lines))
                type_candidates.append(
                    ASTExpansionCandidate(
                        symbol=rec.symbol,
                        edge_kind=rec.edge_kind,
                        intent=ModificationIntent.IMPORTED_TYPE,
                        start_line=rec.symbol.start_line,
                        end_line=end_l,
                        estimated_tokens=est,
                        file_path=rec.file.file_path,
                        diversity_key=rec.file.file_path,
                    )
                )
            elif rec.intent_role == "direct_caller":
                call_line = self._find_call_site_line(
                    rec.file.raw_content, rec.symbol, focus_symbol.qualified_name
                )
                start_l = max(rec.symbol.start_line, call_line - 5)
                end_l = min(rec.symbol.end_line, call_line + 5)
                snippet_lines = rec.file.raw_content.splitlines()[start_l - 1 : end_l]
                est = self.estimate_tokens("\n".join(snippet_lines))
                raw_caller_candidates.append(
                    ASTExpansionCandidate(
                        symbol=rec.symbol,
                        edge_kind=rec.edge_kind or "CALLS",
                        intent=ModificationIntent.DIRECT_CALLER,
                        start_line=start_l,
                        end_line=end_l,
                        estimated_tokens=est,
                        file_path=rec.file.file_path,
                        diversity_key=rec.file.file_path,
                    )
                )

        selected_callers = self._select_diverse_callers(
            raw_caller_candidates,
            limit=self.max_direct_callers,
            focus_file_path="",
        )
        test_candidate = test_candidates[0] if test_candidates else None

        accumulated_tokens = 0
        budget_exhausted = False
        dropped_count = 0

        type_slices: list[CodeSlicePointer] = []
        caller_slices: list[CodeSlicePointer] = []
        test_slices: list[CodeSlicePointer] = []

        all_candidates_ordered: list[tuple[ASTExpansionCandidate, list[CodeSlicePointer]]] = []
        primary_types = [(c, type_slices) for c in type_candidates[:2]]
        secondary_types = [(c, type_slices) for c in type_candidates[2:]]
        primary_caller = [(c, caller_slices) for c in selected_callers[:1]]
        secondary_callers = [(c, caller_slices) for c in selected_callers[1:]]
        all_candidates_ordered.extend(primary_types)
        all_candidates_ordered.extend(primary_caller)
        all_candidates_ordered.extend(secondary_types)
        all_candidates_ordered.extend(secondary_callers)
        if test_candidate:
            all_candidates_ordered.append((test_candidate, test_slices))

        file_map = {rec.symbol.symbol_id: rec.file for rec in neighbors}

        for cand, target_list in all_candidates_ordered:
            f_rec = file_map.get(cand.symbol.symbol_id)
            repo_name = f_rec.repo_name if f_rec else ""
            if accumulated_tokens + cand.estimated_tokens <= self.max_expansion_token_budget:
                target_list.append(
                    CodeSlicePointer(
                        repo_name=repo_name,
                        file_path=cand.file_path,
                        start_line=cand.start_line,
                        end_line=cand.end_line,
                        qualified_symbol=cand.symbol.qualified_name,
                        selection_reason=(
                            f"1-hop {cand.edge_kind} dependency for {focus_symbol.qualified_name}"
                        ),
                        modification_intent=cand.intent,
                    )
                )
                accumulated_tokens += cand.estimated_tokens
            else:
                budget_exhausted = True
                dropped_count += 1

        return ASTExpansionResult(
            focus_symbol=focus_symbol,
            imported_type_slices=type_slices,
            caller_slices=caller_slices,
            test_fixture_slices=test_slices,
            total_expansion_tokens=accumulated_tokens,
            budget_exhausted=budget_exhausted,
            dropped_candidates_count=dropped_count,
        )

    def _find_call_site_line(
        self, raw_content: str, caller_sym: ASTSymbolRecord, target_qualified_name: str
    ) -> int:
        """Finds the line number within caller_sym where target is invoked."""
        target_name = target_qualified_name.split(".")[-1]
        lines = raw_content.splitlines()[caller_sym.start_line - 1 : caller_sym.end_line]
        call_pattern = re.compile(rf"\b{re.escape(target_name)}\s*\(")
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if call_pattern.search(line) and not stripped.startswith(('"""', "'''", "*", "#")):
                return caller_sym.start_line + idx
        pattern = re.compile(rf"\b{re.escape(target_name)}\b")
        for idx, line in enumerate(lines):
            if pattern.search(line):
                return caller_sym.start_line + idx
        return caller_sym.start_line

    def _select_diverse_callers(
        self,
        candidates: list[ASTExpansionCandidate],
        limit: int,
        focus_file_path: str,
    ) -> list[ASTExpansionCandidate]:
        """Ranks callers by call-site diversity across files using round-robin selection."""
        if len(candidates) <= limit:
            return sorted(
                candidates,
                key=lambda c: (
                    c.file_path == focus_file_path,
                    c.file_path,
                    c.start_line,
                ),
            )

        # Deduplicate multiple calls within the exact same function to maximize diversity
        deduped: dict[tuple[UUID, int], ASTExpansionCandidate] = {}
        for c in candidates:
            key = (c.symbol.symbol_id, c.start_line)
            if key not in deduped:
                deduped[key] = c
        candidates = list(deduped.values())

        by_file: dict[str, list[ASTExpansionCandidate]] = defaultdict(list)
        for c in candidates:
            by_file[c.file_path].append(c)

        for group in by_file.values():
            group.sort(key=lambda c: (c.start_line, c.symbol.qualified_name))

        # Order files: prefer distinct files from focus_file_path first
        ordered_files = sorted(
            by_file.keys(),
            key=lambda f: (f == focus_file_path, f),
        )

        selected: list[ASTExpansionCandidate] = []
        while len(selected) < limit and any(by_file.values()):
            for f in ordered_files:
                if by_file[f]:
                    selected.append(by_file[f].pop(0))
                    if len(selected) == limit:
                        break

        return selected

    def _resolve_test_fixture(
        self,
        focus_symbol: ASTSymbolRecord,
        visible_edges: list[ASTEdgeRecord],
        visible_symbols: dict[UUID, ASTSymbolRecord],
        visible_files: dict[UUID, CodeFileRecord],
    ) -> ASTExpansionCandidate | None:
        """Resolves matching unit test fixture via TESTED_BY edge or naming convention."""
        focus_f = visible_files.get(focus_symbol.file_id)
        focus_repo = focus_f.repo_name if focus_f is not None else None
        # 1. Check explicit TESTED_BY edge (supports canonical prod->test and legacy test->prod)
        target_name = focus_symbol.qualified_name.split(".")[-1]
        expected_test_short = f"test_{target_name}"
        for edge in visible_edges:
            if edge.edge_kind == "TESTED_BY":
                t_sym: ASTSymbolRecord | None = None
                if (
                    edge.source_symbol_id == focus_symbol.symbol_id
                    or edge.target_qualified_name.split(".")[-1] == expected_test_short
                ):
                    if edge.target_symbol_id and edge.target_symbol_id in visible_symbols:
                        cand_t = visible_symbols[edge.target_symbol_id]
                        cand_tf = visible_files.get(cand_t.file_id)
                        if focus_repo is None or (cand_tf and cand_tf.repo_name == focus_repo):
                            t_sym = cand_t
                    else:
                        t_clean = edge.target_qualified_name.split(".")[-1]
                        for s in visible_symbols.values():
                            sf = visible_files.get(s.file_id)
                            if focus_repo is not None and sf and sf.repo_name != focus_repo:
                                continue
                            if (
                                s.qualified_name == edge.target_qualified_name
                                or s.qualified_name.split(".")[-1] == t_clean
                            ):
                                t_sym = s
                                break
                elif (
                    edge.target_symbol_id == focus_symbol.symbol_id
                    or edge.target_qualified_name == focus_symbol.qualified_name
                    or edge.target_qualified_name == target_name
                ):
                    cand_s = visible_symbols.get(edge.source_symbol_id)
                    if cand_s is not None:
                        cand_sf = visible_files.get(cand_s.file_id)
                        if focus_repo is None or (cand_sf and cand_sf.repo_name == focus_repo):
                            t_sym = cand_s

                if t_sym and t_sym.file_id in visible_files:
                    f_rec = visible_files[t_sym.file_id]
                    s_lines = f_rec.raw_content.splitlines()[t_sym.start_line - 1 : t_sym.end_line]
                    return ASTExpansionCandidate(
                        symbol=t_sym,
                        edge_kind="TESTED_BY",
                        intent=ModificationIntent.TEST_FIXTURE,
                        start_line=t_sym.start_line,
                        end_line=t_sym.end_line,
                        estimated_tokens=self.estimate_tokens("\n".join(s_lines)),
                        file_path=f_rec.file_path,
                        diversity_key=f_rec.file_path,
                    )

        # 2. Naming convention fallback (scoped to focus_repo)
        if focus_symbol.file_id not in visible_files:
            return None
        f_rec = visible_files[focus_symbol.file_id]
        mod_name = f_rec.file_path.split("/")[-1]
        for ext in (".py", ".ts", ".tsx"):
            if mod_name.endswith(ext):
                mod_name = mod_name[: -len(ext)]
                break
        test_path_fragment = f"test_{mod_name}"

        for t_file in visible_files.values():
            if focus_repo is not None and t_file.repo_name != focus_repo:
                continue
            if test_path_fragment in t_file.file_path:
                func_name = focus_symbol.qualified_name.split(".")[-1]
                target_test_name = f"test_{func_name}"
                for s in visible_symbols.values():
                    if s.file_id == t_file.file_id and target_test_name in s.qualified_name:
                        s_lines = t_file.raw_content.splitlines()[s.start_line - 1 : s.end_line]
                        return ASTExpansionCandidate(
                            symbol=s,
                            edge_kind="TESTED_BY",
                            intent=ModificationIntent.TEST_FIXTURE,
                            start_line=s.start_line,
                            end_line=s.end_line,
                            estimated_tokens=self.estimate_tokens("\n".join(s_lines)),
                            file_path=t_file.file_path,
                            diversity_key=t_file.file_path,
                        )

        return None


__all__ = [
    "ASTDependencyExpander",
    "ContextCompletenessConfig",
    "ScoutGraphRepository",
]
