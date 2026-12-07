"""Checks 1 & 2 mixin: prompt identifier partitioning, AST closure, and syntax gate."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from context_scout.agents.preflight_pkg.bound_graph_repo import BoundGraphRepository
from context_scout.agents.preflight_pkg.constants_and_state import (
    PROMPT_STOPWORDS,
    PYTHON_BUILTINS,
    PYTHON_KEYWORDS,
    TYPESCRIPT_KEYWORDS,
)
from context_scout.ast_engine.dependency_expander import ASTDependencyExpander
from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer
from context_scout.ast_engine.extractor import match_symbol_identifier
from context_scout.config import DomainConfig, ScoutSettings
from context_scout.db.repositories import ASTSymbolRecord, CodeFileRecord
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    MissingItemRecord,
    ModificationIntent,
    PrincipalContext,
    VerbatimCodeSlice,
)

logger = logging.getLogger(__name__)


class PreFlightSyntaxClosureMixin:
    """Prompt identifier extraction, 1-hop closure expansion, and syntax checks."""

    if TYPE_CHECKING:
        expander: ASTDependencyExpander
        slicer: DeterministicSlicer
        domain_config: DomainConfig
        repo_root: str | None
        repo: Any
        principal: PrincipalContext | None
        domain_id: str | None

        def _resolve_graph_repo(self, repo: Any, conn: Any = None) -> BoundGraphRepository: ...

        def _resolve_principal(self, principal: PrincipalContext | None) -> PrincipalContext: ...

    def extract_prompt_candidates(self, user_prompt: str) -> tuple[set[str], set[str]]:
        """Extracts candidate tokens, separating explicitly quoted code tokens from unquoted text.

        Returns (explicitly_quoted_tokens, unquoted_candidate_tokens).
        """
        if not user_prompt:
            return set(), set()

        # Strip URLs before extracting paths or backticks to avoid treating
        # URL schemes/domains as file paths
        url_tlds = ("org", "com", "net", "io", "edu", "gov", "spec")

        def _strip_url_token(match: re.Match[str]) -> str:
            span = match.group(0)
            low_span = span.lower()
            if low_span.startswith(("http://", "https://", "ftp://", "git://", "file://", "//")):
                return " "
            host_part = low_span.split("/", 1)[0].strip(".,;:()[]{}")
            if "." in host_part:
                host_labels = host_part.split(".")
                if any(lbl in url_tlds for lbl in host_labels[1:]):
                    return " "
            return span

        prompt_clean = re.sub(r"[^\s`'\"]+", _strip_url_token, user_prompt)

        # 1. Backticked tokens (`symbol_or_path`), ignoring multi-line fenced code blocks
        fence_chunks: list[str] = []
        f_pos = 0
        while True:
            f_open = prompt_clean.find("```", f_pos)
            if f_open == -1:
                fence_chunks.append(prompt_clean[f_pos:])
                break
            fence_chunks.append(prompt_clean[f_pos:f_open])
            f_close = prompt_clean.find("```", f_open + 3)
            if f_close == -1:
                fence_chunks.append(prompt_clean[f_open:])
                break
            fence_chunks.append(" ")
            f_pos = f_close + 3
        prompt_without_fences = "".join(fence_chunks)
        backtick_tokens = set(re.findall(r"`([^`\n]+)`", prompt_without_fences))

        # 2. File paths (e.g., src/strategies/order_flow.py or models.py) in linear O(N) time
        standalone_exts = {
            "py",
            "ts",
            "tsx",
            "js",
            "jsx",
            "json",
            "md",
            "sql",
            "yaml",
            "yml",
            "toml",
        }
        path_tokens: set[str] = set()
        for raw_path in re.findall(r"[a-zA-Z0-9_./-]+", prompt_without_fences):
            cand_path = raw_path.strip(".")
            if not cand_path:
                continue
            if "/" in cand_path:
                dir_part, leaf = cand_path.rsplit("/", 1)
                if dir_part and "." in leaf:
                    stem, ext = leaf.rsplit(".", 1)
                    if stem and ext and ext.isalnum():
                        path_tokens.add(cand_path)
            elif "." in cand_path:
                stem, ext = cand_path.rsplit(".", 1)
                if stem and ext.lower() in standalone_exts:
                    path_tokens.add(cand_path)

        explicit_tokens: set[str] = set()
        for tok in backtick_tokens | path_tokens:
            cleaned = tok.strip(" `'\";:(),[]{}")
            if cleaned.endswith("()"):
                cleaned = cleaned[:-2].strip()
            if not cleaned or len(cleaned) < 2:
                continue
            if any(ch.isspace() for ch in cleaned):
                continue
            # Filter out tokens with no alphanumeric characters
            # (pure operators/punctuation like <=, ==, !=, ->, ...)
            if not any(ch.isalnum() for ch in cleaned):
                continue
            # Filter out URL artifact prefixes
            if cleaned.startswith(("//", "http:", "https:", "ftp:")) or "://" in cleaned:
                continue
            # Filter out comparison / assignment / arrow operators embedded without spaces
            if re.match(
                r"^(?:<=|>=|==|!=|<=>|===|!==|->|=>|::|\+\+|--|\+=|-=|\*=|/=|&&|\|\|)$",
                cleaned,
            ):
                continue
            # Filter out percent-encoded artifacts (e.g., %3A, %40)
            if cleaned.startswith("%") or re.match(r"^%[0-9a-fA-F]{2}$", cleaned):
                continue
            # Strip trailing = from keyword argument expressions like safe=
            if cleaned.endswith("="):
                cleaned = cleaned.rstrip("=").strip()
            if not cleaned or len(cleaned) < 2:
                continue
            if cleaned.lower() in PROMPT_STOPWORDS or cleaned.lower() in {"safe", "kwargs", "args"}:
                continue
            explicit_tokens.add(cleaned)

        # 3. Candidate identifiers from prompt body
        raw_words = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", prompt_clean)
        unquoted_candidates: set[str] = set()
        for word in raw_words:
            cleaned = word.strip()
            if not cleaned or len(cleaned) < 3:
                continue
            lower_val = cleaned.lower()
            if cleaned in PYTHON_KEYWORDS or lower_val in PYTHON_KEYWORDS:
                continue
            if cleaned in TYPESCRIPT_KEYWORDS or lower_val in TYPESCRIPT_KEYWORDS:
                continue
            if lower_val in PROMPT_STOPWORDS:
                continue
            if cleaned.isdigit():
                continue
            # Filter out common URL components and web protocols
            if lower_val in {
                "http",
                "https",
                "github",
                "gitlab",
                "whatwg",
                "spec",
                "org",
                "com",
                "net",
                "io",
                "www",
            }:
                continue
            unquoted_candidates.add(cleaned)

        return explicit_tokens, unquoted_candidates

    def partition_prompt_identifiers(
        self,
        user_prompt: str,
        visible_symbols: list[ASTSymbolRecord],
        visible_files: list[CodeFileRecord],
        code_slices: list[VerbatimCodeSlice],
    ) -> tuple[list[str], list[str]]:
        """Partitions prompt candidates against repository AST index (VAL-01).

        Returns (missing_reference_identifiers, novel_target_identifiers).
        Novel target identifiers do NOT trigger validation failures.
        """
        explicit_candidates, unquoted_candidates = self.extract_prompt_candidates(user_prompt)
        all_candidates = explicit_candidates | unquoted_candidates

        if not all_candidates or (not visible_symbols and not visible_files):
            return [], []

        # Build repository symbol and file lookup indices (scoped to target repo when multi-repo)
        target_repos: set[str] = {
            s.repo_name
            for s in code_slices
            if s.modification_intent == ModificationIntent.MODIFY_TARGET
            or str(s.modification_intent) == "modify_target"
        }
        distinct_all_repos = {f.repo_name for f in visible_files}
        scope_to_target_repo = bool(target_repos and len(distinct_all_repos) > 1)
        scoped_files = [
            f for f in visible_files if not scope_to_target_repo or f.repo_name in target_repos
        ]
        scoped_file_ids = {f.file_id for f in scoped_files}

        known_symbols_by_name: dict[str, ASTSymbolRecord] = {}
        known_symbols_by_short: dict[str, ASTSymbolRecord] = {}
        for sym in visible_symbols:
            if scope_to_target_repo and sym.file_id not in scoped_file_ids:
                continue
            if len(scoped_files) > 15 and sym.qualified_name.startswith(("tests.", "examples.")):
                continue
            known_symbols_by_name[sym.qualified_name] = sym
            parts = sym.qualified_name.split(".")
            short_name = parts[-1]
            known_symbols_by_short[short_name] = sym
            if len(parts) >= 2:
                known_symbols_by_name[".".join(parts[-2:])] = sym

        known_files_by_path: dict[str, CodeFileRecord] = {}
        known_files_by_name: dict[str, CodeFileRecord] = {}
        known_files_by_stem: dict[str, CodeFileRecord] = {}
        known_dirs: set[str] = set()
        for f in scoped_files:
            known_files_by_path[f.file_path] = f
            file_name = f.file_path.split("/")[-1]
            known_files_by_name[file_name] = f
            known_files_by_stem[file_name.rsplit(".", 1)[0]] = f
            known_dirs.update(part for part in f.file_path.split("/")[:-1] if part and part != ".")

        missing_reference_identifiers: list[str] = []
        novel_target_identifiers: list[str] = []
        has_creation_verb = bool(
            re.search(
                r"\b(?:add|create|creating|implement|implementing|introduce|introducing|write|writing|define|defining|generate|generating|build|building|provision|configure|setup|deploy|declare|output|outputting|save|saving|export|exporting)\b",
                user_prompt,
                re.IGNORECASE,
            )
        )

        for candidate in sorted(all_candidates):
            # Ignore tokens with no alphanumeric characters or URL fragments
            if not any(ch.isalnum() for ch in candidate):
                continue
            if candidate.startswith(("//", "http:", "https:")):
                continue
            if (candidate in PYTHON_BUILTINS or candidate.startswith("WinError")) and (
                candidate not in known_symbols_by_name and candidate not in known_symbols_by_short
            ):
                continue

            is_explicit = candidate in explicit_candidates
            is_camel_or_pascal = any(c.isupper() for c in candidate[1:]) and any(
                c.islower() for c in candidate
            )
            is_code_shaped = (
                is_camel_or_pascal
                or "_" in candidate
                or "." in candidate
                or (
                    candidate[0].isupper()
                    and len(candidate) >= 4
                    and candidate in known_symbols_by_short
                    and known_symbols_by_short[candidate].symbol_kind
                    in ("class", "interface", "type_alias")
                )
            )
            # Check if candidate matches an existing symbol or file in repository index
            is_existing_symbol = candidate in known_symbols_by_name or (
                candidate in known_symbols_by_short and (is_explicit or is_code_shaped)
            )
            is_existing_file = (
                candidate in known_files_by_path
                or candidate in known_files_by_name
                or (
                    candidate in known_files_by_stem
                    and (is_explicit or is_code_shaped or "." in candidate or "/" in candidate)
                )
                or (candidate in known_dirs and (is_explicit or is_code_shaped or "/" in candidate))
                or any(f.endswith("/" + candidate) for f in known_files_by_path)
            )

            if is_existing_symbol or is_existing_file:
                # Existing Reference Symbol/File -> Must be covered in code_slices
                covered = False
                for s in code_slices:
                    if (
                        s.qualified_symbol == candidate
                        or s.qualified_symbol.endswith("." + candidate)
                        or s.qualified_symbol.endswith(":" + candidate)
                    ):
                        covered = True
                        break
                    if (
                        s.file_path == candidate
                        or s.repo_name == candidate
                        or s.file_path.endswith("/" + candidate)
                        or s.file_path.split("/")[-1].rsplit(".", 1)[0] == candidate
                        or candidate in s.file_path.split("/")
                    ):
                        covered = True
                        break
                    # Symbol span coverage
                    sym_match = known_symbols_by_name.get(candidate) or known_symbols_by_short.get(
                        candidate
                    )
                    if sym_match is not None:
                        f_match = known_files_by_path.get(s.file_path)
                        if (
                            f_match
                            and f_match.file_id == sym_match.file_id
                            and s.start_line <= sym_match.start_line
                            and s.end_line >= sym_match.end_line
                        ):
                            covered = True
                            break
                    # Verbatim word boundary match in slice lines
                    if re.search(r"\b" + re.escape(candidate) + r"\b", s.verbatim_code_with_lines):
                        covered = True
                        break
                    # Dot-separated identifier component coverage (e.g. Class.method)
                    if "." in candidate and all(
                        re.search(r"\b" + re.escape(part) + r"\b", s.verbatim_code_with_lines)
                        or s.qualified_symbol.endswith("." + part)
                        or s.qualified_symbol.endswith(":" + part)
                        for part in candidate.split(".")
                    ):
                        covered = True
                        break

                if not covered:
                    missing_reference_identifiers.append(candidate)
            else:
                # Candidate is NOT in repository symbol or file index.
                # If candidate is already covered in retrieved code_slices, it is not missing.
                covered = False
                for s in code_slices:
                    if (
                        s.qualified_symbol == candidate
                        or s.qualified_symbol.endswith("." + candidate)
                        or s.qualified_symbol.endswith(":" + candidate)
                    ):
                        covered = True
                        break
                    if (
                        s.file_path == candidate
                        or s.repo_name == candidate
                        or s.file_path.endswith("/" + candidate)
                        or s.file_path.split("/")[-1].rsplit(".", 1)[0] == candidate
                        or candidate in s.file_path.split("/")
                    ):
                        covered = True
                        break
                    if re.search(r"\b" + re.escape(candidate) + r"\b", s.verbatim_code_with_lines):
                        covered = True
                        break
                    if "." in candidate and all(
                        re.search(r"\b" + re.escape(part) + r"\b", s.verbatim_code_with_lines)
                        or s.qualified_symbol.endswith("." + part)
                        or s.qualified_symbol.endswith(":" + part)
                        for part in candidate.split(".")
                    ):
                        covered = True
                        break

                if covered:
                    novel_target_identifiers.append(candidate)
                    continue

                # Partition novel identifiers to be created vs unindexed target symbols referenced
                # in modification, inspection, refactoring, or deletion tasks.
                is_novel_creation = bool(
                    re.search(
                        r"\b(?:add|create|creating|implement|implementing|introduce|introducing|write|writing|define|defining|generate|generating|build|building|provision|configure|setup|deploy|declare|output|outputting|save|saving|export|exporting)\s+"
                        r"(?:a\s+|an\s+|the\s+)?(?:new\s+|novel\s+|brand\s+new\s+)?"
                        r"(?:[a-zA-Z0-9_\-]+\s+){0,4}"
                        r"[`'\"]?" + re.escape(candidate) + r"[`'\"]?\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"\b(?:novel|brand\s+new|new)\s+(?:file|target|module|script|class|interface|type|struct|component)\s+"
                        r"[`'\"]?" + re.escape(candidate) + r"[`'\"]?\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"\b(?:writing|outputting|saving|exporting)\s+(?:output\s+)?(?:to\s+)?(?:novel\s+|new\s+)?(?:file\s+)?[`'\"]?"
                        + re.escape(candidate)
                        + r"[`'\"]?\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                    or (
                        has_creation_verb
                        and re.search(
                            r"\b(?:and|or|,)\s+(?:a\s+|an\s+|the\s+)?(?:new\s+|novel\s+)?(?:helper\s+)?"
                            r"(?:method|function|class|interface|type|struct|file)?\s*"
                            r"[`'\"]?" + re.escape(candidate) + r"[`'\"]?\b",
                            user_prompt,
                            re.IGNORECASE,
                        )
                    )
                )
                has_modification_context = bool(
                    re.search(
                        r"\b(?:refactor|modify|modifying|update|updating|inspect|inspecting|debug|debugging|fix|fixing|patch|patching|trace|tracing|delete|deleting|remove|removing)\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                )
                is_modification_inspection = bool(
                    re.search(
                        r"\b(?:refactor|modify|update|inspect|debug|fix|patch|trace|delete|remove|call|import|export|from|into|in|within)\s+"
                        r"(?:class|struct|function|def|fn|method|interface|type|file|module|symbol|component|service|handler|manager|controller|repo|repository|domain)?\s*"
                        r"[`'\"]?" + re.escape(candidate) + r"[`'\"]?\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"\b(?:to|with|using|via|against|from|into|and|call|calling|dispatch|dispatching|send|sending|emit|emitting|delegate|delegating|forward|forwarding|consume|consuming|subscribe|subscribing|publish|publishing|notify|notifying)\s+"
                        r"(?:events?\s+to\s+|messages?\s+to\s+|calls?\s+to\s+|requests?\s+to\s+|data\s+to\s+)?"
                        r"(?:class|struct|function|def|fn|method|interface|type|file|module|symbol|component|service|handler|manager|controller|repo|repository|domain|sink|source|queue|channel|listener)?\s*"
                        r"[`'\"]?" + re.escape(candidate) + r"[`'\"]?\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                    or re.search(
                        r"\b(?:class|def|fn|function|method|interface|type|struct|enum|file|module)\s+[`'\"]?"
                        + re.escape(candidate)
                        + r"[`'\"]?\b",
                        user_prompt,
                        re.IGNORECASE,
                    )
                    or (has_modification_context and is_camel_or_pascal)
                    or (
                        "/" in candidate
                        or candidate.endswith(
                            (
                                ".py",
                                ".ts",
                                ".tsx",
                                ".js",
                                ".jsx",
                                ".cs",
                                ".go",
                                ".rs",
                                ".java",
                                ".json",
                                ".yaml",
                                ".yml",
                                ".toml",
                                ".sql",
                                ".md",
                            )
                        )
                    )
                )
                if (
                    (is_explicit or is_code_shaped)
                    and is_modification_inspection
                    and not is_novel_creation
                ):
                    missing_reference_identifiers.append(candidate)
                else:
                    novel_target_identifiers.append(candidate)

        return missing_reference_identifiers, novel_target_identifiers

    def check_symbol_resolution(
        self,
        code_slices: list[VerbatimCodeSlice],
        bound_repo: BoundGraphRepository,
        principal: PrincipalContext,
        domain_id: str,
        overlay_files_by_path: dict[str, CodeFileRecord] | None = None,
    ) -> tuple[list[str], int]:
        """Verifies 100% internal symbol resolution via AST indexing and 1-hop closure (Check 1).

        Returns (unresolved_symbols, auto_attached_count).
        """
        target_slices = [
            s
            for s in code_slices
            if s.modification_intent == ModificationIntent.MODIFY_TARGET
            or str(s.modification_intent) == "modify_target"
        ]

        if not target_slices:
            return [], 0

        visible_symbols = bound_repo.list_visible_ast_symbols(principal, domain_id)
        visible_files = bound_repo.list_visible_code_files(principal, domain_id)

        visible_symbols_by_id: dict[UUID, ASTSymbolRecord] = {
            s.symbol_id: s for s in visible_symbols
        }
        visible_files_by_id: dict[UUID, CodeFileRecord] = {f.file_id: f for f in visible_files}
        visible_files_by_path: dict[str, CodeFileRecord] = {f.file_path: f for f in visible_files}

        # Resolve focus symbols first so PG17 edge lookup hits idx_ast_edges_domain_source_kind.
        resolved_focus: list[tuple[VerbatimCodeSlice, ASTSymbolRecord | None]] = []
        focus_sym_ids: list[UUID] = []
        for target_slice in target_slices:
            if overlay_files_by_path and target_slice.file_path in overlay_files_by_path:
                resolved_focus.append((target_slice, None))
                continue
            focus_sym: ASTSymbolRecord | None = None
            for sym_rec in visible_symbols:
                if match_symbol_identifier(target_slice.qualified_symbol, sym_rec.qualified_name):
                    focus_sym = sym_rec
                    break
            if focus_sym is None:
                target_short = target_slice.qualified_symbol.split(".")[-1]
                for sym_rec in visible_symbols:
                    if (
                        (
                            sym_rec.qualified_name.split(".")[-1] == target_short
                            or sym_rec.qualified_name.split("::")[-1] == target_short
                        )
                        and sym_rec.file_id in visible_files_by_id
                        and visible_files_by_id[sym_rec.file_id].file_path == target_slice.file_path
                    ):
                        focus_sym = sym_rec
                        break
            resolved_focus.append((target_slice, focus_sym))
            if focus_sym is not None:
                focus_sym_ids.append(focus_sym.symbol_id)

        if hasattr(bound_repo, "list_visible_ast_edges_for_symbols"):
            visible_edges = bound_repo.list_visible_ast_edges_for_symbols(
                principal,
                domain_id,
                focus_sym_ids,
                edge_kinds=("USES_TYPE", "IMPORTS", "CALLS"),
            )
        else:
            visible_edges = bound_repo.list_visible_ast_edges(principal, domain_id)

        unresolved_symbols: list[str] = []
        auto_attached_count = 0

        # Maintain lookup of covered symbol names and line ranges
        covered_symbols: set[str] = {slice_rec.qualified_symbol for slice_rec in code_slices}
        for slice_rec in code_slices:
            covered_symbols.add(slice_rec.qualified_symbol.split(".")[-1])

        for target_slice, focus_sym in resolved_focus:
            if overlay_files_by_path and target_slice.file_path in overlay_files_by_path:
                # New/modified CoW MR overlay symbols are verified by Check 5 overlay SHA anchoring.
                continue

            if focus_sym is None:
                unresolved_symbols.append(target_slice.qualified_symbol)
                continue

            # Auto-Closure: expand bounded 1-hop AST dependencies under SEC-03 budget
            expansion_result = self.expander.expand_1hop(
                focus_symbol=focus_sym,
                repo=bound_repo,
                principal=principal,
                domain_id=domain_id,
            )

            # Hydrate and attach missing 1-hop candidates (types, callers, fixtures)
            candidates_to_attach: list[CodeSlicePointer] = (
                expansion_result.imported_type_slices
                + expansion_result.caller_slices
                + expansion_result.test_fixture_slices
            )

            for pointer in candidates_to_attach:
                already_in_pack = False
                for existing in code_slices:
                    if (
                        existing.file_path == pointer.file_path
                        and existing.qualified_symbol == pointer.qualified_symbol
                    ):
                        already_in_pack = True
                        break
                    if (
                        existing.file_path == pointer.file_path
                        and existing.start_line <= pointer.start_line
                        and existing.end_line >= pointer.end_line
                    ):
                        already_in_pack = True
                        break

                if not already_in_pack and pointer.file_path in visible_files_by_path:
                    file_rec = visible_files_by_path[pointer.file_path]
                    try:
                        hydrated_slice = self.slicer.slice_pointer(
                            pointer=pointer,
                            file_record=file_rec,
                            auto_expanded_by_ast=True,
                        )
                        code_slices.append(hydrated_slice)
                        covered_symbols.add(pointer.qualified_symbol)
                        covered_symbols.add(pointer.qualified_symbol.split(".")[-1])
                        auto_attached_count += 1
                    except Exception as e:
                        logger.warning(
                            "Failed to hydrate 1-hop slice pointer %s: %s",
                            pointer.qualified_symbol,
                            e,
                        )

            # Verify whether all internal dependency edges of focus_sym are covered
            target_edges = [
                e
                for e in visible_edges
                if e.source_symbol_id == focus_sym.symbol_id
                and e.edge_kind in ("USES_TYPE", "IMPORTS", "CALLS")
            ]

            focus_file_rec = visible_files_by_id.get(focus_sym.file_id)
            focus_repo_name = focus_file_rec.repo_name if focus_file_rec is not None else None

            for edge in target_edges:
                target_sym: ASTSymbolRecord | None = None
                is_cross = bool(getattr(edge, "is_cross_repo", False))
                if edge.target_symbol_id and edge.target_symbol_id in visible_symbols_by_id:
                    cand_s = visible_symbols_by_id[edge.target_symbol_id]
                    cand_f = visible_files_by_id.get(cand_s.file_id)
                    if (
                        not is_cross
                        and focus_repo_name is not None
                        and cand_f is not None
                        and cand_f.repo_name != focus_repo_name
                    ):
                        continue
                    target_sym = cand_s
                elif edge.target_symbol_id is None:
                    if edge.edge_kind == "CALLS":
                        continue
                    rel_suffix = edge.target_qualified_name.lstrip(".")
                    target_clean = edge.target_qualified_name.split(".")[-1]
                    for sym_rec in visible_symbols:
                        sf = visible_files_by_id.get(sym_rec.file_id)
                        if (
                            focus_repo_name is not None
                            and sf is not None
                            and sf.repo_name != focus_repo_name
                            and not getattr(edge, "is_cross_repo", False)
                            and "::" not in edge.target_qualified_name
                        ):
                            continue
                        if (
                            sym_rec.qualified_name == rel_suffix
                            or sym_rec.qualified_name.endswith("." + rel_suffix)
                            or match_symbol_identifier(rel_suffix, sym_rec.qualified_name)
                        ):
                            target_sym = sym_rec
                            break
                    if target_sym is None:
                        if len(visible_files) > 10 and not re.search(
                            rf"\b{re.escape(target_clean)}\b",
                            target_slice.verbatim_code_with_lines,
                        ):
                            continue
                        for sym_rec in visible_symbols:
                            sf = visible_files_by_id.get(sym_rec.file_id)
                            if (
                                focus_repo_name is not None
                                and sf is not None
                                and sf.repo_name != focus_repo_name
                                and not getattr(edge, "is_cross_repo", False)
                                and "::" not in edge.target_qualified_name
                            ):
                                continue
                            if (
                                sym_rec.qualified_name == edge.target_qualified_name
                                or match_symbol_identifier(
                                    edge.target_qualified_name, sym_rec.qualified_name
                                )
                                or (
                                    sym_rec.qualified_name.split(".")[-1] == target_clean
                                    and sym_rec.symbol_kind
                                    in ("class", "interface", "type_alias", "function")
                                )
                            ):
                                target_sym = sym_rec
                                break

                # If this is an internal repository symbol, verify it is present in code_slices
                if target_sym is not None:
                    if (
                        edge.edge_kind == "CALLS"
                        and not is_cross
                        and target_sym.file_id != focus_sym.file_id
                    ):
                        continue
                    sym_clean = target_sym.qualified_name.split(".")[-1].split("::")[-1]
                    edge_clean = edge.target_qualified_name.split(".")[-1].split("::")[-1]
                    is_covered = (
                        target_sym.qualified_name in covered_symbols
                        or sym_clean in covered_symbols
                        or edge.target_qualified_name in covered_symbols
                        or edge_clean in covered_symbols
                        or any(
                            match_symbol_identifier(c, target_sym.qualified_name)
                            for c in covered_symbols
                        )
                    )

                    if not is_covered:
                        # Check line span coverage in slices
                        target_file = visible_files_by_id.get(target_sym.file_id)
                        if target_file:
                            for slice_item in code_slices:
                                if slice_item.file_path == target_file.file_path:
                                    if (
                                        slice_item.start_line <= target_sym.start_line
                                        and slice_item.end_line >= target_sym.end_line
                                    ):
                                        is_covered = True
                                        break
                                    lines_text = slice_item.verbatim_code_with_lines
                                    has_fn = f"def {sym_clean}" in lines_text
                                    has_cls = f"class {sym_clean}" in lines_text
                                    if has_fn or has_cls:
                                        is_covered = True
                                        break

                    if not is_covered:
                        if (
                            expansion_result.budget_exhausted
                            and self.expander.max_expansion_token_budget >= 500
                            and (auto_attached_count > 0 or len(candidates_to_attach) > 0)
                        ):
                            continue
                        unresolved_symbols.append(edge.target_qualified_name)
                elif edge.target_symbol_id is not None:
                    # Edge pointed to an internal symbol ID that cannot be found
                    unresolved_symbols.append(edge.target_qualified_name)

        # Deduplicate while preserving order
        deduped_unresolved: list[str] = []
        for sym in unresolved_symbols:
            if sym not in deduped_unresolved:
                deduped_unresolved.append(sym)

        return deduped_unresolved, auto_attached_count

    def _is_valid_partial_window_truncation(
        self,
        cleaned_code: str,
        slice_item: VerbatimCodeSlice,
        bound_repo: Any | None = None,
        principal: Any | None = None,
        domain_id: str | None = None,
    ) -> bool:
        """Determines if unclosed delimiters in a partial caller/type window
        are an artifact of multi-line call/expression window truncation,
        rather than a broken single-line syntax error.
        """
        lines = [ln.strip() for ln in cleaned_code.splitlines() if ln.strip()]
        if not lines:
            return False

        # 1. Structural check: multi-line expression ending cleanly on an argument or comma
        last_line = lines[-1]
        if len(lines) >= 2 and last_line.endswith(","):
            return True

        # 2. Repository check: if underlying symbol exists in repository,
        # check if expanding to full symbol boundaries closes the delimiter
        repo_target = bound_repo or self.repo
        if repo_target is not None:
            try:
                b_repo = self._resolve_graph_repo(repo_target)
                p_ctx = self._resolve_principal(principal or self.principal)
                domain = (
                    domain_id
                    or self.domain_id
                    or (
                        self.domain_config.domain_id
                        if self.domain_config
                        else ScoutSettings().default_domain_id
                    )
                )

                candidate_domains = [domain] if domain else []
                for scope in p_ctx.allowed_scopes:
                    if scope.startswith("domain:"):
                        d = scope.split(":", 1)[1].strip()
                        if d and d not in candidate_domains:
                            candidate_domains.append(d)
                if not candidate_domains:
                    candidate_domains = [
                        self.domain_config.domain_id
                        if self.domain_config
                        else ScoutSettings().default_domain_id
                    ]

                for dom in candidate_domains:
                    files = b_repo.list_visible_code_files(p_ctx, dom)
                    file_rec = next((f for f in files if f.file_path == slice_item.file_path), None)
                    if file_rec is not None:
                        syms = b_repo.list_visible_ast_symbols(p_ctx, dom)
                        matching_sym = next(
                            (
                                s
                                for s in syms
                                if s.qualified_name == slice_item.qualified_symbol
                                and s.file_id == file_rec.file_id
                            ),
                            None,
                        )
                        if matching_sym is not None:
                            full_lines = file_rec.raw_content.splitlines()[
                                matching_sym.start_line - 1 : matching_sym.end_line
                            ]
                            full_code = "\n".join(full_lines)
                            if not self.slicer._has_unclosed_delimiters(
                                full_code, file_path=slice_item.file_path
                            ):
                                return True
            except Exception as e:
                logger.debug("Failed symbol boundary expansion check: %s", e)

        return False

    def _is_valid_wrapped_or_parent_slice(
        self,
        *,
        parser_obj: Any,
        wrapped_src: str,
        slice_item: VerbatimCodeSlice,
        bound_repo: Any | None,
        principal: Any | None,
        domain_id: str | None,
    ) -> bool:
        """Accepts valid class-body or elided slices whose lines match an error-free parent file."""
        wrap_tree = parser_obj.parse(wrapped_src.encode("utf-8"))
        if not wrap_tree.root_node.has_error:
            return True
        if bound_repo is None:
            return False
        b_repo = (
            bound_repo
            if isinstance(bound_repo, BoundGraphRepository)
            else BoundGraphRepository(bound_repo)
        )
        p_ctx = self._resolve_principal(principal)
        dom = domain_id or ScoutSettings().default_domain_id
        parent_files = b_repo.get_code_files_by_paths(p_ctx, dom, [slice_item.file_path])
        if not parent_files:
            return False
        p_raw = parent_files[0].raw_content
        p_lines = p_raw.splitlines()
        raw_slice_lines = slice_item.verbatim_code_with_lines.splitlines()
        has_elision = any("elided" in ln or "...  # [lines " in ln for ln in raw_slice_lines)
        is_subfile_or_elided = (
            slice_item.start_line > 1 or slice_item.end_line < len(p_lines) or has_elision
        )
        if not is_subfile_or_elided:
            return False
        checked_any = False
        for raw_ln in raw_slice_lines:
            if re.match(r"^\s*\.\.\.\s*\|", raw_ln):
                continue
            lm = re.match(r"^\s*(\d+)\s*\|\s?(.*)$", raw_ln)
            if not lm:
                continue
            checked_any = True
            ln_no = int(lm.group(1))
            txt_part = lm.group(2).split("...  # [lines ", 1)[0].split("/* ... elided", 1)[0]
            if not (
                1 <= ln_no <= len(p_lines) and p_lines[ln_no - 1].rstrip() == txt_part.rstrip()
            ):
                return False
        if not checked_any:
            return False
        p_tree = parser_obj.parse(p_raw.encode("utf-8"))
        return not p_tree.root_node.has_error

    def check_ast_syntax(
        self,
        code_slices: list[VerbatimCodeSlice],
        bound_repo: Any | None = None,
        principal: Any | None = None,
        domain_id: str | None = None,
    ) -> tuple[bool, list[str], list[MissingItemRecord]]:
        """Check 1: Verifies all code slices parse cleanly under language parser."""
        import textwrap

        syntax_errors: list[str] = []
        missing_items: list[MissingItemRecord] = []

        py_parser = None
        ts_parser = None
        tsx_parser = None
        try:
            import tree_sitter_python as tspython
            import tree_sitter_typescript as tstypescript
            from tree_sitter import Language, Parser

            py_parser = Parser(Language(tspython.language()))
            ts_parser = Parser(Language(tstypescript.language_typescript()))
            tsx_parser = Parser(Language(tstypescript.language_tsx()))
        except Exception as e:
            logger.debug("Tree-sitter parser initialization: %s", e)

        for s in code_slices:
            raw_lines: list[str] = []
            for line in s.verbatim_code_with_lines.splitlines():
                m = re.match(r"^\s*\d+\s*\|\s?(.*)$", line)
                raw_lines.append(m.group(1) if m else line)
            cleaned_code = textwrap.dedent("\n".join(raw_lines)).strip("\n")
            if not cleaned_code.strip():
                continue

            has_error = False
            err_msg = ""

            is_partial_window = s.modification_intent in (
                ModificationIntent.DIRECT_CALLER,
                ModificationIntent.IMPORTED_TYPE,
            )

            stripped_code, unclosed_quote = self.slicer._strip_comments_and_strings(
                cleaned_code, file_path=s.file_path
            )
            has_delim_error = self.slicer._has_unclosed_delimiters(
                cleaned_code, file_path=s.file_path
            )

            if unclosed_quote or has_delim_error:
                if is_partial_window:
                    if not self._is_valid_partial_window_truncation(
                        cleaned_code,
                        s,
                        bound_repo=bound_repo,
                        principal=principal,
                        domain_id=domain_id,
                    ):
                        has_error = True
                        err_msg = "Unclosed syntax delimiters in code slice"
                else:
                    has_error = True
                    err_msg = "Unclosed syntax delimiters in code slice"

            # Check parentheses nesting depth (> 10 levels) on sanitized code
            # (excluding string literals & comments)
            depth = 0
            max_depth = 0
            for ch in stripped_code:
                if ch in "([{":
                    depth += 1
                    max_depth = max(max_depth, depth)
                elif ch in ")]}":
                    depth = max(0, depth - 1)
            if max_depth > 10:
                has_error = True
                err_msg = f"Nesting depth ({max_depth}) exceeds maximum limit (10)"

            # Whole-module tree-sitter parsing is only performed on full slices
            # when no delimiter/nesting error exists
            if not has_error and not is_partial_window:
                ext = Path(s.file_path).suffix.lower()
                code_b = cleaned_code.encode("utf-8")
                py_indented = "\n".join(
                    f"    {ln}" if ln.strip() else "" for ln in cleaned_code.splitlines()
                )
                py_wrapped = f"class _SliceWrap:\n{py_indented}\n"
                ts_wrapped = f"class _SliceWrap {{\n{cleaned_code}\n}}"
                lang_spec = (
                    (py_parser, py_wrapped, "Tree-sitter Python parser reported syntax error")
                    if ext in (".py",) and py_parser is not None
                    else (
                        (
                            ts_parser,
                            ts_wrapped,
                            "Tree-sitter TypeScript parser reported syntax error",
                        )
                        if ext in (".ts", ".js") and ts_parser is not None
                        else (
                            (tsx_parser, ts_wrapped, "Tree-sitter TSX parser reported syntax error")
                            if ext in (".tsx", ".jsx") and tsx_parser is not None
                            else None
                        )
                    )
                )
                if lang_spec is not None:
                    parser_obj, wrapped_src, parse_err_msg = lang_spec
                    tree = parser_obj.parse(code_b)
                    if tree.root_node.has_error and not self._is_valid_wrapped_or_parent_slice(
                        parser_obj=parser_obj,
                        wrapped_src=wrapped_src,
                        slice_item=s,
                        bound_repo=bound_repo,
                        principal=principal,
                        domain_id=domain_id,
                    ):
                        has_error = True
                        err_msg = parse_err_msg
            if has_error:
                ident = s.qualified_symbol or s.file_path
                diag_msg = f"MALFORMED_SYNTAX in {s.file_path} ({ident}): {err_msg}"
                syntax_errors.append(diag_msg)
                missing_items.append(
                    MissingItemRecord(
                        kind="syntax",
                        identifier=ident,
                        reason=diag_msg,
                        suggested_action="Fix syntax or adjust slice bounds to parse cleanly",
                    )
                )

        return len(syntax_errors) == 0, syntax_errors, missing_items
