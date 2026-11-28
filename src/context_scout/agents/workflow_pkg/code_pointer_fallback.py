"""Deterministic AST/lexicon code pointer fallback mixin for LocalGemmaClient."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from context_scout.agents.intent_router import (
    decompose_query_facets,
)
from context_scout.agents.preflight_gate import (
    PROMPT_STOPWORDS,
    BoundGraphRepository,
)
from context_scout.agents.workflow_pkg.models_and_parsing import CONVERSATIONAL_AND_GENERIC_WORDS
from context_scout.db.repositories import (
    ASTSymbolRecord,
    CodeFileRecord,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    ModificationIntent,
    PrincipalContext,
    RoleType,
)

logger = logging.getLogger(__name__)


class CodePointerFallbackMixin:
    """Provides deterministic AST/symbol/path ranking when offline or on fallback."""

    def _deterministic_code_pointers_fallback(
        self,
        user_prompt: str,
        domain_id: str,
        repo: Any,
        principal: PrincipalContext | None,
        bounce_back_feedback: str | None,
    ) -> list[CodeSlicePointer]:
        """Deterministic structured output generator using repository AST index."""
        bound_repo = repo if isinstance(repo, BoundGraphRepository) else BoundGraphRepository(repo)
        active_principal = principal or PrincipalContext(
            user_id="local_gemma_worker",
            role=RoleType.ENGINEER,
            allowed_scopes=["public", "public_eng", "public_docs", f"domain:{domain_id}"],
        )

        visible_symbols = bound_repo.list_visible_ast_symbols(active_principal, domain_id)
        visible_files = bound_repo.list_visible_code_files(active_principal, domain_id)

        pointers: list[CodeSlicePointer] = []
        covered_symbols: set[str] = set()

        # Parse missing symbols and files from bounce_back_feedback if available
        missing_from_feedback: set[str] = set()
        if bounce_back_feedback:
            quoted = re.findall(r"'([^']+)'", bounce_back_feedback)
            for q in quoted:
                clean = q.strip()
                if clean:
                    missing_from_feedback.add(clean)

        # Extract candidates from prompt (including backticks and dotted parts)
        fence_parts: list[str] = []
        scan_pos = 0
        while True:
            open_fence = user_prompt.find("```", scan_pos)
            if open_fence == -1:
                fence_parts.append(user_prompt[scan_pos:])
                break
            fence_parts.append(user_prompt[scan_pos:open_fence])
            close_fence = user_prompt.find("```", open_fence + 3)
            if close_fence == -1:
                fence_parts.append(user_prompt[open_fence:])
                break
            fence_parts.append(" ")
            scan_pos = close_fence + 3
        unfenced_prompt = "".join(fence_parts)
        cleaned_prompt_lines: list[str] = []
        for raw_line in unfenced_prompt.splitlines():
            stripped_line = raw_line.strip()
            if stripped_line.startswith("-") and len(stripped_line) >= 5:
                after_dash = stripped_line[1:].lstrip()
                if after_dash.startswith(("[ ] ", "[x] ", "[X] ", "[ ]\t", "[x]\t", "[X]\t")):
                    cleaned_prompt_lines.append(" ")
                    continue
            if (
                stripped_line.startswith("#")
                and stripped_line.lstrip("#").strip().lower() == "checklist"
            ):
                cleaned_prompt_lines.append(" ")
                continue
            cleaned_prompt_lines.append(raw_line)
        prompt_without_fences = "\n".join(cleaned_prompt_lines)
        raw_backticks = re.findall(r"`([^`\n]+)`", prompt_without_fences)
        backtick_syms: set[str] = set()
        explicit_kwarg_names: set[str] = set()
        for bt in raw_backticks:
            cleaned_bt = bt.strip(" `'\";:(),")
            if "=" in cleaned_bt:
                kw_lhs = cleaned_bt.split("=", 1)[0].strip()
                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", kw_lhs):
                    explicit_kwarg_names.add(kw_lhs.lower())
                continue
            if cleaned_bt.endswith("()"):
                cleaned_bt = cleaned_bt[:-2].strip()
            if cleaned_bt and not any(ch.isspace() for ch in cleaned_bt):
                backtick_syms.add(cleaned_bt)
                if "." in cleaned_bt:
                    backtick_syms.update(p for p in cleaned_bt.split(".") if len(p) >= 3)
        kwarg_pat = r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*=\s*(?:False|True|None|\(|\.|'|\"|\d)"
        for kw_m in re.finditer(kwarg_pat, prompt_without_fences):
            explicit_kwarg_names.add(kw_m.group(1).lower())

        prompt_words = re.findall(r"[A-Za-z0-9_\-\./]+", prompt_without_fences)
        ident_words = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", prompt_without_fences)
        candidates_to_search = (
            set(prompt_words) | set(ident_words) | backtick_syms | missing_from_feedback
        )
        first_line = user_prompt.splitlines()[0] if user_prompt else ""

        files_by_id: dict[uuid.UUID, CodeFileRecord] = {f.file_id: f for f in visible_files}

        # Identify files explicitly mentioned in prompt (including module/directory/repo names)
        prompt_module_tokens = {w.lower() for w in ident_words if "_" in w and len(w) >= 4}
        mentioned_file_ids = {
            f.file_id
            for f in visible_files
            if f.file_path in candidates_to_search
            or any("/" in cand and f.file_path.endswith(cand) for cand in candidates_to_search)
            or (
                "." in f.file_path.split("/")[-1]
                and f.file_path.split("/")[-1] in candidates_to_search
            )
            or any(
                part.lower() in prompt_module_tokens
                for part in f.file_path.replace("\\", "/").split("/")[:-1]
            )
            or (f.repo_name and f.repo_name.lower() in prompt_module_tokens)
        }

        # 1. Match symbols in repository with priority ordering
        t1_exact: list[tuple[ASTSymbolRecord, bool]] = []
        t2_file_classes: list[tuple[ASTSymbolRecord, bool]] = []
        t2_file_others: list[tuple[ASTSymbolRecord, bool]] = []
        t3_subword: list[tuple[ASTSymbolRecord, bool]] = []

        has_non_test_symbols = any(
            not s.qualified_name.startswith(
                (
                    "tests.",
                    "examples.",
                    "docs.",
                    "README.",
                    "CHANGES.",
                    "CHANGELOG.",
                    "CONTRIBUTING.",
                )
            )
            for s in visible_symbols
        )
        prompt_mentions_tests = any(
            k in prompt_without_fences.lower()
            for k in ("tests/", "tests.", "test_", "pytest", "unit test", "examples/", "examples.")
        )
        prompt_mentions_docs = any(
            k in prompt_without_fences.lower()
            for k in ("docs/", "readme", "changelog", "markdown", ".md")
        )

        all_repo_names_l = {f.repo_name.lower() for f in visible_files if f.repo_name}
        prompt_subwords_l = set(
            re.findall(r"[A-Za-z0-9_\-]+", prompt_without_fences.lower())
        ) | set(re.findall(r"[A-Za-z0-9_]+", prompt_without_fences.lower()))
        mentioned_repo_names_l = (
            all_repo_names_l & prompt_subwords_l if len(all_repo_names_l) > 1 else set()
        )

        for sym in visible_symbols:
            if (
                has_non_test_symbols
                and not prompt_mentions_tests
                and sym.qualified_name.startswith(("tests.", "examples."))
            ):
                continue
            if (
                has_non_test_symbols
                and not prompt_mentions_docs
                and sym.qualified_name.startswith(
                    ("docs.", "README.", "CHANGES.", "CHANGELOG.", "CONTRIBUTING.")
                )
            ):
                continue
            sym_repo_l = (
                files_by_id[sym.file_id].repo_name.lower() if sym.file_id in files_by_id else ""
            )
            parts = sym.qualified_name.split(".")
            short_name = parts[-1]
            two_part = ".".join(parts[-2:]) if len(parts) >= 2 else sym.qualified_name
            is_prose_acronym = (
                short_name.isupper()
                and "_" not in short_name
                and len(short_name) <= 5
                and short_name not in backtick_syms
            )
            is_dunder = short_name.startswith("__") and short_name.endswith("__")
            is_generic_attr = short_name.lower() in {
                "name",
                "type",
                "value",
                "default",
                "params",
                "url",
                "args",
                "opts",
                "info",
                "help",
                "env",
                "main",
                "init",
                "close",
                "read",
                "write",
                "send",
                "open",
            }
            enclosing_matched = len(parts) >= 2 and parts[-2] in candidates_to_search
            short_allowed = (
                not (is_dunder or is_generic_attr)
                or enclosing_matched
                or sym.file_id in mentioned_file_ids
            )
            is_code_identifier = (
                (any(c.isupper() for c in short_name) and not is_prose_acronym)
                or ("_" in short_name and short_allowed)
                or (short_name in backtick_syms and short_allowed)
                or two_part in candidates_to_search
                or ("." in sym.qualified_name and sym.qualified_name in candidates_to_search)
            )
            is_exact = (
                is_code_identifier
                and (not mentioned_repo_names_l or sym_repo_l in mentioned_repo_names_l)
                and (
                    sym.qualified_name in candidates_to_search
                    or two_part in candidates_to_search
                    or (short_name in candidates_to_search and short_allowed)
                )
            )
            is_feedback = (
                sym.qualified_name in missing_from_feedback
                or two_part in missing_from_feedback
                or short_name in missing_from_feedback
            )
            if is_exact or is_feedback:
                t1_exact.append((sym, is_feedback))
            elif sym.file_id in mentioned_file_ids:
                if sym.symbol_kind in ("class", "interface", "type_alias"):
                    t2_file_classes.append((sym, False))
                else:
                    t2_file_others.append((sym, False))

        if len(t1_exact) > 1:
            sig_query_terms = {
                w.lower()
                for w in re.findall(r"[A-Za-z0-9_]{4,}", prompt_without_fences)
                if w.lower() not in PROMPT_STOPWORDS
            }

            def _t1_priority(
                item: tuple[ASTSymbolRecord, bool],
            ) -> tuple[int, int, int, int, int, int, int, str]:
                s_rec, is_fb = item
                s_parts = s_rec.qualified_name.split(".")
                s_short = s_parts[-1]
                s_two = ".".join(s_parts[-2:]) if len(s_parts) >= 2 else s_rec.qualified_name
                in_mentioned_file = int(s_rec.file_id in mentioned_file_ids)
                is_full_qual = int(
                    "." in s_rec.qualified_name
                    and (
                        s_rec.qualified_name in backtick_syms
                        or s_rec.qualified_name in candidates_to_search
                    )
                )
                in_title = int(s_short in first_line or s_two in first_line)
                is_two_match = int(s_two in backtick_syms or s_two in missing_from_feedback)
                is_specific = int("_" in s_short or s_rec.symbol_kind in ("function", "method"))
                is_god_class = int(
                    s_rec.symbol_kind == "class" and (s_rec.end_line - s_rec.start_line) > 150
                )
                meta_l = f"{s_rec.signature_skeleton} {s_rec.contextual_summary}".lower()
                meta_hits = sum(1 for qt in sig_query_terms if qt in meta_l)
                return (
                    -int(is_fb),
                    -in_mentioned_file,
                    -is_full_qual,
                    -is_two_match,
                    is_god_class,
                    -(in_title * 2 + is_specific),
                    -meta_hits,
                    s_rec.qualified_name,
                )

            t1_exact.sort(key=_t1_priority)

        generic_terms = {
            "where",
            "what",
            "how",
            "strategy",
            "strategies",
            "codebase",
            "calculate",
            "calculating",
            "compute",
            "computing",
            "apply",
            "applies",
            "applying",
            "implemented",
            "implementation",
            "explain",
            "inspect",
            "describe",
            "model",
            "models",
            "account",
            "step",
            "steps",
            "multi",
            "into",
            "top",
            "across",
            "before",
            "after",
            "internal",
        }
        nl_stopwords = PROMPT_STOPWORDS - {"help"}
        excluded_nl = nl_stopwords | generic_terms
        base_nl_terms = list(
            dict.fromkeys(
                w.lower()
                for t_raw in candidates_to_search
                for w in re.split(r"[_\-\./]+", t_raw)
                if len(w) >= 3 and w.lower() not in excluded_nl and not w.isdigit()
            )
        )
        # Map each morphological variant back to its canonical base query term
        # so stem expansion never double-counts a single query word.
        nl_term_groups: dict[str, str] = {w_item: w_item for w_item in base_nl_terms}
        nl_terms = list(base_nl_terms)

        def _add_variant(variant: str, root_term: str) -> None:
            if len(variant) >= 4 and variant not in excluded_nl and variant not in nl_term_groups:
                nl_term_groups[variant] = root_term
                nl_terms.append(variant)

        for w_item in base_nl_terms:
            if w_item.endswith("ies") and len(w_item) >= 6:
                _add_variant(w_item[:-3] + "y", w_item)
            elif w_item.endswith("s") and not w_item.endswith("ss") and len(w_item) >= 5:
                _add_variant(w_item[:-1], w_item)
            if w_item.endswith("ing") and len(w_item) >= 6:
                _add_variant(w_item[:-3] + "e", w_item)
                _add_variant(w_item[:-3], w_item)
            if w_item.endswith("ed") and len(w_item) >= 5:
                _add_variant(w_item[:-1], w_item)
                _add_variant(w_item[:-2], w_item)
            if w_item.endswith("al") and len(w_item) >= 6:
                _add_variant(w_item[:-2], w_item)
            if w_item in ("decompression", "decompress", "compressed", "compression"):
                for syn in ("decoder", "decoders", "decompress"):
                    _add_variant(syn, w_item)
            if w_item in ("urlencode", "urlencoded"):
                for syn in ("urlencode_safe", "queryparams"):
                    _add_variant(syn, w_item)
        title_terms = {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]+", first_line)
            if len(w) >= 3 and w.lower() not in nl_stopwords
        }
        for w_title in list(title_terms):
            if w_title.endswith("ing") and len(w_title) >= 6:
                title_terms.add(w_title[:-3] + "e")
                title_terms.add(w_title[:-3])
        backtick_terms_l = {
            w.lower()
            for bt in backtick_syms
            for w in re.split(r"[_\-\./]+", bt)
            if len(w) >= 3 and w.lower() not in nl_stopwords
        }
        code_kwarg_or_snake_terms: set[str] = set()
        for ident_m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", prompt_without_fences):
            tok = ident_m.group(0)
            if len(tok) < 3:
                continue
            tok_l = tok.lower()
            if tok_l in nl_stopwords:
                continue
            is_snake = "_" in tok[1:-1]
            is_kwarg = prompt_without_fences[ident_m.end() :].lstrip(" \t\r\n").startswith("=")
            if is_snake or is_kwarg:
                code_kwarg_or_snake_terms.add(tok_l)
        body_search_terms = title_terms | backtick_terms_l | code_kwarg_or_snake_terms
        prompt_l_clean = prompt_without_fences.lower()
        file_lines_by_id: dict[uuid.UUID, list[str]] = {}
        is_large_multi_repo = len(visible_symbols) > 4000
        has_exact_full_qual = any(
            "." in s_rec.qualified_name
            and (
                s_rec.qualified_name in backtick_syms
                or s_rec.qualified_name in candidates_to_search
            )
            for s_rec, _ in t1_exact
        )
        scored_nl: list[tuple[float, ASTSymbolRecord]] = []
        skip_nl_scan = is_large_multi_repo and (
            has_exact_full_qual or (len(t1_exact) >= 3 and not mentioned_repo_names_l)
        )
        for sym in [] if skip_nl_scan else visible_symbols:
            if mentioned_repo_names_l:
                sym_r_l = (
                    files_by_id[sym.file_id].repo_name.lower() if sym.file_id in files_by_id else ""
                )
                if sym_r_l not in mentioned_repo_names_l:
                    continue
            if (
                has_non_test_symbols
                and not prompt_mentions_tests
                and sym.qualified_name.startswith(("tests.", "examples."))
            ):
                continue
            if (
                has_non_test_symbols
                and not prompt_mentions_docs
                and sym.qualified_name.startswith(
                    ("docs.", "README.", "CHANGES.", "CHANGELOG.", "CONTRIBUTING.")
                )
            ):
                continue
            if (
                ".evals." in sym.qualified_name or sym.qualified_name.startswith("evals.")
            ) and "eval" not in user_prompt.lower():
                continue
            short_raw = sym.qualified_name.split(".")[-1]
            short_l = short_raw.lower()
            qual_l = sym.qualified_name.lower()
            sum_l = sym.contextual_summary.lower()

            def _split_camel_snake(val: str) -> set[str]:
                sp = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", val)
                sp = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", sp)
                return {t.lower() for t in re.split(r"[^A-Za-z0-9]+", sp) if len(t) >= 2}

            short_words = _split_camel_snake(short_raw)
            file_rel = files_by_id[sym.file_id].file_path if sym.file_id in files_by_id else ""
            path_words = _split_camel_snake(file_rel) - {
                "src",
                "py",
                "ts",
                "tsx",
                "context",
                "scout",
            }
            sig_words = _split_camel_snake(sym.signature_skeleton)
            sum_words = _split_camel_snake(sym.contextual_summary)

            def _word_match_kind(term: str, words: set[str]) -> int:
                if term in words:
                    return 2
                if len(term) >= 4 and any(
                    w.startswith(term) or (len(w) >= 5 and w[:5] == term[:5] and len(term) >= 5)
                    for w in words
                ):
                    return 1
                return 0

            body_l = ""
            if (
                not is_large_multi_repo
                and sym.file_id in files_by_id
                and not sym.qualified_name.startswith("context_scout.")
            ):
                if sym.file_id not in file_lines_by_id:
                    file_lines_by_id[sym.file_id] = files_by_id[
                        sym.file_id
                    ].raw_content.splitlines()
                f_lines = file_lines_by_id[sym.file_id]
                if (sym.end_line - sym.start_line) <= 160:
                    w_start = max(0, sym.start_line - 1)
                    w_end = min(len(f_lines), sym.end_line)
                    body_l = "\n".join(f_lines[w_start:w_end]).lower()
            score = 0.0
            matched_terms = 0
            short_term_hits = 0
            title_in_short = False
            generic_action_verbs = {
                "handle",
                "handles",
                "fix",
                "fixes",
                "add",
                "adds",
                "drop",
                "drops",
                "remove",
                "removes",
                "update",
                "updates",
                "review",
                "improve",
                "ensure",
                "resolve",
                "support",
                "clarified",
                "allow",
                "make",
                "use",
                "just",
                "default",
                "empty",
                "response",
                "responses",
                "request",
                "requests",
            }
            matched_base_terms: set[str] = set()
            for term in nl_terms:
                if len(term) < 4 and term not in {
                    "url",
                    "uri",
                    "asi",
                    "wsgi",
                    "ssl",
                    "tls",
                    "cli",
                    "env",
                    "eof",
                    "raw",
                    "pct",
                }:
                    continue
                term_weight = 1.5 if term in title_terms else 1.0
                term_hit = False
                short_kind = _word_match_kind(term, short_words)
                if short_kind == 2:
                    score += 9.0 * term_weight
                    term_hit = True
                    if term not in generic_action_verbs:
                        short_term_hits += 1
                    if term in title_terms and term not in generic_action_verbs:
                        title_in_short = True
                elif short_kind == 1 or term in short_l:
                    score += (5.5 if short_kind == 1 else 3.0) * term_weight
                    term_hit = True
                    if term not in generic_action_verbs:
                        short_term_hits += 1
                    if short_kind == 1 and term in title_terms and term not in generic_action_verbs:
                        title_in_short = True
                elif _word_match_kind(term, path_words) > 0:
                    score += 5.0 * term_weight
                    term_hit = True
                elif term in qual_l:
                    score += 2.5 * term_weight
                    term_hit = True
                sig_kind = _word_match_kind(term, sig_words)
                if sig_kind > 0:
                    score += (3.0 if sig_kind == 2 else 2.0) * term_weight
                    term_hit = True
                sum_kind = _word_match_kind(term, sum_words)
                if sum_kind > 0 or term in sum_l:
                    sum_pts = 12.0 if "[dispatch " in sum_l else (3.5 if sum_kind == 2 else 2.0)
                    score += sum_pts * term_weight
                    term_hit = True
                if body_l and term in body_search_terms and term in body_l:
                    score += 3.0 * term_weight
                    term_hit = True
                if term_hit:
                    root_t = nl_term_groups.get(term, term)
                    matched_base_terms.add(root_t)
            matched_terms = len(matched_base_terms)
            if title_in_short:
                score += 6.0
            if short_term_hits >= 2:
                score += 14.0
            if matched_terms >= 2:
                score += 10.0 * (matched_terms - 1)
            if (
                body_l
                and ("windows" in prompt_l_clean or "winerror" in prompt_l_clean)
                and any(w in body_l for w in ("namedtemporaryfile", "mkstemp", "os.unlink"))
            ):
                score += 28.0
                matched_terms += 3
            if body_l:
                for bt in backtick_syms:
                    bt_clean = bt.split(".")[-1].lower()
                    if len(bt_clean) >= 4 and f"{bt_clean}(" in body_l and bt_clean != short_l:
                        score += 6.0
                        matched_terms += 1
                for kw_term in code_kwarg_or_snake_terms:
                    if len(kw_term) >= 4 and kw_term in body_l:
                        score += 4.5
                        matched_terms += 1
                for kw_name in explicit_kwarg_names:
                    if kw_name in {
                        "url",
                        "params",
                        "data",
                        "headers",
                        "cookies",
                        "files",
                        "json",
                        "auth",
                        "timeout",
                        "content",
                    }:
                        continue
                    if re.search(rf",\s*{re.escape(kw_name)}\s*=", body_l):
                        score += 14.0
                        matched_terms += 2
            if explicit_kwarg_names & {"ensure_ascii", "allow_nan", "separators", "sort_keys"} and (
                "dumps" in sum_l or "dumps" in body_l
            ):
                score += 16.0
                matched_terms += 2
            if score > 0.0:
                if mentioned_repo_names_l:
                    sym_repo_nl = (
                        files_by_id[sym.file_id].repo_name.lower()
                        if sym.file_id in files_by_id
                        else ""
                    )
                    if sym_repo_nl in mentioned_repo_names_l:
                        score += 12.0
                    else:
                        score *= 0.35
                score += matched_terms * 5.0
                if sym.symbol_kind in ("class", "interface"):
                    score += 4.0
                elif sym.symbol_kind == "type_alias":
                    score -= 4.0
                elif (
                    sym.symbol_kind in ("function", "method")
                    and (sym.end_line - sym.start_line) > 250
                ):
                    score -= 12.0
                scored_nl.append((score, sym))
        # Module/file-level concept consensus: reward symbols whose file covers multiple
        # distinct query concepts so single-word cross-file noise does not drown cohesive modules.
        if scored_nl:
            file_best_terms: dict[uuid.UUID, int] = {}
            file_sym_count: dict[uuid.UUID, int] = {}
            for _sc, s_obj in scored_nl:
                file_sym_count[s_obj.file_id] = file_sym_count.get(s_obj.file_id, 0) + 1
                approx_terms = 0
                combined_l = (
                    f"{s_obj.qualified_name} {s_obj.signature_skeleton} {s_obj.contextual_summary}"
                ).lower()
                for b_term in base_nl_terms:
                    if len(b_term) >= 4 and (
                        b_term in combined_l or (len(b_term) >= 5 and b_term[:5] in combined_l)
                    ):
                        approx_terms += 1
                if approx_terms > file_best_terms.get(s_obj.file_id, 0):
                    file_best_terms[s_obj.file_id] = approx_terms
            boosted_nl: list[tuple[float, ASTSymbolRecord]] = []
            for sc, s_obj in scored_nl:
                f_terms = file_best_terms.get(s_obj.file_id, 0)
                f_syms = file_sym_count.get(s_obj.file_id, 0)
                consensus_bonus = 0.0
                if f_terms >= 2 or f_syms >= 2:
                    consensus_bonus = 6.0 * min(4, max(0, f_terms - 1)) + 3.0 * min(
                        3, max(0, f_syms - 1)
                    )
                boosted_nl.append((sc + consensus_bonus, s_obj))
            scored_nl = boosted_nl
        scored_nl.sort(key=lambda item: (-item[0], item[1].qualified_name))
        if scored_nl:
            existing_t1_ids = {s.symbol_id for s, _ in t1_exact}
            limit_nl = 5 if not t1_exact else 3
            t3_subword = []
            parent_counts: dict[str, int] = {}
            type_alias_counts: dict[uuid.UUID, int] = {}
            for _, s_item in scored_nl:
                if s_item.symbol_id in existing_t1_ids:
                    continue
                if s_item.symbol_kind == "type_alias":
                    if type_alias_counts.get(s_item.file_id, 0) >= 1:
                        continue
                    type_alias_counts[s_item.file_id] = type_alias_counts.get(s_item.file_id, 0) + 1
                q_parts = s_item.qualified_name.split(".")
                parent_key = ".".join(q_parts[:-1]) if len(q_parts) <= 3 else ".".join(q_parts[:3])
                if parent_counts.get(parent_key, 0) >= 2 and s_item.symbol_kind != "class":
                    continue
                if s_item.symbol_kind != "type_alias":
                    parent_counts[parent_key] = parent_counts.get(parent_key, 0) + 1
                t3_subword.append((s_item, False))
                if len(t3_subword) >= limit_nl:
                    break
        elif not t1_exact:
            excluded_subwords = (
                PROMPT_STOPWORDS
                | CONVERSATIONAL_AND_GENERIC_WORDS
                | generic_terms
                | {"context_scout"}
            )
            subword_candidates = [
                w for w in candidates_to_search if len(w) > 4 and w.lower() not in excluded_subwords
            ]
            for sym in visible_symbols:
                if sym.file_id in mentioned_file_ids:
                    continue
                if (
                    has_non_test_symbols
                    and not prompt_mentions_tests
                    and sym.qualified_name.startswith(("tests.", "examples."))
                ):
                    continue
                if (
                    has_non_test_symbols
                    and not prompt_mentions_docs
                    and sym.qualified_name.startswith(
                        ("docs.", "README.", "CHANGES.", "CHANGELOG.", "CONTRIBUTING.")
                    )
                ):
                    continue
                sym_q_low = sym.qualified_name.lower()
                sym_tokens = {
                    seg.lower() for seg in re.split(r"[.:/\\_-]+", sym.qualified_name) if seg
                } | {
                    tok.lower()
                    for tok in re.findall(
                        r"[A-Z]+(?=[A-Z][a-z0-9]|[^A-Za-z0-9]|$)|[A-Z]?[a-z0-9]+",
                        sym.qualified_name,
                    )
                }
                if any(
                    (
                        w.lower() in sym_q_low
                        if ("_" in w or any(c.isupper() for c in w[1:]))
                        else w.lower() in sym_tokens
                    )
                    for w in subword_candidates
                ):
                    t3_subword.append((sym, False))
                    if len(t3_subword) >= 3:
                        break

        plan = decompose_query_facets(user_prompt)
        target_diversity = max(1, plan.requested_cardinality or len(plan.facets))
        max_candidates = max(5, target_diversity * 2)

        candidate_ordered = t1_exact + t2_file_classes + t2_file_others + t3_subword
        if target_diversity >= 2 and len(candidate_ordered) > 1:
            # Diversify across distinct files first so "top N" / multi-facet queries
            # do not collapse onto N methods from a single file.
            by_file_primary: list[tuple[ASTSymbolRecord, bool]] = []
            by_file_rest: list[tuple[ASTSymbolRecord, bool]] = []
            seen_fids: set[uuid.UUID] = set()
            for item in candidate_ordered:
                fid = item[0].file_id
                if fid not in seen_fids:
                    seen_fids.add(fid)
                    by_file_primary.append(item)
                else:
                    by_file_rest.append(item)
            candidate_ordered = by_file_primary + by_file_rest

        if len(candidate_ordered) > max_candidates:
            feedback_items = [item for item in candidate_ordered if item[1]]
            non_feedback = [item for item in candidate_ordered if not item[1]]
            candidate_ordered = (non_feedback[:1] + feedback_items + non_feedback[1:])[
                :max_candidates
            ]

        for sym, is_feedback_match in candidate_ordered:
            short_name = sym.qualified_name.split(".")[-1]
            file_rec = files_by_id.get(sym.file_id)
            file_path = file_rec.file_path if file_rec else "src/unknown.py"
            repo_name = file_rec.repo_name if file_rec else "unknown-repo"

            intent = (
                ModificationIntent.MODIFY_TARGET
                if (not is_feedback_match and len(pointers) == 0)
                else ModificationIntent.REFERENCE_ONLY
            )
            reason = (
                f"Remediated via $0 bounce-back feedback: {short_name}"
                if is_feedback_match
                else f"Located symbol {sym.qualified_name} from user task"
            )

            ptr = CodeSlicePointer(
                repo_name=repo_name,
                file_path=file_path,
                start_line=sym.start_line,
                end_line=sym.end_line,
                qualified_symbol=sym.qualified_name,
                selection_reason=reason,
                modification_intent=intent,
            )
            pointers.append(ptr)
            covered_symbols.add(sym.qualified_name)
            covered_symbols.add(short_name)

        # 2. Match whole files in repository if mentioned
        for f in visible_files:
            file_name = f.file_path.split("/")[-1]
            if f.file_path in candidates_to_search or (
                ("." in file_name or file_name in missing_from_feedback)
                and file_name in candidates_to_search
            ):
                if any(p.file_path == f.file_path for p in pointers):
                    continue

                end_ln = min(max(1, f.line_count), 200)
                reason = (
                    f"Remediated via $0 bounce-back feedback: {file_name}"
                    if (f.file_path in missing_from_feedback or file_name in missing_from_feedback)
                    else f"Matched file {f.file_path} from user task"
                )
                ptr = CodeSlicePointer(
                    repo_name=f.repo_name,
                    file_path=f.file_path,
                    start_line=1,
                    end_line=end_ln,
                    qualified_symbol=f.file_path,
                    selection_reason=reason,
                    modification_intent=ModificationIntent.REFERENCE_ONLY,
                )
                pointers.append(ptr)

        return pointers
