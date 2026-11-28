"""Target file slice coalescing and import-header enrichment mixin."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from context_scout.db.repositories import CodeFileRecord
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    ModificationIntent,
    VerbatimCodeSlice,
)

if TYPE_CHECKING:
    from context_scout.ast_engine.deterministic_slicer import DeterministicSlicer

logger = logging.getLogger(__name__)


class SliceCoalesceMixin:
    """Prunes cross-repo noise, coalesces overlapping windows, and attaches import headers."""

    if TYPE_CHECKING:
        slicer: DeterministicSlicer

    def _coalesce_and_enrich_target_file_slices(
        self,
        hydrated_slices: list[VerbatimCodeSlice],
        files_by_path: dict[str, CodeFileRecord],
        user_prompt: str,
    ) -> list[VerbatimCodeSlice]:
        """Prunes cross-repo noise, coalesces same-file slices, and attaches import headers."""
        if not hydrated_slices:
            return hydrated_slices

        primary = hydrated_slices[0]
        primary_repo_prefix = primary.file_path.split("/", 1)[0].lower()
        prompt_lower = user_prompt.lower()
        explicitly_scoped_to_primary_repo = (
            len(primary_repo_prefix) >= 3 and primary_repo_prefix in prompt_lower
        )

        filtered: list[VerbatimCodeSlice] = [primary]
        for s in hydrated_slices[1:]:
            s_repo_prefix = s.file_path.split("/", 1)[0].lower()
            if (
                explicitly_scoped_to_primary_repo
                and s.modification_intent == ModificationIntent.REFERENCE_ONLY
                and s_repo_prefix != primary_repo_prefix
                and s_repo_prefix not in prompt_lower
            ):
                continue
            filtered.append(s)

        file_rec = files_by_path.get(primary.file_path)
        if file_rec is None:
            return filtered

        same_file_slices = [s for s in filtered if s.file_path == primary.file_path]
        # 1. If the target file is compact (<= 60 lines) and has multiple slices in the pack,
        # widen the primary MODIFY_TARGET slice to span the contiguous file so the executor
        # never receives disjoint out-of-order fragments with missing gap lines.
        if file_rec.line_count <= 60 and len(same_file_slices) >= 2:
            try:
                coalesced_ptr = CodeSlicePointer(
                    repo_name=primary.repo_name,
                    file_path=primary.file_path,
                    start_line=1,
                    end_line=file_rec.line_count,
                    qualified_symbol=primary.qualified_symbol,
                    selection_reason=primary.selection_reason,
                    modification_intent=primary.modification_intent,
                )
                filtered[0] = self.slicer.slice_pointer(
                    pointer=coalesced_ptr,
                    file_record=file_rec,
                    auto_expanded_by_ast=primary.auto_expanded_by_ast,
                )
            except Exception as exc:
                logger.debug(
                    "Compact-file slice coalescing skipped for %s (%s): %s",
                    primary.file_path,
                    type(exc).__name__,
                    exc,
                )
        elif len(same_file_slices) >= 2:
            # 2. For larger files, merge same-file slices separated by <= 15 lines
            raw_lines = file_rec.raw_content.splitlines()
            min_l = primary.start_line
            max_l = primary.end_line
            for sf in sorted(same_file_slices[1:], key=lambda x: x.start_line):
                if (
                    sf.modification_intent == primary.modification_intent
                    and sf.end_line >= min_l - 15
                    and sf.start_line <= max_l + 15
                ):
                    new_min = min(min_l, sf.start_line)
                    new_max = max(max_l, sf.end_line)
                    if (new_max - new_min + 1) <= 85:
                        cand_code = "\n".join(raw_lines[new_min - 1 : new_max])
                        if not self.slicer._has_unclosed_delimiters(
                            cand_code, file_path=primary.file_path
                        ):
                            min_l, max_l = new_min, new_max
            if min_l != primary.start_line or max_l != primary.end_line:
                try:
                    coalesced_ptr = CodeSlicePointer(
                        repo_name=primary.repo_name,
                        file_path=primary.file_path,
                        start_line=min_l,
                        end_line=max_l,
                        qualified_symbol=primary.qualified_symbol,
                        selection_reason=primary.selection_reason,
                        modification_intent=primary.modification_intent,
                    )
                    filtered[0] = self.slicer.slice_pointer(
                        pointer=coalesced_ptr,
                        file_record=file_rec,
                        auto_expanded_by_ast=primary.auto_expanded_by_ast,
                    )
                except Exception as exc:
                    logger.debug(
                        "Adjacent slice merge skipped for %s (%s): %s",
                        primary.file_path,
                        type(exc).__name__,
                        exc,
                    )

        # 3. Attach compact top-of-file import & referenced module-constant header
        raw_lines = file_rec.raw_content.splitlines()
        target_text = filtered[0].verbatim_code_with_lines
        if filtered[0].start_line > 15 and not any(
            s.file_path == primary.file_path and s.start_line <= 5 for s in filtered
        ):
            limit_line = min(35, filtered[0].start_line - 1, len(raw_lines))
            last_header_line = 0
            for idx in range(limit_line):
                stripped = raw_lines[idx].strip()
                if stripped.startswith(("import ", "from ", "package ", "use ")):
                    last_header_line = idx + 1
                else:
                    const_m = re.match(
                        r"^(?:export\s+)?(?:const\s+)?([A-Z_][A-Z0-9_]{2,})\s*(?::[^=]+)?=",
                        stripped,
                    )
                    if const_m and re.search(rf"\b{re.escape(const_m.group(1))}\b", target_text):
                        last_header_line = idx + 1
            if last_header_line > 0:
                while last_header_line > 0 and self.slicer._has_unclosed_delimiters(
                    "\n".join(raw_lines[:last_header_line]), file_path=primary.file_path
                ):
                    last_header_line -= 1
            if last_header_line > 0:
                try:
                    hdr_ptr = CodeSlicePointer(
                        repo_name=primary.repo_name,
                        file_path=primary.file_path,
                        start_line=1,
                        end_line=last_header_line,
                        qualified_symbol=primary.qualified_symbol,
                        selection_reason=(f"Top-of-file import header for {primary.file_path}"),
                        modification_intent=ModificationIntent.REFERENCE_ONLY,
                    )
                    hdr_slice = self.slicer.slice_pointer(
                        pointer=hdr_ptr,
                        file_record=file_rec,
                        auto_expanded_by_ast=True,
                    )
                    filtered.append(hdr_slice)
                except Exception as exc:
                    logger.debug(
                        "Top-of-file import header slice skipped for %s (%s): %s",
                        primary.file_path,
                        type(exc).__name__,
                        exc,
                    )

        # 4. If MODIFY_TARGET is a class method, attach enclosing class header & __init__/fields
        if filtered[0].start_line > 10 and len(raw_lines) >= filtered[0].start_line:
            target_first_raw = raw_lines[filtered[0].start_line - 1]
            target_indent = len(target_first_raw) - len(target_first_raw.lstrip())
            if target_indent > 0 or "." in primary.qualified_symbol:
                enclosing_cls_line: int | None = None
                for idx in range(filtered[0].start_line - 2, -1, -1):
                    ln = raw_lines[idx]
                    ln_stripped = ln.lstrip()
                    ln_indent = len(ln) - len(ln_stripped)
                    if ln_indent < target_indent and ln_stripped.startswith(
                        ("class ", "export class ", "abstract class ", "export abstract class ")
                    ):
                        enclosing_cls_line = idx + 1
                        break
                if enclosing_cls_line is not None:
                    cls_end_cap = min(
                        filtered[0].start_line - 1,
                        enclosing_cls_line + 24,
                        len(raw_lines),
                    )
                    max_scan = min(
                        filtered[0].start_line - 1,
                        enclosing_cls_line + 80,
                        len(raw_lines),
                    )
                    candidate_end = cls_end_cap
                    delim_ok = False
                    while candidate_end <= max_scan:
                        code_cand = "\n".join(raw_lines[enclosing_cls_line - 1 : candidate_end])
                        if not self.slicer._has_unclosed_delimiters(
                            code_cand, file_path=primary.file_path
                        ):
                            cls_end_cap = candidate_end
                            delim_ok = True
                            break
                        candidate_end += 1

                    if not delim_ok:
                        candidate_end = cls_end_cap - 1
                        while candidate_end >= enclosing_cls_line:
                            code_cand = "\n".join(raw_lines[enclosing_cls_line - 1 : candidate_end])
                            if not self.slicer._has_unclosed_delimiters(
                                code_cand, file_path=primary.file_path
                            ):
                                cls_end_cap = candidate_end
                                delim_ok = True
                                break
                            candidate_end -= 1

                    already_covers_cls = any(
                        s.file_path == primary.file_path
                        and s.start_line <= enclosing_cls_line
                        and s.end_line >= min(enclosing_cls_line + 3, cls_end_cap)
                        for s in filtered
                    )
                    if delim_ok and not already_covers_cls and cls_end_cap >= enclosing_cls_line:
                        try:
                            cls_ptr = CodeSlicePointer(
                                repo_name=primary.repo_name,
                                file_path=primary.file_path,
                                start_line=enclosing_cls_line,
                                end_line=cls_end_cap,
                                qualified_symbol=primary.qualified_symbol,
                                selection_reason=(
                                    "Enclosing class & constructor state for "
                                    f"{primary.qualified_symbol}"
                                ),
                                modification_intent=ModificationIntent.REFERENCE_ONLY,
                            )
                            cls_slice = self.slicer.slice_pointer(
                                pointer=cls_ptr,
                                file_record=file_rec,
                                auto_expanded_by_ast=True,
                            )
                            filtered.append(cls_slice)
                        except Exception as exc:
                            logger.debug(
                                "Enclosing class slice skipped for %s (%s): %s",
                                primary.file_path,
                                type(exc).__name__,
                                exc,
                            )

        return filtered
