"""Local Best-of-N multi-turn self-play distillation engine across all 5 archetypes."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from context_scout.agents.llm_backend import GPUPriorityClass, LLMBackendSPI
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
)
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    DomainKnowledgeBrief,
    ModificationIntent,
)
from context_scout.tuning.distiller_pkg.models_and_splits import (
    TARGET_BOUNCE_BACK_RATIO,
    BestOfNStats,
    SelfPlayTaskSpec,
)
from context_scout.tuning.specialization_compiler import (
    ChangeImpactMRReviewReport,
    CompiledSpecialization,
    ComplianceAuditFinding,
    ComplianceSecurityAuditReport,
    SpecializationArchetype,
    SpecializationValidationResult,
)


class BestOfNSelfPlayEngine:
    """Local Best-of-8 multi-turn self-play generator across all 5 specialization archetypes."""

    def __init__(
        self,
        *,
        compiled: CompiledSpecialization,
        llm_backend: LLMBackendSPI | None = None,
        n: int = 8,
        require_live_teacher: bool = False,
        seed: int = 42,
    ) -> None:
        if n < 1:
            raise ValueError(f"Best-of-N n must be >= 1, got {n}")
        self.compiled = compiled
        self.llm_backend = llm_backend
        self.n = int(n)
        self.require_live_teacher = require_live_teacher
        self._rng = random.Random(seed)

    @staticmethod
    def _score_candidate(res: SpecializationValidationResult) -> tuple[float, int, int]:
        payload = res.parsed_payload
        grounding_count = 0
        completeness = 1.0
        if isinstance(payload, list):
            grounding_count = len(payload)
        elif isinstance(payload, DomainKnowledgeBrief):
            grounding_count = len(payload.verified_citations)
            completeness = float(payload.completeness_ratio)
        elif isinstance(payload, ComplianceSecurityAuditReport):
            grounding_count = len(payload.findings) + len(payload.verified_citations)
        elif isinstance(payload, ChangeImpactMRReviewReport):
            grounding_count = len(payload.impacted_slices) + len(payload.supporting_citations)
        elif isinstance(payload, Mapping):
            grounding_count = max(1, len(payload))
        return (completeness, grounding_count, -len(res.canonical_json))

    @staticmethod
    def _dummy_value_for_schema(prop_schema: Mapping[str, Any], key_name: str, idx: int) -> Any:
        if "enum" in prop_schema and isinstance(prop_schema["enum"], list) and prop_schema["enum"]:
            return prop_schema["enum"][idx % len(prop_schema["enum"])]
        ptype = str(prop_schema.get("type") or "string")
        if ptype == "integer":
            minimum = prop_schema.get("minimum")
            base = int(minimum) if isinstance(minimum, (int, float)) else 1
            return base + idx
        if ptype == "number":
            minimum = prop_schema.get("minimum")
            base_f = float(minimum) if isinstance(minimum, (int, float)) else 1.0
            return round(base_f + 0.1 * idx, 3)
        if ptype == "boolean":
            return idx % 2 == 0
        if ptype == "array":
            item_schema = prop_schema.get("items") or {"type": "string"}
            if isinstance(item_schema, Mapping):
                return [
                    BestOfNSelfPlayEngine._dummy_value_for_schema(
                        item_schema, f"{key_name}_item", idx
                    )
                ]
            return [f"{key_name}_{idx}"]
        if ptype == "object":
            sub_props = prop_schema.get("properties") or {}
            if isinstance(sub_props, Mapping) and sub_props:
                return {
                    k: BestOfNSelfPlayEngine._dummy_value_for_schema(v, str(k), idx)
                    for k, v in sub_props.items()
                    if isinstance(v, Mapping)
                }
            return {"key": f"{key_name}_{idx}"}
        min_len = int(prop_schema.get("minLength") or 4)
        base_str = f"{key_name}_verified_{idx}"
        while len(base_str) < min_len:
            base_str += f"_{idx}"
        return base_str

    def build_tasks_from_corpus(
        self,
        *,
        code_files: Sequence[CodeFileRecord],
        ast_symbols: Sequence[ASTSymbolRecord],
        ast_edges: Sequence[ASTEdgeRecord],
        doc_chunks: Sequence[DocChunkRecord],
        max_tasks: int = 80,
    ) -> list[SelfPlayTaskSpec]:
        """Builds grounded tasks tailored to the compiled specialization archetype."""
        del ast_edges
        arch = self.compiled.archetype
        domain_id = self.compiled.domain_id
        files_by_id = {f.file_id: f for f in code_files}
        tasks: list[SelfPlayTaskSpec] = []

        if arch in (
            SpecializationArchetype.POINTER_LOCALIZATION,
            SpecializationArchetype.CHANGE_IMPACT_MR_REVIEW,
        ):
            eligible_syms = [
                s
                for s in ast_symbols
                if s.file_id in files_by_id
                and files_by_id[s.file_id].line_count >= max(1, s.start_line)
            ]
            if not eligible_syms and code_files:
                for idx, cf in enumerate(code_files[:max_tasks]):
                    end_ln = max(1, min(cf.line_count, 30))
                    ptr = CodeSlicePointer(
                        repo_name=cf.repo_name,
                        file_path=cf.file_path,
                        start_line=1,
                        end_line=end_ln,
                        qualified_symbol=Path(cf.file_path).stem,
                        selection_reason=f"Grounded file slice for {cf.file_path}",
                        modification_intent=ModificationIntent.MODIFY_TARGET,
                    )
                    ts = getattr(cf, "indexed_at", None) or datetime.now(UTC)
                    gold = (
                        json.dumps([ptr.model_dump()], indent=2)
                        if arch == SpecializationArchetype.POINTER_LOCALIZATION
                        else ChangeImpactMRReviewReport(
                            domain_id=domain_id,
                            mr_or_commit_ref=cf.git_commit_sha,
                            risk_level="medium",
                            review_summary=f"Review change impact on {cf.file_path}",
                            impacted_slices=[ptr],
                        ).model_dump_json(indent=2)
                    )
                    bad_ptr = ptr.model_copy(update={"end_line": cf.line_count + 500})
                    tasks.append(
                        SelfPlayTaskSpec(
                            task_id=f"sp_{arch.value}_{idx}",
                            domain_id=domain_id,
                            user_prompt=(
                                f"Inspect and localize `{cf.file_path}` in `{cf.repo_name}`."
                            ),
                            context_block=(
                                f"Candidate: [repo={cf.repo_name} | file={cf.file_path} | "
                                f"lines=1-{end_ln}]"
                            ),
                            repo_name=cf.repo_name,
                            doc_id="",
                            timestamp=ts,
                            gold_output_json=gold,
                            bad_draft_json=json.dumps([bad_ptr.model_dump()], indent=2),
                            split_group_id=f"src_file:{cf.repo_name}:{Path(cf.file_path).parent}",
                        )
                    )
                return tasks[:max_tasks]

            for idx, sym in enumerate(eligible_syms[:max_tasks]):
                cf = files_by_id[sym.file_id]
                end_ln = max(sym.start_line, min(sym.end_line, cf.line_count))
                ptr = CodeSlicePointer(
                    repo_name=cf.repo_name,
                    file_path=cf.file_path,
                    start_line=sym.start_line,
                    end_line=end_ln,
                    qualified_symbol=sym.qualified_name,
                    selection_reason=f"Grounded AST symbol {sym.qualified_name}",
                    modification_intent=ModificationIntent.MODIFY_TARGET,
                )
                bad_ptr = ptr.model_copy(update={"end_line": cf.line_count + 999})
                ts = getattr(cf, "indexed_at", None) or datetime.now(UTC)
                if arch == SpecializationArchetype.POINTER_LOCALIZATION:
                    gold_json = json.dumps([ptr.model_dump()], indent=2)
                    bad_json = json.dumps([bad_ptr.model_dump()], indent=2)
                    prompt = (
                        f"Localize the exact AST slice for `{sym.qualified_name}` in "
                        f"`{cf.file_path}`."
                    )
                else:
                    gold_mr = ChangeImpactMRReviewReport(
                        domain_id=domain_id,
                        mr_or_commit_ref=cf.git_commit_sha,
                        risk_level="medium",
                        review_summary=(
                            f"Change impact review for `{sym.qualified_name}` in `{cf.file_path}`"
                        ),
                        impacted_slices=[ptr],
                        side_effect_risks=[f"Verify callers of {sym.qualified_name}"],
                    )
                    gold_json = gold_mr.model_dump_json(indent=2)
                    bad_mr = gold_mr.model_copy(update={"impacted_slices": [bad_ptr]})
                    bad_json = bad_mr.model_dump_json(indent=2)
                    prompt = (
                        f"Assess merge-request change impact for `{sym.qualified_name}` in "
                        f"`{cf.file_path}`."
                    )
                parts = Path(cf.file_path).parts
                mod_grp = (
                    f"src/context_scout/{parts[2]}"
                    if len(parts) >= 3 and parts[0] == "src" and parts[1] == "context_scout"
                    else str(Path(cf.file_path).parent)
                )
                tasks.append(
                    SelfPlayTaskSpec(
                        task_id=f"sp_{arch.value}_{idx}",
                        domain_id=domain_id,
                        user_prompt=self.compiled.expand_query_with_glossary(prompt),
                        context_block=(
                            f"Retrieved AST Candidate: [repo={cf.repo_name} | "
                            f"file={cf.file_path} | "
                            f"symbol={sym.qualified_name} | lines={sym.start_line}-{end_ln}]"
                        ),
                        repo_name=cf.repo_name,
                        doc_id="",
                        timestamp=ts,
                        gold_output_json=gold_json,
                        bad_draft_json=bad_json,
                        split_group_id=mod_grp,
                    )
                )
            return tasks[:max_tasks]

        if arch == SpecializationArchetype.EXTRACTIVE_SYNTHESIS:
            for idx, chk in enumerate(doc_chunks[:max_tasks]):
                lines = [
                    ln.strip() for ln in chk.verbatim_content.splitlines() if len(ln.strip()) >= 20
                ]
                quote = (lines[0][:180] if lines else chk.verbatim_content[:180]).strip()
                if len(quote) < 12:
                    continue
                cit = DocCitationSpan(
                    chunk_id=str(chk.chunk_id),
                    doc_id=chk.doc_id,
                    doc_title=chk.doc_title,
                    source_uri=chk.source_uri,
                    section_heading=chk.section_heading or "Main",
                    verbatim_quote=quote,
                )
                brief = DomainKnowledgeBrief(
                    brief_title=f"{chk.doc_title} — {chk.section_heading or 'Main'}",
                    domain_id=domain_id,
                    executive_summary=f"Grounded synthesis: {quote}",
                    core_findings_and_rules=[quote],
                    domain_constraints_and_caveats=[f"Grounded in {chk.doc_id}"],
                    known_risks_and_failure_modes=["Verify freshness against latest revision"],
                    verified_citations=[cit],
                    completeness_ratio=1.0,
                    sufficiency_verdict="sufficient",
                    missing_aspects=[],
                )
                bad_cit = cit.model_copy(
                    update={"verbatim_quote": "Fabricated claim missing from retrieved chunk."}
                )
                bad_brief = brief.model_copy(update={"verified_citations": [bad_cit]})
                ts_dt = (
                    datetime.combine(chk.published_date, datetime.min.time(), tzinfo=UTC)
                    if chk.published_date is not None
                    else datetime.now(UTC)
                )
                tasks.append(
                    SelfPlayTaskSpec(
                        task_id=f"sp_synth_{idx}",
                        domain_id=domain_id,
                        user_prompt=self.compiled.expand_query_with_glossary(
                            f"Synthesize a grounded knowledge brief for `{chk.doc_title}` "
                            f"({chk.section_heading})."
                        ),
                        context_block=(
                            f"[Chunk | chunk_id={chk.chunk_id} | doc_id={chk.doc_id} | "
                            f"title={chk.doc_title} | section={chk.section_heading}]\n"
                            f"{chk.verbatim_content[:1400]}"
                        ),
                        repo_name="",
                        doc_id=chk.doc_id,
                        timestamp=ts_dt,
                        gold_output_json=brief.model_dump_json(indent=2),
                        bad_draft_json=bad_brief.model_dump_json(indent=2),
                        split_group_id=chk.doc_id,
                    )
                )
            return tasks[:max_tasks]

        if arch == SpecializationArchetype.COMPLIANCE_SECURITY_AUDIT:
            for idx, chk in enumerate(doc_chunks[:max_tasks]):
                quote = chk.verbatim_content.strip().splitlines()[0][:180].strip()
                if len(quote) < 12:
                    continue
                cit = DocCitationSpan(
                    chunk_id=str(chk.chunk_id),
                    doc_id=chk.doc_id,
                    doc_title=chk.doc_title,
                    source_uri=chk.source_uri,
                    section_heading=chk.section_heading or "Policy",
                    verbatim_quote=quote,
                )
                finding = ComplianceAuditFinding(
                    control_id=f"CTRL-{idx + 1:03d}",
                    rule_or_policy=chk.section_heading or chk.doc_title,
                    status="pass",
                    remediation="Maintain control enforcement and continuous audit logging.",
                    evidence_citation=cit,
                )
                report = ComplianceSecurityAuditReport(
                    domain_id=domain_id,
                    audit_verdict="compliant",
                    severity="low",
                    executive_summary=f"Compliance audit grounded in {chk.doc_id}: {quote}",
                    findings=[finding],
                    verified_citations=[cit],
                )
                bad_cit = cit.model_copy(
                    update={"verbatim_quote": "Unverified policy text absent from chunk."}
                )
                bad_report = report.model_copy(
                    update={
                        "findings": [finding.model_copy(update={"evidence_citation": bad_cit})],
                        "verified_citations": [bad_cit],
                    }
                )
                ts_dt = (
                    datetime.combine(chk.published_date, datetime.min.time(), tzinfo=UTC)
                    if chk.published_date is not None
                    else datetime.now(UTC)
                )
                tasks.append(
                    SelfPlayTaskSpec(
                        task_id=f"sp_audit_{idx}",
                        domain_id=domain_id,
                        user_prompt=self.compiled.expand_query_with_glossary(
                            f"Audit compliance controls in `{chk.doc_title}`."
                        ),
                        context_block=(
                            f"[Policy Chunk | chunk_id={chk.chunk_id} | doc_id={chk.doc_id}]\n"
                            f"{chk.verbatim_content[:1400]}"
                        ),
                        repo_name="",
                        doc_id=chk.doc_id,
                        timestamp=ts_dt,
                        gold_output_json=report.model_dump_json(indent=2),
                        bad_draft_json=bad_report.model_dump_json(indent=2),
                        split_group_id=chk.doc_id,
                    )
                )
            for idx, cf in enumerate(code_files[: max(0, max_tasks - len(tasks))]):
                end_ln = max(1, min(cf.line_count, 25))
                ptr = CodeSlicePointer(
                    repo_name=cf.repo_name,
                    file_path=cf.file_path,
                    start_line=1,
                    end_line=end_ln,
                    qualified_symbol=Path(cf.file_path).stem,
                    selection_reason=f"Security audit evidence in {cf.file_path}",
                    modification_intent=ModificationIntent.REFERENCE_ONLY,
                )
                finding = ComplianceAuditFinding(
                    control_id=f"SEC-{idx + 1:03d}",
                    rule_or_policy="Access & Input Boundary Verification",
                    status="pass",
                    remediation="Enforce strict boundary validation and parameterized queries.",
                    evidence_pointer=ptr,
                )
                report = ComplianceSecurityAuditReport(
                    domain_id=domain_id,
                    audit_verdict="compliant",
                    severity="low",
                    executive_summary=f"Code security audit of {cf.file_path}",
                    findings=[finding],
                    code_pointers=[ptr],
                )
                bad_ptr = ptr.model_copy(update={"end_line": cf.line_count + 500})
                bad_report = report.model_copy(
                    update={
                        "findings": [finding.model_copy(update={"evidence_pointer": bad_ptr})],
                        "code_pointers": [bad_ptr],
                    }
                )
                tasks.append(
                    SelfPlayTaskSpec(
                        task_id=f"sp_audit_code_{idx}",
                        domain_id=domain_id,
                        user_prompt=f"Perform a security audit on `{cf.file_path}`.",
                        context_block=(
                            f"[Code Candidate | repo={cf.repo_name} | file={cf.file_path} | "
                            f"lines=1-{end_ln}]"
                        ),
                        repo_name=cf.repo_name,
                        doc_id="",
                        timestamp=getattr(cf, "indexed_at", None) or datetime.now(UTC),
                        gold_output_json=report.model_dump_json(indent=2),
                        bad_draft_json=bad_report.model_dump_json(indent=2),
                        split_group_id=f"{cf.repo_name}:{cf.file_path}",
                    )
                )
            return tasks[:max_tasks]

        schema = self.compiled.output_json_schema
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        source_records: list[tuple[str, str, str, datetime, str]] = [
            (
                cf.repo_name,
                "",
                f"Generate custom JSON contract for `{cf.file_path}`.",
                getattr(cf, "indexed_at", None) or datetime.now(UTC),
                f"{cf.repo_name}:{cf.file_path}",
            )
            for cf in code_files
        ] + [
            (
                "",
                dc.doc_id,
                f"Generate custom JSON contract for `{dc.doc_title}`.",
                datetime.combine(dc.published_date, datetime.min.time(), tzinfo=UTC)
                if dc.published_date is not None
                else datetime.now(UTC),
                dc.doc_id,
            )
            for dc in doc_chunks
        ]
        for idx, (r_name, d_id, prompt, ts_dt, grp) in enumerate(source_records[:max_tasks]):
            instance: dict[str, Any] = {}
            if isinstance(props, Mapping):
                for key, sub_schema in props.items():
                    if isinstance(sub_schema, Mapping):
                        instance[str(key)] = self._dummy_value_for_schema(sub_schema, str(key), idx)
            bad_instance = {"_malformed_contract": True}
            tasks.append(
                SelfPlayTaskSpec(
                    task_id=f"sp_custom_{idx}",
                    domain_id=domain_id,
                    user_prompt=self.compiled.expand_query_with_glossary(prompt),
                    context_block=f"Domain: {domain_id} | Group: {grp}",
                    repo_name=r_name,
                    doc_id=d_id,
                    timestamp=ts_dt,
                    gold_output_json=json.dumps(instance, indent=2),
                    bad_draft_json=json.dumps(bad_instance, indent=2),
                    split_group_id=grp,
                )
            )
        return tasks[:max_tasks]

    def _invoke_backend_completion(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
    ) -> str:
        assert self.llm_backend is not None
        complete_fn = getattr(self.llm_backend, "complete_messages", None)
        if callable(complete_fn):
            res = complete_fn(
                messages,
                domain_id=self.compiled.domain_id,
                temperature=temperature,
                max_tokens=1024,
                json_schema=self.compiled.output_json_schema,
                priority=GPUPriorityClass.P2,
            )
            return str(getattr(res, "content", res))

        sys_msg = "\n".join(str(m["content"]) for m in messages if m.get("role") == "system")
        conv_msg = "\n\n".join(
            f"{m['role']}: {m['content']}" for m in messages if m.get("role") != "system"
        )
        return self.llm_backend.complete(
            conv_msg,
            domain_id=self.compiled.domain_id,
            system_instruction=sys_msg or None,
            max_tokens=1024,
            priority=GPUPriorityClass.P2,
        )

    def run_self_play(
        self,
        tasks: Sequence[SelfPlayTaskSpec],
        *,
        code_files: Sequence[CodeFileRecord] = (),
        ast_symbols: Sequence[ASTSymbolRecord] = (),
        doc_chunks: Sequence[DocChunkRecord] = (),
        bounce_back_ratio: float = TARGET_BOUNCE_BACK_RATIO,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], BestOfNStats]:
        """Runs Best-of-N self-play tournament & bounce-back recovery over ``tasks``."""
        sft_items: list[dict[str, Any]] = []
        dpo_items: list[dict[str, Any]] = []
        candidates_evaluated = 0
        candidates_passed = 0
        bounce_back_count = 0

        target_bounces = max(1, round(len(tasks) * bounce_back_ratio)) if len(tasks) >= 5 else 0

        for idx, task in enumerate(tasks):
            user_content = f"{task.user_prompt}\n{task.context_block}".strip()
            base_messages = self.compiled.format_messages(user_content)
            passing: list[tuple[tuple[float, int, int], str]] = []
            failing: list[tuple[str, str]] = []

            if self.llm_backend is not None:
                for cand_idx in range(self.n):
                    temp = min(0.8, 0.05 + 0.10 * cand_idx)
                    raw_out = self._invoke_backend_completion(base_messages, temperature=temp)
                    candidates_evaluated += 1
                    val_res = self.compiled.validate_output(
                        raw_out,
                        code_files=code_files or None,
                        ast_symbols=ast_symbols or None,
                        doc_chunks=doc_chunks or None,
                    )
                    if val_res.passed:
                        candidates_passed += 1
                        passing.append((self._score_candidate(val_res), val_res.canonical_json))
                    else:
                        failing.append(
                            (
                                raw_out,
                                val_res.bounce_back_feedback or "Fix schema and grounding.",
                            )
                        )
            else:
                if self.require_live_teacher:
                    raise RuntimeError(
                        "require_live_teacher=True requires an online LLMBackendSPI instance "
                        "(paid_tokens_spent=0, zero fabricated fallback)"
                    )
                synthetic_pool: list[str] = [task.gold_output_json]
                if task.bad_draft_json:
                    synthetic_pool.append(task.bad_draft_json)
                synthetic_pool.append('{"invalid_truncated_json": ')
                while len(synthetic_pool) < self.n:
                    synthetic_pool.append(task.gold_output_json)
                for cand_raw in synthetic_pool[: self.n]:
                    candidates_evaluated += 1
                    val_res = self.compiled.validate_output(
                        cand_raw,
                        code_files=code_files or None,
                        ast_symbols=ast_symbols or None,
                        doc_chunks=doc_chunks or None,
                    )
                    if val_res.passed:
                        candidates_passed += 1
                        passing.append((self._score_candidate(val_res), val_res.canonical_json))
                    else:
                        failing.append(
                            (
                                cand_raw,
                                val_res.bounce_back_feedback or "Fix schema and grounding.",
                            )
                        )

            best_json: str | None = None
            if passing:
                passing.sort(key=lambda item: item[0], reverse=True)
                best_json = passing[0][1]

            need_bounce = (best_json is None and bool(failing)) or (
                bounce_back_count < target_bounces and (idx % 5 == 0) and bool(failing)
            )
            item_meta = {
                "domain_id": self.compiled.domain_id,
                "archetype": self.compiled.archetype.value,
                "repo_name": task.repo_name,
                "doc_id": task.doc_id,
                "split_group_id": task.split_group_id or task.repo_name or task.doc_id,
                "timestamp": task.timestamp.isoformat(),
                "source_kind": task.source_kind,
                "is_bounce_back": False,
            }

            if need_bounce and failing:
                failed_raw, feedback = failing[0]
                turn2_json: str | None = best_json
                if self.llm_backend is not None and turn2_json is None:
                    repair_msgs = self.compiled.format_messages(
                        user_content,
                        extra_turns=[
                            {"role": "assistant", "content": failed_raw},
                            {"role": "user", "content": feedback},
                        ],
                    )
                    raw_t2 = self._invoke_backend_completion(repair_msgs, temperature=0.05)
                    candidates_evaluated += 1
                    val_t2 = self.compiled.validate_output(
                        raw_t2,
                        code_files=code_files or None,
                        ast_symbols=ast_symbols or None,
                        doc_chunks=doc_chunks or None,
                    )
                    if val_t2.passed:
                        candidates_passed += 1
                        turn2_json = val_t2.canonical_json

                if turn2_json is not None:
                    bounce_msgs = self.compiled.format_messages(
                        user_content,
                        extra_turns=[
                            {"role": "assistant", "content": failed_raw},
                            {"role": "user", "content": feedback},
                        ],
                        assistant_response=turn2_json,
                    )
                    bounce_meta = dict(item_meta)
                    bounce_meta["is_bounce_back"] = True
                    sft_items.append({"messages": bounce_msgs, "metadata": bounce_meta})
                    bounce_back_count += 1
                    dpo_items.append(
                        {
                            "prompt": user_content,
                            "chosen": turn2_json,
                            "rejected": failed_raw,
                            "metadata": {
                                **bounce_meta,
                                "dpo_source": "self_play_bounce_back",
                            },
                        }
                    )
                    continue

            if best_json is not None:
                sft_msgs = self.compiled.format_messages(user_content, assistant_response=best_json)
                sft_items.append({"messages": sft_msgs, "metadata": item_meta})
                for failed_raw, _fb in failing[:1]:
                    dpo_items.append(
                        {
                            "prompt": user_content,
                            "chosen": best_json,
                            "rejected": failed_raw,
                            "metadata": {
                                **item_meta,
                                "dpo_source": "best_of_n_rejection",
                            },
                        }
                    )

        return (
            sft_items,
            dpo_items,
            BestOfNStats(
                tasks_processed=len(tasks),
                candidates_evaluated=candidates_evaluated,
                candidates_passed=candidates_passed,
                bounce_back_count=bounce_back_count,
                dpo_pairs_generated=len(dpo_items),
            ),
        )
