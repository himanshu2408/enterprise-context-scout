"""Historical Git/MR/Jira diff mining and DPO preference pair collection under Forced RLS."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from context_scout.db.repositories import (
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    InMemoryRLSRepository,
    JiraIssueRecord,
    OverlayFileDeltaRecord,
    PostgresRLSRepository,
    RefSnapshotRecord,
    RepoCommitRecord,
)
from context_scout.schemas.contracts import CodeSlicePointer, ModificationIntent, PrincipalContext
from context_scout.security.pre_index_scrubber import PreIndexScrubber
from context_scout.tuning.distiller_pkg.models_and_splits import (
    _JIRA_KEY_RE,
    SelfPlayTaskSpec,
    scrub_dpo_record,
)
from context_scout.tuning.specialization_compiler import (
    ChangeImpactMRReviewReport,
    CompiledSpecialization,
    SpecializationArchetype,
)


class GitMRJiraDiffMiner:
    """Mines historical Git commits, CoW MR overlays, and Jira issues under RLS."""

    def __init__(
        self,
        *,
        conn_mgr: Any,
        pg_repo: PostgresRLSRepository,
        in_memory_repo: InMemoryRLSRepository | None = None,
    ) -> None:
        self.conn_mgr = conn_mgr
        self.pg_repo = pg_repo
        self.in_memory_repo = in_memory_repo

    def mine_tasks(
        self,
        *,
        domain_id: str,
        principal: PrincipalContext,
        compiled: CompiledSpecialization,
        code_files: Sequence[CodeFileRecord],
        ast_symbols: Sequence[ASTSymbolRecord],
        doc_chunks: Sequence[DocChunkRecord],
    ) -> list[SelfPlayTaskSpec]:
        """Mines Git commit/MR/Jira diff supervision strictly inside ``principal`` RLS scope."""
        del doc_chunks
        ceiling = set(principal.allowed_scopes)
        commits: list[tuple[str, RepoCommitRecord]] = []
        snapshots: list[RefSnapshotRecord] = []
        deltas_by_snap: dict[UUID, list[OverlayFileDeltaRecord]] = {}
        jira_issues: list[JiraIssueRecord] = []

        if self.in_memory_repo is not None:
            repos = self.in_memory_repo.list_repositories(principal, domain_id)
            for repo in repos:
                if set(repo.allowed_scopes).intersection(ceiling):
                    for c in self.in_memory_repo.get_repo_commits(principal, repo.repo_id):
                        commits.append((repo.repo_name, c))
            snapshots = [
                s
                for s in self.in_memory_repo.list_ref_snapshots(principal, domain_id)
                if set(s.allowed_scopes).intersection(ceiling)
            ]
            for snap in snapshots:
                deltas_by_snap[snap.snapshot_id] = [
                    d
                    for d in self.in_memory_repo.list_overlay_file_deltas(
                        principal, domain_id, snap.snapshot_id
                    )
                    if set(d.allowed_scopes).intersection(ceiling)
                ]
            jira_issues = [
                j
                for j in self.in_memory_repo.list_jira_issues(principal, domain_id)
                if set(j.allowed_scopes).intersection(ceiling)
            ]
        else:
            with self.conn_mgr.scoped_transaction(
                principal, enable_hnsw_iterative_scan=False
            ) as conn:
                repos = self.pg_repo.list_repositories(conn, domain_id)
                for repo in repos:
                    if set(repo.allowed_scopes).intersection(ceiling):
                        for c in self.pg_repo.get_repo_commits(conn, repo.repo_id):
                            commits.append((repo.repo_name, c))
                snapshots = [
                    s
                    for s in self.pg_repo.list_ref_snapshots(conn, domain_id)
                    if set(s.allowed_scopes).intersection(ceiling)
                ]
                for snap in snapshots:
                    deltas_by_snap[snap.snapshot_id] = [
                        d
                        for d in self.pg_repo.list_overlay_file_deltas(
                            conn, domain_id, snap.snapshot_id
                        )
                        if set(d.allowed_scopes).intersection(ceiling)
                    ]
                jira_issues = [
                    j
                    for j in self.pg_repo.list_jira_issues(conn, domain_id)
                    if set(j.allowed_scopes).intersection(ceiling)
                ]

        files_by_repo_path: dict[tuple[str, str], CodeFileRecord] = {
            (cf.repo_name, cf.file_path): cf for cf in code_files
        }
        files_by_path: dict[str, CodeFileRecord] = {cf.file_path: cf for cf in code_files}
        syms_by_file_id: dict[UUID, list[ASTSymbolRecord]] = {}
        for sym in ast_symbols:
            syms_by_file_id.setdefault(sym.file_id, []).append(sym)
        jira_by_key = {j.issue_key: j for j in jira_issues}

        tasks: list[SelfPlayTaskSpec] = []
        arch = compiled.archetype

        for snap in snapshots:
            if snap.ref_kind not in {"merge_request", "pull_request", "feature_branch"}:
                continue
            deltas = deltas_by_snap.get(snap.snapshot_id, [])
            impacted_ptrs: list[CodeSlicePointer] = []
            for d in deltas:
                if d.change_type == "deleted":
                    continue
                base_cf = files_by_repo_path.get((d.repo_name, d.file_path)) or files_by_path.get(
                    d.file_path
                )
                if base_cf is None or base_cf.line_count < 1:
                    continue
                file_syms = syms_by_file_id.get(base_cf.file_id, [])
                if file_syms:
                    sym = file_syms[0]
                    s_ln = max(1, sym.start_line)
                    e_ln = max(s_ln, min(sym.end_line, base_cf.line_count))
                    q_sym = sym.qualified_name
                else:
                    s_ln = 1
                    e_ln = max(1, min(base_cf.line_count, 25))
                    q_sym = Path(base_cf.file_path).stem
                impacted_ptrs.append(
                    CodeSlicePointer(
                        repo_name=base_cf.repo_name,
                        file_path=base_cf.file_path,
                        start_line=s_ln,
                        end_line=e_ln,
                        qualified_symbol=q_sym,
                        selection_reason=f"MR {snap.ref_name} ({d.change_type}) diff hunk",
                        modification_intent=ModificationIntent.MODIFY_TARGET,
                    )
                )
            if not impacted_ptrs:
                continue
            jira_keys = sorted(
                set(_JIRA_KEY_RE.findall(snap.ref_name))
                | {k for k, j in jira_by_key.items() if snap.ref_name in j.linked_mrs}
            )
            jira_summary = "; ".join(
                f"{k}: {jira_by_key[k].summary}" for k in jira_keys if k in jira_by_key
            )
            ts = snap.updated_at or snap.created_at or datetime.now(UTC)
            if arch == SpecializationArchetype.CHANGE_IMPACT_MR_REVIEW:
                mr_rep = ChangeImpactMRReviewReport(
                    domain_id=domain_id,
                    mr_or_commit_ref=snap.head_commit_sha,
                    risk_level="high" if len(impacted_ptrs) > 1 else "medium",
                    review_summary=(
                        f"MR `{snap.ref_name}` touches {len(impacted_ptrs)} file(s)"
                        + (f" ({jira_summary})" if jira_summary else "")
                    ),
                    impacted_slices=impacted_ptrs,
                    linked_ticket_keys=jira_keys,
                )
                gold_json = mr_rep.model_dump_json(indent=2)
            elif arch == SpecializationArchetype.POINTER_LOCALIZATION:
                gold_json = json.dumps([p.model_dump() for p in impacted_ptrs], indent=2)
            else:
                continue

            bad_ptr = impacted_ptrs[0].model_copy(update={"end_line": 999_999})
            bad_json = (
                json.dumps([bad_ptr.model_dump()], indent=2)
                if arch == SpecializationArchetype.POINTER_LOCALIZATION
                else '{"invalid_mr_review": true}'
            )
            overlay_headers = "\n".join(
                f"MR AST Candidate: [repo={p.repo_name} | file={p.file_path} | "
                f"symbol={p.qualified_symbol} | lines={p.start_line}-{p.end_line}]"
                for p in impacted_ptrs
            )
            first_parent = str(Path(impacted_ptrs[0].file_path).parent)
            mr_mod_grp = (
                first_parent if first_parent not in {"", "."} else impacted_ptrs[0].file_path
            )
            tasks.append(
                SelfPlayTaskSpec(
                    task_id=f"mr_mine_{snap.snapshot_id}",
                    domain_id=domain_id,
                    user_prompt=(
                        f"Analyze MR `{snap.ref_name}` (`{snap.head_commit_sha[:10]}`) in "
                        f"repo `{snap.repo_name}`"
                        + (f" linked to {', '.join(jira_keys)}" if jira_keys else "")
                        + "."
                    ),
                    context_block=(
                        f"{overlay_headers}\n"
                        + (f"Jira Context: {jira_summary}" if jira_summary else "")
                    ).strip(),
                    repo_name=snap.repo_name,
                    doc_id="",
                    timestamp=ts,
                    gold_output_json=gold_json,
                    bad_draft_json=bad_json,
                    split_group_id=mr_mod_grp,
                    source_kind="mr_jira_diff_mine",
                )
            )

        files_by_repo: dict[str, list[CodeFileRecord]] = {}
        for cf in code_files:
            files_by_repo.setdefault(cf.repo_name, []).append(cf)

        for repo_name, commit in commits:
            repo_files = files_by_repo.get(repo_name, [])
            if not repo_files:
                continue
            matched_files = [
                cf for cf in repo_files if Path(cf.file_path).name in commit.commit_message
            ] or repo_files[:1]
            target_cf = matched_files[0]
            if target_cf.line_count < 1:
                continue
            file_syms = syms_by_file_id.get(target_cf.file_id, [])
            if file_syms:
                sym = file_syms[0]
                s_ln = max(1, sym.start_line)
                e_ln = max(s_ln, min(sym.end_line, target_cf.line_count))
                q_sym = sym.qualified_name
            else:
                s_ln, e_ln = 1, max(1, min(target_cf.line_count, 25))
                q_sym = Path(target_cf.file_path).stem

            ptr = CodeSlicePointer(
                repo_name=target_cf.repo_name,
                file_path=target_cf.file_path,
                start_line=s_ln,
                end_line=e_ln,
                qualified_symbol=q_sym,
                selection_reason=(
                    f"Historical commit {commit.commit_sha[:8]}: {commit.commit_message[:80]}"
                ),
                modification_intent=ModificationIntent.MODIFY_TARGET,
            )
            jira_keys = sorted(set(_JIRA_KEY_RE.findall(commit.commit_message)))
            if arch == SpecializationArchetype.POINTER_LOCALIZATION:
                gold_json = json.dumps([ptr.model_dump()], indent=2)
            elif arch == SpecializationArchetype.CHANGE_IMPACT_MR_REVIEW:
                gold_json = ChangeImpactMRReviewReport(
                    domain_id=domain_id,
                    mr_or_commit_ref=commit.commit_sha,
                    risk_level="medium",
                    review_summary=f"Commit {commit.commit_sha[:8]}: {commit.commit_message[:120]}",
                    impacted_slices=[ptr],
                    linked_ticket_keys=jira_keys,
                ).model_dump_json(indent=2)
            else:
                continue

            bad_ptr = ptr.model_copy(update={"end_line": target_cf.line_count + 999})
            git_parent = str(Path(target_cf.file_path).parent)
            git_mod_grp = git_parent if git_parent not in {"", "."} else target_cf.file_path
            tasks.append(
                SelfPlayTaskSpec(
                    task_id=f"git_mine_{commit.commit_sha[:10]}",
                    domain_id=domain_id,
                    user_prompt=(
                        f"Localize code impacted by commit `{commit.commit_sha[:8]}` "
                        f"({commit.commit_message[:100]})."
                    ),
                    context_block=(
                        f"Commit AST Candidate: [repo={target_cf.repo_name} | "
                        f"file={target_cf.file_path} | symbol={q_sym} | "
                        f"lines={s_ln}-{e_ln}]"
                    ),
                    repo_name=target_cf.repo_name,
                    doc_id="",
                    timestamp=commit.committed_at,
                    gold_output_json=gold_json,
                    bad_draft_json=json.dumps([bad_ptr.model_dump()], indent=2),
                    split_group_id=git_mod_grp,
                    source_kind="git_commit_diff_mine",
                )
            )
        return tasks


class DPOPairCollector:
    """Collects verified ``(chosen, rejected)`` DPO preference pairs from 3 local sources."""

    def __init__(
        self,
        *,
        conn_mgr: Any,
        in_memory_repo: InMemoryRLSRepository | None = None,
        scrubber: PreIndexScrubber | None = None,
    ) -> None:
        self.conn_mgr = conn_mgr
        self.in_memory_repo = in_memory_repo
        self.scrubber = scrubber or PreIndexScrubber(use_gitleaks_cli=True)

    def collect_all(
        self,
        *,
        domain_id: str,
        principal: PrincipalContext,
        compiled: CompiledSpecialization,
        self_play_dpo: Sequence[dict[str, Any]] = (),
        ui_feedback_events: Sequence[Mapping[str, Any]] = (),
        code_files: Sequence[CodeFileRecord] = (),
        ast_symbols: Sequence[ASTSymbolRecord] = (),
        doc_chunks: Sequence[DocChunkRecord] = (),
    ) -> tuple[list[dict[str, Any]], int]:
        """Merges, verifies, and scrubs DPO preference pairs under RLS."""
        raw_pairs: list[dict[str, Any]] = [dict(p) for p in self_play_dpo]

        for ev in ui_feedback_events:
            prompt = str(ev.get("prompt") or "").strip()
            chosen = ev.get("chosen") or ev.get("corrected_response")
            rejected = ev.get("rejected") or ev.get("original_response")
            if not prompt or not chosen or not rejected:
                continue
            chosen_str = (
                chosen if isinstance(chosen, str) else json.dumps(chosen, ensure_ascii=False)
            )
            rejected_str = (
                rejected if isinstance(rejected, str) else json.dumps(rejected, ensure_ascii=False)
            )
            if chosen_str.strip() == rejected_str.strip():
                continue
            raw_pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen_str,
                    "rejected": rejected_str,
                    "metadata": {
                        "domain_id": domain_id,
                        "dpo_source": "ui_feedback",
                        "split_group_id": str(ev.get("split_group_id") or ""),
                        "repo_name": str(ev.get("repo_name") or ""),
                        "doc_id": str(ev.get("doc_id") or ""),
                    },
                }
            )

        ceiling = set(principal.allowed_scopes)
        session_rows: list[tuple[str, list[dict[str, Any]], list[str]]] = []
        if self.in_memory_repo is not None:
            for (tid, sid), rec in self.in_memory_repo._sessions.items():
                if (
                    tid == principal.tenant_id
                    and rec.domain_id == domain_id
                    and set(rec.allowed_scopes).intersection(ceiling)
                ):
                    session_rows.append((sid, rec.recent_turns_json, rec.allowed_scopes))
        else:
            with self.conn_mgr.scoped_transaction(
                principal, enable_hnsw_iterative_scan=False
            ) as conn:
                rows = conn.execute(
                    """
                    SELECT session_id, recent_turns_json, allowed_scopes
                    FROM scout_sessions
                    WHERE domain_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 50;
                    """,
                    (domain_id,),
                ).fetchall()
                for row in rows:
                    s_scopes = [str(s) for s in (row[2] or ())]
                    if set(s_scopes).intersection(ceiling):
                        turns = row[1] if isinstance(row[1], list) else []
                        session_rows.append((str(row[0]), turns, s_scopes))

        for sid, turns, _scopes in session_rows:
            if len(turns) >= 4:
                u1 = str(turns[0].get("content") or "")
                a1 = str(turns[1].get("content") or "")
                a2 = str(turns[-1].get("content") or "")
                if u1 and a1 and a2 and a1 != a2:
                    raw_pairs.append(
                        {
                            "prompt": u1,
                            "chosen": a2,
                            "rejected": a1,
                            "metadata": {
                                "domain_id": domain_id,
                                "dpo_source": "scout_session_bounce_back",
                                "split_group_id": f"session:{sid}",
                            },
                        }
                    )

        verified: list[dict[str, Any]] = []
        scrubbed_total = 0
        for pair in raw_pairs:
            val_res = compiled.validate_output(
                pair["chosen"],
                code_files=code_files or None,
                ast_symbols=ast_symbols or None,
                doc_chunks=doc_chunks or None,
            )
            if not val_res.passed:
                continue
            normalized_pair = dict(pair)
            normalized_pair["chosen"] = val_res.canonical_json
            cleaned_pair, n_found = scrub_dpo_record(normalized_pair, self.scrubber)
            scrubbed_total += n_found
            verified.append(cleaned_pair)

        return verified, scrubbed_total


@dataclass(frozen=True)
class IetfRfcDocument:
    """Structured IETF RFC metadata for lineage-based DPO pair mining."""

    rfc_number: int
    title: str
    published_year: int
    obsoletes: tuple[int, ...] = ()
    updates: tuple[int, ...] = ()
    abstract: str = ""


class IetfRfcObsoletesMiner:
    """Mines DPO preference pairs strictly from RFC ``Obsoletes:`` lineage headers.

    ``Updates:`` / ``Updated-By:`` headers are intentionally ignored because an updating RFC
    often amends only a small section rather than superseding the full specification.
    """

    def __init__(self, *, scrubber: PreIndexScrubber | None = None) -> None:
        self.scrubber = scrubber or PreIndexScrubber(use_gitleaks_cli=False)

    def mine_obsoletes_pairs(
        self,
        rfcs: Sequence[IetfRfcDocument],
        *,
        domain_id: str = "enterprise_docs_scout",
    ) -> list[dict[str, Any]]:
        by_num = {r.rfc_number: r for r in rfcs}
        pairs: list[dict[str, Any]] = []
        for newer in sorted(rfcs, key=lambda r: r.rfc_number):
            for old_num in newer.obsoletes:
                older = by_num.get(old_num)
                if older is None or newer.rfc_number == older.rfc_number:
                    continue
                prompt = (
                    f"Which RFC specification is authoritative between RFC {older.rfc_number} "
                    f"({older.title}) and RFC {newer.rfc_number} ({newer.title})?"
                )
                chosen = (
                    f"RFC {newer.rfc_number} ({newer.title}, {newer.published_year}) is "
                    f"authoritative because it explicitly obsoletes RFC {older.rfc_number}. "
                    f"{newer.abstract}".strip()
                )
                rejected = (
                    f"RFC {older.rfc_number} ({older.title}, {older.published_year}) is "
                    f"current and authoritative. {older.abstract}".strip()
                )
                record = {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "metadata": {
                        "domain_id": domain_id,
                        "dpo_source": "ietf_rfc_obsoletes",
                        "chosen_rfc": newer.rfc_number,
                        "rejected_rfc": older.rfc_number,
                        "split_group_id": f"rfc:{older.rfc_number}->{newer.rfc_number}",
                    },
                }
                cleaned, _ = scrub_dpo_record(record, self.scrubber)
                pairs.append(cleaned)
        return pairs
