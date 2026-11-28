"""Domain scaffolding, distillation, sync, and query CLI commands."""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import yaml

from context_scout.agents.domain_registry import DomainRegistry
from context_scout.agents.gemini_executor import GeminiImplementationExecutor
from context_scout.agents.preflight_gate import (
    CUSTOM_DOC_EXTENSIONS,
    BoundGraphRepository,
    build_custom_doc_chunk_records,
    derive_custom_repo_name,
    extract_document_text,
    is_multi_repo_source_dir,
    persist_custom_domain_to_pg,
    read_custom_sync_manifest,
    sync_custom_domain_corpus_if_needed,
    write_custom_sync_manifest,
)
from context_scout.agents.scout_workflow import ScoutWorkflow
from context_scout.ast_engine.contract_linker import CrossBoundaryContractLinker
from context_scout.ast_engine.extractor import ASTExtractor
from context_scout.ast_engine.models import ParsedEdge, ParsedSymbol
from context_scout.db.repositories import (
    ASTEdgeRecord,
    ASTSymbolRecord,
    CodeFileRecord,
    DocChunkRecord,
    PostgresRLSRepository,
)
from context_scout.ingestion.git_merkle_indexer import (
    CODE_EXTENSIONS,
    LANG_MAP,
    compute_git_blob_sha,
)
from context_scout.plugins.registry import PluginRegistry
from context_scout.retrieval.embedder import get_embedding_provider
from context_scout.schemas.contracts import (
    CodeSlicePointer,
    DocCitationSpan,
    DomainKnowledgeBrief,
    ImplementationContextPack,
    ModificationIntent,
    PrincipalContext,
    RoleType,
)

logger = logging.getLogger(__name__)


def _resolve_persist_custom_domain() -> Any:
    """Allows tests patching `context_scout.cli.persist_custom_domain_to_pg` to intercept calls."""
    cli_mod = sys.modules.get("context_scout.cli")
    if cli_mod is not None and hasattr(cli_mod, "persist_custom_domain_to_pg"):
        return cli_mod.persist_custom_domain_to_pg
    return persist_custom_domain_to_pg


def cmd_init_domain(
    domain_id: str,
    kind: str = "code",
    display_name: str | None = None,
    domains_dir: Path = Path("domains"),
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """Scaffolds a new DomainPack directory with domain.yaml, prompts, tuning, and adapters."""
    if not re.match(r"^[a-z0-9_]+$", domain_id):
        raise ValueError(
            f"domain_id '{domain_id}' must contain only lowercase letters, digits, and _"
        )
    allowed_kinds = ("code", "research", "knowledge", "document")
    if kind not in allowed_kinds:
        raise ValueError(f"kind must be one of {allowed_kinds}, got '{kind}'")

    domain_root = domains_dir / domain_id
    prompts_dir = domain_root / "prompts"
    tuning_dir = domain_root / "tuning"
    adapter_rel = f"adapters/gemma4_26b_{domain_id}"
    adapter_dir = domain_root / adapter_rel

    prompts_dir.mkdir(parents=True, exist_ok=True)
    tuning_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    is_code = kind == "code"
    resolved_name = display_name or f"{domain_id.replace('_', ' ').title()} ({kind.title()} Scout)"

    scope_defaults = (
        ["public", "public_eng", f"domain:{domain_id}"]
        if is_code
        else ["public", "public_docs", f"domain:{domain_id}"]
    )
    manifest_data: dict[str, Any] = {
        "domain_id": domain_id,
        "display_name": resolved_name,
        "base_model_id": "google/gemma-4-26B-A4B-it",
        "contextualizer_model_id": "google/gemma-4-E4B-it",
        "lora_adapter_id": f"gemma4_26b_{domain_id}",
        "lora_adapter_path": f"domains/{domain_id}/{adapter_rel}",
        "embedding_model_id": "google/embeddinggemma-2",
        "embedding_dimensions": 768,
        "default_scopes": scope_defaults,
        "mcp_read_tools_allowed": (
            [
                "code_repo_mcp:assemble_verified_context_pack",
                "code_repo_mcp:search_code_trigram",
                "code_repo_mcp:lookup_ast_symbol",
                "code_repo_mcp:expand_ast_1hop_closure",
                "code_repo_mcp:slice_file_lines",
            ]
            if is_code
            else [
                "doc_corpus_mcp:search_hybrid_rrf",
                "doc_corpus_mcp:verify_citation_quote",
                "doc_corpus_mcp:get_document_section",
            ]
        ),
        "authority_rules": {
            "primary_truth_source": "code" if is_code else "document",
            "require_out_of_sample_check": False,
            "require_transaction_cost_check": False,
            "freshness_half_life_days": 90 if is_code else 365,
        },
        "output_contract": ("ImplementationContextPack" if is_code else "DomainKnowledgeBrief"),
    }
    if source_dir is not None:
        manifest_data["source_dir"] = str(source_dir)

    manifest_path = domain_root / "domain.yaml"
    with open(manifest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest_data, f, sort_keys=False)

    spec_data: dict[str, Any] = {
        "domain_id": domain_id,
        "display_name": resolved_name,
        "archetype": "pointer_localization" if is_code else "extractive_synthesis",
        "base_model_id": "google/gemma-4-26B-A4B-it",
        "training_scope_ceiling": scope_defaults,
        "lora_policy": {
            "enabled": True,
            "use_rslora": True,
            "use_dora": False,
            "rank": 16,
            "lora_alpha": 32,
            "loraplus_lr_ratio": 8.0,
            "neftune_noise_alpha": 5.0,
            "general_replay_ratio": 0.15,
            "assistant_only_loss": True,
        },
    }
    spec_path = domain_root / "specialization.yaml"
    with open(spec_path, "w", encoding="utf-8") as sf:
        yaml.safe_dump(spec_data, sf, sort_keys=False)

    prompt_path = prompts_dir / "system_prompt.md"
    if not prompt_path.exists():
        prompt_path.write_text(
            f"# {resolved_name}\n\n"
            f"You are the {resolved_name} specialized agent. "
            "Emit strictly grounded JSON adhering to the domain output contract.\n",
            encoding="utf-8",
        )

    _resolve_persist_custom_domain()(
        domain_id=domain_id,
        display_name=resolved_name,
        kind=kind,
        manifest_config=manifest_data,
        code_files=[],
        ast_symbols=[],
        ast_edges=[],
        doc_chunks=[],
    )

    out_payload: dict[str, Any] = {
        "domain_id": domain_id,
        "kind": kind,
        "manifest_path": str(manifest_path),
        "specialization_path": str(spec_path),
        "adapter_dir": str(adapter_dir),
    }
    if source_dir is not None:
        out_payload["source_dir"] = str(source_dir)
    return out_payload


def _resolve_repo_name_for_path(cf: Path, source_dir: Path, domain_id: str) -> str:
    """Determines sub-repository name when source_dir is a multi-repo directory."""
    return derive_custom_repo_name(cf, source_dir, domain_id)


def cmd_distill_custom_domain(
    domain_id: str,
    source_dir: Path | None = None,
    num_samples: int = 40,
    domains_dir: Path = Path("domains"),
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Distills RAG-conditioned train.jsonl and valid.jsonl from a local source directory."""
    manifest_path = domains_dir / domain_id / "domain.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Domain '{domain_id}' not initialized at {manifest_path}. "
            "Run `context-scout init-domain` first."
        )

    with open(manifest_path, encoding="utf-8") as f:
        manifest = yaml.safe_load(f) or {}

    if source_dir is None:
        recorded_src = manifest.get("source_dir")
        if recorded_src:
            source_dir = Path(str(recorded_src))
        else:
            raise ValueError(
                f"No --source-dir provided and no 'source_dir' found in {manifest_path}."
            )

    if not source_dir.exists():
        raise FileNotFoundError(f"source_dir does not exist: {source_dir}")

    if not manifest.get("source_dir"):
        manifest["source_dir"] = str(source_dir.resolve())
        with open(manifest_path, "w", encoding="utf-8") as mf:
            yaml.safe_dump(manifest, mf, sort_keys=False)

    is_code = manifest.get("output_contract") == "ImplementationContextPack"
    resolved_kind = (
        "code"
        if is_code
        else (
            "knowledge" if manifest.get("output_contract") == "DomainKnowledgeBrief" else "research"
        )
    )

    code_file_records: list[CodeFileRecord] = []
    ast_symbol_records: list[ASTSymbolRecord] = []
    ast_edge_records: list[ASTEdgeRecord] = []
    doc_chunk_records: list[DocChunkRecord] = []
    repo_commit_shas: dict[str, str] = {}

    examples: list[dict[str, Any]] = []
    if is_code:
        import hashlib

        effective_exts = set(CODE_EXTENSIONS) | {".cs"}
        effective_langs = {**LANG_MAP, ".cs": "csharp"}

        ignored_dirs = {
            ".git",
            "node_modules",
            "__pycache__",
            ".venv",
            "venv",
            "dist",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
        }
        has_sub_repos = is_multi_repo_source_dir(source_dir)

        def _ignore_path(p_cand: Path) -> bool:
            r_parts = p_cand.relative_to(source_dir).parts
            for idx_p, part_p in enumerate(r_parts):
                if part_p in ignored_dirs:
                    return True
                if part_p == "build":
                    if has_sub_repos and idx_p == 0:
                        continue
                    if idx_p > 0 and r_parts[idx_p - 1] == "src":
                        continue
                    return True
            return False

        code_files = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in effective_exts and not _ignore_path(p)
        )
        if not code_files:
            raise ValueError(f"No code files found in {source_dir}")

        ast_extractor = ASTExtractor()
        candidates: list[tuple[str, str, str, int, int, str]] = []
        sym_name_to_id: dict[str, uuid.UUID] = {}
        repo_sym_to_id: dict[tuple[str, str], uuid.UUID] = {}
        pending_edges: list[tuple[str, str, str, str, list[str]]] = []

        for cf in code_files:
            try:
                raw_bytes = cf.read_bytes()
                if b"\x00" in raw_bytes[:8192]:
                    continue
                text = raw_bytes.decode("utf-8")
            except Exception as exc:
                logger.debug(
                    "Skipping unreadable code file %s during distillation (%s): %s",
                    cf,
                    type(exc).__name__,
                    exc,
                )
                continue

            rel = str(cf.relative_to(source_dir)) if cf.is_relative_to(source_dir) else cf.name
            repo_name = _resolve_repo_name_for_path(cf, source_dir, domain_id)
            scopes = ["public", "public_eng", f"repo:{repo_name}"]
            lines = text.splitlines()
            file_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"{domain_id}:file:{rel}")
            repo_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"{domain_id}:repo:{repo_name}")
            lang = effective_langs.get(cf.suffix.lower(), cf.suffix.lstrip("."))
            blob_sha = compute_git_blob_sha(raw_bytes)
            commit_sha = hashlib.sha1(f"{domain_id}:{rel}:{blob_sha}".encode()).hexdigest()
            repo_commit_shas[repo_name] = commit_sha

            code_file_records.append(
                CodeFileRecord(
                    file_id=file_uuid,
                    domain_id=domain_id,
                    repo_name=repo_name,
                    file_path=rel,
                    git_commit_sha=commit_sha,
                    git_blob_sha=blob_sha,
                    language=lang,
                    allowed_scopes=scopes,
                    raw_content=text,
                    line_count=max(1, len(lines)),
                    repo_id=repo_uuid,
                )
            )

            parsed_syms: list[ParsedSymbol] = []
            parsed_edges: list[ParsedEdge] = []
            repo_rel_path = rel
            if (
                repo_name != domain_id
                and rel.startswith(f"{repo_name}/")
                and (source_dir / repo_name).is_dir()
            ):
                repo_rel_path = rel[len(repo_name) + 1 :]
            try:
                parsed_syms, parsed_edges = ast_extractor.parse_source(
                    code=text,
                    language=lang,
                    file_path=repo_rel_path,
                )
            except Exception as exc:
                logger.warning(
                    "AST extraction failed for %s during distillation (%s): %s",
                    repo_rel_path,
                    type(exc).__name__,
                    exc,
                )
                parsed_syms, parsed_edges = [], []

            if parsed_syms:
                for ps in parsed_syms:
                    sym_uuid = uuid.uuid5(
                        uuid.NAMESPACE_DNS,
                        f"{domain_id}:sym:{rel}:{ps.qualified_name}:{ps.start_line}",
                    )
                    sym_name_to_id[ps.qualified_name] = sym_uuid
                    repo_sym_to_id[(repo_name, ps.qualified_name)] = sym_uuid
                    repo_sym_to_id[(repo_name, ps.name)] = sym_uuid
                    summary = (
                        ps.contextual_summary
                        or ps.docstring
                        or ps.signature_skeleton
                        or ps.signature
                    )
                    candidates.append(
                        (
                            repo_name,
                            rel,
                            ps.qualified_name,
                            ps.start_line,
                            ps.end_line,
                            summary,
                        )
                    )
                    ast_symbol_records.append(
                        ASTSymbolRecord(
                            symbol_id=sym_uuid,
                            file_id=file_uuid,
                            domain_id=domain_id,
                            qualified_name=ps.qualified_name,
                            symbol_kind=ps.symbol_kind,
                            start_line=ps.start_line,
                            end_line=max(ps.start_line, ps.end_line),
                            signature_skeleton=ps.signature_skeleton,
                            contextual_summary=summary,
                            allowed_scopes=scopes,
                            embedding=get_embedding_provider().embed_text(
                                f"{ps.qualified_name}\n{ps.signature_skeleton}\n{summary}",
                                is_query=False,
                            ),
                            repo_id=repo_uuid,
                            repo_qualified_id=f"{repo_name}::{ps.qualified_name}",
                            bare_name=ps.bare_name or ps.name,
                        )
                    )
                for pe in parsed_edges:
                    pending_edges.append(
                        (
                            repo_name,
                            pe.source_qualified_name,
                            pe.target_qualified_name,
                            pe.edge_kind,
                            scopes,
                        )
                    )
            else:
                file_has_sym = False
                sym_pat = (
                    r"^\s*(?:class|def|async\s+def|function|interface|fn|struct)"
                    r"\s+([A-Za-z0-9_]+)"
                )
                for idx, ln in enumerate(lines, start=1):
                    m = re.match(sym_pat, ln)
                    if m:
                        sym = m.group(1)
                        s_ln = idx
                        e_ln = min(len(lines), idx + 35)
                        q_sym = f"{cf.stem}.{sym}"
                        candidates.append((repo_name, rel, q_sym, s_ln, e_ln, ln.strip()))
                        file_has_sym = True
                        sym_uuid = uuid.uuid5(
                            uuid.NAMESPACE_DNS, f"{domain_id}:sym:{rel}:{q_sym}:{s_ln}"
                        )
                        sym_name_to_id[q_sym] = sym_uuid
                        repo_sym_to_id[(repo_name, q_sym)] = sym_uuid
                        fallback_kind = "class" if "class" in ln or "struct" in ln else "function"
                        ctx_txt = "\n".join(lines[s_ln - 1 : min(len(lines), s_ln + 8)])
                        ast_symbol_records.append(
                            ASTSymbolRecord(
                                symbol_id=sym_uuid,
                                file_id=file_uuid,
                                domain_id=domain_id,
                                qualified_name=q_sym,
                                symbol_kind=fallback_kind,
                                start_line=s_ln,
                                end_line=e_ln,
                                signature_skeleton=ln.strip(),
                                contextual_summary=ctx_txt,
                                allowed_scopes=scopes,
                                embedding=get_embedding_provider().embed_text(
                                    f"{q_sym}\n{ln.strip()}\n{ctx_txt}",
                                    is_query=False,
                                ),
                                repo_id=repo_uuid,
                                repo_qualified_id=f"{repo_name}::{q_sym}",
                                bare_name=sym,
                            )
                        )
                if not file_has_sym and lines:
                    s_ln, e_ln = 1, min(len(lines), 40)
                    candidates.append((repo_name, rel, cf.stem, s_ln, e_ln, lines[0].strip()))
                    sym_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_id}:sym:{rel}:{cf.stem}:1")
                    sym_name_to_id[cf.stem] = sym_uuid
                    repo_sym_to_id[(repo_name, cf.stem)] = sym_uuid
                    ctx_txt = "\n".join(lines[: min(len(lines), 10)])
                    ast_symbol_records.append(
                        ASTSymbolRecord(
                            symbol_id=sym_uuid,
                            file_id=file_uuid,
                            domain_id=domain_id,
                            qualified_name=cf.stem,
                            symbol_kind="function",
                            start_line=s_ln,
                            end_line=e_ln,
                            signature_skeleton=lines[0].strip(),
                            contextual_summary=ctx_txt,
                            allowed_scopes=scopes,
                            embedding=get_embedding_provider().embed_text(
                                f"{cf.stem}\n{lines[0].strip()}\n{ctx_txt}",
                                is_query=False,
                            ),
                            repo_id=repo_uuid,
                            repo_qualified_id=f"{repo_name}::{cf.stem}",
                            bare_name=cf.stem,
                        )
                    )

        for e_idx, (e_repo, src_q, tgt_q, e_kind, e_scopes) in enumerate(pending_edges):
            src_id = (
                repo_sym_to_id.get((e_repo, src_q))
                or sym_name_to_id.get(src_q)
                or repo_sym_to_id.get((e_repo, src_q.split(".")[-1]))
            )
            if src_id is None:
                continue
            tgt_id = repo_sym_to_id.get((e_repo, tgt_q)) or repo_sym_to_id.get(
                (e_repo, tgt_q.split(".")[-1])
            )
            edge_uuid = uuid.uuid5(
                uuid.NAMESPACE_DNS, f"{domain_id}:edge:{e_idx}:{src_q}:{tgt_q}:{e_kind}"
            )
            ast_edge_records.append(
                ASTEdgeRecord(
                    edge_id=edge_uuid,
                    domain_id=domain_id,
                    source_symbol_id=src_id,
                    target_qualified_name=tgt_q,
                    target_symbol_id=tgt_id,
                    edge_kind=e_kind,
                    allowed_scopes=e_scopes,
                    is_cross_repo=False,
                )
            )

        cross_edges = CrossBoundaryContractLinker().link_contracts(
            domain_id=domain_id,
            symbols=ast_symbol_records,
            code_files=code_file_records,
            doc_chunks=doc_chunk_records,
        )
        ast_edge_records.extend(cross_edges)

        # Prioritize non-test candidates for primary distillation targets
        prod_candidates = [
            c
            for c in candidates
            if not c[1].startswith(("tests/", "test_")) and ".test_" not in c[2]
        ] or candidates

        for i in range(num_samples):
            repo_n, rel, sym, s_ln, e_ln, _summary_txt = prod_candidates[i % len(prod_candidates)]
            short_sym = sym.split(".")[-1]
            # Build 5-candidate distractor prompt on 80% of samples, 1-candidate on 20%
            if len(prod_candidates) >= 5 and (i % 5 != 0):
                distractors = [
                    prod_candidates[(i + offset * 7 + 3) % len(prod_candidates)]
                    for offset in range(1, 5)
                    if prod_candidates[(i + offset * 7 + 3) % len(prod_candidates)][2] != sym
                ][:4]
                cand_pool = [(repo_n, rel, sym, s_ln, e_ln, "modify_target")] + [
                    (d[0], d[1], d[2], d[3], d[4], "reference_only") for d in distractors
                ]
                # Rotate target position deterministically across slots 0..min(2, len-1)
                rot = i % min(3, len(cand_pool))
                if rot > 0:
                    cand_pool[0], cand_pool[rot] = cand_pool[rot], cand_pool[0]
                cand_lines = [
                    f"Retrieved AST Candidate: [repo={c_repo} | file={c_rel} | "
                    f"symbol={c_sym} | lines={c_s}-{c_e} | intent={c_int}]"
                    for c_repo, c_rel, c_sym, c_s, c_e, c_int in cand_pool
                ]
                user_prompt = (
                    f"Localize the AST code slice for `{short_sym}` in `{rel}` "
                    f"to review implementation logic and performance.\n" + "\n".join(cand_lines)
                )
            else:
                user_prompt = (
                    f"Locate exact slice pointers for `{sym}` in `{rel}` "
                    f"to inspect implementation.\n"
                    f"Retrieved AST Candidate: [repo={repo_n} | file={rel} | "
                    f"symbol={sym} | lines={s_ln}-{e_ln} | intent=modify_target]"
                )
            ptr = CodeSlicePointer(
                repo_name=repo_n,
                file_path=rel,
                start_line=s_ln,
                end_line=e_ln,
                qualified_symbol=sym,
                selection_reason=f"Localized {sym} from retrieved AST candidate",
                modification_intent=ModificationIntent.MODIFY_TARGET,
            )
            examples.append(
                {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": json.dumps([ptr.model_dump()], indent=2)},
                    ]
                }
            )
    else:
        import hashlib

        doc_files = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in CUSTOM_DOC_EXTENSIONS and ".git" not in p.parts
        )
        if not doc_files:
            raise ValueError(
                f"No supported document files ({', '.join(CUSTOM_DOC_EXTENSIONS)}) "
                f"found in {source_dir}"
            )

        doc_file_entries: list[tuple[Path, str, str, bytes, str]] = []
        for df in doc_files:
            try:
                text = extract_document_text(df)
                raw_doc_bytes = df.read_bytes()
                doc_blob_sha = hashlib.sha1(raw_doc_bytes).hexdigest()
            except Exception as exc:
                logger.debug(
                    "Skipping unreadable doc file %s during distillation (%s): %s",
                    df,
                    type(exc).__name__,
                    exc,
                )
                continue
            if not text.strip():
                continue
            rel_doc = str(df.relative_to(source_dir)) if df.is_relative_to(source_dir) else df.name
            doc_file_entries.append((df, rel_doc, text, raw_doc_bytes, doc_blob_sha))

        doc_chunk_records = build_custom_doc_chunk_records(
            domain_id=domain_id,
            file_entries=doc_file_entries,
            batch_size=64,
        )

        doc_passages: list[tuple[str, str, str, str, str]] = []
        for rec in doc_chunk_records:
            valid_lines = [
                ln.strip()
                for ln in rec.verbatim_content.splitlines()
                if len(ln.strip()) >= 30
                and not ln.strip().startswith(("%", "#", "```", "---"))
                and len(re.findall(r"[A-Za-z]{3,}", ln)) >= 3
            ]
            quote = (
                valid_lines[0][:180]
                if valid_lines
                else (
                    rec.verbatim_content.strip().splitlines()[0][:180]
                    or "Verified empirical domain finding."
                )
            )
            doc_passages.append(
                (rec.doc_id, rec.doc_title, rec.section_heading, quote, str(rec.chunk_id))
            )

        if not doc_passages:
            raise ValueError(f"No non-empty document chunks could be extracted from {source_dir}")

        train_passages = [p for p in doc_passages if "eval_holdout" not in p[0]] or doc_passages
        doc_passages = train_passages

        distill_plugin = (
            PluginRegistry.get_domain_plugin(domain_id)
            or PluginRegistry.get_primary_domain_plugin()
        )

        for i in range(num_samples):
            doc_id, title, sec_head, quote, chk_id = doc_passages[i % len(doc_passages)]
            if distill_plugin is not None:
                user_prompt, assistant_json = distill_plugin.build_distillation_prompt_and_brief(
                    domain_id=domain_id,
                    doc_id=doc_id,
                    title=title,
                    sec_head=sec_head,
                    quote=quote,
                    chk_id=chk_id,
                    manifest=manifest,
                )
            else:
                doc_slug = doc_id.split(":")[-1]
                cit = DocCitationSpan(
                    chunk_id=chk_id,
                    doc_id=doc_id,
                    doc_title=title,
                    source_uri=f"urn:{domain_id}:{doc_slug}",
                    section_heading=sec_head,
                    verbatim_quote=quote,
                )
                kb_brief = DomainKnowledgeBrief(
                    brief_title=f"{title} — {sec_head}",
                    domain_id=domain_id,
                    executive_summary=f"Grounded synthesis for {title}: {quote}",
                    formal_expression_or_rule=None,
                    core_findings_and_rules=[quote],
                    domain_constraints_and_caveats=[f"Grounded in {doc_id} ({sec_head})"],
                    known_risks_and_failure_modes=["Out-of-distribution domain regime shift"],
                    structured_metadata={
                        "domain_id": domain_id,
                        "verified_citations_count": 1,
                    },
                    verified_citations=[cit],
                )
                assistant_json = kb_brief.model_dump_json(indent=2)
                user_prompt = (
                    f"Synthesize a verified domain brief for `{title}`.\n"
                    f"Retrieved Corpus Chunk: [chunk_id={chk_id} | doc_id={doc_id} | "
                    f"title={title} | uri=urn:{domain_id}:{doc_slug} | section={sec_head} | "
                    f"topic={kb_brief.brief_title} | quote={json.dumps(quote)}]"
                )
            examples.append(
                {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": assistant_json},
                    ]
                }
            )

    cf_cnt, sym_cnt, edge_cnt, doc_cnt = _resolve_persist_custom_domain()(
        domain_id=domain_id,
        display_name=str(manifest.get("display_name", domain_id)),
        kind=resolved_kind,
        manifest_config=manifest,
        code_files=code_file_records,
        ast_symbols=ast_symbol_records,
        ast_edges=ast_edge_records,
        doc_chunks=doc_chunk_records,
        repo_commit_shas=repo_commit_shas,
        reset_domain_rows=True,
    )

    legacy_index_path = domains_dir / domain_id / "corpus_index.json"
    legacy_index_path.unlink(missing_ok=True)
    sync_manifest_path = domains_dir / domain_id / "sync_manifest.json"
    write_custom_sync_manifest(
        manifest_path=sync_manifest_path,
        domain_id=domain_id,
        kind=resolved_kind,
        source_dir=str(source_dir.resolve()),
        repo_commit_shas=repo_commit_shas,
        code_files_indexed=cf_cnt,
        ast_symbols_indexed=sym_cnt,
        ast_edges_indexed=edge_cnt,
        doc_chunks_indexed=doc_cnt,
    )

    from context_scout.tuning.teacher_distiller import (
        generate_synthetic_canaries,
        inject_canaries_into_train_context,
    )

    if len(examples) >= 3:
        n_valid = max(1, round(len(examples) * 0.10))
        n_eval = max(1, round(len(examples) * 0.10))
        n_train = max(1, len(examples) - n_valid - n_eval)
        train_set = [dict(x) for x in examples[:n_train]]
        valid_set = [dict(x) for x in examples[n_train : n_train + n_valid]]
        eval_set = [dict(x) for x in examples[n_train + n_valid :]]
    else:
        train_set = [dict(x) for x in examples]
        valid_set = [dict(examples[-1])] if examples else []
        eval_set = [dict(examples[0])] if examples else []

    for split_label, split_items in (("valid", valid_set), ("eval", eval_set)):
        for it in split_items:
            meta = dict(it.get("metadata") or {})
            meta["split"] = split_label
            it["metadata"] = meta

    canaries = generate_synthetic_canaries(domain_id, count=10)
    inject_canaries_into_train_context(train_set, canaries)

    roots = [domains_dir / domain_id / "tuning"]
    if data_dir is not None:
        roots.append(data_dir / domain_id)
    for root in roots:
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "train.jsonl", "w", encoding="utf-8") as f:
            for item in train_set:
                f.write(json.dumps(item) + "\n")
        with open(root / "valid.jsonl", "w", encoding="utf-8") as f:
            for item in valid_set:
                f.write(json.dumps(item) + "\n")
        with open(root / "eval.jsonl", "w", encoding="utf-8") as f:
            for item in eval_set:
                f.write(json.dumps(item) + "\n")
        (root / "canaries.json").write_text(
            json.dumps([c.to_dict() for c in canaries], indent=2),
            encoding="utf-8",
        )

    primary_root = (
        data_dir / domain_id if data_dir is not None else domains_dir / domain_id / "tuning"
    )
    return {
        "domain_id": domain_id,
        "files_indexed": cf_cnt + doc_cnt,
        "symbols_indexed": sym_cnt,
        "edges_indexed": edge_cnt,
        "train_samples": len(train_set),
        "valid_samples": len(valid_set),
        "eval_samples": len(eval_set),
        "train_path": str(primary_root / "train.jsonl"),
        "valid_path": str(primary_root / "valid.jsonl"),
        "eval_path": str(primary_root / "eval.jsonl"),
    }


def cmd_query_domain(
    domain_id: str,
    prompt: str,
    domains_dir: Path = Path("domains"),
    handoff_apply: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Runs local Scout discovery ($0) on PostgreSQL 17 and optionally triggers handoff."""
    allowed_scopes = [
        "public",
        "public_eng",
        "public_docs",
        "docs_restricted",
        f"domain:{domain_id}",
        f"repo:{domain_id}",
    ]
    manifest_meta = read_custom_sync_manifest(domain_id)
    if manifest_meta is not None:
        for rname in manifest_meta.get("repo_commit_shas") or {}:
            rscope = f"repo:{rname}"
            if rscope not in allowed_scopes:
                allowed_scopes.append(rscope)

    registry = DomainRegistry(domains_dir=domains_dir)
    registry.load_all()
    pg_repo = PostgresRLSRepository()
    bound_repo = BoundGraphRepository(pg_repo)
    workflow = ScoutWorkflow(registry=registry, repo=bound_repo)

    principal = PrincipalContext(
        user_id="cli_operator",
        role=RoleType.ENGINEER,
        allowed_scopes=allowed_scopes,
    )
    result = workflow.run(user_prompt=prompt, principal=principal, domain_id=domain_id)

    payload: dict[str, Any] = {
        "domain_id": domain_id,
        "result_type": type(result).__name__,
    }
    if isinstance(result, ImplementationContextPack):
        payload["trace_id"] = result.trace_id
        payload["pack_token_count"] = result.pack_token_count
        payload["code_slices_count"] = len(result.code_slices)
        payload["code_slices"] = [
            {
                "repo_name": s.repo_name,
                "file_path": s.file_path,
                "qualified_symbol": s.qualified_symbol,
                "start_line": s.start_line,
                "end_line": s.end_line,
                "modification_intent": s.modification_intent.value,
            }
            for s in result.code_slices
        ]
        payload["supporting_doc_citations_count"] = len(result.supporting_doc_citations)
        payload["supporting_doc_citations"] = [
            c.model_dump(mode="json") for c in result.supporting_doc_citations
        ]
        if result.domain_knowledge_brief is not None:
            payload["domain_knowledge_brief"] = result.domain_knowledge_brief.model_dump(
                mode="json"
            )
        payload["preflight_report"] = result.preflight_report.model_dump(mode="json")
        if handoff_apply:
            target_root = repo_root
            if target_root is None:
                manifest_path = domains_dir / domain_id / "domain.yaml"
                if manifest_path.exists():
                    with open(manifest_path, encoding="utf-8") as f:
                        manifest_data = yaml.safe_load(f) or {}
                    src_hint = manifest_data.get("source_dir")
                    if src_hint and Path(str(src_hint)).exists():
                        target_root = Path(str(src_hint))
            if target_root is None:
                target_root = Path.cwd()
            # Normalize slice paths when target_root is a sub-repo inside a multi-repo corpus
            pack_for_exec = result
            if result.code_slices:
                adjusted_slices = []
                for sl in result.code_slices:
                    adj_path = sl.file_path
                    if (
                        adj_path.startswith(f"{sl.repo_name}/")
                        and not (target_root / adj_path).exists()
                        and (target_root / adj_path[len(sl.repo_name) + 1 :]).exists()
                    ):
                        adj_path = adj_path[len(sl.repo_name) + 1 :]
                    adjusted_slices.append(sl.model_copy(update={"file_path": adj_path}))
                pack_for_exec = result.model_copy(update={"code_slices": adjusted_slices})
            primary_file = (
                pack_for_exec.code_slices[0].file_path if pack_for_exec.code_slices else ""
            )
            lint_cmd = (
                ["python3", "-m", "py_compile", primary_file]
                if primary_file.endswith(".py")
                else ["python3", "-c", "pass"]
            )
            test_cmd = ["python3", "-c", "pass"]
            executor = GeminiImplementationExecutor(require_confirmation=False)
            patch_res, telemetry_rec = executor.execute_implementation(
                pack=pack_for_exec,
                principal=principal,
                repo_root=target_root,
                repo=pg_repo,
                auto_confirm=True,
                lint_cmd=lint_cmd,
                test_cmd=test_cmd,
            )
            payload["execution_handoff"] = {
                "patch_result": patch_res.model_dump(mode="json"),
                "telemetry": telemetry_rec.model_dump(mode="json"),
            }
    else:
        payload["result"] = result.model_dump(mode="json")

    return payload


def cmd_sync_domain(
    domain_id: str,
    domains_dir: Path = Path("domains"),
    force: bool = True,
) -> dict[str, Any]:
    """Incrementally syncs a custom domain into PostgreSQL 17 from its live working tree."""
    import time

    manifest_meta = read_custom_sync_manifest(domain_id)
    domain_yaml = domains_dir / domain_id / "domain.yaml"
    if manifest_meta is None and not domain_yaml.exists():
        registry = DomainRegistry(domains_dir=domains_dir)
        try:
            registry.get(domain_id)
        except KeyError as exc:
            raise FileNotFoundError(
                f"Sync manifest / domain pack not found for domain '{domain_id}'. "
                "Run `context-scout distill` first."
            ) from exc
    hint_path = domains_dir / domain_id / "sync_manifest.json" if domain_yaml.exists() else None
    t0 = time.perf_counter()
    report = sync_custom_domain_corpus_if_needed(
        domain_id=domain_id,
        index_path=hint_path,
        force=force,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "domain_id": domain_id,
        "sync_latency_ms": elapsed_ms,
        **(report or {}),
    }
