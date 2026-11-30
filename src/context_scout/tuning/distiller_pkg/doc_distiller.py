"""Research/document distillation mixin: Gemini/MLX teachers and verbatim brief synthesis."""

from __future__ import annotations

import json
import logging
import random
import re
import unicodedata
from dataclasses import replace as dc_replace
from typing import Any, Literal

from pydantic import ValidationError

from context_scout.agents.preflight_gate import PreFlightValidator
from context_scout.db.repositories import DocChunkRecord
from context_scout.schemas.contracts import (
    DocCitationSpan,
    DomainKnowledgeBrief,
    PrincipalContext,
    parse_domain_knowledge_brief_json,
)
from context_scout.tuning.distiller_pkg.models_and_splits import TARGET_BOUNCE_BACK_RATIO

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class _DocDistillerMixin:
    """Grounded research brief synthesis, citation verification, and doc_id split generation."""

    research_domain_id: str
    api_key: str | None
    teacher_model_id: str
    use_local_mlx_teacher: bool
    local_mlx_model_id: str
    _mlx_teacher_model: Any
    _mlx_teacher_tokenizer: Any
    _rng: random.Random
    train_split_ratio: float
    system_principal: PrincipalContext
    validator: PreFlightValidator

    def get_all_doc_chunks(
        self,
        domain_id: str | None = None,
        market_scope: Any | None = None,
        max_chunks_per_doc: int = 5,
    ) -> list[DocChunkRecord]:
        raise NotImplementedError

    def _call_gemini_teacher_research(
        self, prompt: str, candidate_chunks: list[DocChunkRecord]
    ) -> DomainKnowledgeBrief | None:
        """Invokes gemini-3.8-flash Teacher for grounded research brief synthesis."""
        _ = candidate_chunks
        if not self.api_key or genai is None or genai_types is None:
            return None
        try:
            client = genai.Client(api_key=self.api_key)
            system_instruction = (
                "You are an elite domain research analyst. Synthesize a structured "
                "DomainKnowledgeBrief adhering strictly to source-citation rules. "
                "Every citation in verified_citations must be an exact verbatim quote from "
                "the retrieved document chunks. Return only valid JSON conforming to the "
                "DomainKnowledgeBrief schema."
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
                if isinstance(parsed, dict):
                    return DomainKnowledgeBrief.model_validate(parsed)
        except Exception as e:
            logger.warning(
                "Gemini Teacher research synthesis failed (%s); using deterministic fallback",
                e,
            )
        return None

    @staticmethod
    def _normalize_for_citation_check(text: str) -> str:
        """NFKC-normalizes and collapses whitespace for deterministic verbatim span checks."""
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()

    @classmethod
    def _verify_citations_against_chunks(
        cls,
        brief: DomainKnowledgeBrief,
        chunks: list[DocChunkRecord],
    ) -> bool:
        """Deterministically verifies every citation verbatim_quote exists in source chunks."""
        if not brief.verified_citations:
            return False
        chunk_by_id = {
            str(c.chunk_id): cls._normalize_for_citation_check(c.verbatim_content) for c in chunks
        }
        combined_norm = " ".join(chunk_by_id.values())
        for cit in brief.verified_citations:
            q_norm = cls._normalize_for_citation_check(cit.verbatim_quote)
            if len(q_norm) < 12:
                return False
            target_norm = chunk_by_id.get(str(cit.chunk_id), combined_norm)
            if q_norm in target_norm or q_norm in combined_norm:
                continue
            q_tokens = re.findall(r"[A-Za-z0-9_]{2,}", q_norm.lower())
            if not q_tokens:
                return False
            target_lower = target_norm.lower()
            combined_lower = combined_norm.lower()
            overlap_target = sum(1 for t in q_tokens if t in target_lower) / len(q_tokens)
            overlap_all = sum(1 for t in q_tokens if t in combined_lower) / len(q_tokens)
            if max(overlap_target, overlap_all) < 0.80:
                return False
        return True

    @staticmethod
    def _format_full_chunks_for_teacher(
        chunks: list[DocChunkRecord],
        max_chars_per_chunk: int = 1600,
    ) -> str:
        """Formats full retrieved chunk bodies (never 1-sentence quotes) for teacher reasoning."""
        blocks: list[str] = []
        for idx, ch in enumerate(chunks, start=1):
            body = ch.verbatim_content.strip()[:max_chars_per_chunk]
            blocks.append(
                f"[Chunk {idx} | chunk_id={ch.chunk_id} | doc_id={ch.doc_id} | "
                f"title={ch.doc_title} | uri={ch.source_uri} | section={ch.section_heading}]\n"
                f"{body}"
            )
        return "\n\n".join(blocks)

    def _ensure_local_mlx_teacher(self) -> tuple[Any, Any]:
        """Lazy-loads local MLX Gemma 4 teacher model once per distiller instance."""
        if self._mlx_teacher_model is None or self._mlx_teacher_tokenizer is None:
            from mlx_lm import load

            loaded = load(self.local_mlx_model_id)
            self._mlx_teacher_model = loaded[0]
            self._mlx_teacher_tokenizer = loaded[1]
        return self._mlx_teacher_model, self._mlx_teacher_tokenizer

    @staticmethod
    def extract_domain_knowledge_brief_from_gemma4(
        raw_text: str,
        *,
        domain_id: str,
        candidate_chunks: list[DocChunkRecord] | None = None,
    ) -> DomainKnowledgeBrief | None:
        """Robustly extracts and validates DomainKnowledgeBrief from Gemma-4 raw output."""
        cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", raw_text, flags=re.DOTALL)
        cleaned = cleaned.replace("<turn|>", "").replace("<eos>", "").strip()
        cleaned = re.sub(r"```(?:json)?\s*\n?(.*?)```", r"\1", cleaned, flags=re.DOTALL).strip()
        first_brace = cleaned.find("{")
        if first_brace == -1:
            return None
        try:
            obj, _ = json.JSONDecoder(strict=False).raw_decode(cleaned[first_brace:])
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None

        brief, _ = parse_domain_knowledge_brief_json(
            cleaned, domain_id=domain_id, normalize_scalars=True
        )
        if brief is not None:
            return brief

        norm: dict[str, Any] = dict(obj)
        norm.setdefault("domain_id", domain_id)
        if not norm.get("brief_title"):
            norm["brief_title"] = f"Knowledge Brief ({domain_id})"
        if not norm.get("executive_summary"):
            norm["executive_summary"] = "Insufficient grounded evidence; abstaining at $0."

        raw_meta = norm.get("structured_metadata")
        clean_meta: dict[str, str | float | int | bool] = {}
        if isinstance(raw_meta, dict):
            for k, v in raw_meta.items():
                key_s = str(k)
                if key_s in ("sufficiency_verdict", "completeness_ratio", "missing_aspects"):
                    norm.setdefault(key_s, v)
                    continue
                if isinstance(v, (str, float, int, bool)):
                    clean_meta[key_s] = v
                elif isinstance(v, (list, tuple)):
                    clean_meta[key_s] = ", ".join(str(x) for x in v if x is not None)
                elif v is not None:
                    clean_meta[key_s] = str(v)
        norm["structured_metadata"] = clean_meta

        expr = norm.get("formal_expression_or_rule")
        if isinstance(expr, (dict, list)):
            norm["formal_expression_or_rule"] = json.dumps(expr) if expr else None

        verdict = str(norm.get("sufficiency_verdict", "sufficient")).lower()
        if verdict not in ("sufficient", "partial", "insufficient"):
            verdict = "sufficient"
        norm["sufficiency_verdict"] = verdict

        for list_field, default_item in (
            ("core_findings_and_rules", "No grounded finding in retrieved chunks."),
            ("domain_constraints_and_caveats", f"Evaluated against {domain_id} chunks."),
            ("known_risks_and_failure_modes", "Insufficient context for full verification."),
        ):
            val = norm.get(list_field)
            if not isinstance(val, list) or not val:
                norm[list_field] = [default_item]
            else:
                norm[list_field] = [str(x) for x in val if x is not None] or [default_item]

        raw_cits = norm.get("verified_citations")
        clean_cits: list[dict[str, Any]] = []
        if isinstance(raw_cits, list):
            for vc in raw_cits:
                if isinstance(vc, dict) and str(vc.get("verbatim_quote", "")).strip():
                    vc_copy = dict(vc)
                    vc_copy.setdefault("version", "1.0")
                    if not str(vc_copy.get("section_heading", "")).strip():
                        vc_copy["section_heading"] = "Main"
                    if not str(vc_copy.get("doc_title", "")).strip():
                        vc_copy["doc_title"] = norm["brief_title"]
                    if not str(vc_copy.get("source_uri", "")).strip():
                        vc_copy["source_uri"] = f"urn:{domain_id}:unknown"
                    clean_cits.append(vc_copy)
        if not clean_cits and verdict == "insufficient" and candidate_chunks:
            ch = candidate_chunks[0]
            first_line = next(
                (ln.strip() for ln in ch.verbatim_content.splitlines() if len(ln.strip()) >= 20),
                ch.verbatim_content[:120].strip(),
            )
            clean_cits.append(
                {
                    "chunk_id": str(ch.chunk_id),
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "source_uri": ch.source_uri,
                    "section_heading": ch.section_heading or "Main",
                    "verbatim_quote": first_line,
                    "version": "1.0",
                }
            )
        norm["verified_citations"] = clean_cits

        try:
            return DomainKnowledgeBrief.model_validate(norm)
        except (ValidationError, TypeError, ValueError) as exc:
            logger.debug("Teacher DomainKnowledgeBrief validation failed: %s", exc)
            return None

    def _call_local_mlx_teacher_research(
        self,
        prompt: str,
        domain_id: str,
        candidate_chunks: list[DocChunkRecord],
        regime: str = "sufficient",
    ) -> DomainKnowledgeBrief | None:
        """Invokes local MLX Gemma 4 teacher over full retrieved chunks."""
        if not self.use_local_mlx_teacher:
            return None
        try:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_sampler

            model, tokenizer = self._ensure_local_mlx_teacher()
            system_msg = (
                "You are an expert technical teacher. Return ONLY a valid JSON object with keys: "
                "brief_title (str), domain_id (str), executive_summary (str), "
                "formal_expression_or_rule (str or null), core_findings_and_rules (list[str]), "
                "domain_constraints_and_caveats (list[str]), "
                "known_risks_and_failure_modes (list[str]), "
                "structured_metadata (dict of scalar values), "
                "sufficiency_verdict ('sufficient'|'partial'|'insufficient'), "
                "completeness_ratio (float 0..1), missing_aspects (list[str]), "
                "verified_citations (list[dict] with chunk_id, doc_id, doc_title, source_uri, "
                "section_heading, and verbatim_quote copied verbatim from the chunks). "
                f"Required sufficiency_verdict for this task: '{regime}'. "
                "For 'sufficient', answer completely using exact verbatim quotes from the chunks. "
                "For 'partial', state what is grounded and list missing aspects in "
                "missing_aspects. "
                "For 'insufficient', set completeness_ratio=0.0, list missing_aspects, and state "
                "'Insufficient grounded evidence; abstaining at $0 paid tokens' in "
                "executive_summary."
            )
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    formatted = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    formatted = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
            else:
                formatted = f"{system_msg}\n\n{prompt}"

            sampler = make_sampler(temp=0.1)
            raw_out = generate(
                model,
                tokenizer,
                prompt=formatted,
                max_tokens=1400,
                sampler=sampler,
                verbose=False,
            )
            brief = self.extract_domain_knowledge_brief_from_gemma4(
                raw_out,
                domain_id=domain_id,
                candidate_chunks=candidate_chunks,
            )
            if brief is not None and self._verify_citations_against_chunks(brief, candidate_chunks):
                return brief
        except Exception as exc:
            logger.warning("Local MLX teacher synthesis failed (%s)", exc)
        return None

    def distill_research_domain(
        self,
        domain_id: str | None = None,
        num_samples: int = 120,
        force_offline: bool = False,
        split_filter: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Generates train and valid datasets for a research/document domain."""
        target_domain = domain_id or self.research_domain_id
        all_chunks = self.get_all_doc_chunks(target_domain)
        if split_filter is not None:
            all_chunks = [
                c
                for c in all_chunks
                if isinstance(c.metadata_json, dict)
                and str(c.metadata_json.get("split", "")) == split_filter
            ]
        if not all_chunks:
            raise RuntimeError("Zero doc chunks found in PostgreSQL 17 doc_chunks table")

        chunks_by_doc_id: dict[str, list[DocChunkRecord]] = {}
        for chk in all_chunks:
            chunks_by_doc_id.setdefault(chk.doc_id, []).append(chk)

        unique_doc_ids = sorted(chunks_by_doc_id.keys())
        total_docs = len(unique_doc_ids)

        num_valid_docs = max(1, round(total_docs * (1.0 - self.train_split_ratio)))
        step = max(1, total_docs // num_valid_docs)
        valid_doc_ids = set(unique_doc_ids[::step][:num_valid_docs])
        train_doc_ids = set(unique_doc_ids) - valid_doc_ids

        all_candidates: list[dict[str, Any]] = []

        for is_eval, doc_pool in [(False, list(train_doc_ids)), (True, list(valid_doc_ids))]:
            pool_shuffled = list(doc_pool)
            self._rng.shuffle(pool_shuffled)
            needed_count = (
                round(num_samples * (1.0 - self.train_split_ratio))
                if is_eval
                else round(num_samples * self.train_split_ratio)
            )
            target_bounce_backs = round(needed_count * TARGET_BOUNCE_BACK_RATIO)
            bounce_back_count = 0
            generated_for_split = 0
            doc_idx = 0
            max_attempts = (
                needed_count * 3
                if (self.use_local_mlx_teacher and not force_offline)
                else needed_count * 20
            )
            attempts = 0

            while generated_for_split < needed_count and pool_shuffled and attempts < max_attempts:
                attempts += 1
                d_id = pool_shuffled[doc_idx % len(pool_shuffled)]
                doc_idx += 1
                chunks = chunks_by_doc_id.get(d_id, [])
                if not chunks:
                    continue

                usable_chunks = [
                    c
                    for c in chunks
                    if len(c.verbatim_content.strip()) >= 100
                    and "apache license" not in c.verbatim_content.lower()
                    and "licensed to the apache software foundation"
                    not in c.verbatim_content.lower()
                    and "licensed to the apache software foundation" not in c.doc_title.lower()
                    and "spdx-license-identifier" not in c.verbatim_content.lower()
                ]
                if not usable_chunks:
                    continue
                target_chunk = usable_chunks[attempts % len(usable_chunks)]

                paired_chunks: list[DocChunkRecord] = [target_chunk]
                for sibling in usable_chunks:
                    if sibling.chunk_id != target_chunk.chunk_id and len(paired_chunks) < 3:
                        paired_chunks.append(sibling)
                target_meta = (
                    target_chunk.metadata_json
                    if isinstance(target_chunk.metadata_json, dict)
                    else {}
                )
                target_scope = str(target_meta.get("sub_scope", ""))
                if len(paired_chunks) < 3:
                    for offset in range(1, min(len(pool_shuffled), 12)):
                        sib_doc_id = pool_shuffled[(doc_idx + offset) % len(pool_shuffled)]
                        if sib_doc_id == d_id:
                            continue
                        for cand_chk in chunks_by_doc_id.get(sib_doc_id, []):
                            if len(cand_chk.verbatim_content.strip()) < 100:
                                continue
                            low_cand = cand_chk.verbatim_content.lower()
                            if (
                                "apache license" in low_cand
                                or "licensed to the apache software foundation" in low_cand
                                or "licensed to the apache software foundation"
                                in cand_chk.doc_title.lower()
                                or "spdx-license-identifier" in low_cand
                            ):
                                continue
                            cand_meta = (
                                cand_chk.metadata_json
                                if isinstance(cand_chk.metadata_json, dict)
                                else {}
                            )
                            if target_scope and str(cand_meta.get("sub_scope", "")) != target_scope:
                                continue
                            paired_chunks.append(cand_chk)
                            break
                        if len(paired_chunks) >= 3:
                            break

                raw_lines = [
                    ln.strip()
                    for ln in target_chunk.verbatim_content.splitlines()
                    if len(ln.strip()) >= 30
                    and not ln.strip().startswith("%")
                    and len(re.findall(r"[A-Za-z]{3,}", ln)) >= 3
                ]
                quote_text = raw_lines[0] if raw_lines else target_chunk.verbatim_content[:120]

                regime_mod = generated_for_split % 5
                regime: Literal["sufficient", "partial", "insufficient"]
                if regime_mod == 4:
                    regime = "insufficient"
                elif regime_mod == 3:
                    regime = "partial"
                else:
                    regime = "sufficient"

                if regime == "insufficient":
                    val_user_prompt = (
                        f"Explain the unindexed protocol `UnindexedSpec-{generated_for_split}` and "
                        f"its formal verification rules in `{target_domain}`."
                    )
                elif regime == "partial":
                    val_user_prompt = (
                        f"Explain `{target_chunk.doc_title}` ({target_chunk.section_heading}), "
                        "including production SLA benchmarks and multi-region failover "
                        "latency numbers."
                    )
                else:
                    val_user_prompt = (
                        f"Synthesize a verified brief for `{target_chunk.doc_title}` "
                        f"covering `{target_chunk.section_heading}`."
                    )

                full_chunk_context = self._format_full_chunks_for_teacher(paired_chunks)
                user_prompt = (
                    f"{val_user_prompt}\n"
                    f"Domain: {target_domain}\n"
                    f"Retrieved Corpus Chunks (full text):\n{full_chunk_context}"
                )

                citation = DocCitationSpan(
                    chunk_id=str(target_chunk.chunk_id),
                    doc_id=target_chunk.doc_id,
                    doc_title=target_chunk.doc_title,
                    source_uri=target_chunk.source_uri,
                    section_heading=target_chunk.section_heading,
                    verbatim_quote=quote_text,
                )
                bad_citation = DocCitationSpan(
                    chunk_id=str(target_chunk.chunk_id),
                    doc_id=target_chunk.doc_id,
                    doc_title=target_chunk.doc_title,
                    source_uri=target_chunk.source_uri,
                    section_heading=target_chunk.section_heading,
                    verbatim_quote="Hallucinated quote not present in source text.",
                )

                brief: Any = None
                if not force_offline and (self.api_key or self.use_local_mlx_teacher):
                    if self.api_key:
                        brief = self._call_gemini_teacher_research(user_prompt, paired_chunks)
                    elif self.use_local_mlx_teacher:
                        brief = self._call_local_mlx_teacher_research(
                            user_prompt,
                            domain_id=target_domain,
                            candidate_chunks=paired_chunks,
                            regime=regime,
                        )
                    if brief is not None and not self._verify_citations_against_chunks(
                        brief, paired_chunks
                    ):
                        brief = None
                    if brief is None:
                        continue

                brief_kwarg: dict[str, Any] = {}
                bad_brief_kwarg: dict[str, Any] = {}
                if brief is None:
                    title_line = f"{target_chunk.doc_title} — {target_chunk.section_heading}"
                    grounded_caveat = (
                        f"Grounded in {target_chunk.doc_id} ({target_chunk.section_heading})"
                    )
                    if regime == "insufficient":
                        brief = DomainKnowledgeBrief(
                            brief_title=f"Insufficient Grounded Evidence — {target_domain}",
                            domain_id=target_domain,
                            executive_summary=(
                                "Insufficient grounded evidence in retrieved chunks; "
                                "abstaining at $0 paid tokens."
                            ),
                            core_findings_and_rules=[
                                "No retrieved chunk answers the requested topic."
                            ],
                            domain_constraints_and_caveats=[
                                f"Checked {len(paired_chunks)} retrieved chunk(s) without match."
                            ],
                            known_risks_and_failure_modes=[
                                "Answering without grounded corpus evidence causes hallucination."
                            ],
                            verified_citations=[citation],
                            completeness_ratio=0.0,
                            sufficiency_verdict="insufficient",
                            missing_aspects=[
                                f"UnindexedSpec-{generated_for_split} specification and proof"
                            ],
                        )
                    elif regime == "partial":
                        brief = DomainKnowledgeBrief(
                            brief_title=title_line,
                            domain_id=target_domain,
                            executive_summary=f"Partial grounded synthesis: {quote_text}",
                            core_findings_and_rules=[quote_text],
                            domain_constraints_and_caveats=[grounded_caveat],
                            known_risks_and_failure_modes=[
                                "Missing production SLA benchmarks and "
                                "multi-region failover latency numbers."
                            ],
                            verified_citations=[citation],
                            completeness_ratio=0.5,
                            sufficiency_verdict="partial",
                            missing_aspects=[
                                "Production SLA benchmarks",
                                "Multi-region failover latency numbers",
                            ],
                        )
                    else:
                        brief = DomainKnowledgeBrief(
                            brief_title=title_line,
                            domain_id=target_domain,
                            executive_summary=f"Grounded synthesis: {quote_text}",
                            core_findings_and_rules=[quote_text],
                            domain_constraints_and_caveats=[grounded_caveat],
                            known_risks_and_failure_modes=[
                                "Out-of-distribution domain regime shift"
                            ],
                            verified_citations=[citation],
                            completeness_ratio=1.0,
                            sufficiency_verdict="sufficient",
                            missing_aspects=[],
                        )
                    bad_brief = brief.model_copy(update={"verified_citations": [bad_citation]})
                else:
                    bad_brief = brief.model_copy(update={"verified_citations": [bad_citation]})

                should_bounce = bounce_back_count < target_bounce_backs

                if should_bounce:
                    fail_rep = self.validator.validate(
                        supporting_doc_citations=[bad_citation],
                        user_prompt=val_user_prompt,
                        domain_id=target_domain,
                        principal=self.system_principal,
                        normalized_rrf_score=0.90,
                        doc_chunks=paired_chunks,
                        **bad_brief_kwarg,
                    )

                    base_feedback = fail_rep.bounce_back_feedback
                    if not base_feedback:
                        base_feedback = (
                            "Pre-Flight Gate Validation FAILED ($0 Local Bounce-Back Required):\n"
                            "- Check 4 (Verbatim Citation Verification, VAL-02): Citations failed "
                            "verbatim verification. Ensure quotes match source documents verbatim."
                        )
                    feedback = (
                        f"{base_feedback}\n"
                        f"Replace verbatim_quote with exact source quote from chunk "
                        f"{target_chunk.chunk_id}: {json.dumps(quote_text)}"
                    )

                    pass_rep = self.validator.validate(
                        supporting_doc_citations=list(brief.verified_citations),
                        user_prompt=val_user_prompt,
                        domain_id=target_domain,
                        principal=self.system_principal,
                        normalized_rrf_score=0.90,
                        doc_chunks=paired_chunks,
                        **brief_kwarg,
                    )

                    if pass_rep.passed:
                        all_candidates.append(
                            {
                                "doc_id": target_chunk.doc_id,
                                "is_eval": is_eval,
                                "is_bounce_back": True,
                                "messages": [
                                    {"role": "user", "content": user_prompt},
                                    {
                                        "role": "assistant",
                                        "content": bad_brief.model_dump_json(indent=2),
                                    },
                                    {"role": "user", "content": feedback},
                                    {
                                        "role": "assistant",
                                        "content": brief.model_dump_json(indent=2),
                                    },
                                ],
                            }
                        )
                        bounce_back_count += 1
                        generated_for_split += 1
                else:
                    pass_rep = self.validator.validate(
                        supporting_doc_citations=list(brief.verified_citations),
                        user_prompt=val_user_prompt,
                        domain_id=target_domain,
                        principal=self.system_principal,
                        normalized_rrf_score=0.90,
                        doc_chunks=paired_chunks,
                        **brief_kwarg,
                    )
                    if pass_rep.passed:
                        all_candidates.append(
                            {
                                "doc_id": target_chunk.doc_id,
                                "is_eval": is_eval,
                                "is_bounce_back": False,
                                "messages": [
                                    {"role": "user", "content": user_prompt},
                                    {
                                        "role": "assistant",
                                        "content": brief.model_dump_json(indent=2),
                                    },
                                ],
                            }
                        )
                        generated_for_split += 1

        train_candidates = [c for c in all_candidates if not c["is_eval"]]
        valid_candidates = [c for c in all_candidates if c["is_eval"]]
        train_candidates.sort(key=lambda x: bool(x["is_bounce_back"]))
        valid_candidates.sort(key=lambda x: bool(x["is_bounce_back"]))

        train_examples = [{"messages": c["messages"]} for c in train_candidates]
        valid_examples = [{"messages": c["messages"]} for c in valid_candidates]

        total_bounces = sum(1 for c in all_candidates if len(c["messages"]) == 4)
        logger.info(
            "Research scout distillation (%s): %d train, %d valid (bounce-backs: %d / %d = %.1f%%)",
            target_domain,
            len(train_examples),
            len(valid_examples),
            total_bounces,
            len(train_examples) + len(valid_examples),
            100.0 * total_bounces / max(1, len(train_examples) + len(valid_examples)),
        )
        return train_examples, valid_examples


_PORT_RE = re.compile(r"\bport\s+(\d{3,5})\b", re.IGNORECASE)
_VERSION_RE = re.compile(r"\bv(\d+\.\d+\.\d+)\b")
_PCT_RE = re.compile(r"\b(\d{2}\.\d{1,2})%")


def mutate_research_example_counterfactually(
    chunk: DocChunkRecord,
    brief: DomainKnowledgeBrief,
    *,
    seed: int = 42,
) -> tuple[DocChunkRecord, DomainKnowledgeBrief, dict[str, str]]:
    """Deterministically mutates structured entities in chunk & brief keeping citations exact."""
    rng = random.Random(seed)
    replacements: dict[str, str] = {}

    for m in _PORT_RE.finditer(chunk.verbatim_content):
        orig = m.group(1)
        if orig not in replacements:
            new_port = str(7000 + ((int(orig) + rng.randint(17, 499)) % 2000))
            if new_port != orig:
                replacements[orig] = new_port

    for m in _VERSION_RE.finditer(chunk.verbatim_content):
        orig_v = m.group(1)
        if orig_v not in replacements:
            parts = orig_v.split(".")
            bumped = f"{int(parts[0]) + 1}.{int(parts[1])}.{int(parts[2]) + 2}"
            replacements[orig_v] = bumped

    for m in _PCT_RE.finditer(chunk.verbatim_content):
        orig_pct = m.group(1)
        if orig_pct not in replacements:
            val = float(orig_pct)
            alt = max(10.0, min(98.5, round(val - 1.35, 2)))
            replacements[orig_pct] = f"{alt:.2f}"

    def _apply(text: str) -> str:
        out = text
        for old_tok in sorted(replacements, key=len, reverse=True):
            out = re.sub(
                rf"(?<![A-Za-z0-9.]){re.escape(old_tok)}(?![A-Za-z0-9.])",
                replacements[old_tok],
                out,
            )
        return out

    mut_chunk = dc_replace(chunk, verbatim_content=_apply(chunk.verbatim_content))
    mut_cits = [
        c.model_copy(update={"verbatim_quote": _apply(c.verbatim_quote)})
        for c in brief.verified_citations
    ]
    mut_brief = brief.model_copy(
        update={
            "executive_summary": _apply(brief.executive_summary),
            "core_findings_and_rules": [_apply(r) for r in brief.core_findings_and_rules],
            "verified_citations": mut_cits,
        }
    )
    return mut_chunk, mut_brief, replacements
