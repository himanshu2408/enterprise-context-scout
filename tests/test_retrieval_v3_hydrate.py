"""Unit tests for retrieval_v3 hydration, colliding doc_id merge, alias & token routing."""

from __future__ import annotations


def test_merge_duplicate_rows_emits_colliding_banners_for_all_four_ids() -> None:
    from scripts.ingest_v3_whole_docs import UPSTREAM_COLLIDING_DOC_IDS

    from context_scout.retrieval_v3.hydrate import merge_duplicate_rows

    assert len(UPSTREAM_COLLIDING_DOC_IDS) == 4
    assert "dsid_6df52fdb96ae4edcb76464738bca3340" in UPSTREAM_COLLIDING_DOC_IDS
    for did in UPSTREAM_COLLIDING_DOC_IDS:
        merged = merge_duplicate_rows(
            [
                {
                    "doc_id": did,
                    "source_type": "confluence",
                    "title": "Alpha Spec",
                    "content": "Date: 2026-01-10\nAlpha content.",
                },
                {
                    "doc_id": did,
                    "source_type": "jira",
                    "title": "Beta Ticket",
                    "content": "Beta content.",
                },
            ]
        )
        assert merged["merged_row_count"] == 2
        assert "[COLLIDING UPSTREAM RECORD 1 OF 2 SHARING doc_id=" in merged["content"]
        assert "[COLLIDING UPSTREAM RECORD 2 OF 2 SHARING doc_id=" in merged["content"]
        assert "\n\n---\n\n" in merged["content"]
        assert "Alpha content." in merged["content"]
        assert "Beta content." in merged["content"]
        assert merged["date_hint"] == "2026-01-10"
        assert "confluence" in merged["source_type"] and "jira" in merged["source_type"]


def test_extract_date_hint_and_build_doc_header() -> None:
    from context_scout.retrieval_v3.hydrate import build_doc_header, extract_date_hint

    assert extract_date_hint("Created_At: 2026-05-14T09:30:00Z\nHello") == "2026-05-14T09:30:00Z"
    assert extract_date_hint("No dates here at all.") == ""
    hdr = build_doc_header(
        alias="D3",
        rank=3,
        source_type="github",
        title="PR 42",
        content="updated: 2026-06-01\nbody",
        truncated=True,
    )
    assert hdr.startswith("[D3 | rank=3 | source=github | title=PR 42 | date=2026-06-01")
    assert "truncated=true" in hdr


def test_bracketed_only_citation_alias_resolver_preserves_bare_tokens() -> None:
    from context_scout.retrieval_v3.hydrate import parse_synthesis_response

    alias_map = {"D1": "dsid_aaa", "D2": "dsid_bbb"}
    raw = (
        "<evidence>\n"
        "- [D1] Tier D1 pricing is $10; D2 differs from [D2]\n"
        "</evidence>\n"
        "<answer>\n"
        "Model D1 beat D2 per [D1] and [D2], ignoring [D99].\n"
        "</answer>\n"
        "<cited>D1, D2, D99</cited>\n"
        "<abstained>false</abstained>"
    )
    parsed = parse_synthesis_response(raw, alias_map, {"dsid_aaa", "dsid_bbb"})
    # Bare D1 and D2 MUST stay untouched in prose; only [D1] and [D2] expand
    assert parsed["answer"] == "Model D1 beat D2 per [dsid_aaa] and [dsid_bbb], ignoring [D99]."
    assert parsed["evidence"][0] == "[dsid_aaa] Tier D1 pricing is $10; D2 differs from [dsid_bbb]"
    assert parsed["cited_doc_ids"] == ["dsid_aaa", "dsid_bbb"]
    assert parsed["cited_aliases"] == ["D1", "D2"]
    assert parsed["abstained"] is False


def test_token_routed_context_packing_single_compact_and_heavy_54k() -> None:
    from context_scout.retrieval_v3.contracts import (
        P57_SYSTEM_PROMPT,
        P57C_DOC_TOKEN_BUDGET,
        P57C_HEAVY_SYSTEM_PROMPT,
    )
    from context_scout.retrieval_v3.hydrate import (
        WordTokenCounter,
        build_hydrated_context,
    )

    tok = WordTokenCounter()
    cands: list[dict[str, object]] = [
        {"doc_id": f"dsid_{i:04d}", "rank": i + 1, "logit_score": 4.0 - i * 0.05, "score_8b": 0.9}
        for i in range(25)
    ]
    short_docs: dict[str, dict[str, object]] = {
        str(c["doc_id"]): {
            "doc_id": str(c["doc_id"]),
            "source_type": "confluence" if i % 2 == 0 else "jira",
            "title": f"Doc {i}",
            "content": "concise fact text about auth rotation policy " * 10,
        }
        for i, c in enumerate(cands)
    }

    # Single-doc query -> decoy-free top-15
    ctx_single = build_hydrated_context(
        "What is the exact auth rotation timeout?",
        cands,
        short_docs,
        tokenizer=tok,
    )
    assert ctx_single.route == "single_15"
    assert len(ctx_single.documents) == 15
    assert ctx_single.system_prompt == P57_SYSTEM_PROMPT

    # Compact multi-doc (<36k raw tokens) -> top-25 verbatim
    ctx_compact = build_hydrated_context(
        "List all incidents across teams during Q2 migration.",
        cands,
        short_docs,
        tokenizer=tok,
    )
    assert ctx_compact.route == "compact_multi"
    assert len(ctx_compact.documents) == 25
    assert not any(d.truncated for d in ctx_compact.documents)

    # Heavy multi-doc (>=36k raw tokens, e.g. 75k raw) -> top-25 capped <= 54,000 doc tokens
    heavy_docs: dict[str, dict[str, object]] = {
        str(c["doc_id"]): {
            "doc_id": str(c["doc_id"]),
            "source_type": "github" if i % 2 == 0 else "slack",
            "title": f"Heavy {i}",
            "content": ("entry word " * 3000),  # ~3,000 tokens * 25 = ~75,000 raw tokens
        }
        for i, c in enumerate(cands)
    }
    ctx_heavy = build_hydrated_context(
        "List all architecture decisions across all services.",
        cands,
        heavy_docs,
        tokenizer=tok,
    )
    assert ctx_heavy.route == "heavy_54k"
    assert ctx_heavy.raw_doc_tokens >= 36_000
    assert ctx_heavy.doc_token_budget == P57C_DOC_TOKEN_BUDGET
    assert len(ctx_heavy.documents) == 25
    assert any(d.truncated for d in ctx_heavy.documents)
    packed_tokens = sum(
        len(tok.encode(d.content, add_special_tokens=False)) for d in ctx_heavy.documents
    )
    assert packed_tokens <= P57C_DOC_TOKEN_BUDGET + 50  # small marker allowance
    assert ctx_heavy.system_prompt == P57C_HEAVY_SYSTEM_PROMPT
