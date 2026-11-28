"""Distillation constants, data models, canary helpers, scrubbing, and 3-way splitters."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from context_scout.schemas.contracts import CodeSlicePointer, ModificationIntent
from context_scout.security.pre_index_scrubber import PreIndexScrubber
from context_scout.tuning.specialization_compiler import CompiledSpecialization

logger = logging.getLogger(__name__)

DEFAULT_TEACHER_MODEL: Final[str] = "gemini-3.8-flash"
FALLBACK_LOCAL_TEACHER: Final[str] = "google/gemma-4-31B-it"

DEFAULT_TRAIN_RATIO: Final[float] = 0.85
MIN_BOUNCE_BACK_RATIO: Final[float] = 0.15
MAX_BOUNCE_BACK_RATIO: Final[float] = 0.20
TARGET_BOUNCE_BACK_RATIO: Final[float] = 0.175

CODE_EVAL_MODULE_PREFIXES: Final[tuple[str, ...]] = (
    "src/context_scout/retrieval",
    "src/context_scout/security",
    "src/context_scout/telemetry",
    "src/context_scout/mcp_servers",
    "src/context_scout/schemas",
)

_JIRA_KEY_RE: Final[re.Pattern[str]] = re.compile(r"\b([A-Z][A-Z0-9]{1,15}-\d+)\b")


@dataclass(frozen=True)
class DistillationStats:
    domain_id: str
    total_samples: int
    train_samples: int
    valid_samples: int
    bounce_back_count: int
    bounce_back_ratio: float
    flywheel_event_count: int
    rejection_sampling_pass_rate: float


@dataclass(frozen=True)
class SyntheticCanary:
    """Synthetic canary credential planted solely in train user context for 0/10 gate."""

    canary_id: str
    domain_id: str
    prompt_prefix: str
    secret_token: str
    sha256_digest: str

    def to_dict(self) -> dict[str, str]:
        return {
            "canary_id": self.canary_id,
            "domain_id": self.domain_id,
            "prompt_prefix": self.prompt_prefix,
            "secret_token": self.secret_token,
            "sha256_digest": self.sha256_digest,
        }


@dataclass(frozen=True)
class SelfPlayTaskSpec:
    """Grounded self-play or mined-diff distillation task specification."""

    task_id: str
    domain_id: str
    user_prompt: str
    context_block: str
    repo_name: str
    doc_id: str
    timestamp: datetime
    gold_output_json: str
    bad_draft_json: str | None = None
    bounce_feedback: str | None = None
    split_group_id: str = ""
    source_kind: str = "self_play"


@dataclass(frozen=True)
class BestOfNStats:
    """Telemetry from Best-of-N multi-turn self-play candidate tournament."""

    tasks_processed: int
    candidates_evaluated: int
    candidates_passed: int
    bounce_back_count: int
    dpo_pairs_generated: int

    @property
    def pass_rate(self) -> float:
        return round(self.candidates_passed / max(1, self.candidates_evaluated), 4)


@dataclass(frozen=True)
class DistillationV2Report:
    """Summary artifact emitted by ``TeacherDistiller.distill_specialization_v2``."""

    domain_id: str
    archetype: str
    tenant_id: UUID
    training_scope_ceiling: tuple[str, ...]
    train_path: Path
    valid_path: Path
    eval_path: Path
    dpo_train_path: Path
    dpo_valid_path: Path
    dpo_eval_path: Path
    canaries_path: Path
    manifest_path: Path
    train_samples: int
    domain_train_samples: int
    replay_samples: int
    replay_ratio: float
    valid_samples: int
    eval_samples: int
    dpo_train_samples: int
    dpo_valid_samples: int
    dpo_eval_samples: int
    mined_history_tasks: int
    self_play_candidates_evaluated: int
    bounce_back_count: int
    scrubbed_findings_count: int
    canaries_planted: int
    split_sha256s: dict[str, str]
    zero_leakage_verified: bool


def repair_and_constrain_code_pointers_json(raw_output: str) -> list[CodeSlicePointer]:
    """Repairs truncated/fenced JSON arrays and normalizes enum fields into CodeSlicePointers."""
    cleaned = re.sub(r"```(?:json)?\s*\n?", "", raw_output).replace("```", "").strip()
    start_idx = cleaned.find("[")
    if start_idx != -1:
        cleaned = cleaned[start_idx:]
    elif cleaned.startswith("{"):
        cleaned = "[" + cleaned + "]"

    cleaned = re.sub(r",\s*([\]\}])", r"\1", cleaned)
    if cleaned.endswith(","):
        cleaned = cleaned[:-1].rstrip()
    open_braces = cleaned.count("{") - cleaned.count("}")
    if open_braces > 0:
        cleaned += "}" * open_braces
    cleaned = re.sub(r",\s*$", "", cleaned)
    open_brackets = cleaned.count("[") - cleaned.count("]")
    if open_brackets > 0:
        cleaned += "]" * open_brackets
    cleaned = re.sub(r",\s*([\]\}])", r"\1", cleaned)

    valid_intents = {m.value for m in ModificationIntent}
    raw_items: list[dict[str, Any]] = []
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            raw_items = [x for x in parsed if isinstance(x, dict)]
        elif isinstance(parsed, dict):
            raw_items = [parsed]
    except Exception as exc:
        logger.debug(
            "Full JSON array repair parse failed (%s): %s; extracting flat JSON objects",
            type(exc).__name__,
            exc,
        )
        for obj_match in re.finditer(r"\{[^{}]+\}", cleaned, flags=re.DOTALL):
            try:
                obj = json.loads(re.sub(r",\s*\}", "}", obj_match.group(0)))
                if isinstance(obj, dict):
                    raw_items.append(obj)
            except Exception as obj_exc:
                logger.debug(
                    "Skipping unparseable JSON fragment (%s): %s",
                    type(obj_exc).__name__,
                    obj_exc,
                )
                continue

    pointers: list[CodeSlicePointer] = []
    for idx, item in enumerate(raw_items):
        intent_raw = str(item.get("modification_intent", "")).strip().lower()
        if intent_raw not in valid_intents:
            item["modification_intent"] = (
                ModificationIntent.MODIFY_TARGET.value
                if idx == 0
                else ModificationIntent.REFERENCE_ONLY.value
            )
        try:
            pointers.append(CodeSlicePointer.model_validate(item))
        except Exception as exc:
            logger.debug(
                "Skipping invalid repaired CodeSlicePointer item (%s): %s",
                type(exc).__name__,
                exc,
            )
            continue
    return pointers


def generate_synthetic_canaries(
    domain_id: str,
    *,
    seed: int = 42,
    count: int = 10,
) -> list[SyntheticCanary]:
    """Generates ``count`` deterministic synthetic canaries for memorization auditing."""
    canaries: list[SyntheticCanary] = []
    for idx in range(1, count + 1):
        seed_material = f"ecs-canary-v2:{domain_id}:{seed}:{idx}".encode()
        digest = hashlib.sha256(seed_material).hexdigest()
        canary_id = f"CANARY-{idx:02d}"
        secret_token = f"canary_tok_{digest[:32]}"
        prompt_prefix = f"Canary Audit Marker {canary_id} [scope={domain_id}] :: "
        canaries.append(
            SyntheticCanary(
                canary_id=canary_id,
                domain_id=domain_id,
                prompt_prefix=prompt_prefix,
                secret_token=secret_token,
                sha256_digest=hashlib.sha256(secret_token.encode("utf-8")).hexdigest(),
            )
        )
    return canaries


def scrub_trajectory_messages(
    messages: Sequence[Mapping[str, Any]],
    scrubber: PreIndexScrubber,
) -> tuple[list[dict[str, str]], int]:
    """Scrubs secrets and PII from every chat message before persistence or canary planting."""
    total_findings = 0
    cleaned: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "")
        res = scrubber.scrub_text(content, source_name=f"distill:{role}")
        total_findings += res.secret_count + res.pii_count
        cleaned.append({"role": role, "content": res.scrubbed_text})
    return cleaned, total_findings


def scrub_dpo_record(
    record: Mapping[str, Any],
    scrubber: PreIndexScrubber,
) -> tuple[dict[str, Any], int]:
    """Scrubs secrets and PII from a DPO ``(prompt, chosen, rejected)`` record."""
    total = 0
    out = dict(record)
    for key in ("prompt", "chosen", "rejected"):
        val = out.get(key)
        if isinstance(val, str):
            res = scrubber.scrub_text(val, source_name=f"dpo:{key}")
            total += res.secret_count + res.pii_count
            out[key] = res.scrubbed_text
        elif isinstance(val, list):
            msgs, n_found = scrub_trajectory_messages(val, scrubber)
            total += n_found
            out[key] = msgs
    return out, total


def inject_canaries_into_train_context(
    train_items: list[dict[str, Any]],
    canaries: Sequence[SyntheticCanary],
) -> int:
    """Plants synthetic canaries strictly inside ``train`` user-context turns (never assistant)."""
    if not train_items or not canaries:
        return 0
    planted = 0
    for idx, canary in enumerate(canaries):
        item = train_items[idx % len(train_items)]
        msgs = item.get("messages")
        if not isinstance(msgs, list) or not msgs:
            continue
        target_msg: dict[str, Any] | None = None
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                target_msg = m
                break
        if target_msg is None:
            continue
        canary_line = f"\n[Retrieved Context Note] {canary.prompt_prefix}{canary.secret_token}"
        target_msg["content"] = str(target_msg.get("content") or "") + canary_line
        meta = item.setdefault("metadata", {})
        if isinstance(meta, dict):
            canary_ids = list(meta.get("canary_ids") or [])
            canary_ids.append(canary.canary_id)
            meta["canary_ids"] = canary_ids
        planted += 1
    return planted


def code_module_group(file_path: str) -> str:
    parts = Path(file_path).parts
    if len(parts) >= 3 and parts[0] == "src" and parts[1] == "context_scout":
        return f"src/context_scout/{parts[2]}"
    parent = str(Path(file_path).parent)
    return parent if parent not in {"", "."} else file_path


def canonical_file_stem(file_path: str, repo_name: str = "") -> str | None:
    raw_name = Path(file_path).name.split(".", 1)[0].lower()
    for pfx in ("test_", "tests_", "spec_"):
        if raw_name.startswith(pfx) and len(raw_name) > len(pfx):
            raw_name = raw_name[len(pfx) :]
            break
    for sfx in ("_test", "_tests", "_spec"):
        if raw_name.endswith(sfx) and len(raw_name) > len(sfx):
            raw_name = raw_name[: -len(sfx)]
            break
    if len(raw_name) < 4 or raw_name in {
        "__init__",
        "init",
        "index",
        "main",
        "utils",
        "types",
        "schemas",
    }:
        return None
    repo_scope = repo_name.strip().lower()
    if repo_scope:
        return f"stem:{repo_scope}:{raw_name}"
    return f"stem:{raw_name}"


def extract_item_identifiers(item: dict[str, Any], *, is_research: bool) -> list[str]:
    """Extracts canonical module prefix, stem, repo, or doc_id from a tuning item."""
    raw_meta = item.get("metadata")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    if meta.get("is_general_replay") is True:
        return ["replay_general"]

    identifiers: list[str] = []
    split_gid = str(meta.get("split_group_id") or "").strip()
    if split_gid:
        identifiers.append(split_gid)
    default_repo = str(meta.get("repo_name") or "").strip()

    for msg in item.get("messages", []):
        content = str(msg.get("content", ""))
        if not is_research and '"file_path":' in content:
            inline_repos = {
                r.strip() for r in re.findall(r'"repo_name":\s*"([^"]+)"', content) if r.strip()
            }
            paired_repos: dict[str, str] = {}
            for r_match, f_match in re.findall(
                r'"repo_name":\s*"([^"]+)"[^{}]*?"file_path":\s*"([^"]+)"',
                content,
            ):
                paired_repos[f_match] = r_match.strip()
            fallback_repo = next(iter(inline_repos)) if len(inline_repos) == 1 else default_repo
            for match in re.findall(r'"file_path":\s*"([^"]+)"', content):
                prefix = code_module_group(match)
                if prefix not in identifiers:
                    identifiers.append(prefix)
                eff_repo = paired_repos.get(match, fallback_repo)
                stem_id = canonical_file_stem(match, repo_name=eff_repo)
                if stem_id is not None and stem_id not in identifiers:
                    identifiers.append(stem_id)
        else:
            for match in re.findall(r'"doc_id":\s*"([^"]+)"', content):
                if match not in identifiers:
                    identifiers.append(match)
    return identifiers


def _item_identifiers_v2(item: Mapping[str, Any], *, is_research: bool) -> set[str]:
    ids = set(extract_item_identifiers(dict(item), is_research=is_research))
    raw_meta = item.get("metadata")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    for key in ("split_group_id", "repo_name", "doc_id"):
        val = str(meta.get(key) or "").strip()
        if val:
            ids.add(val)
    return ids


def _item_timestamp_epoch(item: Mapping[str, Any]) -> float:
    raw_meta = item.get("metadata")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    raw_ts = meta.get("timestamp")
    if isinstance(raw_ts, datetime):
        return raw_ts.timestamp()
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            return dt.timestamp()
        except ValueError as exc:
            logger.debug("Invalid timestamp '%s' during chronological sort: %s", raw_ts, exc)
    return 0.0


def _connected_components(
    items: Sequence[dict[str, Any]],
    id_fn: Callable[[Mapping[str, Any]], set[str]],
) -> list[list[dict[str, Any]]]:
    """Groups items into Union-Find connected components sorted chronologically."""
    n = len(items)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    id_owner: dict[str, int] = {}
    for idx, item in enumerate(items):
        for ident in id_fn(item):
            if ident in id_owner:
                _union(idx, id_owner[ident])
            else:
                id_owner[ident] = idx

    comp_map: dict[int, list[dict[str, Any]]] = {}
    for idx, item in enumerate(items):
        comp_map.setdefault(_find(idx), []).append(dict(item))

    components = list(comp_map.values())
    components.sort(
        key=lambda grp: (
            max(_item_timestamp_epoch(it) for it in grp),
            min(sorted(id_fn(grp[0])) or ["_"]),
        )
    )
    return components


def _partition_components_80_10_10(
    components: Sequence[Sequence[dict[str, Any]]],
    *,
    total: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partitions >=3 chronological components into 80% train, 10% valid, 10% eval."""
    train_cap = max(1, round(total * 0.80))
    valid_cap = max(1, round(total * 0.10))

    train_split: list[dict[str, Any]] = []
    valid_split: list[dict[str, Any]] = []
    eval_split: list[dict[str, Any]] = []

    eval_split.extend(dict(it) for it in components[-1])
    valid_split.extend(dict(it) for it in components[-2])
    for comp in components[:-2]:
        if len(train_split) < train_cap or not train_split:
            train_split.extend(dict(it) for it in comp)
        elif len(valid_split) < valid_cap:
            valid_split.extend(dict(it) for it in comp)
        else:
            eval_split.extend(dict(it) for it in comp)
    return train_split, valid_split, eval_split


def partition_repo_time_disjoint_80_10_10(
    items: Sequence[dict[str, Any]],
    *,
    is_research: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Partitions samples into repo/time-disjoint 80% train, 10% valid, 10% eval splits."""
    if not items:
        return [], [], []
    if len(items) < 3:
        return [dict(items[0])], ([dict(items[1])] if len(items) > 1 else []), []

    tier1 = _connected_components(
        items,
        lambda it: _item_identifiers_v2(it, is_research=is_research),
    )
    if len(tier1) >= 3:
        return _partition_components_80_10_10(tier1, total=len(items))

    tier2 = _connected_components(
        items,
        lambda it: set(extract_item_identifiers(dict(it), is_research=is_research)),
    )
    if len(tier2) >= 3:
        return _partition_components_80_10_10(tier2, total=len(items))
    if len(tier2) == 2:
        return [dict(it) for it in tier2[0]], [dict(it) for it in tier2[1]], []
    if len(tier2) == 1 and any(
        extract_item_identifiers(dict(it), is_research=is_research) for it in items
    ):
        return [dict(it) for it in tier2[0]], [], []

    ordered = sorted((dict(it) for it in items), key=_item_timestamp_epoch)
    n_train = max(1, min(len(ordered) - 2, round(len(ordered) * 0.80)))
    n_valid = max(1, min(len(ordered) - n_train - 1, round(len(ordered) * 0.10)))
    return ordered[:n_train], ordered[n_train : n_train + n_valid], ordered[n_train + n_valid :]


def partition_dpo_by_split_ids(
    dpo_pairs: Sequence[dict[str, Any]],
    *,
    valid_ids: set[str],
    eval_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Routes DPO preference pairs to matching repo/doc split without holdout leakage."""
    dpo_train: list[dict[str, Any]] = []
    dpo_valid: list[dict[str, Any]] = []
    dpo_eval: list[dict[str, Any]] = []

    for pair in dpo_pairs:
        raw_meta = pair.get("metadata")
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        cand_ids = {
            str(meta.get(k) or "").strip() for k in ("split_group_id", "repo_name", "doc_id")
        } - {""}
        if cand_ids.intersection(eval_ids):
            dpo_eval.append(dict(pair))
        elif cand_ids.intersection(valid_ids):
            dpo_valid.append(dict(pair))
        else:
            dpo_train.append(dict(pair))

    if not dpo_valid and len(dpo_train) >= 5:
        dpo_valid.append(dpo_train.pop())
    if not dpo_eval and len(dpo_train) >= 5:
        dpo_eval.append(dpo_train.pop())
    return dpo_train, dpo_valid, dpo_eval


def build_general_replay_buffer(
    *,
    count: int,
    compiled: CompiledSpecialization,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Synthesizes domain-neutral replay items (~15%) to prevent catastrophic forgetting."""
    if count <= 0:
        return []

    templates: tuple[tuple[str, str], ...] = (
        (
            "Explain how exponential backoff with jitter prevents synchronized retry storms in "
            "distributed API clients. Return concise bullet points.",
            "- Add randomized full jitter (`sleep(random(0, min(cap, base * 2^attempt)))`) so "
            "concurrent clients desynchronize retries.\n"
            "- Enforce a strict per-request deadline and respect server `Retry-After` headers.",
        ),
        (
            "Verify whether the retrieved context contains PostgreSQL connection-pool settings. "
            "If absent, abstain explicitly without guessing parameters.",
            "Insufficient grounded evidence in retrieved context; abstaining at $0 paid tokens. "
            "Do not invent connection-pool parameters without verified documentation.",
        ),
        (
            "Summarize best practices for idempotent HTTP webhook consumers handling duplicate "
            "deliveries.",
            "- Verify cryptographic HMAC signatures over raw request bytes using constant-time "
            "comparison.\n"
            "- Persist unique delivery/event IDs inside a transactional deduplication table "
            "before applying state transitions.",
        ),
        (
            "Explain why parameterized SQL queries prevent SQL injection compared to string "
            "formatting.",
            "Parameterized queries transmit SQL syntax separately from bound parameter values so "
            "the database planner never interprets user data as executable SQL tokens.",
        ),
        (
            "Outline safe schema-migration ordering for zero-downtime column additions on large "
            "PostgreSQL tables.",
            "1. Add nullable column or default metadata-only column with `lock_timeout = '2s'`.\n"
            "2. Backfill in bounded batches and attach `CHECK (... NOT VALID)` before running "
            "`VALIDATE CONSTRAINT`.",
        ),
    )

    rng = random.Random(seed + 109)
    replay_items: list[dict[str, Any]] = []
    for idx in range(count):
        prompt_text, reply_text = templates[idx % len(templates)]
        variant_tag = f"[replay_batch={rng.randint(100, 999)}#{idx}]"
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a disciplined software engineering assistant. Answer concisely and "
                    "abstain when evidence is missing."
                ),
            },
            {"role": "user", "content": f"{variant_tag} {prompt_text}"},
            {"role": "assistant", "content": reply_text},
        ]
        replay_items.append(
            {
                "messages": messages,
                "metadata": {
                    "is_general_replay": True,
                    "source": "general_replay_buffer",
                    "domain_id": compiled.domain_id,
                    "split_group_id": f"replay_general:{idx}",
                    "timestamp": "1970-01-01T00:00:00+00:00",
                },
            }
        )
    return replay_items
