"""Multi-architecture Open-Weights vLLM/SGLang & Apple Silicon MLX-LM Executor (M4-01)."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from context_scout.agents.llm_backend import (
    AdapterRouteDecision,
    AdapterRouter,
    GPUPriorityClass,
    RedisGPUQuotaManager,
    compute_adaptive_complexity_budget,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    _INLINE_THINK_RE as _INLINE_THINK_RE,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    DEFAULT_STRUCTURAL_BEGIN_TAG as DEFAULT_STRUCTURAL_BEGIN_TAG,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    DEFAULT_STRUCTURAL_END_TAG as DEFAULT_STRUCTURAL_END_TAG,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    DEFAULT_VLLM_ENDPOINT as DEFAULT_VLLM_ENDPOINT,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    FROZEN_MAMBA_SSM_PATTERNS as FROZEN_MAMBA_SSM_PATTERNS,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    FROZEN_MOE_ROUTER_PATTERNS as FROZEN_MOE_ROUTER_PATTERNS,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    VALID_VLLM_LORA_RANKS as VALID_VLLM_LORA_RANKS,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    LoRACompatibilityError as LoRACompatibilityError,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    ModelArchitectureAdapter as ModelArchitectureAdapter,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    ModelArchitectureProfile as ModelArchitectureProfile,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    ModelTopologyKind as ModelTopologyKind,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    OpenWeightsBackendUnavailableError as OpenWeightsBackendUnavailableError,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    ParsedModelCompletion as ParsedModelCompletion,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    RuntimeBackendKind as RuntimeBackendKind,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    StructuredOutputValidationError as StructuredOutputValidationError,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    VLLMLoRADryRunReport as VLLMLoRADryRunReport,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    _validate_json_against_schema as _validate_json_against_schema,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    compute_prefix_cache_salt as compute_prefix_cache_salt,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    detect_architecture_profile as detect_architecture_profile,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    inspect_safetensors_header as inspect_safetensors_header,
)
from context_scout.agents.vllm_pkg.architecture_adapter import (
    validate_lora_safetensors_for_vllm as validate_lora_safetensors_for_vllm,
)
from context_scout.config import ModelGovernancePolicy
from context_scout.schemas.contracts import (
    InsufficientContextDiagnostic,
    PrincipalContext,
)

logger = logging.getLogger(__name__)

_MLX_MODEL_CACHE_LOCK = threading.Lock()
_MLX_MODEL_CACHE: OrderedDict[tuple[str, str], tuple[Any, Any]] = OrderedDict()


class OpenWeightsVLLMExecutor:
    """Self-hosted ``LLMBackendSPI`` for GKE/K8s ``vLLM``/``SGLang`` & Apple Silicon ``mlx-lm``."""

    def __init__(
        self,
        model_id: str = "google/gemma-4-26B-A4B-it",
        *,
        endpoint_url: str = DEFAULT_VLLM_ENDPOINT,
        runtime_backend: RuntimeBackendKind = "vllm",
        default_max_model_len: int = 32_768,
        reasoning_parser: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 30.0,
        adapter_router: AdapterRouter | None = None,
        gpu_quota_manager: RedisGPUQuotaManager | None = None,
        architecture_adapter: ModelArchitectureAdapter | None = None,
        http_client: httpx.Client | None = None,
        mlx_loader_fn: Callable[..., tuple[Any, Any]] | None = None,
        mlx_generate_fn: Callable[..., str] | None = None,
        governance_policy: ModelGovernancePolicy | None = None,
        auto_discover_max_len: bool = True,
    ) -> None:
        self.policy = governance_policy or ModelGovernancePolicy.default()
        validated_model = self.policy.validate_local_model_id(model_id)
        self._runtime_backend: RuntimeBackendKind = runtime_backend
        self.endpoint_url = ModelArchitectureAdapter.normalize_v1_base_url(endpoint_url)
        self.api_key = api_key or os.environ.get("SCOUT_VLLM_API_KEY")
        self.timeout_seconds = float(timeout_seconds)
        self.architecture = architecture_adapter or ModelArchitectureAdapter(
            validated_model,
            default_max_model_len=default_max_model_len,
            reasoning_parser=reasoning_parser,
            governance_policy=self.policy,
        )
        self.adapter_router = adapter_router or AdapterRouter(
            default_base_model_id=validated_model,
        )
        self.gpu_quota_manager = gpu_quota_manager
        self._http_client = http_client or httpx.Client(timeout=self.timeout_seconds)
        self._owns_http_client = http_client is None
        self._mlx_loader_fn = mlx_loader_fn
        self._mlx_generate_fn = mlx_generate_fn
        self._auto_discover_max_len = auto_discover_max_len
        self._last_completion_var: contextvars.ContextVar[ParsedModelCompletion | None] = (
            contextvars.ContextVar(
                f"open_weights_last_completion_{id(self)}",
                default=None,
            )
        )

    @property
    def last_completion(self) -> ParsedModelCompletion | None:
        return self._last_completion_var.get()

    @last_completion.setter
    def last_completion(self, value: ParsedModelCompletion | None) -> None:
        self._last_completion_var.set(value)

    @property
    def model_id(self) -> str:
        return self.architecture.model_id

    @property
    def runtime_backend(self) -> RuntimeBackendKind:
        return self._runtime_backend

    @property
    def max_model_len(self) -> int:
        if self._auto_discover_max_len and self._runtime_backend in {"vllm", "sglang", "auto"}:
            return self.architecture.discover_max_model_len(
                self.endpoint_url,
                http_client=self._http_client,
                api_key=self.api_key,
                timeout_seconds=min(self.timeout_seconds, 5.0),
            )
        return self.architecture.max_model_len

    def close(self) -> None:
        if self._owns_http_client:
            self._http_client.close()

    def _auth_headers(self, cache_salt: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if cache_salt:
            headers["X-Prefix-Cache-Salt"] = cache_salt
        return headers

    def is_online(self) -> bool:
        """Probes backend readiness without fabricating completions."""
        if self._runtime_backend == "mlx-lm":
            if self._mlx_loader_fn is not None and self._mlx_generate_fn is not None:
                return True
            try:
                import mlx_lm  # noqa: F401

                return os.environ.get("CONTEXT_SCOUT_USE_LIVE_MLX", "").strip() == "1"
            except ImportError:
                return False

        try:
            resp = self._http_client.get(
                f"{self.endpoint_url}/models",
                headers=self._auth_headers(),
                timeout=min(self.timeout_seconds, 3.0),
            )
            if resp.status_code == 200:
                if self._auto_discover_max_len:
                    self.architecture.discover_max_model_len(
                        self.endpoint_url,
                        http_client=self._http_client,
                        api_key=self.api_key,
                    )
                return True
        except Exception as exc:
            logger.debug(
                "vLLM/SGLang readiness probe failed at %s/models (%s): %s",
                self.endpoint_url,
                type(exc).__name__,
                exc,
            )

        if self._runtime_backend == "auto":
            return self._mlx_loader_fn is not None and self._mlx_generate_fn is not None
        return False

    def compute_query_budget(
        self,
        user_prompt: str,
        *,
        is_cross_repo: bool = False,
    ) -> tuple[str, int]:
        """Computes Adaptive Complexity Budget clamped to ``0.60 * max_model_len``."""
        tier, budget = compute_adaptive_complexity_budget(
            user_prompt,
            max_model_len=self.max_model_len,
            is_cross_repo=is_cross_repo,
        )
        return tier, budget

    @staticmethod
    def _ensure_structural_tag_instruction(
        messages: Sequence[Mapping[str, str]],
        *,
        begin_tag: str,
        end_tag: str,
    ) -> list[dict[str, str]]:
        normalized = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in messages
        ]
        if any(begin_tag in m["content"] for m in normalized):
            return normalized
        directive = (
            f"\nEmit the final JSON object strictly enclosed between {begin_tag} and {end_tag}."
        )
        for msg in normalized:
            if msg["role"] == "system":
                msg["content"] = f"{msg['content']}{directive}"
                return normalized
        if normalized:
            normalized[-1]["content"] = f"{normalized[-1]['content']}{directive}"
        else:
            normalized.append({"role": "user", "content": directive.strip()})
        return normalized

    @staticmethod
    def _release_mlx_metal_cache() -> None:
        try:
            import mlx.core as mx

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception as exc:
            logger.debug("Ignoring MLX Metal cache release error (%s)", type(exc).__name__)

    def _validate_local_mlx_directory(self, path_str: str) -> None:
        cand = Path(path_str)
        if not cand.exists() or not cand.is_dir():
            return
        all_files = [p for p in cand.iterdir() if p.is_file()]
        disallowed_archives = [
            p.name for p in all_files if p.suffix.lower() in {".npz", ".gguf", ".onnx"}
        ]
        if disallowed_archives:
            raise LoRACompatibilityError(
                f"ModelGovernancePolicy requires .safetensors weights only; rejected: "
                f"{disallowed_archives}"
            )

        cfg_file = cand / "config.json"
        cfg_payload: Mapping[str, Any] | None = None
        if cfg_file.is_file():
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, Mapping):
                cfg_payload = raw_cfg

        adapter_cfg_file = cand / "adapter_config.json"
        adapter_cfg_payload: Mapping[str, Any] | None = None
        if adapter_cfg_file.is_file():
            raw_acfg = json.loads(adapter_cfg_file.read_text(encoding="utf-8"))
            if not isinstance(raw_acfg, Mapping):
                raise LoRACompatibilityError("adapter_config.json must contain a JSON object.")
            adapter_cfg_payload = raw_acfg
            self.policy.validate_weights_safety(
                all_files,
                trust_remote_code=False,
                config_payload=adapter_cfg_payload,
            )
            st_files = sorted(cand.glob("*.safetensors"))
            if not st_files:
                raise LoRACompatibilityError(
                    f"Missing .safetensors weights in LoRA directory '{cand}'."
                )
            for st_file in st_files:
                validate_lora_safetensors_for_vllm(
                    st_file, adapter_cfg_payload, base_model_id=self.model_id
                )
            return

        weight_candidates = [
            p
            for p in all_files
            if p.suffix.lower()
            in {".safetensors", ".bin", ".pt", ".pth", ".pkl", ".pickle", ".h5", ".ckpt"}
        ]
        if weight_candidates or cfg_payload is not None:
            self.policy.validate_weights_safety(
                all_files,
                trust_remote_code=False,
                config_payload=cfg_payload,
            )

    def _complete_via_mlx_lm(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        route_decision: AdapterRouteDecision,
        cache_salt: str,
        max_tokens: int,
        json_schema: Mapping[str, Any] | type[BaseModel] | None = None,
        begin_tag: str = DEFAULT_STRUCTURAL_BEGIN_TAG,
        end_tag: str = DEFAULT_STRUCTURAL_END_TAG,
        enable_thinking: bool | None = None,
    ) -> ParsedModelCompletion:
        target_model = route_decision.base_model_id or self.model_id
        self.policy.validate_local_model_id(target_model)
        self._validate_local_mlx_directory(target_model)

        from context_scout.agents.llm_backend import detect_adapter_weight_format

        adapter_path: str | None = None
        if route_decision.routed_to_lora and route_decision.lora_adapter_path:
            weight_fmt = detect_adapter_weight_format(route_decision.lora_adapter_path)
            if weight_fmt != "mlx_lm":
                logger.warning(
                    "Adapter at %s has format '%s' (incompatible with mlx-lm); "
                    "serving clean base model %s",
                    route_decision.lora_adapter_path,
                    weight_fmt,
                    target_model,
                )
            else:
                self._validate_local_mlx_directory(route_decision.lora_adapter_path)
                adapter_path = route_decision.lora_adapter_path

        load_fn: Callable[..., Any] | None = self._mlx_loader_fn
        gen_fn: Callable[..., Any] | None = self._mlx_generate_fn
        if load_fn is None or gen_fn is None:
            try:
                import mlx_lm

                if load_fn is None:
                    load_fn = mlx_lm.load
                if gen_fn is None:
                    gen_fn = mlx_lm.generate
            except ImportError as exc:
                raise self._build_unavailable_error(
                    domain_id=route_decision.domain_id,
                    detail=f"mlx-lm package unavailable: {exc}",
                ) from exc
        assert load_fn is not None and gen_fn is not None

        cache_key = (target_model, adapter_path or "")
        with _MLX_MODEL_CACHE_LOCK:
            if cache_key in _MLX_MODEL_CACHE:
                _MLX_MODEL_CACHE.move_to_end(cache_key)
                model, tokenizer = _MLX_MODEL_CACHE[cache_key]
            else:
                if len(_MLX_MODEL_CACHE) >= 1:
                    _MLX_MODEL_CACHE.clear()
                    self._release_mlx_metal_cache()
                if adapter_path:
                    loaded = load_fn(
                        target_model,
                        adapter_path=adapter_path,
                        tokenizer_config={"trust_remote_code": False},
                    )
                else:
                    loaded = load_fn(
                        target_model,
                        tokenizer_config={"trust_remote_code": False},
                    )
                model, tokenizer = loaded[0], loaded[1]
                _MLX_MODEL_CACHE[cache_key] = (model, tokenizer)

        effective_messages: Sequence[Mapping[str, str]] = (
            self._ensure_structural_tag_instruction(messages, begin_tag=begin_tag, end_tag=end_tag)
            if json_schema is not None
            else messages
        )
        formatted_prompt = self.architecture.format_chat_messages(
            effective_messages,
            tokenizer=tokenizer,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        gen_kwargs: dict[str, Any] = {
            "prompt": formatted_prompt,
            "max_tokens": max_tokens,
        }
        if self._mlx_generate_fn is None:
            try:
                from mlx_lm.sample_utils import make_sampler

                gen_kwargs["sampler"] = make_sampler(temp=0.0)
            except Exception as exc:
                logger.debug("mlx_lm.sample_utils unavailable (%s)", type(exc).__name__)
        try:
            raw_out = str(gen_fn(model, tokenizer, **gen_kwargs))
        except TypeError:
            raw_out = str(
                gen_fn(
                    model,
                    tokenizer,
                    prompt=formatted_prompt,
                    max_tokens=max_tokens,
                )
            )
        content, reasoning, p_tok, c_tok, t_tok = (
            self.architecture.extract_completion_and_reasoning(
                {"choices": [{"message": {"content": raw_out}}]},
                parse_inline_fallback=True,
            )
        )
        if json_schema is not None:
            validated_obj = self.architecture.extract_and_validate_structural_json(
                content,
                json_schema,
                begin_tag=begin_tag,
                end_tag=end_tag,
            )
            content = json.dumps(validated_obj, separators=(",", ":"), sort_keys=True)

        parsed = ParsedModelCompletion(
            content=content,
            reasoning_content=reasoning,
            routed_model=route_decision.lora_request or target_model,
            lora_request=route_decision.lora_request if route_decision.routed_to_lora else None,
            cache_salt=cache_salt,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            route_decision=route_decision,
        )
        self.last_completion = parsed
        return parsed

    def _complete_via_vllm_http(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        route_decision: AdapterRouteDecision,
        cache_salt: str,
        max_tokens: int,
        temperature: float = 0.0,
        json_schema: Mapping[str, Any] | type[BaseModel] | None = None,
        begin_tag: str = DEFAULT_STRUCTURAL_BEGIN_TAG,
        end_tag: str = DEFAULT_STRUCTURAL_END_TAG,
        enable_thinking: bool | None = None,
    ) -> ParsedModelCompletion:
        if self._auto_discover_max_len:
            self.architecture.discover_max_model_len(
                self.endpoint_url,
                http_client=self._http_client,
                api_key=self.api_key,
            )

        routed_model = (
            route_decision.lora_request
            if (route_decision.routed_to_lora and route_decision.lora_request)
            else self.model_id
        )
        normalized_msgs = (
            self._ensure_structural_tag_instruction(messages, begin_tag=begin_tag, end_tag=end_tag)
            if json_schema is not None
            else [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in messages
            ]
        )
        # Render via AutoTokenizer.apply_chat_template to guarantee template compatibility check
        formatted_prompt = self.architecture.format_chat_messages(
            normalized_msgs,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

        extra_body: dict[str, Any] = {
            "cache_salt": cache_salt,
        }
        body: dict[str, Any] = {
            "model": routed_model,
            "messages": normalized_msgs,
            "max_tokens": max(1, int(max_tokens)),
            "temperature": float(temperature),
            "cache_salt": cache_salt,
        }
        if enable_thinking is not None:
            tpl_kwargs = {"enable_thinking": enable_thinking}
            body["chat_template_kwargs"] = tpl_kwargs
            extra_body["chat_template_kwargs"] = tpl_kwargs

        if json_schema is not None:
            response_format, xg_extra = self.architecture.build_xgrammar_structural_tag_format(
                json_schema,
                begin_tag=begin_tag,
                end_tag=end_tag,
            )
            body["response_format"] = response_format
            body.update(xg_extra)
            extra_body.update(xg_extra)

        body["extra_body"] = extra_body
        body["metadata"] = {
            "formatted_prompt_sha256": hashlib.sha256(formatted_prompt.encode("utf-8")).hexdigest(),
            "lora_routed": str(route_decision.routed_to_lora).lower(),
        }

        try:
            resp = self._http_client.post(
                f"{self.endpoint_url}/chat/completions",
                headers=self._auth_headers(cache_salt=cache_salt),
                json=body,
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            raise self._build_unavailable_error(
                domain_id=route_decision.domain_id,
                detail=(
                    f"{self._runtime_backend} HTTP inference failed ({type(exc).__name__}): {exc}"
                ),
            ) from exc

        if not isinstance(payload, Mapping):
            raise self._build_unavailable_error(
                domain_id=route_decision.domain_id,
                detail="Non-JSON object returned by /v1/chat/completions.",
            )

        content, reasoning, p_tok, c_tok, t_tok = (
            self.architecture.extract_completion_and_reasoning(
                payload,
                parse_inline_fallback=False,
            )
        )
        if json_schema is not None:
            validated_obj = self.architecture.extract_and_validate_structural_json(
                content,
                json_schema,
                begin_tag=begin_tag,
                end_tag=end_tag,
            )
            content = json.dumps(validated_obj, separators=(",", ":"), sort_keys=True)

        parsed = ParsedModelCompletion(
            content=content,
            reasoning_content=reasoning,
            routed_model=routed_model,
            lora_request=route_decision.lora_request if route_decision.routed_to_lora else None,
            cache_salt=cache_salt,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            route_decision=route_decision,
        )
        self.last_completion = parsed
        return parsed

    def _build_unavailable_error(
        self,
        *,
        domain_id: str,
        detail: str,
    ) -> OpenWeightsBackendUnavailableError:
        diag = InsufficientContextDiagnostic(
            trace_id=str(uuid.uuid4()),
            domain_id=domain_id or "none",
            reason=(
                f"Open-weights model '{self.model_id}' ({self._runtime_backend}) is offline or "
                f"failed: {detail}. Paid tokens spent: 0."
            ),
            is_abstention=True,
            paid_tokens_spent=0,
            missing_items=[f"model:{self.model_id}:unavailable"],
            failure_check="MODEL_UNAVAILABLE",
        )
        return OpenWeightsBackendUnavailableError(
            diag.reason,
            diagnostic=diag,
            paid_tokens_spent=0,
        )

    def complete_messages(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        domain_id: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        principal: PrincipalContext | None = None,
        priority: GPUPriorityClass = GPUPriorityClass.P0,
        json_schema: Mapping[str, Any] | type[BaseModel] | None = None,
        begin_tag: str = DEFAULT_STRUCTURAL_BEGIN_TAG,
        end_tag: str = DEFAULT_STRUCTURAL_END_TAG,
        enable_thinking: bool | None = None,
    ) -> ParsedModelCompletion:
        """Executes ACL-routed, prefix-cache-salted, optional ``xgrammar`` completion."""
        route_decision = self.adapter_router.route(
            domain_id,
            principal,
            verify_weights=True,
        )
        cache_salt = compute_prefix_cache_salt(principal)

        def _dispatch() -> ParsedModelCompletion:
            if self._runtime_backend == "mlx-lm":
                return self._complete_via_mlx_lm(
                    messages,
                    route_decision=route_decision,
                    cache_salt=cache_salt,
                    max_tokens=max_tokens,
                    json_schema=json_schema,
                    begin_tag=begin_tag,
                    end_tag=end_tag,
                    enable_thinking=enable_thinking,
                )
            if self._runtime_backend == "auto":
                try:
                    return self._complete_via_vllm_http(
                        messages,
                        route_decision=route_decision,
                        cache_salt=cache_salt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        json_schema=json_schema,
                        begin_tag=begin_tag,
                        end_tag=end_tag,
                        enable_thinking=enable_thinking,
                    )
                except OpenWeightsBackendUnavailableError:
                    if self._mlx_loader_fn is not None or self._mlx_generate_fn is not None:
                        return self._complete_via_mlx_lm(
                            messages,
                            route_decision=route_decision,
                            cache_salt=cache_salt,
                            max_tokens=max_tokens,
                            json_schema=json_schema,
                            begin_tag=begin_tag,
                            end_tag=end_tag,
                            enable_thinking=enable_thinking,
                        )
                    raise
            return self._complete_via_vllm_http(
                messages,
                route_decision=route_decision,
                cache_salt=cache_salt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_schema=json_schema,
                begin_tag=begin_tag,
                end_tag=end_tag,
                enable_thinking=enable_thinking,
            )

        if self.gpu_quota_manager is not None and principal is not None:
            with self.gpu_quota_manager.lease(
                principal,
                priority=priority,
                estimated_tokens=max(256, int(max_tokens)),
            ) as gpu_lease:
                result = _dispatch()
                if result.total_tokens > 0:
                    gpu_lease.record_actual_tokens(result.total_tokens)
                return result

        return _dispatch()

    def complete_structured(
        self,
        prompt: str,
        json_schema: Mapping[str, Any] | type[BaseModel],
        *,
        domain_id: str | None = None,
        system_instruction: str | None = None,
        max_tokens: int = 1024,
        principal: PrincipalContext | None = None,
        priority: GPUPriorityClass = GPUPriorityClass.P0,
        begin_tag: str = DEFAULT_STRUCTURAL_BEGIN_TAG,
        end_tag: str = DEFAULT_STRUCTURAL_END_TAG,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Executes ``xgrammar`` ``structural_tag`` constrained decoding and returns parsed JSON."""
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        parsed = self.complete_messages(
            messages,
            domain_id=domain_id,
            max_tokens=max_tokens,
            principal=principal,
            priority=priority,
            json_schema=json_schema,
            begin_tag=begin_tag,
            end_tag=end_tag,
            enable_thinking=enable_thinking,
        )
        return dict(json.loads(parsed.content))

    def complete(
        self,
        prompt: str,
        domain_id: str | None = None,
        system_instruction: str | None = None,
        max_tokens: int = 1024,
        *,
        principal: PrincipalContext | None = None,
        priority: GPUPriorityClass = GPUPriorityClass.P0,
    ) -> str:
        """Implements ``LLMBackendSPI.complete`` with zero heuristic fallback."""
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        parsed = self.complete_messages(
            messages,
            domain_id=domain_id,
            max_tokens=max_tokens,
            principal=principal,
            priority=priority,
        )
        return parsed.content

    def run_vllm_lora_dry_run_probe(
        self,
        *,
        adapter_id: str,
        adapter_dir: Path,
        admin_endpoint_url: str = "http://127.0.0.1:8001/v1",
        probe_live_vllm: bool = False,
    ) -> VLLMLoRADryRunReport:
        """Runs a 1-step vLLM multi-LoRA compatibility dry-run probe."""
        cfg_file = adapter_dir / "adapter_config.json"
        if not cfg_file.is_file():
            raise LoRACompatibilityError(f"Missing adapter_config.json in {adapter_dir}")
        st_candidates = sorted(adapter_dir.glob("*.safetensors"))
        self.policy.validate_weights_safety(
            [p for p in adapter_dir.iterdir() if p.is_file()],
            trust_remote_code=False,
        )
        adapter_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not isinstance(adapter_cfg, Mapping):
            raise LoRACompatibilityError("adapter_config.json must contain a JSON object")

        rank = 0
        all_tensors: list[str] = []
        for st_file in st_candidates:
            shard_rank, shard_names = validate_lora_safetensors_for_vllm(
                st_file,
                adapter_cfg,
                base_model_id=self.model_id,
            )
            rank = shard_rank
            all_tensors.extend(shard_names)
        tensor_names = tuple(sorted(set(all_tensors)))

        if probe_live_vllm:
            admin_v1 = ModelArchitectureAdapter.normalize_v1_base_url(admin_endpoint_url)
            dry_name = f"dryrun_{adapter_id}_{uuid.uuid4().hex[:6]}"
            load_resp = self._http_client.post(
                f"{admin_v1}/load_lora_adapter",
                headers=self._auth_headers(),
                json={"lora_name": dry_name, "lora_path": str(adapter_dir.resolve())},
            )
            load_resp.raise_for_status()
            try:
                step_resp = self._http_client.post(
                    f"{self.endpoint_url}/chat/completions",
                    headers=self._auth_headers(),
                    json={
                        "model": dry_name,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                        "temperature": 0.0,
                    },
                )
                step_resp.raise_for_status()
            finally:
                self._http_client.post(
                    f"{admin_v1}/unload_lora_adapter",
                    headers=self._auth_headers(),
                    json={"lora_name": dry_name},
                )

        return VLLMLoRADryRunReport(
            adapter_id=adapter_id,
            base_model_id=self.model_id,
            rank=rank,
            use_rslora=True,
            use_dora=False,
            safetensors_tensor_count=len(tensor_names),
            frozen_router_and_ssm_verified=True,
            live_endpoint_probed=probe_live_vllm,
            passed=True,
            detail=(
                "Verified rank<=32, use_rslora=True, use_dora=False, and frozen MoE/SSM tensors."
            ),
        )


__all__ = [
    "DEFAULT_STRUCTURAL_BEGIN_TAG",
    "DEFAULT_STRUCTURAL_END_TAG",
    "DEFAULT_VLLM_ENDPOINT",
    "FROZEN_MAMBA_SSM_PATTERNS",
    "FROZEN_MOE_ROUTER_PATTERNS",
    "VALID_VLLM_LORA_RANKS",
    "LoRACompatibilityError",
    "ModelArchitectureAdapter",
    "ModelArchitectureProfile",
    "ModelTopologyKind",
    "OpenWeightsBackendUnavailableError",
    "OpenWeightsVLLMExecutor",
    "ParsedModelCompletion",
    "RuntimeBackendKind",
    "StructuredOutputValidationError",
    "VLLMLoRADryRunReport",
    "compute_prefix_cache_salt",
    "detect_architecture_profile",
    "inspect_safetensors_header",
    "validate_lora_safetensors_for_vllm",
]
