"""Suite orchestrator and Markdown/JSON report writer."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from context_scout.api.main import create_app
from context_scout.evals.authenticity_pkg.cases_catalog import (
    DEFAULT_AUTHENTICITY_CASES,
    AuthenticityCase,
    BackendAuthenticityReport,
    CaseExecutionResult,
)
from context_scout.evals.authenticity_pkg.flow_runners import (
    _run_special_flow_case,
    _run_standard_scout_case,
)

logger = logging.getLogger(__name__)
CaseCategory = Literal[
    "A_GROUNDED",
    "B_REJECTION",
    "C_MIDDLEWARE_FLOW",
    "D_SECURITY_RBAC",
    "E_FOUNDATIONAL_AND_FEDERATED",
]


async def _run_suite_async(
    cases: Sequence[AuthenticityCase],
    *,
    repo_root: Path,
    use_postgres: bool,
    use_live_mlx: bool,
    vllm_url: str | None,
    fail_under_threshold: float,
) -> BackendAuthenticityReport:
    prev_mlx = os.environ.get("CONTEXT_SCOUT_USE_LIVE_MLX")
    prev_vllm = os.environ.get("SCOUT_LOCAL_MLX_ENDPOINT")
    prev_dev = os.environ.get("SCOUT_ALLOW_INSECURE_DEV_SECRET")
    prev_env = os.environ.get("SCOUT_ENV")

    if use_live_mlx:
        os.environ["CONTEXT_SCOUT_USE_LIVE_MLX"] = "1"
    if vllm_url:
        os.environ["SCOUT_LOCAL_MLX_ENDPOINT"] = vllm_url
    os.environ.setdefault("SCOUT_ENV", "development")
    os.environ.setdefault("SCOUT_ALLOW_INSECURE_DEV_SECRET", "true")

    from context_scout.api.dependencies import (
        reset_local_gemma_client,
        reset_shared_repository,
    )

    reset_local_gemma_client()
    reset_shared_repository()

    app = create_app()
    results: list[CaseExecutionResult] = []
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://127.0.0.1",
                timeout=httpx.Timeout(120.0),
            ) as client:
                for case in cases:
                    if case.flow_kind == "scout_query":
                        res = await _run_standard_scout_case(
                            client,
                            case,
                            repo_root=repo_root,
                            require_live_mlx=use_live_mlx,
                        )
                    else:
                        res = await _run_special_flow_case(
                            client,
                            case,
                            repo_root=repo_root,
                            require_live_mlx=use_live_mlx,
                        )
                    results.append(res)
    finally:
        if prev_mlx is None:
            os.environ.pop("CONTEXT_SCOUT_USE_LIVE_MLX", None)
        else:
            os.environ["CONTEXT_SCOUT_USE_LIVE_MLX"] = prev_mlx
        if prev_vllm is None:
            os.environ.pop("SCOUT_LOCAL_MLX_ENDPOINT", None)
        else:
            os.environ["SCOUT_LOCAL_MLX_ENDPOINT"] = prev_vllm
        if prev_dev is None:
            os.environ.pop("SCOUT_ALLOW_INSECURE_DEV_SECRET", None)
        else:
            os.environ["SCOUT_ALLOW_INSECURE_DEV_SECRET"] = prev_dev
        if prev_env is None:
            os.environ.pop("SCOUT_ENV", None)
        else:
            os.environ["SCOUT_ENV"] = prev_env
        reset_local_gemma_client()
        reset_shared_repository()

    cat_summary: dict[str, dict[str, Any]] = {}
    for res in results:
        bucket = cat_summary.setdefault(res.category, {"total": 0, "passed": 0, "latencies": []})
        bucket["total"] += 1
        if res.passed:
            bucket["passed"] += 1
        bucket["latencies"].append(res.latency_ms)

    final_cat: dict[str, dict[str, Any]] = {}
    for cat, data in cat_summary.items():
        tot = int(data["total"])
        pas = int(data["passed"])
        lats: list[float] = data["latencies"]
        final_cat[cat] = {
            "total": tot,
            "passed": pas,
            "failed": tot - pas,
            "pass_rate": round(pas / max(1, tot), 4),
            "avg_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
        }

    total_n = len(results)
    passed_n = sum(1 for r in results if r.passed)
    pass_rate = passed_n / max(1, total_n)

    return BackendAuthenticityReport(
        timestamp=datetime.now(UTC).isoformat(),
        use_postgres=use_postgres,
        use_live_mlx=use_live_mlx,
        vllm_url=vllm_url,
        total_cases=total_n,
        passed_cases=passed_n,
        failed_cases=total_n - passed_n,
        pass_rate=pass_rate,
        threshold=fail_under_threshold,
        passed_threshold=pass_rate >= fail_under_threshold,
        category_summary=final_cat,
        results=results,
    )


def run_backend_authenticity_suite(
    *,
    repo_root: Path | None = None,
    use_postgres: bool = True,
    use_live_mlx: bool = False,
    vllm_url: str | None = None,
    domain_ids: Sequence[str] | None = None,
    fail_under_threshold: float = 0.90,
    output_json: Path | None = None,
    output_md: Path | None = None,
    cases: Sequence[AuthenticityCase] | None = None,
) -> BackendAuthenticityReport:
    """Runs the 48-case headless backend & MCP middleware authenticity suite."""
    root = (repo_root or Path.cwd()).resolve()
    selected = list(cases or DEFAULT_AUTHENTICITY_CASES)
    if domain_ids:
        allowed = {d.strip() for d in domain_ids if d.strip()}
        selected = [c for c in selected if c.domain_id in allowed]

    report = asyncio.run(
        _run_suite_async(
            selected,
            repo_root=root,
            use_postgres=use_postgres,
            use_live_mlx=use_live_mlx,
            vllm_url=vllm_url,
            fail_under_threshold=fail_under_threshold,
        )
    )

    json_target = output_json or Path("/tmp/context_scout_backend_authenticity.json")
    md_target = output_md or Path("/tmp/context_scout_backend_authenticity.md")
    json_target.parent.mkdir(parents=True, exist_ok=True)
    md_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_target.write_text(report.to_markdown(), encoding="utf-8")
    return report
