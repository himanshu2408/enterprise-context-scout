"""Headless Backend & Middleware Authenticity Evaluation Suite (48-Case Battle-Test)."""

from __future__ import annotations

from context_scout.evals.authenticity_pkg.cases_catalog import (
    DEFAULT_AUTHENTICITY_CASES,
    AuthenticityCase,
    BackendAuthenticityReport,
    CaseCategory,
    CaseExecutionResult,
)
from context_scout.evals.authenticity_pkg.suite_runner import run_backend_authenticity_suite

__all__ = [
    "DEFAULT_AUTHENTICITY_CASES",
    "AuthenticityCase",
    "BackendAuthenticityReport",
    "CaseCategory",
    "CaseExecutionResult",
    "run_backend_authenticity_suite",
]
