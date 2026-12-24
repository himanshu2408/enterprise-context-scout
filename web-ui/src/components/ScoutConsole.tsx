import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  GitBranch,
  Layers,
  Loader2,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  ApiClientError,
  executeScoutQuery,
  FEDERATED_ALL_DOMAIN_ID,
} from "../api/client";
import { streamScoutWorkflow } from "../api/sse";
import {
  BranchOverlayOption,
  ContextPack,
  DomainInfo,
  InsufficientContextDiagnostic,
  PipelineStageSpec,
  PrincipalContext,
  ScoutTokenSavingsBreakdown,
  SourceFilterType,
  SSEBounceBackData,
  SSEStageEvent,
  StageConfidence,
  StageExecutionTrace,
} from "../types/contracts";
import { ExecutionStage, PipelineStagesGrid, StageStatus } from "./PipelineStagesGrid";

export interface PipelineSummaryMeta {
  completedCount: number;
  totalCount: number;
  elapsedMs: number | null;
  shieldSafe: boolean;
  guardrailBlocked: boolean;
  isRunning: boolean;
  stages: ExecutionStage[];
}

export interface ScoutConsoleProps {
  selectedDomain: string;
  activeDomainLabel?: string;
  principal: PrincipalContext;
  domains?: DomainInfo[];
  pipelineStages?: PipelineStageSpec[];
  sourceFilter?: SourceFilterType;
  scopeResetVersion?: number;
  sessionResetVersion?: number;
  externalQuery?: string | null;
  onQueryChange?: (q: string) => void;
  activeSessionId?: string;
  selectedBranchId?: string;
  branches?: BranchOverlayOption[];
  onSelectBranch?: (branchId: string) => void;
  domainSelectorSlot?: React.ReactNode;
  isScopeOpen?: boolean;
  onToggleScope?: () => void;
  mode?: "stream" | "rest";
  onModeChange?: (mode: "stream" | "rest") => void;
  speedTier?: "accurate" | "fast";
  onSpeedTierChange?: (tier: "accurate" | "fast") => void;
  showInlineModeControls?: boolean;
  hasResults?: boolean;
  timelineExpanded?: boolean;
  onToggleTimeline?: () => void;
  showPipelineToggle?: boolean;
  onPipelineMetaChange?: (meta: PipelineSummaryMeta) => void;
  onSelectDomain?: (domainId: string) => void;
  onContextPackReady: (
    pack: ContextPack | null,
    tokenSavings: ScoutTokenSavingsBreakdown | null,
    diagnostic?: InsufficientContextDiagnostic | null,
    stageTraces?: StageExecutionTrace[]
  ) => void;
  onClearContextPack?: () => void;
  onQueryStart?: () => void;
  onQueryComplete?: () => void;
}

interface DynamicSamplePill {
  id: string;
  domainId: string;
  domainTag: string;
  query: string;
}

const SOURCE_FILTER_LABELS: Record<SourceFilterType, string> = {
  all: "All Federated Sources",
  code: "Code Repos",
  wiki: "Confluence & Docs",
  jira: "Jira & Issues",
};

function buildInitialStages(
  specs?: PipelineStageSpec[]
): ExecutionStage[] {
  if (specs && specs.length > 0) {
    return specs.map((spec) => ({
      id: spec.stage_id,
      number: spec.number,
      title: spec.title,
      summary: spec.summary,
      whatHappens: spec.what_happens,
      gateCondition: spec.gate_condition,
      status: "pending",
      detail: spec.summary,
      elapsedMs: null,
      confidence: null,
      trace: null,
    }));
  }
  return [1, 2, 3, 4].map((num) => ({
    id: num,
    number: `0${num}`,
    title: `Stage ${num}`,
    summary: "Awaiting workspace pipeline specification...",
    whatHappens: "",
    gateCondition: "",
    status: "pending",
    detail: "Waiting for query execution...",
    elapsedMs: null,
    confidence: null,
    trace: null,
  }));
}

export const ScoutConsole: React.FC<ScoutConsoleProps> = ({
  selectedDomain,
  activeDomainLabel,
  principal,
  domains = [],
  pipelineStages,
  sourceFilter = "all",
  scopeResetVersion = 0,
  sessionResetVersion = 0,
  externalQuery = null,
  onQueryChange,
  activeSessionId,
  selectedBranchId,
  branches,
  onSelectBranch,
  domainSelectorSlot,
  isScopeOpen = false,
  onToggleScope,
  mode: modeProp,
  onModeChange,
  speedTier: speedTierProp,
  onSpeedTierChange,
  showInlineModeControls = true,
  hasResults = false,
  timelineExpanded: timelineExpandedProp,
  onToggleTimeline,
  showPipelineToggle = true,
  onPipelineMetaChange,
  onSelectDomain,
  onContextPackReady,
  onClearContextPack,
  onQueryStart,
  onQueryComplete,
}) => {
  const samplePills = useMemo<DynamicSamplePill[]>(() => {
    if (domains.length === 0) return [];
    if (selectedDomain === FEDERATED_ALL_DOMAIN_ID) {
      const interleaved: DynamicSamplePill[] = [];
      const maxPerDomain = 2;
      for (let qIdx = 0; qIdx < maxPerDomain; qIdx += 1) {
        for (const d of domains) {
          const q = d.sample_queries[qIdx];
          if (q && q.trim()) {
            interleaved.push({
              id: `${d.domain_id}-${qIdx}`,
              domainId: d.domain_id,
              domainTag: d.display_name || d.domain_id,
              query: q,
            });
          }
        }
      }
      return interleaved.slice(0, 3);
    }

    const activeDomain = domains.find((d) => d.domain_id === selectedDomain);
    if (!activeDomain) return [];
    return activeDomain.sample_queries
      .filter((q) => q.trim().length > 0)
      .slice(0, 3)
      .map((q, idx) => ({
        id: `${activeDomain.domain_id}-${idx}`,
        domainId: activeDomain.domain_id,
        domainTag: activeDomain.display_name || activeDomain.domain_id,
        query: q,
      }));
  }, [domains, selectedDomain]);

  const allBackendSampleQueries = useMemo(() => {
    const set = new Set<string>();
    for (const d of domains) {
      for (const q of d.sample_queries) {
        if (q.trim()) set.add(q.trim());
      }
    }
    return set;
  }, [domains]);

  const [query, setQuery] = useState<string>("");
  const [internalMode, setInternalMode] = useState<"stream" | "rest">("stream");
  const [internalSpeedTier, setInternalSpeedTier] = useState<"accurate" | "fast">("accurate");
  const [streamedPreview, setStreamedPreview] = useState<string>("");
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [internalTimelineExpanded, setInternalTimelineExpanded] =
    useState<boolean>(false);
  const [expandedStageId, setExpandedStageId] = useState<number | null>(null);
  const [stages, setStages] = useState<ExecutionStage[]>(() =>
    buildInitialStages(pipelineStages)
  );
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [bounceBack, setBounceBack] = useState<SSEBounceBackData | null>(null);
  const [guardrailAlert, setGuardrailAlert] = useState<{
    category: string;
    rationale: string;
  } | null>(null);
  const [shieldSafe, setShieldSafe] = useState<boolean>(false);
  const [abstainedDiagnostic, setAbstainedDiagnostic] =
    useState<InsufficientContextDiagnostic | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const mode = modeProp ?? internalMode;
  const setMode = (next: "stream" | "rest"): void => {
    if (onModeChange) onModeChange(next);
    else setInternalMode(next);
  };
  const speedTier = speedTierProp ?? internalSpeedTier;
  const setSpeedTier = (next: "accurate" | "fast"): void => {
    if (onSpeedTierChange) onSpeedTierChange(next);
    else setInternalSpeedTier(next);
  };
  const timelineExpanded = timelineExpandedProp ?? internalTimelineExpanded;
  const toggleTimeline = (): void => {
    if (onToggleTimeline) onToggleTimeline();
    else setInternalTimelineExpanded((v) => !v);
  };

  const cancelStreamRef = useRef<(() => void) | null>(null);
  const runStartMsRef = useRef<number | null>(null);
  const skipAutoFillRef = useRef<boolean>(false);

  // Sync stage definitions from backend workspaceConfig when idle
  useEffect(() => {
    if (!pipelineStages || pipelineStages.length === 0) return;
    setStages((prev) =>
      pipelineStages.map((spec) => {
        const existing = prev.find((s) => s.id === spec.stage_id);
        return {
          id: spec.stage_id,
          number: spec.number,
          title: spec.title,
          summary: spec.summary,
          whatHappens: spec.what_happens,
          gateCondition: spec.gate_condition,
          status: existing?.status ?? "pending",
          detail:
            existing && existing.status !== "pending"
              ? existing.detail
              : spec.summary,
          elapsedMs: existing?.elapsedMs ?? null,
          confidence: existing?.confidence ?? null,
          trace: existing?.trace ?? null,
        };
      })
    );
  }, [pipelineStages]);

  useEffect(() => {
    if (!onPipelineMetaChange) return;
    onPipelineMetaChange({
      completedCount: stages.filter((s) => s.status === "completed").length,
      totalCount: stages.length || 4,
      elapsedMs,
      shieldSafe,
      guardrailBlocked: Boolean(guardrailAlert),
      isRunning,
      stages,
    });
  }, [stages, elapsedMs, shieldSafe, guardrailAlert, isRunning, onPipelineMetaChange]);

  // Populate default sample query from backend domain config on initial mount only
  useEffect(() => {
    if (skipAutoFillRef.current) return;
    if (samplePills.length === 0) return;
    const firstQuery = samplePills[0].query;
    setQuery((prevQuery) => {
      const trimmed = prevQuery.trim();
      if (!trimmed || allBackendSampleQueries.has(trimmed)) {
        return firstQuery;
      }
      return prevQuery;
    });
  }, [selectedDomain, samplePills, allBackendSampleQueries]);

  // Reset full query & pipeline state when starting a new session
  useEffect(() => {
    if (sessionResetVersion > 0) {
      if (cancelStreamRef.current) {
        cancelStreamRef.current();
        cancelStreamRef.current = null;
      }
      skipAutoFillRef.current = true;
      setQuery(externalQuery ?? "");
      setIsRunning(false);
      setStages(buildInitialStages(pipelineStages));
      setElapsedMs(null);
      setBounceBack(null);
      setGuardrailAlert(null);
      setShieldSafe(false);
      setAbstainedDiagnostic(null);
      setApiError(null);
      setStreamedPreview("");
      setExpandedStageId(null);
    }
  }, [sessionResetVersion, externalQuery, pipelineStages]);

  useEffect(() => {
    onQueryChange?.(query);
  }, [query, onQueryChange]);

  useEffect(() => {
    if (scopeResetVersion > 0) {
      if (cancelStreamRef.current) {
        cancelStreamRef.current();
        cancelStreamRef.current = null;
      }
      setIsRunning(false);
      setStages(buildInitialStages(pipelineStages));
      setElapsedMs(null);
      setBounceBack(null);
      setGuardrailAlert(null);
      setShieldSafe(false);
      setAbstainedDiagnostic(null);
      setApiError(null);
      setStreamedPreview("");
      setExpandedStageId(null);
    }
  }, [scopeResetVersion, pipelineStages]);

  useEffect(() => {
    return () => {
      if (cancelStreamRef.current) {
        cancelStreamRef.current();
        cancelStreamRef.current = null;
      }
    };
  }, []);

  const getElapsedMs = (): number | null => {
    if (runStartMsRef.current === null) return null;
    return Math.max(0, Math.round(performance.now() - runStartMsRef.current));
  };

  const resetRunState = (activeStages: ExecutionStage[]): void => {
    setStages(activeStages);
    setElapsedMs(null);
    setBounceBack(null);
    setGuardrailAlert(null);
    setShieldSafe(false);
    setAbstainedDiagnostic(null);
    setApiError(null);
    setStreamedPreview("");
    setExpandedStageId(null);
  };

  const applyTracesAndConfidences = (
    traces: StageExecutionTrace[] | undefined,
    confidences: StageConfidence[] | undefined
  ): void => {
    const traceMap = new Map<number, StageExecutionTrace>();
    for (const t of traces ?? []) {
      traceMap.set(t.stage, t);
    }
    const confMap = new Map<number, StageConfidence>();
    for (const c of confidences ?? []) {
      confMap.set(c.stage, c);
    }
    if (traceMap.size === 0 && confMap.size === 0) return;
    setStages((prev) =>
      prev.map((st) => {
        const t = traceMap.get(st.id);
        const c = confMap.get(st.id);
        return {
          ...st,
          trace: t ?? st.trace ?? null,
          confidence: c ?? st.confidence ?? null,
          detail: t?.summary || st.detail,
          elapsedMs: t?.elapsed_ms ?? st.elapsedMs ?? null,
        };
      })
    );
  };

  const handleCancel = (): void => {
    if (cancelStreamRef.current) {
      cancelStreamRef.current();
      cancelStreamRef.current = null;
    }
    setIsRunning(false);
    const totalMs = getElapsedMs();
    if (totalMs !== null) {
      setElapsedMs(totalMs);
    }
    setStages((prev) =>
      prev.map((st) =>
        st.status === "running"
          ? {
              ...st,
              status: "failed",
              detail: "Cancelled by user.",
              elapsedMs: totalMs,
            }
          : st
      )
    );
  };

  const handleSSEEvent = (evt: SSEStageEvent): void => {
    const nowElapsed = getElapsedMs();
    if (nowElapsed !== null) {
      setElapsedMs(nowElapsed);
    }

    if (evt.event === "stage_update") {
      const {
        stage,
        stage_name,
        status,
        details,
        message,
        confidence,
        stage_trace,
        elapsed_ms,
      } = evt.data;
      const mappedStatus: StageStatus =
        status === "completed"
          ? "completed"
          : status === "failed"
            ? "failed"
            : "running";
      const detailText =
        stage_trace?.summary || details || message || "Processing...";
      const stageElapsed =
        typeof elapsed_ms === "number"
          ? elapsed_ms
          : stage_trace?.elapsed_ms ?? nowElapsed;

      setStages((prev) =>
        prev.map((st) => {
          if (st.id === stage) {
            return {
              ...st,
              title:
                st.title.startsWith("Stage ") && stage_name
                  ? stage_name
                  : st.title,
              status: mappedStatus,
              detail: detailText,
              elapsedMs: stageElapsed,
              confidence: confidence ?? st.confidence ?? null,
              trace: stage_trace ?? st.trace ?? null,
            };
          }
          if (
            st.id < stage &&
            (st.status === "pending" || st.status === "running")
          ) {
            return {
              ...st,
              status: "completed",
              detail: st.status === "pending" ? "Completed." : st.detail,
            };
          }
          if (
            mappedStatus === "completed" &&
            st.id === stage + 1 &&
            st.status === "pending"
          ) {
            return { ...st, status: "running", detail: "In progress..." };
          }
          return st;
        })
      );
      return;
    }

    if (evt.event === "token_delta") {
      if (evt.data.delta) {
        setStreamedPreview((prev) => `${prev}${evt.data.delta}`);
      }
      return;
    }

    if (evt.event === "bounce_back") {
      setBounceBack(evt.data);
      setStages((prev) =>
        prev.map((st) =>
          st.id === 4
            ? {
                ...st,
                status: "running",
                detail: `Self-correcting ($0): ${evt.data.feedback}`,
                elapsedMs: nowElapsed,
              }
            : st
        )
      );
      return;
    }

    if (evt.event === "context_pack_ready") {
      const pack = evt.data.pack;
      const finalTraces = evt.data.stage_traces ?? pack?.stage_traces ?? [];
      const traceMap = new Map<number, StageExecutionTrace>();
      for (const t of finalTraces) {
        traceMap.set(t.stage, t);
      }

      const confMap = new Map<number, StageConfidence>();
      for (const c of pack?.stage_confidences ?? []) {
        confMap.set(c.stage, c);
      }

      const finalDetail = pack
        ? `Verified ${pack.code_slices.length} code slice(s) & ${pack.supporting_doc_citations.length} doc citation(s) (${pack.pack_token_count} pack tokens).`
        : "Completed in grounded run.";

      setStages((prev) =>
        prev.map((st) => {
          const t = traceMap.get(st.id);
          return {
            ...st,
            status:
              t?.status === "failed" || st.status === "failed"
                ? "failed"
                : "completed",
            detail:
              t?.summary ||
              (st.id === 4 && st.status === "pending"
                ? finalDetail
                : st.status === "pending"
                  ? "Completed in grounded run."
                  : st.detail),
            elapsedMs: t?.elapsed_ms ?? st.elapsedMs ?? nowElapsed,
            confidence: confMap.get(st.id) ?? st.confidence ?? null,
            trace: t ?? st.trace ?? null,
          };
        })
      );
      setShieldSafe(true);
      setIsRunning(false);
      onContextPackReady(
        evt.data.pack,
        evt.data.token_savings,
        null,
        finalTraces
      );
      onQueryComplete?.();
      return;
    }

    if (evt.event === "error") {
      const { category, rationale, stage, status, diagnostic } = evt.data;
      setIsRunning(false);

      if (
        status === "blocked" ||
        stage === "guardrails" ||
        category === "prompt_injection" ||
        category === "security_policy" ||
        category === "SECURITY_GUARDRAIL_TRIGGERED"
      ) {
        setGuardrailAlert({
          category: category || "guardrail_block",
          rationale:
            rationale || "Blocked by local ShieldGemma / security gate.",
        });
        setStages((prev) =>
          prev.map((st) =>
            st.id === 1
              ? {
                  ...st,
                  status: "failed",
                  detail: rationale,
                  elapsedMs: nowElapsed,
                  confidence: {
                    stage: 1,
                    stage_name: st.title,
                    confidence_score: 0,
                    confidence_band: "low",
                    signals: { security_gate: "blocked", category },
                    summary: "Blocked at Stage 1 security policy gate.",
                  },
                }
              : st
          )
        );
        onClearContextPack?.();
        onContextPackReady(null, null, null);
        return;
      }

      if (diagnostic || category === "insufficient_context") {
        const diag: InsufficientContextDiagnostic = diagnostic ?? {
          trace_id: "abstain_sse",
          domain_id: selectedDomain,
          reason: rationale,
          is_abstention: true,
          missing_symbols: [],
          partial_candidate_files: [],
          missing_items: [],
          failure_check: category,
          paid_tokens_spent: 0,
        };
        setAbstainedDiagnostic(diag);

        const traceMap = new Map<number, StageExecutionTrace>();
        for (const t of diag.stage_traces ?? []) {
          traceMap.set(t.stage, t);
        }
        const confMap = new Map<number, StageConfidence>();
        for (const c of diag.stage_confidences ?? []) {
          confMap.set(c.stage, c);
        }

        setStages((prev) =>
          prev.map((st) => {
            const t = traceMap.get(st.id);
            if (st.id < 4) {
              return {
                ...st,
                status: t?.status === "failed" ? "failed" : "completed",
                detail: t?.summary || st.detail,
                elapsedMs: t?.elapsed_ms ?? st.elapsedMs,
                confidence: confMap.get(st.id) ?? st.confidence ?? null,
                trace: t ?? st.trace ?? null,
              };
            }
            return {
              ...st,
              status: "failed",
              detail:
                t?.summary ||
                `Abstained ($0 frontier spend): ${diag.reason}`,
              elapsedMs: t?.elapsed_ms ?? nowElapsed,
              trace: t ?? st.trace ?? null,
              confidence: confMap.get(st.id) ??
                st.confidence ?? {
                  stage: 4,
                  stage_name: st.title,
                  confidence_score: 0,
                  confidence_band: "low",
                  signals: { paid_tokens_spent: diag.paid_tokens_spent },
                  summary: "Abstained at Pre-Flight Gate ($0 frontier spend).",
                },
            };
          })
        );
        onClearContextPack?.();
        onContextPackReady(null, null, diag, diag.stage_traces);
        onQueryComplete?.();
        return;
      }

      setApiError(rationale || "Execution failed.");
      setStages((prev) =>
        prev.map((st) =>
          st.status === "running" || st.id === 4
            ? {
                ...st,
                status: "failed",
                detail: rationale,
                elapsedMs: nowElapsed,
              }
            : st
        )
      );
    }
  };

  const handleRun = async (): Promise<void> => {
    const trimmedQuery = query.trim();
    if (!trimmedQuery || isRunning) return;

    if (cancelStreamRef.current) {
      cancelStreamRef.current();
      cancelStreamRef.current = null;
    }

    runStartMsRef.current = performance.now();
    setIsRunning(true);
    onQueryStart?.();
    const freshStages = buildInitialStages(pipelineStages);
    resetRunState(
      freshStages.map((st, idx) =>
        idx === 0
          ? {
              ...st,
              status: "running",
              detail:
                "Minting signed Bearer session and running ShieldGemma check...",
            }
          : st
      )
    );

    const requestPayload = {
      domain_id: selectedDomain,
      query: trimmedQuery,
      source_filter: sourceFilter,
      ...(speedTier !== "accurate" ? { speed_tier: speedTier } : {}),
      ...(activeSessionId ? { session_id: activeSessionId } : {}),
      ...(selectedBranchId ? { branch_id: selectedBranchId } : {}),
    };

    if (mode === "stream") {
      cancelStreamRef.current = streamScoutWorkflow({
        request: requestPayload,
        principal,
        onEvent: handleSSEEvent,
        onError: (err) => {
          cancelStreamRef.current = null;
          setIsRunning(false);
          const nowElapsed = getElapsedMs();
          if (nowElapsed !== null) setElapsedMs(nowElapsed);
          setApiError(err.message);
          setStages((prev) =>
            prev.map((st) =>
              st.status === "running" || st.id === 1
                ? {
                    ...st,
                    status: "failed",
                    detail: err.message,
                    elapsedMs: nowElapsed,
                  }
                : st
            )
          );
        },
        onComplete: () => {
          cancelStreamRef.current = null;
          setIsRunning(false);
          const nowElapsed = getElapsedMs();
          if (nowElapsed !== null) setElapsedMs(nowElapsed);
        },
      });
      return;
    }

    try {
      setStages((prev) =>
        prev.map((st) =>
          st.id <= 2
            ? {
                ...st,
                status: st.id === 2 ? "running" : "completed",
                detail:
                  st.id === 2
                    ? "Querying PostgreSQL 17 RLS + local Gemma 4 synchronously..."
                    : "Signed Bearer & ShieldGemma 2 passed.",
              }
            : st
        )
      );

      const res = await executeScoutQuery(requestPayload, principal);
      setIsRunning(false);
      const nowElapsed = getElapsedMs();
      if (nowElapsed !== null) setElapsedMs(nowElapsed);

      const finalTraces =
        res.stage_traces ??
        res.context_pack?.stage_traces ??
        res.diagnostic?.stage_traces ??
        [];

      if (res.passed && res.context_pack) {
        setStages((prev) =>
          prev.map((st) => ({
            ...st,
            status: "completed",
            detail:
              st.id === 4
                ? `Verified ${res.context_pack?.code_slices.length ?? 0} slice(s) & ${res.citations.length} citation(s) (${res.context_pack?.pack_token_count ?? 0} tokens).`
                : st.id === 3
                  ? `Synthesized locally (${res.token_savings.local_tokens_explored.toLocaleString()} tokens filtered).`
                  : "Completed.",
            elapsedMs: nowElapsed,
          }))
        );
        applyTracesAndConfidences(
          finalTraces,
          res.context_pack.stage_confidences
        );
        setShieldSafe(true);
        onContextPackReady(
          res.context_pack,
          res.token_savings,
          null,
          finalTraces
        );
        onQueryComplete?.();
        return;
      }

      if (res.diagnostic) {
        setAbstainedDiagnostic(res.diagnostic);
        setStages((prev) =>
          prev.map((st) =>
            st.id < 4
              ? { ...st, status: "completed", detail: "Completed." }
              : {
                  ...st,
                  status: "failed",
                  detail: `Abstained ($0 frontier spend): ${res.diagnostic?.reason ?? "Insufficient grounded evidence."}`,
                  elapsedMs: nowElapsed,
                }
          )
        );
        applyTracesAndConfidences(
          finalTraces,
          res.diagnostic.stage_confidences
        );
        onClearContextPack?.();
        onContextPackReady(
          null,
          res.token_savings,
          res.diagnostic,
          finalTraces
        );
        onQueryComplete?.();
        return;
      }

      setApiError("Query completed without context pack or diagnostic.");
    } catch (err: unknown) {
      setIsRunning(false);
      const nowElapsed = getElapsedMs();
      if (nowElapsed !== null) setElapsedMs(nowElapsed);
      if (
        err instanceof ApiClientError &&
        err.status === 403 &&
        /inject|guardrail|shield|block|policy/i.test(err.detail)
      ) {
        setGuardrailAlert({
          category: "prompt_injection",
          rationale: err.detail,
        });
        setStages((prev) =>
          prev.map((st) =>
            st.id === 1
              ? {
                  ...st,
                  status: "failed",
                  detail: err.detail,
                  elapsedMs: nowElapsed,
                }
              : st
          )
        );
        onClearContextPack?.();
        onContextPackReady(null, null, null);
        return;
      }

      const message =
        err instanceof Error ? err.message : "REST query request failed.";
      setApiError(message);
      setStages((prev) =>
        prev.map((st) =>
          st.status === "running" || st.id === 1
            ? {
                ...st,
                status: "failed",
                detail: message,
                elapsedMs: nowElapsed,
              }
            : st
        )
      );
    }
  };

  const handleSamplePillClick = (pill: DynamicSamplePill): void => {
    setQuery(pill.query);
    if (
      selectedDomain !== FEDERATED_ALL_DOMAIN_ID &&
      onSelectDomain &&
      pill.domainId !== selectedDomain
    ) {
      onSelectDomain(pill.domainId);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>): void => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      void handleRun();
    }
  };

  const missingItemLabels = abstainedDiagnostic
    ? abstainedDiagnostic.missing_items.map((item) =>
        typeof item === "string"
          ? item
          : `${item.identifier}${item.reason ? ` (${item.reason})` : ""}`
      )
    : [];

  const scopeButtonLabel =
    activeDomainLabel ??
    (selectedDomain === FEDERATED_ALL_DOMAIN_ID ? "All Sources" : selectedDomain);

  return (
    <section
      className={`console-calm ${hasResults ? "console-calm-results" : "console-calm-empty"}`}
      data-testid="scout-console"
    >
      {!hasResults && (
        <div className="console-empty-hero">
          <h1 className="console-empty-title">Ask your codebase and docs</h1>
          <p className="console-empty-subtitle">
            Local-first grounded answers backed by PostgreSQL 17 RLS, AST code
            slices, and verified citations.
          </p>
        </div>
      )}

      {(showInlineModeControls || sourceFilter !== "all") && (
        <div className="console-top-row">
          <div className="console-title-group">
            {showInlineModeControls && (
              <span
                className={`domain-context-pill ${
                  selectedDomain === "federated_all"
                    ? "domain-context-pill-federated"
                    : "domain-context-pill-pinned"
                }`}
                data-testid="console-domain-target-pill"
              >
                {selectedDomain === "federated_all"
                  ? "Auto-Route:"
                  : "Pinned Domain:"}{" "}
                <code>{selectedDomain}</code>
              </span>
            )}
            {sourceFilter !== "all" && (
              <span
                className="status-tag status-tag-info"
                data-testid="console-source-filter-pill"
              >
                {SOURCE_FILTER_LABELS[sourceFilter]}
              </span>
            )}
          </div>

          {showInlineModeControls && (
            <div
              className="mode-toggle-group"
              role="group"
              aria-label="Execution mode"
            >
              <button
                type="button"
                className={`mode-btn ${mode === "stream" ? "mode-btn-active" : ""}`}
                onClick={() => setMode("stream")}
                disabled={isRunning}
                data-testid="mode-stream-btn"
              >
                Live Stream (SSE)
              </button>
              <button
                type="button"
                className={`mode-btn ${mode === "rest" ? "mode-btn-active" : ""}`}
                onClick={() => setMode("rest")}
                disabled={isRunning}
                data-testid="mode-rest-btn"
              >
                Fast REST Sync
              </button>
              <button
                type="button"
                className={`mode-btn ${speedTier === "fast" ? "mode-btn-active" : ""}`}
                onClick={() =>
                  setSpeedTier(speedTier === "accurate" ? "fast" : "accurate")
                }
                disabled={isRunning}
                title="Toggle between accurate and fast local model tier"
                data-testid="speed-tier-btn"
              >
                {speedTier === "fast" ? "Tier: Fast (MoE)" : "Tier: Accurate"}
              </button>
            </div>
          )}
        </div>
      )}

      <div
        className={`composer-card ${hasResults ? "composer-card-compact" : ""}`}
      >
        <textarea
          id="scout-query-input"
          name="scout_query"
          aria-label="Ask your codebase and docs"
          className="composer-textarea"
          rows={hasResults ? 2 : 3}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about architecture, callers, RLS policies, or docs... (⌘+Enter)"
          data-testid="scout-query-input"
        />

        <div className="composer-footer-row">
          <div className="composer-controls-left">
            {domainSelectorSlot && onToggleScope && (
              <>
                <button
                  type="button"
                  className="composer-dropdown-btn"
                  onClick={onToggleScope}
                  aria-expanded={isScopeOpen}
                  data-testid="scope-dropdown-btn"
                >
                  <Layers size={13} aria-hidden="true" />
                  <span className="composer-dropdown-label">
                    Scope: {scopeButtonLabel}
                  </span>
                  <ChevronDown size={13} aria-hidden="true" />
                </button>
                {isScopeOpen && (
                  <div
                    className="scope-inline-popover"
                    role="dialog"
                    aria-modal="true"
                    aria-label="Select knowledge scope"
                    data-testid="scope-popover"
                  >
                    {domainSelectorSlot}
                  </div>
                )}
              </>
            )}

            {branches && branches.length > 0 && onSelectBranch && (
              <label className="sr-only-wrapper" aria-label="Branch or overlay">
                <span className="branch-inline-wrap">
                  <GitBranch size={13} className="icon-muted" aria-hidden="true" />
                  <select
                    id="composer-branch-select"
                    aria-label="Branch or MR overlay"
                    className="composer-branch-select"
                    value={selectedBranchId ?? branches[0].branch_id}
                    onChange={(e) => onSelectBranch(e.target.value)}
                    data-testid="composer-branch-select"
                  >
                    {branches.map((opt) => (
                      <option key={opt.branch_id} value={opt.branch_id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </span>
              </label>
            )}
          </div>

          <div className="action-buttons">
            {isRunning && (
              <button
                type="button"
                className="btn-secondary"
                onClick={handleCancel}
                data-testid="cancel-stream-btn"
              >
                <XCircle size={15} aria-hidden="true" /> Stop
              </button>
            )}
            <button
              type="button"
              className="btn-primary"
              onClick={() => void handleRun()}
              disabled={isRunning || !query.trim()}
              data-testid="run-scout-btn"
            >
              {isRunning ? (
                <>
                  <Loader2 size={15} className="spin" aria-hidden="true" />{" "}
                  Searching...
                </>
              ) : (
                <>
                  <Search size={15} aria-hidden="true" /> Search
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {!hasResults && samplePills.length > 0 && (
        <div
          className="starter-questions-list"
          aria-label="Starter questions"
          data-testid="dynamic-sample-queries"
        >
          {samplePills.map((pill) => (
            <button
              key={pill.id}
              type="button"
              className="starter-question-btn"
              onClick={() => handleSamplePillClick(pill)}
              disabled={isRunning}
              title={pill.query}
              data-testid={`quick-pick-${pill.id}`}
            >
              <span className="starter-question-text">{pill.query}</span>
              <span className="starter-question-meta">{pill.domainTag}</span>
            </button>
          ))}
        </div>
      )}

      {showPipelineToggle && shieldSafe && !guardrailAlert && (
        <div
          className="status-banner status-banner-safe"
          data-testid="shield-gemma-safe-badge"
        >
          <ShieldCheck size={15} aria-hidden="true" />
          <span>Security &amp; RBAC gate passed — zero external egress</span>
        </div>
      )}

      {guardrailAlert && (
        <div
          className="alert-banner alert-banner-danger"
          data-testid="guardrail-alert-banner"
          role="alert"
        >
          <div className="alert-banner-header">
            <ShieldAlert size={18} />
            <strong data-testid="shield-gemma-alert-badge">
              Blocked by ShieldGemma 2 Security Gate ({guardrailAlert.category})
            </strong>
          </div>
          <p className="alert-banner-body">{guardrailAlert.rationale}</p>
        </div>
      )}

      {apiError && (
        <div
          className="alert-banner alert-banner-danger"
          data-testid="api-error-banner"
          role="alert"
        >
          <div className="alert-banner-header">
            <AlertTriangle size={18} />
            <strong>Request Failed (Fail-Closed)</strong>
          </div>
          <p className="alert-banner-body">{apiError}</p>
        </div>
      )}

      {streamedPreview && isRunning && (
        <div
          className="alert-banner alert-banner-info"
          data-testid="live-token-delta-preview"
        >
          <div className="alert-banner-header">
            <Loader2 size={15} className="spin" />
            <strong>Live Synthesis Stream ($0 Local MLX)</strong>
          </div>
          <pre className="alert-banner-body" style={{ whiteSpace: "pre-wrap" }}>
            {streamedPreview.slice(-1200)}
          </pre>
        </div>
      )}

      {bounceBack && (
        <div
          className="alert-banner alert-banner-warning"
          data-testid="bounce-back-badge"
        >
          <div className="alert-banner-header">
            <RefreshCw size={16} />
            <strong>
              $0 Self-Correction Retry
              {typeof bounceBack.bounce_count === "number"
                ? ` #${bounceBack.bounce_count}`
                : ""}
            </strong>
            <span className="status-tag status-tag-warn tabular-num">
              ${bounceBack.cost_usd.toFixed(2)} Frontier Cost
            </span>
          </div>
          <p className="alert-banner-body">{bounceBack.feedback}</p>
          {bounceBack.remediation_action && (
            <p className="alert-banner-meta">
              Action: <code>{bounceBack.remediation_action}</code>
            </p>
          )}
        </div>
      )}

      {abstainedDiagnostic && (
        <div
          className="alert-banner alert-banner-info"
          data-testid="insufficient-context-banner"
        >
          <div className="alert-banner-header">
            <ShieldCheck size={17} className="icon-emerald" />
            <strong>
              $0.00 Paid-Model Protection — Honest Abstention (
              {abstainedDiagnostic.paid_tokens_spent} Paid Tokens Spent)
            </strong>
          </div>
          <p className="alert-banner-body">{abstainedDiagnostic.reason}</p>
          <div className="diagnostic-details">
            {abstainedDiagnostic.failure_check && (
              <span>
                Gate check: <code>{abstainedDiagnostic.failure_check}</code>
              </span>
            )}
            {abstainedDiagnostic.missing_symbols.length > 0 && (
              <div>
                Missing symbols:{" "}
                <code>{abstainedDiagnostic.missing_symbols.join(", ")}</code>
              </div>
            )}
            {missingItemLabels.length > 0 && (
              <div>
                Gaps: <code>{missingItemLabels.join("; ")}</code>
              </div>
            )}
          </div>
        </div>
      )}

      {showPipelineToggle && (
        <div className="pipeline-section">
          <button
            type="button"
            className="timeline-header-btn"
            onClick={toggleTimeline}
            data-testid="toggle-timeline-btn"
            aria-expanded={timelineExpanded}
          >
            <span className="timeline-title-wrap">
              {timelineExpanded ? (
                <ChevronDown size={15} aria-hidden="true" />
              ) : (
                <ChevronRight size={15} aria-hidden="true" />
              )}
              <span>Inspect pipeline</span>
            </span>
            <span className="timeline-status-summary tabular-num">
              {stages.filter((s) => s.status === "completed").length}/4 completed
              {elapsedMs !== null && (
                <span data-testid="timeline-elapsed-ms"> ({elapsedMs}ms)</span>
              )}
            </span>
          </button>

          {timelineExpanded && (
            <PipelineStagesGrid
              stages={stages}
              expandedStageId={expandedStageId}
              onToggleStage={setExpandedStageId}
            />
          )}
        </div>
      )}
    </section>
  );
};
