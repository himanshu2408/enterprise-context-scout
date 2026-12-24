import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Code,
  Cpu,
  Database,
  KeyRound,
  Layers,
  Map as MapIcon,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  RefreshCw,
  Shield,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Ticket,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import {
  ApiClientError,
  exchangeAuthSession,
  FEDERATED_ALL_DOMAIN_ID,
  fetchCurrentPrincipal,
  fetchDomains,
  fetchHealth,
  fetchROIMetrics,
  fetchWorkspaceConfig,
  mapDomainDetailToInfo,
  setRuntimeAuthMode,
} from "./api/client";
import { ArchitectureMapViewer } from "./components/ArchitectureMapViewer";
import { CitationInspector } from "./components/CitationInspector";
import {
  DomainSelector,
  matchesDomainSourceFilter,
} from "./components/DomainSelector";
import { FrontierHandoffModal } from "./components/FrontierHandoffModal";
import { PipelineStagesGrid } from "./components/PipelineStagesGrid";
import { ProductTruthView } from "./components/ProductTruthView";
import { ROLE_DEFAULT_SCOPES, RoleSwitcher } from "./components/RoleSwitcher";
import { PipelineSummaryMeta, ScoutConsole } from "./components/ScoutConsole";
import { SpecializationAdminView } from "./components/SpecializationAdminView";
import { TokenSavingsMeter } from "./components/TokenSavingsMeter";
import {
  BranchOverlayOption,
  ContextPack,
  DomainInfo,
  HealthResponse,
  InsufficientContextDiagnostic,
  PrincipalContext,
  ROIMetricsResponse,
  ScoutSessionSummary,
  ScoutTokenSavingsBreakdown,
  SourceFilterType,
  WorkspaceConfigResponse,
} from "./types/contracts";
import {
  applyTheme,
  persistTheme,
  resolveInitialTheme,
  ThemeMode,
} from "./utils/theme";

type WorkbenchView =
  | "workbench"
  | "product_truth"
  | "architecture_map"
  | "specialization_admin";

interface SessionSnapshot {
  query: string;
  contextPack: ContextPack | null;
  tokenSavings: ScoutTokenSavingsBreakdown | null;
  abstainedDiagnostic: InsufficientContextDiagnostic | null;
}

const SOURCE_FILTERS: Array<{
  id: SourceFilterType;
  label: string;
  testId: string;
}> = [
  { id: "all", label: "All Sources", testId: "source-filter-all" },
  { id: "code", label: "Code", testId: "source-filter-code" },
  { id: "wiki", label: "Docs", testId: "source-filter-wiki" },
  { id: "jira", label: "Issues", testId: "source-filter-jira" },
];

const WORKBENCH_TABS: Array<{
  id: WorkbenchView;
  label: string;
  testId: string;
}> = [
  {
    id: "workbench",
    label: "Workbench",
    testId: "view-tab-workbench",
  },
  {
    id: "product_truth",
    label: "Product Truth",
    testId: "view-tab-product-truth",
  },
  {
    id: "architecture_map",
    label: "Architecture Map",
    testId: "view-tab-architecture-map",
  },
  {
    id: "specialization_admin",
    label: "Admin",
    testId: "view-tab-specialization-admin",
  },
];

const DEFAULT_BRANCHES: BranchOverlayOption[] = [
  {
    branch_id: "main",
    label: "HEAD (main)",
    kind: "head",
    commit_sha: "HEAD",
  },
  {
    branch_id: "mr-overlay-active",
    label: "MR Overlay (CoW)",
    kind: "mr_overlay",
    commit_sha: "overlay",
    mr_iid: "MR-active",
  },
];

let sessionSeq = 0;
function createSessionId(): string {
  sessionSeq += 1;
  return `sess-${Date.now().toString(36)}-${sessionSeq}`;
}

function principalsEqual(a: PrincipalContext, b: PrincipalContext): boolean {
  if (
    a.user_id !== b.user_id ||
    a.role !== b.role ||
    a.max_session_paid_tokens !== b.max_session_paid_tokens ||
    a.allowed_scopes.length !== b.allowed_scopes.length
  ) {
    return false;
  }
  return a.allowed_scopes.every((s, idx) => s === b.allowed_scopes[idx]);
}

function formatCompactPgVersion(raw: string | null | undefined): string {
  if (!raw) return "PG17 RLS";
  const match = raw.match(/\b(\d{2})/);
  return match ? `PG${match[1]} RLS` : "PG17 RLS";
}

export function App(): React.ReactElement {
  const [theme, setTheme] = useState<ThemeMode>(() => resolveInitialTheme());
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);
  const [statusPopoverOpen, setStatusPopoverOpen] = useState<boolean>(false);
  const [optionsPopoverOpen, setOptionsPopoverOpen] = useState<boolean>(false);
  const [scopePopoverOpen, setScopePopoverOpen] = useState<boolean>(false);

  const [queryMode, setQueryMode] = useState<"stream" | "rest">("stream");
  const [speedTier, setSpeedTier] = useState<"accurate" | "fast">("accurate");
  const [timelineExpanded, setTimelineExpanded] = useState<boolean>(false);
  const [expandedStageId, setExpandedStageId] = useState<number | null>(null);
  const [pipelineMeta, setPipelineMeta] = useState<PipelineSummaryMeta>({
    completedCount: 0,
    totalCount: 4,
    elapsedMs: null,
    shieldSafe: false,
    guardrailBlocked: false,
    isRunning: false,
    stages: [],
  });

  const [principal, setPrincipal] = useState<PrincipalContext>({
    user_id: "demo_engineer",
    role: "engineer",
    allowed_scopes: [...ROLE_DEFAULT_SCOPES.engineer],
    max_session_paid_tokens: 64000,
  });
  const [isProductionMode, setIsProductionMode] = useState<boolean>(false);
  const [activeView, setActiveView] = useState<WorkbenchView>("workbench");

  const [selectedDomain, setSelectedDomain] = useState<string>(
    FEDERATED_ALL_DOMAIN_ID
  );
  const [sourceFilter, setSourceFilter] = useState<SourceFilterType>("all");
  const [scopeResetVersion, setScopeResetVersion] = useState<number>(0);
  const [sessionResetVersion, setSessionResetVersion] = useState<number>(0);
  const [restoreQuery, setRestoreQuery] = useState<string | null>(null);
  const currentQueryRef = useRef<string>("");

  const [initialSessionId] = useState<string>(() => createSessionId());
  const [sessions, setSessions] = useState<ScoutSessionSummary[]>(() => [
    {
      session_id: initialSessionId,
      title: "Current Session",
      domain_id: FEDERATED_ALL_DOMAIN_ID,
      turn_count: 0,
      compacted_tokens: 0,
      updated_at: new Date().toISOString(),
      has_commit_drift: false,
    },
  ]);
  const [activeSessionId, setActiveSessionId] =
    useState<string>(initialSessionId);
  const sessionSnapshotsRef = useRef<Record<string, SessionSnapshot>>({});
  const [selectedBranchId, setSelectedBranchId] = useState<string>("main");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [workspaceConfig, setWorkspaceConfig] =
    useState<WorkspaceConfigResponse | null>(null);
  const [domains, setDomains] = useState<DomainInfo[]>([]);
  const [domainsLoading, setDomainsLoading] = useState<boolean>(true);
  const [domainsError, setDomainsError] = useState<string | null>(null);
  const [configAttempt, setConfigAttempt] = useState<number>(0);

  const [roiMetrics, setRoiMetrics] = useState<ROIMetricsResponse | null>(null);
  const [roiLoading, setRoiLoading] = useState<boolean>(true);
  const [roiError, setRoiError] = useState<string | null>(null);

  const [authStatus, setAuthStatus] = useState<
    "authenticating" | "ready" | "error"
  >("authenticating");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authAttempt, setAuthAttempt] = useState<number>(0);

  const [contextPack, setContextPack] = useState<ContextPack | null>(null);
  const [tokenSavings, setTokenSavings] =
    useState<ScoutTokenSavingsBreakdown | null>(null);
  const [abstainedDiagnostic, setAbstainedDiagnostic] =
    useState<InsufficientContextDiagnostic | null>(null);
  const [diffModalOpen, setDiffModalOpen] = useState<boolean>(false);

  const initialScopesHydratedRef = useRef<boolean>(false);
  const inFlightHealthRef = useRef<Promise<HealthResponse | null> | null>(null);
  const resolvedHealthRef = useRef<HealthResponse | null>(null);
  const hydratedProductionKeyRef = useRef<string | null>(null);

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  useEffect(() => {
    const anyPopover =
      statusPopoverOpen || optionsPopoverOpen || scopePopoverOpen;
    if (!anyPopover) return;
    const onKeyDown = (e: KeyboardEvent): void => {
      if (e.key === "Escape") {
        setStatusPopoverOpen(false);
        setOptionsPopoverOpen(false);
        setScopePopoverOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [statusPopoverOpen, optionsPopoverOpen, scopePopoverOpen]);

  const handleToggleTheme = (): void => {
    setTheme((prev) => {
      const next: ThemeMode = prev === "light" ? "dark" : "light";
      persistTheme(next);
      return next;
    });
  };

  const saveCurrentSessionSnapshot = useCallback((): void => {
    sessionSnapshotsRef.current[activeSessionId] = {
      query: currentQueryRef.current,
      contextPack,
      tokenSavings,
      abstainedDiagnostic,
    };
  }, [activeSessionId, contextPack, tokenSavings, abstainedDiagnostic]);

  const handleConsoleQueryChange = useCallback((q: string): void => {
    currentQueryRef.current = q;
  }, []);

  const loadHealth = useCallback(async (): Promise<HealthResponse | null> => {
    if (inFlightHealthRef.current) {
      return inFlightHealthRef.current;
    }
    setHealthError(null);
    const pending = (async (): Promise<HealthResponse | null> => {
      try {
        const h = await fetchHealth();
        resolvedHealthRef.current = h;
        setHealth(h);
        if (h.hardware_profile?.runtime_mode === "production") {
          setRuntimeAuthMode("production");
          setIsProductionMode(true);
        }
        return h;
      } catch (err: unknown) {
        resolvedHealthRef.current = null;
        setHealth(null);
        setHealthError(
          err instanceof Error ? err.message : "Health endpoint unavailable"
        );
        return null;
      } finally {
        inFlightHealthRef.current = null;
      }
    })();
    inFlightHealthRef.current = pending;
    return pending;
  }, []);

  const loadRoi = useCallback(
    async (activePrincipal?: PrincipalContext): Promise<void> => {
      setRoiLoading(true);
      setRoiError(null);
      try {
        const data = await fetchROIMetrics(activePrincipal);
        setRoiMetrics(data);
      } catch (err: unknown) {
        setRoiError(
          err instanceof Error ? err.message : "Failed to load ROI metrics"
        );
      } finally {
        setRoiLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    if (authStatus === "ready") {
      void loadRoi(isProductionMode ? undefined : principal);
    } else if (authStatus === "error") {
      void loadRoi();
    }
  }, [authStatus, isProductionMode, principal, loadRoi]);

  useEffect(() => {
    const prodKey = `${authAttempt}:${configAttempt}:${principal.user_id}:${principal.role}:${principal.allowed_scopes.join(",")}`;
    if (isProductionMode && hydratedProductionKeyRef.current === prodKey) {
      return;
    }
    let cancelled = false;
    setAuthStatus("authenticating");
    setAuthError(null);
    setDomainsLoading(true);
    setDomainsError(null);

    const hydrateProductionIdentity = async (): Promise<void> => {
      setRuntimeAuthMode("production");
      try {
        const me = await fetchCurrentPrincipal();
        if (cancelled) return;
        let domainList: DomainInfo[] = [];
        let domErrMsg: string | null = null;
        try {
          domainList = await fetchDomains(me);
        } catch (domErr: unknown) {
          domErrMsg =
            domErr instanceof Error
              ? domErr.message
              : "Domains endpoint unavailable";
        }
        if (cancelled) return;
        hydratedProductionKeyRef.current = `${authAttempt}:${configAttempt}:${me.user_id}:${me.role}:${me.allowed_scopes.join(",")}`;
        setIsProductionMode(true);
        setPrincipal((prev) => (principalsEqual(prev, me) ? prev : me));
        setDomains(domainList);
        setDomainsError(domErrMsg);
        setAuthStatus("ready");
      } catch (meErr: unknown) {
        if (cancelled) return;
        hydratedProductionKeyRef.current = prodKey;
        setIsProductionMode(true);
        setAuthStatus("error");
        setAuthError(
          meErr instanceof Error
            ? meErr.message
            : "Production OIDC / IAP identity verification failed."
        );
        setDomains([]);
        setDomainsError("Authentication required to load workspace domains.");
      } finally {
        if (!cancelled) {
          setDomainsLoading(false);
        }
      }
    };

    const runAuthBootstrap = async (): Promise<void> => {
      const currentHealth =
        resolvedHealthRef.current ?? (await loadHealth());
      if (cancelled) return;

      if (
        isProductionMode ||
        currentHealth?.hardware_profile?.runtime_mode === "production"
      ) {
        await hydrateProductionIdentity();
        return;
      }

      try {
        const session = await exchangeAuthSession(principal);
        if (cancelled) return;

        let activePrincipal = session.principal ?? principal;
        try {
          const verifiedMe = await fetchCurrentPrincipal(principal);
          if (cancelled) return;
          activePrincipal = verifiedMe;
        } catch (meErr: unknown) {
          if (!(meErr instanceof ApiClientError && meErr.status === 404)) {
            // Keep session.principal when /auth/me is unavailable in legacy mocks
          }
        }

        setAuthStatus("ready");
        try {
          const cfg = await fetchWorkspaceConfig(activePrincipal);
          if (cancelled) return;
          setWorkspaceConfig(cfg);
          if (cfg.runtime_mode === "production") {
            setRuntimeAuthMode("production");
            setIsProductionMode(true);
          }
          setDomains(cfg.domains.map(mapDomainDetailToInfo));
          setDomainsError(null);
          if (!initialScopesHydratedRef.current) {
            initialScopesHydratedRef.current = true;
            const matchedPreset = cfg.role_presets.find(
              (r) => r.role === activePrincipal.role
            );
            if (matchedPreset && matchedPreset.default_scopes.length > 0) {
              const sameLength =
                matchedPreset.default_scopes.length ===
                activePrincipal.allowed_scopes.length;
              const sameSet =
                sameLength &&
                matchedPreset.default_scopes.every((s) =>
                  activePrincipal.allowed_scopes.includes(s)
                );
              if (!sameSet) {
                setPrincipal((prev) => ({
                  ...prev,
                  allowed_scopes: [...matchedPreset.default_scopes],
                }));
              }
            }
          }
        } catch (cfgErr: unknown) {
          if (cancelled) return;
          setWorkspaceConfig(null);
          setDomains([]);
          setDomainsError(
            cfgErr instanceof Error
              ? cfgErr.message
              : "Workspace config unavailable"
          );
        } finally {
          if (!cancelled) {
            setDomainsLoading(false);
          }
        }
      } catch (err: unknown) {
        if (cancelled) return;
        if (err instanceof ApiClientError && err.status === 403) {
          await hydrateProductionIdentity();
          return;
        }
        setAuthStatus("error");
        setAuthError(
          err instanceof Error
            ? err.message
            : "Signed Bearer authentication failed."
        );
        setDomains([]);
        setDomainsError("Authentication required to load workspace domains.");
        setDomainsLoading(false);
      }
    };

    void runAuthBootstrap();

    return () => {
      cancelled = true;
    };
  }, [principal, authAttempt, configAttempt, isProductionMode, loadHealth]);

  const handleChangePrincipal = (next: PrincipalContext): void => {
    initialScopesHydratedRef.current = true;
    if (next.role !== "engineer") {
      setDiffModalOpen(false);
    }
    const scopesShrank = principal.allowed_scopes.some(
      (s) => !next.allowed_scopes.includes(s)
    );
    if (scopesShrank) {
      // Wipe ALL cached session snapshots too so old privileged packs can never be restored
      sessionSnapshotsRef.current = {};
      setContextPack(null);
      setTokenSavings(null);
      setAbstainedDiagnostic(null);
      setTimelineExpanded(false);
      setExpandedStageId(null);
      setScopeResetVersion((v) => v + 1);
    }
    setPrincipal(next);
  };

  const handleContextPackReady = (
    pack: ContextPack | null,
    savings: ScoutTokenSavingsBreakdown | null,
    diagnostic?: InsufficientContextDiagnostic | null
  ): void => {
    setContextPack(pack);
    setTokenSavings(savings);
    setAbstainedDiagnostic(diagnostic ?? null);

    const targetSessionId = pack?.session_id ?? activeSessionId;
    sessionSnapshotsRef.current[targetSessionId] = {
      query: currentQueryRef.current,
      contextPack: pack,
      tokenSavings: savings,
      abstainedDiagnostic: diagnostic ?? null,
    };

    if (pack) {
      const driftWarnings = pack.commit_drift_warnings ?? [];
      setSessions((prev) => {
        const idx = prev.findIndex((s) => s.session_id === targetSessionId);
        const nextTitle =
          pack.user_task.length > 44
            ? `${pack.user_task.slice(0, 41)}...`
            : pack.user_task;
        if (idx === -1) {
          return [
            {
              session_id: targetSessionId,
              title: nextTitle || "Scout Session",
              domain_id: pack.domain_id,
              turn_count: 1,
              compacted_tokens: pack.pack_token_count,
              updated_at: new Date().toISOString(),
              has_commit_drift: driftWarnings.length > 0,
              commit_drift_details: driftWarnings,
            },
            ...prev,
          ];
        }
        return prev.map((s) =>
          s.session_id === targetSessionId
            ? {
                ...s,
                title: s.turn_count === 0 && nextTitle ? nextTitle : s.title,
                domain_id: pack.domain_id,
                turn_count: s.turn_count + 1,
                compacted_tokens: s.compacted_tokens + pack.pack_token_count,
                updated_at: new Date().toISOString(),
                has_commit_drift:
                  s.has_commit_drift || driftWarnings.length > 0,
                commit_drift_details:
                  driftWarnings.length > 0
                    ? driftWarnings
                    : s.commit_drift_details,
              }
            : s
        );
      });
      if (pack.session_id) {
        setActiveSessionId(pack.session_id);
      }
    }
  };

  // Preserve timelineExpanded across searches so users watching the pipeline don't lose it
  const handleClearContextPack = useCallback((): void => {
    setContextPack(null);
    setTokenSavings(null);
    setAbstainedDiagnostic(null);
  }, []);

  const handleQueryComplete = (): void => {
    void loadRoi(isProductionMode ? undefined : principal);
  };

  const handleNewSession = (): void => {
    saveCurrentSessionSnapshot();
    const newId = createSessionId();
    setSessions((prev) => [
      {
        session_id: newId,
        title: `Session ${prev.length + 1}`,
        domain_id: selectedDomain,
        turn_count: 0,
        compacted_tokens: 0,
        updated_at: new Date().toISOString(),
        has_commit_drift: false,
      },
      ...prev,
    ]);
    setActiveSessionId(newId);
    setRestoreQuery("");
    currentQueryRef.current = "";
    setContextPack(null);
    setTokenSavings(null);
    setAbstainedDiagnostic(null);
    setTimelineExpanded(false);
    setExpandedStageId(null);
    setSessionResetVersion((v) => v + 1);
    setActiveView("workbench");
  };

  const handleSelectSession = (sessionId: string): void => {
    if (sessionId === activeSessionId) {
      setActiveView("workbench");
      return;
    }
    saveCurrentSessionSnapshot();
    const snap = sessionSnapshotsRef.current[sessionId];
    setActiveSessionId(sessionId);
    setRestoreQuery(snap?.query ?? "");
    currentQueryRef.current = snap?.query ?? "";
    setContextPack(snap?.contextPack ?? null);
    setTokenSavings(snap?.tokenSavings ?? null);
    setAbstainedDiagnostic(snap?.abstainedDiagnostic ?? null);
    setExpandedStageId(null);
    setSessionResetVersion((v) => v + 1);
    setActiveView("workbench");
  };

  const handleDeleteSession = (sessionId: string): void => {
    delete sessionSnapshotsRef.current[sessionId];
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.session_id !== sessionId);
      if (sessionId === activeSessionId) {
        if (remaining.length === 0) {
          const freshId = createSessionId();
          setActiveSessionId(freshId);
          setRestoreQuery("");
          currentQueryRef.current = "";
          setContextPack(null);
          setTokenSavings(null);
          setAbstainedDiagnostic(null);
          setTimelineExpanded(false);
          setExpandedStageId(null);
          setSessionResetVersion((v) => v + 1);
          return [
            {
              session_id: freshId,
              title: "Current Session",
              domain_id: selectedDomain,
              turn_count: 0,
              compacted_tokens: 0,
              updated_at: new Date().toISOString(),
              has_commit_drift: false,
            },
          ];
        }
        const next = remaining[0];
        const snap = sessionSnapshotsRef.current[next.session_id];
        setActiveSessionId(next.session_id);
        setRestoreQuery(snap?.query ?? "");
        currentQueryRef.current = snap?.query ?? "";
        setContextPack(snap?.contextPack ?? null);
        setTokenSavings(snap?.tokenSavings ?? null);
        setAbstainedDiagnostic(snap?.abstainedDiagnostic ?? null);
        setExpandedStageId(null);
        setSessionResetVersion((v) => v + 1);
      }
      return remaining;
    });
  };

  const handleSelectDomain = useCallback(
    (nextDomain: string): void => {
      setSelectedDomain(nextDomain);
      setScopePopoverOpen(false);
      if (nextDomain !== selectedDomain) {
        saveCurrentSessionSnapshot();
        const freshId = createSessionId();
        setSessions((prev) => [
          {
            session_id: freshId,
            title:
              nextDomain === FEDERATED_ALL_DOMAIN_ID
                ? "Federated Session"
                : `${nextDomain} Session`,
            domain_id: nextDomain,
            turn_count: 0,
            compacted_tokens: 0,
            updated_at: new Date().toISOString(),
            has_commit_drift: false,
          },
          ...prev,
        ]);
        setActiveSessionId(freshId);
      }
    },
    [selectedDomain, saveCurrentSessionSnapshot]
  );

  const handleSelectSourceFilter = (nextFilter: SourceFilterType): void => {
    setSourceFilter(nextFilter);
    if (nextFilter === "all" || selectedDomain === FEDERATED_ALL_DOMAIN_ID) {
      return;
    }
    const current = domains.find((d) => d.domain_id === selectedDomain);
    if (current && matchesDomainSourceFilter(current, nextFilter)) {
      return;
    }
    const firstMatch = domains.find((d) =>
      matchesDomainSourceFilter(d, nextFilter)
    );
    setSelectedDomain(
      firstMatch ? firstMatch.domain_id : FEDERATED_ALL_DOMAIN_ID
    );
  };

  const availableDomainScopes = useMemo(() => {
    const scopes = new Set<string>();
    for (const d of domains) {
      for (const sc of d.default_scopes) {
        if (sc) scopes.add(sc);
      }
    }
    return Array.from(scopes);
  }, [domains]);

  const activeDomainLabel = useMemo(() => {
    if (selectedDomain === FEDERATED_ALL_DOMAIN_ID) {
      return "All Sources";
    }
    return (
      domains.find((d) => d.domain_id === selectedDomain)?.display_name ??
      selectedDomain
    );
  }, [domains, selectedDomain]);

  const hw = health?.hardware_profile ?? workspaceConfig?.hardware_profile;
  const adapterEntries = Object.values(health?.adapter_pool_status ?? {});
  const verifiedAdapterCount = adapterEntries.filter((a) => a.is_valid).length;
  const dbConnected =
    health?.database_connected ?? workspaceConfig?.database_connected ?? false;
  const dbStatus =
    health?.database_status ?? workspaceConfig?.database_status ?? "";
  const pgVersionLabel = hw?.postgres_version
    ? `PG ${hw.postgres_version} RLS`
    : "PG17 RLS Connected";
  const runtimeMode = hw?.runtime_mode ?? workspaceConfig?.runtime_mode;

  const statusDotClass =
    authStatus === "error" || (health && !dbConnected) || healthError
      ? "status-dot-error"
      : dbConnected && authStatus === "ready"
        ? "status-dot-ok"
        : "status-dot-warn";

  const statusSummaryText =
    authStatus === "error"
      ? isProductionMode
        ? "OIDC Auth Error"
        : "Auth Error"
      : healthError
        ? "Backend Offline"
        : dbConnected
          ? `Connected · ${formatCompactPgVersion(hw?.postgres_version)}`
          : health || workspaceConfig
            ? "DB Disconnected"
            : "Connecting...";

  const hasResults = Boolean(contextPack || abstainedDiagnostic);
  const totalSourcesCount = contextPack
    ? contextPack.code_slices.length +
      contextPack.supporting_doc_citations.length
    : 0;
  const elapsedLabel =
    pipelineMeta.elapsedMs !== null
      ? `${(pipelineMeta.elapsedMs / 1000).toFixed(1)}s`
      : null;

  // Co-located accordion: toggle button and expanded 4-stage grid live in one card directly below Answer
  const verificationBarSlot = contextPack ? (
    <div
      className="pipeline-accordion-card"
      data-testid="pipeline-accordion-card"
    >
      <div
        className="verification-summary-bar"
        data-testid="verification-summary-bar"
      >
        <div className="verification-summary-left">
          <span
            className="status-tag status-tag-ok"
            data-testid="shield-gemma-safe-badge"
          >
            <ShieldCheck size={12} aria-hidden="true" />
            {contextPack.preflight_report.passed ? "Verified" : "Review"}
          </span>
          <span className="tabular-num">
            {totalSourcesCount} {totalSourcesCount === 1 ? "source" : "sources"}
            {elapsedLabel ? ` · ${elapsedLabel}` : ""}
          </span>
        </div>

        <button
          type="button"
          className="verification-summary-toggle"
          onClick={() => setTimelineExpanded((v) => !v)}
          aria-expanded={timelineExpanded}
          data-testid="toggle-timeline-btn"
        >
          <span>Inspect pipeline</span>
          {timelineExpanded ? (
            <ChevronDown size={14} aria-hidden="true" />
          ) : (
            <ChevronRight size={14} aria-hidden="true" />
          )}
        </button>
      </div>

      {timelineExpanded && (
        <div
          className="pipeline-accordion-body"
          data-testid="pipeline-accordion-body"
        >
          <PipelineStagesGrid
            stages={pipelineMeta.stages}
            expandedStageId={expandedStageId}
            onToggleStage={setExpandedStageId}
          />
        </div>
      )}
    </div>
  ) : null;

  const domainSelectorNode = (
    <DomainSelector
      domains={domains}
      selectedDomain={selectedDomain}
      onSelectDomain={handleSelectDomain}
      federatedOption={workspaceConfig?.federated_option}
      sourceFilter={sourceFilter}
      loading={domainsLoading}
      error={domainsError}
      onRetry={() => {
        void loadHealth();
        setConfigAttempt((n) => n + 1);
      }}
    />
  );

  const anyPopoverOpen =
    statusPopoverOpen || optionsPopoverOpen || scopePopoverOpen;

  return (
    <div className="workbench-shell">
      {sidebarOpen && (
        <aside
          className="workbench-sidebar"
          aria-label="Workspace navigation"
          data-testid="workbench-sidebar"
        >
          <div className="sidebar-brand-row">
            <div className="sidebar-brand-id">
              <div className="sidebar-brand-mark" aria-hidden="true">
                <Shield size={15} />
              </div>
              <span className="sidebar-brand-name">
                Enterprise Context Scout
              </span>
            </div>
            <button
              type="button"
              className="sidebar-icon-btn"
              onClick={() => setSidebarOpen(false)}
              aria-label="Collapse sidebar"
              data-testid="collapse-sidebar-btn"
            >
              <PanelLeftClose size={15} aria-hidden="true" />
            </button>
          </div>

          <button
            type="button"
            className="sidebar-new-query-btn"
            onClick={handleNewSession}
            data-testid="new-session-btn"
          >
            <Plus size={14} aria-hidden="true" />
            <span>New Query</span>
          </button>

          <nav
            className="sidebar-section"
            role="tablist"
            aria-label="Workbench views"
            data-testid="workbench-view-switcher"
          >
            <span className="sidebar-section-label">Views</span>
            {WORKBENCH_TABS.map((tab) => {
              const active = activeView === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  id={`tab-${tab.id}`}
                  aria-selected={active}
                  aria-controls={`tabpanel-${tab.id}`}
                  className={`sidebar-nav-btn ${
                    active ? "sidebar-nav-btn-active" : ""
                  }`}
                  onClick={() => setActiveView(tab.id)}
                  data-testid={tab.testId}
                >
                  {tab.id === "workbench" && (
                    <Code
                      size={14}
                      className="sidebar-nav-icon"
                      aria-hidden="true"
                    />
                  )}
                  {tab.id === "product_truth" && (
                    <ShieldCheck
                      size={14}
                      className="sidebar-nav-icon"
                      aria-hidden="true"
                    />
                  )}
                  {tab.id === "architecture_map" && (
                    <MapIcon
                      size={14}
                      className="sidebar-nav-icon"
                      aria-hidden="true"
                    />
                  )}
                  {tab.id === "specialization_admin" && (
                    <Wrench
                      size={14}
                      className="sidebar-nav-icon"
                      aria-hidden="true"
                    />
                  )}
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>

          <div
            className="sidebar-section"
            role="group"
            aria-label="Source filter"
            data-testid="source-filter-bar"
          >
            <span className="sidebar-section-label">Sources</span>
            <div className="sidebar-source-list">
              {SOURCE_FILTERS.map((f) => {
                const active = sourceFilter === f.id;
                return (
                  <button
                    key={f.id}
                    type="button"
                    className={`sidebar-source-btn ${
                      active ? "sidebar-source-btn-active" : ""
                    }`}
                    onClick={() => handleSelectSourceFilter(f.id)}
                    aria-pressed={active}
                    data-testid={f.testId}
                  >
                    {f.id === "all" && <Layers size={13} aria-hidden="true" />}
                    {f.id === "code" && <Code size={13} aria-hidden="true" />}
                    {f.id === "wiki" && <BookOpen size={13} aria-hidden="true" />}
                    {f.id === "jira" && <Ticket size={13} aria-hidden="true" />}
                    <span>{f.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="sidebar-section">
            <span className="sidebar-section-label">Recent Sessions</span>
            <ul className="sidebar-session-list">
              {sessions.slice(0, 8).map((session) => {
                const isActive = session.session_id === activeSessionId;
                return (
                  <li
                    key={session.session_id}
                    className={`sidebar-session-row ${
                      isActive ? "sidebar-session-row-active" : ""
                    }`}
                  >
                    <button
                      type="button"
                      className={`sidebar-session-btn ${
                        isActive ? "sidebar-session-btn-active" : ""
                      }`}
                      onClick={() => handleSelectSession(session.session_id)}
                      aria-pressed={isActive}
                      title={session.title}
                      data-testid={`select-session-${session.session_id}`}
                    >
                      <span className="sidebar-session-title">
                        {session.title}
                      </span>
                      {session.has_commit_drift && (
                        <span
                          className="sidebar-drift-dot"
                          title="Commit drift detected"
                          aria-label="Commit drift detected"
                        />
                      )}
                    </button>
                    <button
                      type="button"
                      className="sidebar-session-delete-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteSession(session.session_id);
                      }}
                      aria-label={`Delete session ${session.title}`}
                      title="Delete session"
                      data-testid={`delete-session-${session.session_id}`}
                    >
                      <Trash2 size={12} aria-hidden="true" />
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>

          <div className="sidebar-footer">
            <div className="sidebar-utility-row">
              <button
                type="button"
                className="sidebar-utility-btn"
                onClick={handleToggleTheme}
                aria-label={
                  theme === "light"
                    ? "Switch to dark theme"
                    : "Switch to light theme"
                }
                data-testid="theme-toggle-btn"
              >
                {theme === "light" ? (
                  <>
                    <Moon size={13} aria-hidden="true" /> Dark
                  </>
                ) : (
                  <>
                    <Sun size={13} aria-hidden="true" /> Light
                  </>
                )}
              </button>

              <button
                type="button"
                className={`sidebar-utility-btn ${
                  optionsPopoverOpen ? "sidebar-utility-btn-active" : ""
                }`}
                onClick={() => {
                  setStatusPopoverOpen(false);
                  setScopePopoverOpen(false);
                  setOptionsPopoverOpen((v) => !v);
                }}
                aria-expanded={optionsPopoverOpen}
                data-testid="options-popover-btn"
              >
                <SlidersHorizontal size={13} aria-hidden="true" />
                <span>Options</span>
              </button>
            </div>

            <button
              type="button"
              className={`status-summary-btn ${
                statusPopoverOpen ? "status-summary-btn-active" : ""
              }`}
              onClick={() => {
                setOptionsPopoverOpen(false);
                setScopePopoverOpen(false);
                setStatusPopoverOpen((v) => !v);
              }}
              aria-expanded={statusPopoverOpen}
              data-testid="status-summary-btn"
            >
              <span
                className={`status-dot ${statusDotClass}`}
                aria-hidden="true"
              />
              <span className="status-summary-label">{statusSummaryText}</span>
            </button>
          </div>
        </aside>
      )}

      <main className="workbench-canvas">
        <div className="canvas-topbar">
          <div className="canvas-topbar-left">
            {!sidebarOpen && (
              <button
                type="button"
                className="sidebar-reopen-btn"
                onClick={() => setSidebarOpen(true)}
                aria-label="Expand sidebar"
                data-testid="expand-sidebar-btn"
              >
                <PanelLeftOpen size={14} aria-hidden="true" />
                <span>Menu</span>
              </button>
            )}
          </div>
        </div>

        <div
          className={`canvas-inner ${
            activeView !== "workbench"
              ? "canvas-inner-wide"
              : !hasResults
                ? "canvas-inner-empty"
                : ""
          }`}
        >
          {authStatus === "error" && authError && !optionsPopoverOpen && (
            <div
              className="cold-open-alert"
              role="alert"
              data-testid="auth-error-banner"
            >
              <span>Authentication error: {authError}</span>
              <button
                type="button"
                className="btn-inline-retry"
                data-testid="retry-auth-btn"
                onClick={() => {
                  if (!health) void loadHealth();
                  setAuthAttempt((n) => n + 1);
                }}
              >
                <RefreshCw size={11} aria-hidden="true" /> Retry
              </button>
            </div>
          )}

          {domainsError && !scopePopoverOpen && (
            <div
              className="cold-open-alert"
              role="alert"
              data-testid="domains-error-banner"
            >
              <span>Domains unavailable: {domainsError}</span>
              <button
                type="button"
                className="btn-inline-retry"
                onClick={() => {
                  void loadHealth();
                  setConfigAttempt((n) => n + 1);
                }}
              >
                <RefreshCw size={11} aria-hidden="true" /> Retry
              </button>
            </div>
          )}

          {roiError && !optionsPopoverOpen && (
            <div
              className="cold-open-alert"
              role="alert"
              data-testid="roi-error-banner"
            >
              <span>Telemetry unavailable: {roiError}</span>
            </div>
          )}

          {activeView === "workbench" && (
            <section
              id="tabpanel-workbench"
              role="tabpanel"
              aria-labelledby="tab-workbench"
              className="workspace-main"
            >
              <ScoutConsole
                selectedDomain={selectedDomain}
                activeDomainLabel={activeDomainLabel}
                principal={principal}
                domains={domains}
                pipelineStages={workspaceConfig?.pipeline_stages}
                sourceFilter={sourceFilter}
                scopeResetVersion={scopeResetVersion}
                sessionResetVersion={sessionResetVersion}
                externalQuery={restoreQuery}
                onQueryChange={handleConsoleQueryChange}
                activeSessionId={activeSessionId}
                selectedBranchId={selectedBranchId}
                branches={DEFAULT_BRANCHES}
                onSelectBranch={setSelectedBranchId}
                domainSelectorSlot={domainSelectorNode}
                isScopeOpen={scopePopoverOpen}
                onToggleScope={() => {
                  setOptionsPopoverOpen(false);
                  setStatusPopoverOpen(false);
                  setScopePopoverOpen((v) => !v);
                }}
                mode={queryMode}
                onModeChange={setQueryMode}
                speedTier={speedTier}
                onSpeedTierChange={setSpeedTier}
                showInlineModeControls={false}
                hasResults={hasResults}
                timelineExpanded={timelineExpanded}
                onToggleTimeline={() => setTimelineExpanded((v) => !v)}
                showPipelineToggle={!contextPack}
                onPipelineMetaChange={setPipelineMeta}
                onSelectDomain={setSelectedDomain}
                onContextPackReady={handleContextPackReady}
                onClearContextPack={handleClearContextPack}
                onQueryStart={handleClearContextPack}
                onQueryComplete={handleQueryComplete}
              />

              <CitationInspector
                contextPack={contextPack}
                tokenSavings={tokenSavings}
                principalRole={principal.role}
                sourceFilter={sourceFilter}
                onOpenDiffModal={() => setDiffModalOpen(true)}
                abstainedDiagnostic={abstainedDiagnostic}
                verificationBarSlot={verificationBarSlot}
              />
            </section>
          )}

          {activeView === "product_truth" && (
            <div
              id="tabpanel-product_truth"
              role="tabpanel"
              aria-labelledby="tab-product_truth"
            >
              <ProductTruthView
                contextPack={contextPack}
                principalRole={principal.role}
                selectedDomain={selectedDomain}
              />
            </div>
          )}

          {activeView === "architecture_map" && (
            <div
              id="tabpanel-architecture_map"
              role="tabpanel"
              aria-labelledby="tab-architecture_map"
            >
              <ArchitectureMapViewer
                contextPack={contextPack}
                selectedDomain={selectedDomain}
              />
            </div>
          )}

          {activeView === "specialization_admin" && (
            <div
              id="tabpanel-specialization_admin"
              role="tabpanel"
              aria-labelledby="tab-specialization_admin"
            >
              <SpecializationAdminView
                domains={domains}
                principal={principal}
                hardwareProfile={hw}
                adapterPoolStatus={health?.adapter_pool_status}
              />
            </div>
          )}
        </div>
      </main>

      {anyPopoverOpen && (
        <div
          className="popover-backdrop"
          aria-hidden="true"
          onClick={() => {
            setStatusPopoverOpen(false);
            setOptionsPopoverOpen(false);
            setScopePopoverOpen(false);
          }}
        />
      )}

      {statusPopoverOpen && (
        <div
          className={`workbench-popover ${
            sidebarOpen ? "" : "workbench-popover-collapsed"
          }`}
          role="dialog"
          aria-modal="true"
          aria-label="System connection details"
          data-testid="status-popover"
        >
          <div className="popover-header">
            <h2 className="popover-title">Connection &amp; Runtime Details</h2>
            <button
              type="button"
              className="sidebar-icon-btn"
              aria-label="Close status details"
              onClick={() => setStatusPopoverOpen(false)}
            >
              <X size={15} aria-hidden="true" />
            </button>
          </div>

          <div className="status-detail-grid">
            {hw ? (
              <div
                className="status-detail-row tabular-num"
                data-testid="hardware-profile-chip"
              >
                <span className="alert-row">
                  <Cpu size={14} className="icon-accent" aria-hidden="true" />
                  Hardware
                </span>
                <span>
                  {hw.device}, {hw.unified_memory}, {hw.quantization}
                  {adapterEntries.length > 0
                    ? `, ${verifiedAdapterCount}/${adapterEntries.length} Adapters`
                    : ""}
                  {`, LoRA ${hw.lora_slots_allocated}/${hw.lora_slots_capacity}`}
                  {runtimeMode ? ` · ${runtimeMode}` : ""}
                </span>
              </div>
            ) : (
              <div className="status-detail-row">
                <span className="alert-row">
                  <Activity size={14} aria-hidden="true" />
                  Runtime
                </span>
                <span>{healthError ?? "Connecting to runtime..."}</span>
              </div>
            )}

            <div className="status-detail-row" data-testid="health-db-badge">
              <span className="alert-row">
                <Database size={14} aria-hidden="true" />
                Database
              </span>
              <span
                className={`status-tag ${
                  dbConnected ? "status-tag-ok" : "status-tag-danger"
                }`}
              >
                {health || workspaceConfig
                  ? dbConnected
                    ? pgVersionLabel
                    : `DB Disconnected (${dbStatus})`
                  : "PG17 Status Pending"}
              </span>
            </div>

            {isProductionMode ? (
              <div
                className="status-detail-row"
                data-testid="production-oidc-badge"
              >
                <span className="alert-row">
                  <ShieldCheck size={14} aria-hidden="true" />
                  Identity
                </span>
                <span
                  className={`status-tag ${
                    authStatus === "ready"
                      ? "status-tag-ok"
                      : authStatus === "error"
                        ? "status-tag-danger"
                        : "status-tag-info"
                  }`}
                >
                  {authStatus === "ready"
                    ? `OIDC: ${principal.user_id} (${principal.role})`
                    : authStatus === "authenticating"
                      ? "Verifying OIDC..."
                      : "OIDC Auth Error"}
                </span>
              </div>
            ) : (
              <div
                className="status-detail-row"
                data-testid="header-auth-badge"
              >
                <span className="alert-row">
                  <KeyRound size={14} aria-hidden="true" />
                  Session
                </span>
                <span
                  className={`status-tag ${
                    authStatus === "ready"
                      ? "status-tag-ok"
                      : authStatus === "error"
                        ? "status-tag-danger"
                        : "status-tag-info"
                  }`}
                >
                  {authStatus === "ready"
                    ? `Bearer: ${principal.role}`
                    : authStatus === "authenticating"
                      ? "Signing Session..."
                      : "Bearer Error"}
                  {authStatus === "error" && (
                    <button
                      type="button"
                      className="btn-header-retry"
                      aria-label="Retry authentication"
                      onClick={() => setAuthAttempt((n) => n + 1)}
                    >
                      <RefreshCw size={11} aria-hidden="true" />
                    </button>
                  )}
                </span>
              </div>
            )}

            <div className="status-detail-row">
              <span>Active Scopes</span>
              <code className="domain-id-code">
                {principal.allowed_scopes.join(", ")}
              </code>
            </div>
          </div>
        </div>
      )}

      {optionsPopoverOpen && (
        <div
          className={`workbench-popover ${
            sidebarOpen ? "" : "workbench-popover-collapsed"
          }`}
          role="dialog"
          aria-modal="true"
          aria-label="Workbench options"
          data-testid="options-popover"
        >
          <div className="popover-header">
            <h2 className="popover-title">Options &amp; Controls</h2>
            <button
              type="button"
              className="sidebar-icon-btn"
              aria-label="Close options"
              onClick={() => setOptionsPopoverOpen(false)}
            >
              <X size={15} aria-hidden="true" />
            </button>
          </div>

          <div className="popover-section">
            <span className="field-label">Execution Protocol &amp; Tier</span>
            <div
              className="mode-toggle-group"
              role="group"
              aria-label="Execution mode"
            >
              <button
                type="button"
                className={`mode-btn ${
                  queryMode === "stream" ? "mode-btn-active" : ""
                }`}
                onClick={() => setQueryMode("stream")}
                data-testid="mode-stream-btn"
              >
                Live Stream (SSE)
              </button>
              <button
                type="button"
                className={`mode-btn ${
                  queryMode === "rest" ? "mode-btn-active" : ""
                }`}
                onClick={() => setQueryMode("rest")}
                data-testid="mode-rest-btn"
              >
                Fast REST Sync
              </button>
              <button
                type="button"
                className={`mode-btn ${
                  speedTier === "fast" ? "mode-btn-active" : ""
                }`}
                onClick={() =>
                  setSpeedTier((prev) =>
                    prev === "accurate" ? "fast" : "accurate"
                  )
                }
                data-testid="speed-tier-btn"
              >
                {speedTier === "fast" ? "Tier: Fast (MoE)" : "Tier: Accurate"}
              </button>
            </div>
          </div>

          {!isProductionMode && (
            <>
              <div className="popover-divider" />
              <div className="popover-section">
                <RoleSwitcher
                  principal={principal}
                  onChangePrincipal={handleChangePrincipal}
                  rolePresets={workspaceConfig?.role_presets}
                  availableScopes={availableDomainScopes}
                  authStatus={authStatus}
                  authError={authError}
                  onRetryAuth={() => {
                    if (!health) void loadHealth();
                    setAuthAttempt((n) => n + 1);
                  }}
                />
              </div>
            </>
          )}

          <div className="popover-divider" />
          <div className="popover-section">
            <TokenSavingsMeter
              currentQuerySavings={tokenSavings}
              roiMetrics={roiMetrics}
              roiLoading={roiLoading}
              roiError={roiError}
              defaultExpanded={false}
            />
          </div>
        </div>
      )}

      {contextPack && (
        <FrontierHandoffModal
          isOpen={diffModalOpen}
          onClose={() => setDiffModalOpen(false)}
          contextPack={contextPack}
          principal={principal}
        />
      )}
    </div>
  );
}

export default App;
