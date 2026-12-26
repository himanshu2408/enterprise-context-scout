import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  EyeOff,
  GitBranch,
  Loader2,
  Pin,
  ShieldCheck,
  X,
  XCircle,
} from "lucide-react";
import { applyHandoff, fetchModelPricing, previewHandoff } from "../api/client";
import {
  ContextPack,
  HandoffApplyResponse,
  HandoffExportFormat,
  HandoffPreviewResponse,
  ModelPricingEntry,
  PrincipalContext,
  SliceFeedbackMap,
  SliceFeedbackStatus,
  VerbatimCodeSlice,
} from "../types/contracts";

export interface FrontierHandoffModalProps {
  isOpen: boolean;
  onClose: () => void;
  contextPack: ContextPack;
  principal: PrincipalContext;
}

type FrontierModelChoice = string;

const DEFAULT_FRONTIER_MODEL_ID = "gemini-4-carbon";

const EXPORT_FORMAT_OPTIONS: Array<{
  id: HandoffExportFormat;
  label: string;
  testId: string;
}> = [
  {
    id: "claude_xml",
    label: "Claude XML",
    testId: "handoff-format-claude_xml",
  },
  {
    id: "cursor_antigravity_md",
    label: "Cursor / Antigravity @-MD",
    testId: "handoff-format-cursor_antigravity_md",
  },
  {
    id: "gemini_json",
    label: "Gemini JSON",
    testId: "handoff-format-gemini_json",
  },
  {
    id: "codex_patch",
    label: "Codex Bundle",
    testId: "handoff-format-codex_patch",
  },
  {
    id: "local_llm_pack",
    label: "Local LLM Pack",
    testId: "handoff-format-local_llm_pack",
  },
];

function getSliceKey(slice: VerbatimCodeSlice, index: number): string {
  return `${slice.repo_name}:${slice.file_path}:${slice.start_line}-${slice.end_line}:${index}`;
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

async function copyTextWithFallback(text: string): Promise<boolean> {
  if (
    typeof navigator !== "undefined" &&
    navigator.clipboard &&
    typeof navigator.clipboard.writeText === "function"
  ) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand textarea fallback
    }
  }
  if (typeof document === "undefined" || !document.body) {
    return false;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  textarea.style.pointerEvents = "none";
  document.body.appendChild(textarea);
  try {
    textarea.select();
    textarea.setSelectionRange(0, text.length);
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    document.body.removeChild(textarea);
  }
}

function buildOrderedSlices(
  slices: VerbatimCodeSlice[],
  feedback: SliceFeedbackMap
): Array<{ slice: VerbatimCodeSlice; status: SliceFeedbackStatus }> {
  const pinned: Array<{ slice: VerbatimCodeSlice; status: SliceFeedbackStatus }> = [];
  const included: Array<{ slice: VerbatimCodeSlice; status: SliceFeedbackStatus }> = [];

  slices.forEach((slice, idx) => {
    const key = getSliceKey(slice, idx);
    const status: SliceFeedbackStatus = feedback[key] ?? "included";
    if (status === "excluded") return;
    if (status === "pinned") {
      pinned.push({ slice, status });
    } else {
      included.push({ slice, status });
    }
  });

  return [...pinned, ...included];
}

function formatHandoffExport(
  format: HandoffExportFormat,
  contextPack: ContextPack,
  orderedSlices: Array<{ slice: VerbatimCodeSlice; status: SliceFeedbackStatus }>,
  patchDiff: string | null
): string {
  const slices = orderedSlices.map((item) => item.slice);
  const planLines = contextPack.architectural_execution_plan ?? [];
  const citations = contextPack.supporting_doc_citations ?? [];

  if (format === "claude_xml") {
    const sliceXml = orderedSlices
      .map(
        ({ slice, status }) =>
          `  <code_slice priority="${status}" file="${escapeXml(slice.file_path)}" lines="${slice.start_line}-${slice.end_line}" symbol="${escapeXml(slice.qualified_symbol)}" commit="${escapeXml(slice.git_commit_sha)}">\n${escapeXml(slice.verbatim_code_with_lines)}\n  </code_slice>`
      )
      .join("\n");
    const citationXml = citations
      .map(
        (c) =>
          `  <citation id="${escapeXml(c.chunk_id)}" title="${escapeXml(c.doc_title)}">${escapeXml(c.verbatim_quote)}</citation>`
      )
      .join("\n");
    return [
      `<context_pack trace_id="${escapeXml(contextPack.trace_id)}" domain="${escapeXml(contextPack.domain_id)}">`,
      `  <task>${escapeXml(contextPack.user_task)}</task>`,
      `  <execution_plan>\n${planLines.map((step) => `    <step>${escapeXml(step)}</step>`).join("\n")}\n  </execution_plan>`,
      `  <code_slices>\n${sliceXml}\n  </code_slices>`,
      `  <citations>\n${citationXml}\n  </citations>`,
      `</context_pack>`,
    ].join("\n");
  }

  if (format === "cursor_antigravity_md") {
    const refs = orderedSlices
      .map(
        ({ slice, status }) =>
          `- ${status === "pinned" ? "[PINNED] " : ""}@${slice.file_path}:L${slice.start_line}-L${slice.end_line} (\`${slice.qualified_symbol}\`)`
      )
      .join("\n");
    const codeBlocks = slices
      .map(
        (slice) =>
          `### @${slice.file_path}:L${slice.start_line}-L${slice.end_line}\n\`\`\`\n${slice.verbatim_code_with_lines}\n\`\`\``
      )
      .join("\n\n");
    return [
      `# Grounded Context Pack (${contextPack.domain_id})`,
      `**Task:** ${contextPack.user_task}`,
      `## Grounded References\n${refs || "- (no slices selected)"}`,
      `## Execution Plan\n${planLines.map((s, i) => `${i + 1}. ${s}`).join("\n")}`,
      codeBlocks,
    ]
      .filter(Boolean)
      .join("\n\n");
  }

  if (format === "gemini_json") {
    return JSON.stringify(
      {
        trace_id: contextPack.trace_id,
        domain_id: contextPack.domain_id,
        user_task: contextPack.user_task,
        architectural_execution_plan: planLines,
        code_slices: orderedSlices.map(({ slice, status }) => ({
          priority: status,
          repo_name: slice.repo_name,
          file_path: slice.file_path,
          start_line: slice.start_line,
          end_line: slice.end_line,
          qualified_symbol: slice.qualified_symbol,
          git_commit_sha: slice.git_commit_sha,
          verbatim_code_with_lines: slice.verbatim_code_with_lines,
        })),
        supporting_doc_citations: citations.map((c) => ({
          chunk_id: c.chunk_id,
          doc_title: c.doc_title,
          verbatim_quote: c.verbatim_quote,
        })),
      },
      null,
      2
    );
  }

  if (format === "codex_patch") {
    const manifest = orderedSlices
      .map(
        ({ slice, status }) =>
          `# [${status.toUpperCase()}] ${slice.file_path}:${slice.start_line}-${slice.end_line} (${slice.qualified_symbol})`
      )
      .join("\n");
    return [
      `# Codex Unified Bundle | trace=${contextPack.trace_id}`,
      `# Task: ${contextPack.user_task}`,
      manifest,
      patchDiff ? `\n${patchDiff}` : "# (Sandbox diff preview pending)",
    ].join("\n");
  }

  // local_llm_pack
  const localSlices = orderedSlices
    .map(
      ({ slice, status }) =>
        `[${status.toUpperCase()}] ${slice.file_path}:${slice.start_line}-${slice.end_line} (${slice.qualified_symbol})\n${slice.verbatim_code_with_lines}`
    )
    .join("\n---\n");
  return [
    `### Open-Weights Prompt Pack`,
    `Domain: ${contextPack.domain_id} | Trace: ${contextPack.trace_id}`,
    `Task: ${contextPack.user_task}`,
    `Plan:\n${planLines.map((s, i) => `${i + 1}. ${s}`).join("\n")}`,
    `Grounded Code Slices:\n${localSlices || "(none)"}`,
  ].join("\n\n");
}

export const FrontierHandoffModal: React.FC<FrontierHandoffModalProps> = ({
  isOpen,
  onClose,
  contextPack,
  principal,
}) => {
  const [selectedModel, setSelectedModel] =
    useState<FrontierModelChoice>(DEFAULT_FRONTIER_MODEL_ID);
  const [frontierModels, setFrontierModels] = useState<ModelPricingEntry[]>([]);

  useEffect(() => {
    if (!isOpen) return;
    let active = true;
    void fetchModelPricing()
      .then((catalog) => {
        if (!active) return;
        setFrontierModels(catalog.frontier_models);
      })
      .catch(() => {
        if (!active) return;
        setFrontierModels([]);
      });
    return () => {
      active = false;
    };
  }, [isOpen]);
  const [exportFormat, setExportFormat] =
    useState<HandoffExportFormat>("claude_xml");
  const [sliceFeedback, setSliceFeedback] = useState<SliceFeedbackMap>({});
  const [copiedPack, setCopiedPack] = useState<boolean>(false);
  const [copiedPatch, setCopiedPatch] = useState<boolean>(false);

  const [preview, setPreview] = useState<HandoffPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState<boolean>(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [confirmed, setConfirmed] = useState<boolean>(false);
  const [applying, setApplying] = useState<boolean>(false);
  const [applyResult, setApplyResult] = useState<HandoffApplyResponse | null>(
    null
  );
  const [applyError, setApplyError] = useState<string | null>(null);

  const orderedSlices = useMemo(
    () => buildOrderedSlices(contextPack.code_slices, sliceFeedback),
    [contextPack.code_slices, sliceFeedback]
  );

  const filteredContextPack = useMemo<ContextPack>(() => {
    const filteredCodeSlices = orderedSlices.map((item) => item.slice);
    return {
      ...contextPack,
      code_slices: filteredCodeSlices,
    };
  }, [contextPack, orderedSlices]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!isOpen) return;

    let cancelled = false;
    setPreviewLoading(true);
    setPreviewError(null);
    setApplyResult(null);
    setApplyError(null);
    setConfirmed(false);

    void previewHandoff(filteredContextPack, selectedModel, principal)
      .then((res) => {
        if (cancelled) return;
        setPreview(res);
        setPreviewLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPreview(null);
        setPreviewLoading(false);
        setPreviewError(
          err instanceof Error ? err.message : "Failed to load diff preview."
        );
      });

    return () => {
      cancelled = true;
    };
  }, [isOpen, filteredContextPack, selectedModel, principal]);

  useEffect(() => {
    setSliceFeedback({});
    setCopiedPack(false);
    setCopiedPatch(false);
  }, [contextPack.trace_id]);

  const feedbackCounts = useMemo(() => {
    let pinned = 0;
    let included = 0;
    let excluded = 0;
    contextPack.code_slices.forEach((slice, idx) => {
      const status = sliceFeedback[getSliceKey(slice, idx)] ?? "included";
      if (status === "pinned") pinned += 1;
      else if (status === "excluded") excluded += 1;
      else included += 1;
    });
    return { pinned, included, excluded };
  }, [contextPack.code_slices, sliceFeedback]);

  const exportText = useMemo(
    () =>
      formatHandoffExport(
        exportFormat,
        contextPack,
        orderedSlices,
        preview?.patch_diff ?? null
      ),
    [exportFormat, contextPack, orderedSlices, preview?.patch_diff]
  );

  if (!isOpen) return null;

  const toggleSliceFeedback = (
    slice: VerbatimCodeSlice,
    idx: number,
    targetStatus: "pinned" | "excluded"
  ): void => {
    const key = getSliceKey(slice, idx);
    setSliceFeedback((prev) => {
      const current = prev[key] ?? "included";
      return {
        ...prev,
        [key]: current === targetStatus ? "included" : targetStatus,
      };
    });
  };

  const handleCopyExport = async (): Promise<void> => {
    const ok = await copyTextWithFallback(exportText);
    if (ok) {
      setCopiedPack(true);
      setTimeout(() => setCopiedPack(false), 1800);
    } else {
      setCopiedPack(false);
    }
  };

  const handleCopyGitApplyPatch = async (): Promise<void> => {
    const patchText = applyResult?.confirmed_patch_diff || preview?.patch_diff || "";
    if (!patchText) return;
    const ok = await copyTextWithFallback(patchText);
    if (ok) {
      setCopiedPatch(true);
      setTimeout(() => setCopiedPatch(false), 1800);
    } else {
      setCopiedPatch(false);
    }
  };

  const handleApply = async (): Promise<void> => {
    if (!preview || !confirmed || applying) return;

    setApplying(true);
    setApplyError(null);

    try {
      const result = await applyHandoff(
        {
          confirmation_token: preview.confirmation_token,
          confirmed: true,
        },
        principal
      );
      setApplyResult(result);
    } catch (err: unknown) {
      setApplyError(
        err instanceof Error ? err.message : "Patch application failed."
      );
    } finally {
      setApplying(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="diff-modal-title"
      data-testid="frontier-handoff-modal"
    >
      <div className="modal-container" data-testid="gemini-diff-modal">
        <div className="modal-header">
          <div className="panel-title-row">
            <GitBranch size={18} className="icon-accent" aria-hidden="true" />
            <h2 id="diff-modal-title" className="modal-title">
              Frontier Handoff &amp; Export Pack (HITL)
            </h2>
          </div>
          <button
            type="button"
            className="modal-close-btn"
            onClick={onClose}
            aria-label="Close modal"
            data-testid="modal-close-btn"
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        <div className="modal-model-bar">
          <span className="field-label">Frontier Executor Model:</span>
          <div className="model-btn-group">
            {(frontierModels.length > 0
              ? frontierModels
              : [
                  {
                    model_id: "gemini-3.8-flash",
                    display_name: "Gemini 3.8 Flash",
                  },
                  {
                    model_id: "gemini-3.1-pro-preview",
                    display_name: "Gemini 3.1 Pro Preview",
                  },
                  {
                    model_id: "gemini-4-hydrogen",
                    display_name: "Gemini 4 Hydrogen",
                  },
                  {
                    model_id: "gemini-4-neon",
                    display_name: "Gemini 4 Neon",
                  },
                  {
                    model_id: "gemini-4-carbon",
                    display_name: "Gemini 4 Carbon",
                  },
                  {
                    model_id: "claude-sonnet-5-5",
                    display_name: "Claude Sonnet 5.5",
                  },
                  {
                    model_id: "claude-opus-5-5",
                    display_name: "Claude Opus 5.5",
                  },
                  {
                    model_id: "gpt-6.2-sol",
                    display_name: "GPT-6.2 Sol",
                  },
                  {
                    model_id: "gpt-6.3-astra",
                    display_name: "GPT-6.3 Astra",
                  },
                ]
            ).map((model) => {
              const shortTestKey = model.model_id.replace(/^gemini-(?:4|3\.\d)-/, "");
              return (
                <button
                  key={model.model_id}
                  type="button"
                  className={`model-choice-btn ${
                    selectedModel === model.model_id ? "model-choice-active" : ""
                  }`}
                  onClick={() => setSelectedModel(model.model_id)}
                  data-testid={`select-model-${shortTestKey}`}
                  disabled={applying}
                >
                  {model.display_name}
                </button>
              );
            })}
          </div>
        </div>

        <div className="modal-body">
          <section
            className="handoff-export-section"
            aria-labelledby="handoff-export-heading"
          >
            <div className="handoff-export-header">
              <h3 id="handoff-export-heading" className="handoff-subsection-title">
                Vendor-Neutral Context Export
              </h3>
              <button
                type="button"
                className="btn-secondary btn-compact"
                onClick={() => void handleCopyExport()}
                data-testid="copy-handoff-pack-btn"
              >
                {copiedPack ? (
                  <>
                    <Check size={13} aria-hidden="true" /> Copied Pack
                  </>
                ) : (
                  <>
                    <Copy size={13} aria-hidden="true" /> Copy Pack
                  </>
                )}
              </button>
            </div>

            <div
              className="handoff-format-tabs"
              role="tablist"
              aria-label="Handoff export formats"
            >
              {EXPORT_FORMAT_OPTIONS.map((fmt) => {
                const active = exportFormat === fmt.id;
                return (
                  <button
                    key={fmt.id}
                    type="button"
                    role="tab"
                    id={`handoff-tab-${fmt.id}`}
                    aria-controls={`handoff-tabpanel-${fmt.id}`}
                    aria-selected={active}
                    className={`handoff-format-tab ${
                      active ? "handoff-format-tab-active" : ""
                    }`}
                    onClick={() => setExportFormat(fmt.id)}
                    data-testid={fmt.testId}
                  >
                    {fmt.label}
                  </button>
                );
              })}
            </div>
            <div
              role="tabpanel"
              id={`handoff-tabpanel-${exportFormat}`}
              aria-labelledby={`handoff-tab-${exportFormat}`}
            >

            <div className="handoff-slice-feedback-header">
              <span
                className="slice-feedback-summary"
                data-testid="slice-feedback-summary"
              >
                Pinned: {feedbackCounts.pinned} · Included:{" "}
                {feedbackCounts.included} · Excluded: {feedbackCounts.excluded}
              </span>
            </div>

            {contextPack.code_slices.length > 0 && (
              <ul
                className="handoff-slice-feedback-list"
                data-testid="handoff-slice-feedback-list"
              >
                {contextPack.code_slices.map((slice, idx) => {
                  const key = getSliceKey(slice, idx);
                  const status = sliceFeedback[key] ?? "included";
                  return (
                    <li
                      key={key}
                      className={`handoff-slice-feedback-item handoff-slice-status-${status}`}
                    >
                      <div className="handoff-slice-meta">
                        <code>
                          {slice.file_path}:{slice.start_line}-{slice.end_line}
                        </code>
                        <span className="handoff-slice-symbol">
                          {slice.qualified_symbol}
                        </span>
                      </div>
                      <div className="handoff-slice-actions">
                        <button
                          type="button"
                          className={`btn-slice-toggle ${
                            status === "pinned" ? "btn-slice-toggle-pin" : ""
                          }`}
                          aria-pressed={status === "pinned"}
                          onClick={() =>
                            toggleSliceFeedback(slice, idx, "pinned")
                          }
                          data-testid={`pin-slice-btn-${idx}`}
                        >
                          <Pin size={12} aria-hidden="true" />{" "}
                          {status === "pinned" ? "Pinned" : "Pin"}
                        </button>
                        <button
                          type="button"
                          className={`btn-slice-toggle ${
                            status === "excluded"
                              ? "btn-slice-toggle-exclude"
                              : ""
                          }`}
                          aria-pressed={status === "excluded"}
                          onClick={() =>
                            toggleSliceFeedback(slice, idx, "excluded")
                          }
                          data-testid={`exclude-slice-btn-${idx}`}
                        >
                          <EyeOff size={12} aria-hidden="true" />{" "}
                          {status === "excluded" ? "Excluded" : "Exclude"}
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}

            <pre
              className="handoff-export-preview"
              data-testid="handoff-export-preview"
            >
              {exportText}
            </pre>
            </div>
          </section>

          <section
            className="handoff-sandbox-section"
            aria-labelledby="handoff-sandbox-heading"
          >
            <h3 id="handoff-sandbox-heading" className="handoff-subsection-title">
              Sandboxed Patch Preview (Read-Only Diff)
            </h3>

            {previewLoading && (
              <div className="modal-loading-state" data-testid="preview-loading">
                <Loader2 size={18} className="spin" aria-hidden="true" />
                <span>
                  Generating grounded patch preview with {selectedModel}...
                </span>
              </div>
            )}

            {previewError && (
              <div
                className="alert-banner alert-banner-danger"
                data-testid="preview-error-banner"
                role="alert"
              >
                <AlertTriangle size={16} aria-hidden="true" />
                <span>{previewError}</span>
              </div>
            )}

            {!previewLoading && preview && (
              <>
                <div className="handoff-cost-strip">
                  <div className="stat-box">
                    <span className="stat-label">Est. Frontier Cost</span>
                    <span className="stat-value">
                      ${preview.estimated_paid_cost_usd.toFixed(4)}
                    </span>
                  </div>
                  <div className="stat-box">
                    <span className="stat-label">Cost Range (L/E/H)</span>
                    <span className="stat-value">
                      {preview.cost_low_usd !== undefined &&
                      preview.cost_low_usd !== null &&
                      preview.cost_high_usd !== undefined &&
                      preview.cost_high_usd !== null
                        ? `$${preview.cost_low_usd.toFixed(4)}–$${preview.cost_high_usd.toFixed(4)}`
                        : `$${preview.estimated_paid_cost_usd.toFixed(4)}`}
                    </span>
                  </div>
                  <div className="stat-box">
                    <span className="stat-label">Est. Local Savings</span>
                    <span className="stat-value stat-value-accent">
                      ${preview.estimated_paid_savings_usd.toFixed(4)}
                    </span>
                  </div>
                  <div className="stat-box">
                    <span className="stat-label">Target Files</span>
                    <span className="stat-value">
                      {preview.target_files.join(", ") || "None"}
                    </span>
                  </div>
                </div>

                <div className="diff-toolbar">
                  <span>
                    Confirmation Token:{" "}
                    <code>{preview.confirmation_token.slice(0, 14)}...</code> ·
                    TTL {preview.expires_in_seconds}s
                  </span>
                  <button
                    type="button"
                    className="btn-secondary btn-compact"
                    onClick={() => void handleCopyGitApplyPatch()}
                    data-testid="copy-git-apply-btn"
                  >
                    {copiedPatch ? (
                      <>
                        <Check size={13} aria-hidden="true" /> Copied git apply Patch
                      </>
                    ) : (
                      <>
                        <Copy size={13} aria-hidden="true" /> Copy git apply Patch
                      </>
                    )}
                  </button>
                </div>

                <pre className="unified-diff-pre" data-testid="unified-diff-view">
                  {preview.patch_diff.split("\n").map((line, i) => {
                    const cls = line.startsWith("+")
                      ? "diff-line-add"
                      : line.startsWith("-")
                        ? "diff-line-del"
                        : line.startsWith("@@")
                          ? "diff-line-hunk"
                          : "diff-line-ctx";
                    return (
                      <div key={i} className={cls}>
                        {line || " "}
                      </div>
                    );
                  })}
                </pre>

                {applyResult && applyResult.success && (
                  <div
                    className="alert-banner alert-banner-safe"
                    data-testid="apply-success-view"
                  >
                    <div className="alert-banner-header">
                      <CheckCircle2 size={17} aria-hidden="true" />
                      <strong>
                        Verified for Client-Side git apply (No host files mutated)
                      </strong>
                    </div>
                    <p className="alert-banner-body">{applyResult.details}</p>
                    <div className="apply-checks-row">
                      <span>
                        Syntax/Lint: {applyResult.lint_passed ? "Passed" : "Failed"}
                      </span>
                      <span>
                        Diff Validation:{" "}
                        {applyResult.tests_passed ? "Passed" : "Failed"}
                      </span>
                      <span>
                        Server Files Mutated:{" "}
                        {applyResult.server_files_mutated ? "Yes" : "No"}
                      </span>
                    </div>
                  </div>
                )}

                {(applyError || (applyResult && !applyResult.success)) && (
                  <div
                    className="alert-banner alert-banner-danger"
                    data-testid="apply-failure-view"
                    role="alert"
                  >
                    <div className="alert-banner-header">
                      <XCircle size={17} aria-hidden="true" />
                      <strong>Patch Validation Rejected / Failed</strong>
                    </div>
                    <p className="alert-banner-body">
                      {applyError ?? applyResult?.details}
                    </p>
                  </div>
                )}
              </>
            )}
          </section>
        </div>

        <div className="modal-footer">
          <label className="confirm-checkbox-label">
            <input
              id="confirm-apply-checkbox"
              name="confirm_apply"
              type="checkbox"
              checked={confirmed}
              onChange={(e) => setConfirmed(e.target.checked)}
              disabled={!preview || applying || Boolean(applyResult?.success)}
              data-testid="confirm-apply-checkbox"
            />
            <span>
              I reviewed the unified diff &amp; target files and approve
              generating a client-side git apply patch (no host files mutated).
            </span>
          </label>

          <div className="modal-actions">
            <button
              type="button"
              className="btn-secondary"
              onClick={onClose}
              data-testid="reject-patch-btn"
            >
              Reject / Cancel
            </button>
            <button
              type="button"
              className="btn-primary"
              disabled={
                !preview ||
                !confirmed ||
                applying ||
                Boolean(applyResult?.success)
              }
              onClick={() => void handleApply()}
              data-testid="approve-apply-btn"
            >
              {applying ? (
                <>
                  <Loader2 size={15} className="spin" aria-hidden="true" /> Validating Patch...
                </>
              ) : (
                <>
                  <ShieldCheck size={15} aria-hidden="true" /> Approve &amp; Generate Patch
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
