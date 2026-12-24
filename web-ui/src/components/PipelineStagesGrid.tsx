import React from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Loader2,
  XCircle,
} from "lucide-react";
import {
  ConfidenceBand,
  StageConfidence,
  StageExecutionTrace,
} from "../types/contracts";

export type StageStatus = "pending" | "running" | "completed" | "failed";

export interface ExecutionStage {
  id: number;
  number: string;
  title: string;
  summary: string;
  whatHappens: string;
  gateCondition: string;
  status: StageStatus;
  detail: string;
  elapsedMs?: number | null;
  confidence?: StageConfidence | null;
  trace?: StageExecutionTrace | null;
}

function formatConfidenceBand(band: ConfidenceBand): string {
  if (band === "high") return "High";
  if (band === "medium") return "Medium";
  return "Low";
}

function formatSignalKey(key: string): string {
  return key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function formatSignalValue(val: number | string | boolean): string {
  if (typeof val === "boolean") return val ? "Yes" : "No";
  if (typeof val === "number") {
    return Number.isInteger(val) ? String(val) : val.toFixed(3);
  }
  return val;
}

export interface PipelineStagesGridProps {
  stages: ExecutionStage[];
  expandedStageId: number | null;
  onToggleStage: (stageId: number | null) => void;
}

export const PipelineStagesGrid: React.FC<PipelineStagesGridProps> = ({
  stages,
  expandedStageId,
  onToggleStage,
}) => {
  return (
    <div className="stages-track" data-testid="pipeline-stages-grid">
      {stages.map((st) => {
        const conf = st.confidence;
        const pct = conf
          ? Math.round(Math.min(1, Math.max(0, conf.confidence_score)) * 100)
          : null;
        const isSignalsOpen = expandedStageId === st.id;
        const trace = st.trace;

        return (
          <div
            key={st.id}
            className={`stage-step stage-step-${st.status}`}
            data-testid={`stage-card-${st.id}`}
          >
            <button
              type="button"
              className="stage-step-trigger"
              onClick={() => onToggleStage(isSignalsOpen ? null : st.id)}
              aria-expanded={isSignalsOpen}
              data-testid={`stage-toggle-${st.id}`}
            >
              <div className="stage-step-head">
                <div className="stage-title-row">
                  <span className="stage-num tabular-num">{st.number}</span>
                  <span className="stage-name">{st.title}</span>
                </div>
                <div className="stage-indicator">
                  {typeof st.elapsedMs === "number" && (
                    <span className="stage-elapsed tabular-num">
                      {st.elapsedMs}ms
                    </span>
                  )}
                  {st.status === "running" && (
                    <Loader2
                      size={15}
                      className="spin icon-accent"
                      data-testid={`spinner-stage-${st.id}`}
                    />
                  )}
                  {st.status === "completed" && (
                    <CheckCircle2
                      size={15}
                      className="icon-emerald"
                      data-testid={`check-stage-${st.id}`}
                    />
                  )}
                  {st.status === "failed" && (
                    <XCircle
                      size={15}
                      className="icon-danger"
                      data-testid={`fail-stage-${st.id}`}
                    />
                  )}
                  {isSignalsOpen ? (
                    <ChevronDown size={13} className="icon-muted" aria-hidden="true" />
                  ) : (
                    <ChevronRight size={13} className="icon-muted" aria-hidden="true" />
                  )}
                </div>
              </div>

              <p className="stage-detail">{st.detail}</p>

              {conf && pct !== null && (
                <div className="stage-conf-row">
                  <div className="stage-conf-track">
                    <div
                      className={`stage-conf-fill stage-conf-fill-${conf.confidence_band}`}
                      style={{ width: `${pct}%` }}
                      data-testid={`stage-confidence-bar-${st.id}`}
                    />
                  </div>
                  <span
                    className={`stage-conf-badge stage-conf-badge-${conf.confidence_band} tabular-num`}
                    data-testid={`stage-confidence-badge-${st.id}`}
                  >
                    {pct}% {formatConfidenceBand(conf.confidence_band)}
                  </span>
                </div>
              )}
            </button>

            {isSignalsOpen && (
              <div
                className="stage-signals-drawer"
                data-testid={`stage-signals-${st.id}`}
              >
                {st.whatHappens && (
                  <div className="xray-spec-block">
                    <p className="xray-spec-text">
                      <strong>What happens:</strong> {st.whatHappens}
                    </p>
                    {st.gateCondition && (
                      <p className="xray-spec-gate">
                        <strong>Gate:</strong> {st.gateCondition}
                      </p>
                    )}
                  </div>
                )}

                {trace && (
                  <div
                    className="xray-trace-body"
                    data-testid={`stage-xray-trace-${st.id}`}
                  >
                    {st.id === 1 && (
                      <div className="xray-kv-section">
                        <div className="xray-kv-grid">
                          {trace.principal_id && (
                            <div className="signal-kv">
                              <dt>Principal</dt>
                              <dd className="tabular-num">{trace.principal_id}</dd>
                            </div>
                          )}
                          {trace.guardrail_verdict && (
                            <div className="signal-kv">
                              <dt>Guardrail</dt>
                              <dd>{trace.guardrail_verdict}</dd>
                            </div>
                          )}
                          {trace.query_type && (
                            <div className="signal-kv">
                              <dt>Query Type</dt>
                              <dd>{trace.query_type}</dd>
                            </div>
                          )}
                          {trace.core_subject && (
                            <div className="signal-kv">
                              <dt>Core Subject</dt>
                              <dd>{trace.core_subject}</dd>
                            </div>
                          )}
                        </div>
                        {trace.principal_scopes && trace.principal_scopes.length > 0 && (
                          <div className="xray-chips-line">
                            <span className="field-label">RLS Scopes:</span>
                            {trace.principal_scopes.map((sc) => (
                              <code key={sc} className="xray-chip">
                                {sc}
                              </code>
                            ))}
                          </div>
                        )}
                        {trace.required_facets && trace.required_facets.length > 0 && (
                          <div className="xray-chips-line">
                            <span className="field-label">QueryPlan Facets:</span>
                            {trace.required_facets.map((f) => (
                              <span key={f} className="xray-chip">
                                {f}
                              </span>
                            ))}
                          </div>
                        )}
                        {trace.target_domains && trace.target_domains.length > 0 && (
                          <div className="xray-chips-line">
                            <span className="field-label">Candidate Domains:</span>
                            {trace.target_domains.map((td) => (
                              <code key={td} className="xray-chip">
                                {td}
                              </code>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    {st.id === 2 && (
                      <div className="xray-kv-section">
                        {(typeof trace.ast_one_hop_count === "number" ||
                          typeof trace.ast_two_hop_count === "number") && (
                          <div className="xray-chips-line">
                            <span className="field-label">AST Closure:</span>
                            <span className="xray-chip tabular-num">
                              1-hop: {trace.ast_one_hop_count ?? 0}
                            </span>
                            <span className="xray-chip tabular-num">
                              2-hop: {trace.ast_two_hop_count ?? 0}
                            </span>
                          </div>
                        )}
                        {trace.domain_probes && trace.domain_probes.length > 0 && (
                          <div className="probe-matrix">
                            {trace.domain_probes.map((probe) => (
                              <div
                                key={probe.domain_id}
                                className={`probe-row ${
                                  probe.selected ? "probe-row-selected" : ""
                                }`}
                                data-testid={`domain-probe-${probe.domain_id}`}
                              >
                                <div className="probe-row-head">
                                  <span className="probe-domain-name">
                                    <Database size={11} aria-hidden="true" />
                                    <strong>
                                      {probe.display_name || probe.domain_id}
                                    </strong>
                                  </span>
                                  <span
                                    className={`status-tag ${
                                      probe.selected
                                        ? "status-tag-ok"
                                        : "status-tag-neutral"
                                    }`}
                                  >
                                    {probe.selected ? "Selected" : "Pruned"}
                                  </span>
                                </div>
                                <div className="probe-metrics-line tabular-num">
                                  <span>Probed: {probe.probed_hits}</span>
                                  <span>Accepted: {probe.accepted_hits}</span>
                                  <span>Rejected: {probe.rejected_hits}</span>
                                  <span>
                                    Calibrated:{" "}
                                    {probe.max_calibrated_score.toFixed(3)}
                                  </span>
                                </div>
                                {probe.top_hits.length > 0 && (
                                  <div className="probe-hits-list">
                                    {probe.top_hits.slice(0, 3).map((hit) => (
                                      <div
                                        key={hit.item_id}
                                        className="probe-hit-item tabular-num"
                                      >
                                        <span className="probe-hit-title">
                                          {hit.title}
                                        </span>
                                        <span className="probe-hit-scores">
                                          cos={hit.cosine_similarity.toFixed(2)}{" "}
                                          bm25={hit.bm25_score.toFixed(2)}{" "}
                                          trgm={hit.trigram_score.toFixed(2)}{" "}
                                          cal={hit.calibrated_score.toFixed(2)}
                                        </span>
                                      </div>
                                    ))}
                                  </div>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    {st.id === 3 && (
                      <div className="xray-kv-grid">
                        {trace.model_id && (
                          <div className="signal-kv">
                            <dt>Local Model</dt>
                            <dd>
                              <Cpu size={11} aria-hidden="true" /> {trace.model_id}
                            </dd>
                          </div>
                        )}
                        {trace.adapter_mode && (
                          <div className="signal-kv">
                            <dt>Adapter Mode</dt>
                            <dd>{trace.adapter_mode}</dd>
                          </div>
                        )}
                        {typeof trace.chunks_fed === "number" && (
                          <div className="signal-kv">
                            <dt>Full Chunks Fed</dt>
                            <dd className="tabular-num">{trace.chunks_fed}</dd>
                          </div>
                        )}
                        {typeof trace.local_tokens_read === "number" && (
                          <div className="signal-kv">
                            <dt>Local $0 Tokens</dt>
                            <dd className="tabular-num">
                              {trace.local_tokens_read.toLocaleString()}
                            </dd>
                          </div>
                        )}
                        {trace.sufficiency_verdict && (
                          <div className="signal-kv">
                            <dt>Sufficiency</dt>
                            <dd>{trace.sufficiency_verdict}</dd>
                          </div>
                        )}
                        {typeof trace.grounded_facets === "number" &&
                          typeof trace.total_facets === "number" && (
                            <div className="signal-kv">
                              <dt>Facet Grounding</dt>
                              <dd className="tabular-num">
                                {trace.grounded_facets}/{trace.total_facets}
                              </dd>
                            </div>
                          )}
                      </div>
                    )}

                    {st.id === 4 && (
                      <div className="xray-kv-section">
                        {trace.final_decision && (
                          <div className="xray-chips-line">
                            <span className="field-label">Final Decision:</span>
                            <span
                              className={`status-tag ${
                                trace.final_decision === "handoff_ready"
                                  ? "status-tag-ok"
                                  : "status-tag-warn"
                              }`}
                              data-testid="stage4-final-decision"
                            >
                              {trace.final_decision}
                            </span>
                            {typeof trace.paid_tokens_spent === "number" && (
                              <span className="xray-chip tabular-num">
                                Paid tokens: {trace.paid_tokens_spent}
                              </span>
                            )}
                          </div>
                        )}
                        {trace.checks && trace.checks.length > 0 && (
                          <div
                            className="checks-ledger-table"
                            data-testid="stage4-checks-ledger"
                          >
                            {trace.checks.map((chk) => (
                              <div
                                key={chk.check_name}
                                className="check-ledger-row"
                              >
                                <span
                                  className={`status-tag ${
                                    chk.passed
                                      ? "status-tag-ok"
                                      : "status-tag-danger"
                                  }`}
                                >
                                  {chk.passed ? "PASS" : "FAIL"}
                                </span>
                                <span className="check-ledger-name">
                                  {chk.check_name}
                                </span>
                                <span className="check-ledger-obs tabular-num">
                                  {chk.observed} (req: {chk.threshold})
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {conf && Object.keys(conf.signals).length > 0 && (
                  <dl className="stage-signals-grid">
                    {Object.entries(conf.signals).map(([k, v]) => (
                      <div key={k} className="signal-kv">
                        <dt>{formatSignalKey(k)}</dt>
                        <dd className="tabular-num">{formatSignalValue(v)}</dd>
                      </div>
                    ))}
                  </dl>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};
