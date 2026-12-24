import React, { useMemo, useState } from "react";
import { Check, Code, Copy, GitFork, Layers, Network } from "lucide-react";
import { ContextPack } from "../types/contracts";

export interface ArchitectureMapViewerProps {
  contextPack: ContextPack | null;
  selectedDomain: string;
}

type FlowchartDirection = "LR" | "TD";

interface ArchNode {
  id: string;
  label: string;
  shortLabel: string;
  kind: "target" | "caller" | "dependency" | "test" | "doc" | "effect";
  group: "target" | "caller" | "dependency" | "test";
  filePath: string;
  symbol: string;
  commitSha: string;
}

interface ArchEdge {
  from: string;
  to: string;
  label: string;
}

const INITIAL_NODE_CAP = 8;

export const MERMAID_SECURITY_CONFIG = {
  securityLevel: "strict",
  startOnLoad: false,
  htmlLabels: false,
} as const;

const MERMAID_STRICT_HEADER = "%%{init: {'securityLevel': 'strict'}}%%";

function sanitizeUntrustedMermaidLines(raw: string): string {
  return raw
    .split(/\r?\n/)
    .filter((line) => {
      const trimmed = line.trim();
      if (/^%%\{.*\}%%$/.test(trimmed)) return false;
      if (/^\s*click\b/i.test(trimmed)) return false;
      if (/javascript:/i.test(trimmed)) return false;
      if (/<script/i.test(trimmed)) return false;
      return true;
    })
    .join("\n")
    .trim();
}

function sanitizeMermaidId(raw: string, fallbackIdx: number): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_]/g, "_");
  if (!cleaned) return `node_${fallbackIdx}`;
  return /^[a-zA-Z]/.test(cleaned) ? cleaned : `n_${cleaned}`;
}

function sanitizeMermaidLabel(raw: string): string {
  return raw.replace(/["`<>]/g, "'").slice(0, 48);
}

export function formatShortSymbol(raw: string, filePath?: string): string {
  const trimmed = (raw || "").trim();
  if (trimmed) {
    // Handle "effect_type: resource" cleanly
    if (trimmed.includes(": ")) {
      const [prefix, rest] = trimmed.split(": ", 2);
      const shortRest = rest.split(/[./]/).filter(Boolean).pop() ?? rest;
      return `${prefix}: ${shortRest}`.slice(0, 26);
    }
    const dotParts = trimmed.split(".").filter(Boolean);
    if (dotParts.length > 1) {
      const last = dotParts[dotParts.length - 1];
      return last.length <= 26 ? last : `${last.slice(0, 25)}…`;
    }
    const slashParts = trimmed.split("/").filter(Boolean);
    const leaf = slashParts[slashParts.length - 1] ?? trimmed;
    return leaf.length <= 26 ? leaf : `${leaf.slice(0, 25)}…`;
  }
  const fallback = (filePath || "symbol").split("/").filter(Boolean).pop() ?? "symbol";
  return fallback.length <= 26 ? fallback : `${fallback.slice(0, 25)}…`;
}

function formatEdgeLabel(intent: string): string {
  switch (intent) {
    case "direct_caller":
      return "calls";
    case "imported_type":
      return "imports";
    case "reference_only":
      return "references";
    case "test_fixture":
      return "verifies";
    case "modify_target":
      return "co-modify";
    default:
      return intent.replace(/_/g, " ");
  }
}

function buildGraphFromPack(pack: ContextPack): {
  nodes: ArchNode[];
  edges: ArchEdge[];
} {
  const nodes: ArchNode[] = [];
  const edges: ArchEdge[] = [];
  const seenIds = new Set<string>();
  const targetIds: string[] = [];

  pack.code_slices.forEach((slice, idx) => {
    const id = sanitizeMermaidId(`${slice.qualified_symbol}_${idx}`, idx);
    if (seenIds.has(id)) return;
    seenIds.add(id);

    let kind: ArchNode["kind"] = "dependency";
    let group: ArchNode["group"] = "dependency";
    if (slice.modification_intent === "modify_target") {
      kind = "target";
      group = "target";
      targetIds.push(id);
    } else if (slice.modification_intent === "direct_caller") {
      kind = "caller";
      group = "caller";
    } else if (slice.modification_intent === "test_fixture") {
      kind = "test";
      group = "test";
    }

    const fullLabel = slice.qualified_symbol || slice.file_path;
    nodes.push({
      id,
      label: fullLabel,
      shortLabel: formatShortSymbol(fullLabel, slice.file_path),
      kind,
      group,
      filePath: slice.file_path,
      symbol: slice.qualified_symbol,
      commitSha: slice.git_commit_sha || "HEAD",
    });
  });

  const primaryTargetId = targetIds[0] ?? nodes[0]?.id;

  pack.code_slices.forEach((slice, idx) => {
    const id = sanitizeMermaidId(`${slice.qualified_symbol}_${idx}`, idx);
    if (!primaryTargetId || id === primaryTargetId) return;

    if (
      slice.modification_intent === "imported_type" ||
      slice.modification_intent === "reference_only"
    ) {
      edges.push({
        from: id,
        to: primaryTargetId,
        label: formatEdgeLabel(slice.modification_intent),
      });
    } else if (slice.modification_intent === "direct_caller") {
      edges.push({ from: id, to: primaryTargetId, label: "calls" });
    } else if (slice.modification_intent === "test_fixture") {
      edges.push({ from: id, to: primaryTargetId, label: "verifies" });
    } else if (
      slice.modification_intent === "modify_target" &&
      id !== primaryTargetId
    ) {
      edges.push({ from: primaryTargetId, to: id, label: "co-modify" });
    }
  });

  pack.supporting_doc_citations.slice(0, 4).forEach((cite, idx) => {
    const id = sanitizeMermaidId(
      `doc_${cite.chunk_id}_${idx}`,
      nodes.length + idx
    );
    if (seenIds.has(id)) return;
    seenIds.add(id);
    const fullLabel = cite.doc_title || cite.chunk_id;
    nodes.push({
      id,
      label: fullLabel,
      shortLabel: formatShortSymbol(fullLabel, cite.source_uri),
      kind: "doc",
      group: "dependency",
      filePath: cite.source_uri,
      symbol: cite.section_heading || cite.doc_id,
      commitSha: cite.version ?? "spec",
    });
    if (primaryTargetId) {
      edges.push({ from: id, to: primaryTargetId, label: "spec" });
    }
  });

  (pack.side_effects ?? []).slice(0, 4).forEach((effect, idx) => {
    const id = sanitizeMermaidId(
      `fx_${effect.effect_type}_${idx}`,
      nodes.length + idx
    );
    if (seenIds.has(id)) return;
    seenIds.add(id);
    const fullLabel = `${effect.effect_type}: ${effect.target_resource}`;
    nodes.push({
      id,
      label: fullLabel,
      shortLabel: formatShortSymbol(fullLabel, effect.file_path),
      kind: "effect",
      group: "dependency",
      filePath: effect.file_path,
      symbol: effect.qualified_symbol,
      commitSha: effect.spec_status,
    });
    if (primaryTargetId) {
      edges.push({
        from: primaryTargetId,
        to: id,
        label: effect.effect_type.toLowerCase().replace(/_/g, " "),
      });
    }
  });

  return { nodes, edges };
}

function selectInitialVisibleNodes(
  allNodes: ArchNode[],
  cap: number
): ArchNode[] {
  if (allNodes.length <= cap) return allNodes;

  const targets = allNodes.filter((n) => n.group === "target");
  const callers = allNodes.filter((n) => n.group === "caller");
  const deps = allNodes.filter((n) => n.group === "dependency");
  const tests = allNodes.filter((n) => n.group === "test");

  const picked: ArchNode[] = [];
  const pushUnique = (node: ArchNode | undefined): void => {
    if (!node || picked.length >= cap) return;
    if (!picked.some((p) => p.id === node.id)) {
      picked.push(node);
    }
  };

  // Always include primary target first
  pushUnique(targets[0]);

  // Round-robin across callers, dependencies, tests, and secondary targets
  const queues = [callers, deps, tests, targets.slice(1)];
  let cursor = 0;
  while (picked.length < cap) {
    let addedAny = false;
    for (const q of queues) {
      if (cursor < q.length) {
        pushUnique(q[cursor]);
        addedAny = true;
      }
    }
    if (!addedAny) break;
    cursor += 1;
  }

  return picked;
}

function compileMermaidSource(
  pack: ContextPack,
  direction: FlowchartDirection,
  nodes: ArchNode[],
  edges: ArchEdge[]
): string {
  if (pack.architecture_mermaid && pack.architecture_mermaid.trim().length > 0) {
    const raw = sanitizeUntrustedMermaidLines(pack.architecture_mermaid);
    const body = /^flowchart\s+(LR|TD|TB|RL)/m.test(raw)
      ? raw.replace(/^flowchart\s+(LR|TD|TB|RL)/m, `flowchart ${direction}`)
      : `flowchart ${direction}\n${raw}`;
    return `${MERMAID_STRICT_HEADER}\n${body}`;
  }

  const lines: string[] = [MERMAID_STRICT_HEADER, `flowchart ${direction}`];
  for (const node of nodes) {
    const label = sanitizeMermaidLabel(node.shortLabel);
    lines.push(`  ${node.id}["${label}"]`);
  }
  for (const edge of edges) {
    const edgeLabel = sanitizeMermaidLabel(edge.label);
    lines.push(`  ${edge.from} -->|${edgeLabel}| ${edge.to}`);
  }
  return lines.join("\n");
}

const GROUP_META: Array<{ id: ArchNode["group"]; title: string }> = [
  { id: "target", title: "TARGET" },
  { id: "caller", title: "CALLERS" },
  { id: "dependency", title: "DEPENDENCIES" },
  { id: "test", title: "TESTS" },
];

export const ArchitectureMapViewer: React.FC<ArchitectureMapViewerProps> = ({
  contextPack,
  selectedDomain,
}) => {
  const [direction, setDirection] = useState<FlowchartDirection>("LR");
  const [showMermaidSource, setShowMermaidSource] = useState<boolean>(false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [showAllNodes, setShowAllNodes] = useState<boolean>(false);
  const [copied, setCopied] = useState<boolean>(false);

  const graph = useMemo(() => {
    if (!contextPack) {
      return { nodes: [] as ArchNode[], edges: [] as ArchEdge[] };
    }
    return buildGraphFromPack(contextPack);
  }, [contextPack]);

  const nodeById = useMemo(() => {
    const map = new Map<string, ArchNode>();
    for (const node of graph.nodes) {
      map.set(node.id, node);
    }
    return map;
  }, [graph.nodes]);

  const visibleNodes = useMemo(
    () =>
      showAllNodes
        ? graph.nodes
        : selectInitialVisibleNodes(graph.nodes, INITIAL_NODE_CAP),
    [graph.nodes, showAllNodes]
  );

  const visibleNodeIdSet = useMemo(
    () => new Set(visibleNodes.map((n) => n.id)),
    [visibleNodes]
  );

  const visibleEdges = useMemo(
    () =>
      graph.edges.filter(
        (e) => visibleNodeIdSet.has(e.from) && visibleNodeIdSet.has(e.to)
      ),
    [graph.edges, visibleNodeIdSet]
  );

  const hiddenCount = Math.max(0, graph.nodes.length - visibleNodes.length);

  const mermaidSource = useMemo(() => {
    if (!contextPack) return "";
    return compileMermaidSource(contextPack, direction, graph.nodes, graph.edges);
  }, [contextPack, direction, graph.nodes, graph.edges]);

  const activeNode = useMemo(() => {
    if (graph.nodes.length === 0) return null;
    if (selectedNodeId) {
      const found = graph.nodes.find((n) => n.id === selectedNodeId);
      if (found) return found;
    }
    return visibleNodes[0] ?? graph.nodes[0];
  }, [graph.nodes, visibleNodes, selectedNodeId]);

  const activeNodeEdges = useMemo(() => {
    if (!activeNode) return [];
    return graph.edges.filter(
      (e) => e.from === activeNode.id || e.to === activeNode.id
    );
  }, [activeNode, graph.edges]);

  if (!contextPack) {
    return (
      <section
        className="architecture-map-viewer architecture-map-empty"
        data-testid="architecture-map-viewer"
        aria-label="Architecture dependency map"
      >
        <div className="empty-state-card" data-testid="architecture-map-empty">
          <Network size={24} aria-hidden="true" />
          <h2 className="empty-state-title">Architecture Dependency Map</h2>
          <p className="empty-state-body">
            Run a query in <strong>{selectedDomain}</strong> to inspect the
            grouped dependency hierarchy and Mermaid flowchart.
          </p>
        </div>
      </section>
    );
  }

  // Group visible nodes into non-empty tiers: Target -> Callers -> Dependencies -> Tests
  const activeGroups = GROUP_META.map((meta) => ({
    ...meta,
    nodes: visibleNodes.filter((n) => n.group === meta.id),
  })).filter((g) => g.nodes.length > 0);

  const nodeW = 200;
  const nodeH = 56;
  const headerBand = 32;

  const nodePositions = new Map<string, { x: number; y: number }>();
  const groupHeaders: Array<{ x: number; y: number; title: string; count: number }> = [];

  let svgWidth = 760;
  let svgHeight = 280;

  if (direction === "LR") {
    const colGap = 64;
    const rowGap = 20;
    const padX = 24;
    const padY = 20;
    let maxRows = 1;

    activeGroups.forEach((group, gIdx) => {
      const colX = padX + gIdx * (nodeW + colGap);
      groupHeaders.push({
        x: colX,
        y: padY + 12,
        title: group.title,
        count: group.nodes.length,
      });
      maxRows = Math.max(maxRows, group.nodes.length);
      group.nodes.forEach((node, nIdx) => {
        nodePositions.set(node.id, {
          x: colX,
          y: padY + headerBand + nIdx * (nodeH + rowGap),
        });
      });
    });

    svgWidth = Math.max(
      680,
      padX * 2 +
        activeGroups.length * nodeW +
        Math.max(0, activeGroups.length - 1) * colGap
    );
    svgHeight = Math.max(
      260,
      padY * 2 + headerBand + maxRows * nodeH + Math.max(0, maxRows - 1) * rowGap
    );
  } else {
    const colGap = 24;
    const rowGap = 54;
    const padX = 24;
    const padY = 20;
    let maxCols = 1;

    activeGroups.forEach((group, gIdx) => {
      const rowY = padY + gIdx * (headerBand + nodeH + rowGap);
      groupHeaders.push({
        x: padX,
        y: rowY + 12,
        title: group.title,
        count: group.nodes.length,
      });
      maxCols = Math.max(maxCols, group.nodes.length);
      group.nodes.forEach((node, nIdx) => {
        nodePositions.set(node.id, {
          x: padX + nIdx * (nodeW + colGap),
          y: rowY + headerBand,
        });
      });
    });

    svgWidth = Math.max(
      680,
      padX * 2 + maxCols * nodeW + Math.max(0, maxCols - 1) * colGap
    );
    svgHeight = Math.max(
      280,
      padY * 2 +
        activeGroups.length * (headerBand + nodeH) +
        Math.max(0, activeGroups.length - 1) * rowGap
    );
  }

  const handleCopyMermaid = async (): Promise<void> => {
    if (
      typeof navigator !== "undefined" &&
      navigator.clipboard &&
      typeof navigator.clipboard.writeText === "function"
    ) {
      await navigator.clipboard.writeText(mermaidSource);
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <section
      className="architecture-map-viewer"
      data-testid="architecture-map-viewer"
      aria-label="Architecture dependency map"
    >
      <div className="arch-header-row">
        <div>
          <h2 className="arch-title">Architecture Dependency Map</h2>
          <p className="arch-subtitle">
            Showing {visibleNodes.length} of {graph.nodes.length} symbols ·{" "}
            {visibleEdges.length} visible edges · Grouped hierarchy ({direction})
          </p>
        </div>

        <div className="arch-controls-bar">
          <button
            type="button"
            className="btn-secondary btn-compact"
            onClick={() => setDirection((prev) => (prev === "LR" ? "TD" : "LR"))}
            aria-pressed={direction === "TD"}
            data-testid="arch-layout-toggle-btn"
          >
            <Layers size={14} aria-hidden="true" />
            <span>Layout: {direction === "LR" ? "Left-to-Right" : "Top-Down"}</span>
          </button>

          <button
            type="button"
            className="btn-secondary btn-compact"
            onClick={() => setShowMermaidSource((prev) => !prev)}
            aria-expanded={showMermaidSource}
            aria-controls="mermaid-source-panel"
            data-testid="toggle-mermaid-source-btn"
          >
            <Code size={14} aria-hidden="true" />
            <span>{showMermaidSource ? "Hide Mermaid" : "Mermaid Source"}</span>
          </button>
        </div>
      </div>

      <div className="arch-canvas-grid">
        <div className="arch-svg-container">
          <svg
            className="arch-svg arch-svg-themed"
            viewBox={`0 0 ${svgWidth} ${svgHeight}`}
            role="img"
            aria-label="Context pack dependency architecture diagram"
            data-testid="architecture-map-svg"
          >
            <defs>
              <marker
                id="arch-arrowhead"
                markerWidth="7"
                markerHeight="6"
                refX="6"
                refY="3"
                orient="auto"
              >
                <polygon points="0 0, 7 3, 0 6" fill="var(--rule-strong)" />
              </marker>
              <marker
                id="arch-arrowhead-active"
                markerWidth="7"
                markerHeight="6"
                refX="6"
                refY="3"
                orient="auto"
              >
                <polygon points="0 0, 7 3, 0 6" fill="var(--signal-sky)" />
              </marker>
            </defs>

            {groupHeaders.map((gh) => (
              <text
                key={`${gh.title}-${gh.x}-${gh.y}`}
                x={gh.x}
                y={gh.y}
                className="arch-col-heading"
              >
                {gh.title} ({gh.count})
              </text>
            ))}

            {visibleEdges.map((edge, idx) => {
              const fromPos = nodePositions.get(edge.from);
              const toPos = nodePositions.get(edge.to);
              if (!fromPos || !toPos) return null;

              const isActive =
                activeNode !== null &&
                (edge.from === activeNode.id || edge.to === activeNode.id);

              let x1 = fromPos.x + nodeW;
              let y1 = fromPos.y + nodeH / 2;
              let x2 = toPos.x;
              let y2 = toPos.y + nodeH / 2;

              if (direction === "LR") {
                if (fromPos.x > toPos.x) {
                  x1 = fromPos.x;
                  x2 = toPos.x + nodeW;
                } else if (fromPos.x === toPos.x) {
                  x1 = fromPos.x + nodeW / 2;
                  x2 = toPos.x + nodeW / 2;
                  y1 = fromPos.y < toPos.y ? fromPos.y + nodeH : fromPos.y;
                  y2 = fromPos.y < toPos.y ? toPos.y : toPos.y + nodeH;
                }
              } else {
                x1 = fromPos.x + nodeW / 2;
                x2 = toPos.x + nodeW / 2;
                if (fromPos.y < toPos.y) {
                  y1 = fromPos.y + nodeH;
                  y2 = toPos.y;
                } else if (fromPos.y > toPos.y) {
                  y1 = fromPos.y;
                  y2 = toPos.y + nodeH;
                }
              }

              const skipsColumn =
                direction === "LR" && Math.abs(x2 - x1) > nodeW + 10;
              const midX = (x1 + x2) / 2;
              const midY = (y1 + y2) / 2;
              const ctrlY = skipsColumn ? Math.max(y1, y2) + 56 : midY;
              const pathD = skipsColumn
                ? `M ${x1} ${y1} Q ${midX} ${ctrlY} ${x2} ${y2}`
                : `M ${x1} ${y1} L ${x2} ${y2}`;
              const labelX = midX;
              const labelY = skipsColumn ? 0.25 * y1 + 0.5 * ctrlY + 0.25 * y2 : midY;
              const labelW = Math.max(38, edge.label.length * 5.8 + 10);

              return (
                <g key={`${edge.from}-${edge.to}-${idx}`}>
                  <path
                    d={pathD}
                    fill="none"
                    className={
                      isActive ? "arch-edge-line-active" : "arch-edge-line"
                    }
                    strokeWidth={isActive ? 1.8 : 1.2}
                    strokeOpacity={isActive ? 0.95 : 0.7}
                    markerEnd={
                      isActive
                        ? "url(#arch-arrowhead-active)"
                        : "url(#arch-arrowhead)"
                    }
                  />
                  {visibleEdges.length <= 16 && (
                    <g>
                      <rect
                        x={labelX - labelW / 2}
                        y={labelY - 8}
                        width={labelW}
                        height={15}
                        rx={3}
                        className="arch-edge-label-bg"
                      />
                      <text
                        x={labelX}
                        y={labelY + 3}
                        textAnchor="middle"
                        className="arch-edge-label-text"
                      >
                        {edge.label}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}

            {visibleNodes.map((node, idx) => {
              const pos = nodePositions.get(node.id) ?? { x: 20, y: 20 };
              const isSelected = activeNode?.id === node.id;
              const nodeClass = isSelected
                ? "arch-node-selected"
                : node.kind === "target"
                  ? "arch-node-target"
                  : "arch-node-default";

              return (
                <g
                  key={node.id}
                  transform={`translate(${pos.x}, ${pos.y})`}
                  className={`arch-svg-node ${nodeClass}`}
                  role="button"
                  tabIndex={0}
                  aria-label={`Inspect ${node.shortLabel}`}
                  onClick={() => setSelectedNodeId(node.id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setSelectedNodeId(node.id);
                    }
                  }}
                  data-testid={`arch-node-${idx}`}
                >
                  <rect
                    width={nodeW}
                    height={nodeH}
                    rx={8}
                    strokeWidth={isSelected || node.kind === "target" ? 1.8 : 1.1}
                  />
                  <text x={12} y={24} className="arch-node-title">
                    {node.shortLabel}
                  </text>
                  <text x={12} y={42} className="arch-node-meta">
                    {node.kind === "target"
                      ? "Target"
                      : node.kind === "caller"
                        ? "Caller"
                        : node.kind === "test"
                          ? "Test"
                          : node.kind === "doc"
                            ? "Doc"
                            : node.kind === "effect"
                              ? "Side Effect"
                              : "Dependency"}{" "}
                    · {node.commitSha.slice(0, 7)}
                  </text>
                </g>
              );
            })}
          </svg>

          {(hiddenCount > 0 || showAllNodes) &&
            graph.nodes.length > INITIAL_NODE_CAP && (
              <div className="arch-expand-row">
                <button
                  type="button"
                  className="btn-quiet-toggle"
                  onClick={() => setShowAllNodes((prev) => !prev)}
                  data-testid="arch-expand-nodes-btn"
                >
                  {showAllNodes
                    ? `Show top ${INITIAL_NODE_CAP} symbols`
                    : `+${hiddenCount} more`}
                </button>
              </div>
            )}
        </div>

        <aside
          className="arch-detail-panel"
          aria-label="Selected node details"
          data-testid="arch-selected-node-detail"
        >
          <h3 className="arch-detail-heading">
            <GitFork size={14} aria-hidden="true" />
            <span>Selected Node Detail</span>
          </h3>

          {activeNode ? (
            <dl className="arch-detail-list">
              <div className="arch-detail-row">
                <dt>Symbol</dt>
                <dd>
                  <code>{activeNode.symbol}</code>
                </dd>
              </div>
              <div className="arch-detail-row">
                <dt>File</dt>
                <dd>
                  <code>{activeNode.filePath}</code>
                </dd>
              </div>
              <div className="arch-detail-row">
                <dt>Commit / Version</dt>
                <dd>
                  <code>{activeNode.commitSha}</code>
                </dd>
              </div>
              <div className="arch-detail-row">
                <dt>Relations ({activeNodeEdges.length})</dt>
                <dd>
                  {activeNodeEdges.length === 0 ? (
                    <span>No incident edges</span>
                  ) : (
                    <ul className="arch-edge-list">
                      {activeNodeEdges.map((edge, i) => {
                        const fromShort =
                          nodeById.get(edge.from)?.shortLabel ??
                          formatShortSymbol(edge.from);
                        const toShort =
                          nodeById.get(edge.to)?.shortLabel ??
                          formatShortSymbol(edge.to);
                        return (
                          <li key={`${edge.from}-${edge.to}-${i}`}>
                            <code>{fromShort}</code>{" "}
                            <span className="arch-edge-verb">{edge.label}</span>{" "}
                            <code>{toShort}</code>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="arch-detail-empty">Select a node to inspect.</p>
          )}
        </aside>
      </div>

      {showMermaidSource && (
        <div id="mermaid-source-panel" className="mermaid-source-panel">
          <div className="mermaid-source-header">
            <h3 className="mermaid-source-title">Mermaid Flowchart Source</h3>
            <button
              type="button"
              className="btn-secondary btn-compact"
              onClick={() => {
                void handleCopyMermaid();
              }}
              data-testid="copy-mermaid-source-btn"
            >
              {copied ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Copy size={14} aria-hidden="true" />
              )}
              <span>{copied ? "Copied" : "Copy Source"}</span>
            </button>
          </div>
          <pre
            className="mermaid-source-code"
            data-testid="mermaid-source-code"
          >
            {mermaidSource}
          </pre>
        </div>
      )}
    </section>
  );
};
