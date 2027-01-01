import { afterEach, describe, expect, it, vi } from "vitest";
import { clearCachedAuthSession, executeScoutQuery } from "../api/client";
import { streamScoutWorkflow } from "../api/sse";
import { SSEStageEvent } from "../types/contracts";
import { installMockApiFetch, TEST_ENGINEER_PRINCIPAL } from "./fixtures";

afterEach(() => {
  clearCachedAuthSession();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("Wave 2a speed_tier serialization in client.ts and sse.ts", () => {
  it("serializes request.speed_tier in executeScoutQuery (client.ts)", async () => {
    const baseFetch = installMockApiFetch();
    const capturedBodies: Array<Record<string, unknown>> = [];

    const spyFetch = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/api/v1/scout/query") && typeof init?.body === "string") {
          capturedBodies.push(JSON.parse(init.body) as Record<string, unknown>);
          return new Response(
            JSON.stringify({
              trace_id: "trace_test_speed",
              domain_id: "code_architecture_scout",
              passed: false,
              context_pack: null,
              diagnostic: null,
              citations: [],
              preflight_report: null,
              token_savings: {
                local_tokens_explored: 0,
                pack_tokens_sent: 0,
                tokens_saved: 0,
                estimated_usd_saved: 0,
                frontier_savings_ratio_pct: 0,
                qlora_overhead_eliminated_tokens: 0,
              },
              trace_attributes: {},
            }),
            { status: 200, headers: { "Content-Type": "application/json" } }
          );
        }
        return baseFetch(input, init);
      }
    );
    vi.stubGlobal("fetch", spyFetch);

    await executeScoutQuery(
      {
        domain_id: "code_architecture_scout",
        query: "Check speed tier serialization",
        speed_tier: "fast",
      },
      TEST_ENGINEER_PRINCIPAL
    );

    expect(capturedBodies).toHaveLength(1);
    expect(capturedBodies[0]?.speed_tier).toBe("fast");
  });

  it("serializes request.speed_tier in streamScoutWorkflow (sse.ts)", async () => {
    const baseFetch = installMockApiFetch();
    const capturedBodies: Array<Record<string, unknown>> = [];

    const spyFetch = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.endsWith("/api/v1/scout/stream") && typeof init?.body === "string") {
          capturedBodies.push(JSON.parse(init.body) as Record<string, unknown>);
        }
        return baseFetch(input, init);
      }
    );
    vi.stubGlobal("fetch", spyFetch);

    const events: SSEStageEvent[] = [];
    await new Promise<void>((resolve, reject) => {
      streamScoutWorkflow({
        request: {
          domain_id: "code_architecture_scout",
          query: "Check SSE speed tier serialization",
          speed_tier: "fast",
        },
        principal: TEST_ENGINEER_PRINCIPAL,
        onEvent: (ev) => events.push(ev),
        onError: (err) => reject(err),
        onComplete: () => resolve(),
      });
    });

    expect(capturedBodies).toHaveLength(1);
    expect(capturedBodies[0]?.speed_tier).toBe("fast");
  });
});
