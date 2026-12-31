import type { AIStatus, AIItem, FormulaItem } from "./contracts";
import type { DcnPayload } from "../SourceDashboardPage";
import type { HistoryOverview } from "../HistoryNavigator";
/** Minimal API client for the Shad/Rubika V4 + Formula V3 + AI Shadow release. */

let dashboardApiToken = "";

export function setDashboardApiToken(value: string): void {
  dashboardApiToken = String(value || "").trim();
}

export function errorMessage(reason: unknown): string {
  if (reason instanceof Error) return reason.message;
  return "Unknown API error.";
}

function requestHeaders(initial: HeadersInit = {}): Headers {
  const headers = new Headers(initial);
  if (dashboardApiToken) headers.set("Authorization", "Bearer " + dashboardApiToken);
  return headers;
}

function createRequestSignal(externalSignal?: AbortSignal, timeoutMs = 30_000) {
  const controller = new AbortController();
  const timeout = window.setTimeout(
    () => controller.abort(new Error(`API request timed out after ${timeoutMs} ms.`)),
    timeoutMs,
  );
  const relayAbort = () => controller.abort(externalSignal?.reason);
  if (externalSignal) {
    if (externalSignal.aborted) relayAbort();
    else externalSignal.addEventListener("abort", relayAbort, { once: true });
  }
  return {
    signal: controller.signal,
    dispose: () => {
      window.clearTimeout(timeout);
      externalSignal?.removeEventListener("abort", relayAbort);
    },
  };
}

async function parseJson(response: Response): Promise<unknown> {
  const raw = await response.text();
  try {
    return JSON.parse(raw);
  } catch {
    const preview = raw.trimStart().slice(0, 40).toLowerCase();
    if (preview.startsWith("<!doctype") || preview.startsWith("<html")) {
      throw new Error("API returned HTML instead of JSON. Start web-dashboard/server.py and check the URL.");
    }
    throw new Error(`Invalid JSON response (HTTP ${response.status}).`);
  }
}

export async function fetchJson<T = unknown>(url: string, signal?: AbortSignal): Promise<T> {
  const request = createRequestSignal(signal);
  try {
    const response = await fetch(url, {
      method: "GET", cache: "no-store",
      headers: requestHeaders({ Accept: "application/json" }),
      signal: request.signal,
    });
    const payload = await parseJson(response);
    if (!response.ok) throw new Error(payload && typeof payload === "object" && "error" in payload ? String(payload.error) : `Request failed with HTTP ${response.status}.`);
    return payload as T;
  } finally {
    request.dispose();
  }
}

export async function postJson<T = unknown>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const request = createRequestSignal(signal);
  try {
    const response = await fetch(url, {
      method: "POST", cache: "no-store",
      headers: requestHeaders({ Accept: "application/json", "Content-Type": "application/json" }),
      body: JSON.stringify(body ?? {}), signal: request.signal,
    });
    const payload = await parseJson(response);
    if (!response.ok) {
      const error = new Error(payload && typeof payload === "object" && "error" in payload ? String(payload.error) : `Request failed with HTTP ${response.status}.`) as Error & { status?: number; payload?: unknown };
      error.status = response.status;
      error.payload = payload;
      throw error;
    }
    return payload as T;
  } finally {
    request.dispose();
  }
}

export async function fetchSourceDashboard(
  source: string,
  limit = 180,
  fromMs?: number,
  toMs?: number,
  options: { followLatest?: boolean; windowHours?: number; seriesId?: string } = {},
): Promise<DcnPayload> {
  const qs = new URLSearchParams({ source, limit: String(limit) });
  if (options.seriesId) qs.set("series_id",options.seriesId);
  if (fromMs !== undefined) qs.set("from_ms", String(fromMs));
  if (toMs !== undefined) qs.set("to_ms", String(toMs));
  if (options.followLatest) {
    qs.set("follow_latest", "1");
    qs.set("window_hours", String(options.windowHours ?? 24));
  }
  const path = source === "network-wan" ? "/api/network-wan-dashboard" : "/api/source-dashboard";
  return fetchJson(path + "?" + qs.toString());
}

export async function fetchSourceDashboardOverview(days = 90, source = "shad-rubika", seriesId?:string): Promise<HistoryOverview & {error?: string}> {
  const qs = new URLSearchParams({ source, days: String(days) });
  if (seriesId) qs.set("series_id",seriesId);
  const path = source === "network-wan" ? "/api/network-wan-dashboard-overview" : "/api/source-dashboard-overview";
  return fetchJson(path + "?" + qs.toString());
}

export async function fetchFormulaV3ShadowCurves(seriesTimestamps: Record<string, number[]>): Promise<{ items?: Record<string, FormulaItem> }> {
  return postJson("/api/formula-v3/shadow-curves", { series_timestamps: seriesTimestamps });
}

export async function fetchAiShadowCurves(
  seriesTimestamps: Record<string, number[]>, includeFuture = true,
): Promise<unknown> {
  return postJson("/api/ai/shadow-curves", {
    series_timestamps: seriesTimestamps, include_future: includeFuture,
  });
}

export async function fetchAiForecastCurves(
  seriesTimestamps: Record<string, number[]>, includeFuture = true, eventTime = false, signal?: AbortSignal,
): Promise<{ items?: Record<string, AIItem> }> {
  // The range endpoint uses only the first and last canonical slots.
  const ranges = Object.fromEntries(Object.entries(seriesTimestamps).map(([id,times]) =>
    [id, times.length > 2 ? [times[0],times[times.length-1]] : times]));
  return postJson("/api/ai/forecast-curves", {
    series_timestamps: ranges, include_future: includeFuture, event_time:eventTime,
  }, signal);
}

export async function fetchAiStatus(signal?: AbortSignal): Promise<AIStatus> {
  return fetchJson("/api/ai/status", signal);
}

export async function postShutdown(): Promise<unknown> {
  return postJson("/api/system/shutdown", {});
}

export async function startAiTraining(days: number, seriesIds: string[]): Promise<unknown> {
  return postJson("/api/ai/train/start", { days, series_ids: seriesIds });
}

export async function stopAiTraining(): Promise<unknown> {
  return postJson("/api/ai/train/stop", {});
}

export async function startAiWorker(days: number, interval = 10): Promise<unknown> {
  return postJson("/api/ai/worker/start", { days, interval });
}

export async function stopAiWorker(): Promise<unknown> {
  return postJson("/api/ai/worker/stop", {});
}

export async function startAiWalkForwardReplay(days: number, eventTime: boolean, seriesIds: string[]): Promise<unknown> {
  return postJson("/api/ai/walkforward/start", { days, event_time:eventTime, series_ids:seriesIds });
}

export async function stopAiWalkForwardReplay(): Promise<unknown> {
  return postJson("/api/ai/walkforward/stop", {});
}

export async function fetchHistorySyncStatus(): Promise<unknown> {
  return fetchJson("/api/collector/history-sync/status");
}

export async function fetchHistorySyncPreview(
  graphId: string, days: number, offset = 0, limit = 100, signal?: AbortSignal,
): Promise<unknown> {
  const qs = new URLSearchParams({
    graph_id: graphId, days: String(days), offset: String(offset), limit: String(limit),
  });
  return fetchJson("/api/collector/history-sync/preview?" + qs.toString(), signal);
}
export async function startHistorySync(payload: {graph_id:string;days:number;mode:"grafana"|"csv";csv_base64?:string}): Promise<unknown> {
  return postJson("/api/collector/history-sync/start", payload);
}

export async function stopHistorySync(): Promise<unknown> {
  return postJson("/api/collector/history-sync/stop", {});
}
