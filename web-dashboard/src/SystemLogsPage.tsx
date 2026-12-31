import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, FileText, RefreshCw } from "lucide-react";
import { errorMessage, fetchJson } from "./api/client";
import "./SystemLogsPage.css";

type LogRecord = {
  v?: number;
  kind?: string;
  timestamp_ms?: number;
  level?: string;
  source?: string;
  graph_name?: string;
  graph_names?: string[];
  message?: string;
  [key: string]: unknown;
};

type FileSummary = {
  graph_name?: string | null;
  path?: string;
  exists?: boolean;
  size_bytes?: number;
  records_in_tail?: number;
  tail_errors?: number;
  tail_warnings?: number;
  last_kind?: string | null;
  last_message?: string | null;
  last_timestamp_ms?: number | null;
  last_write_age_seconds?: number;
  last_error_timestamp_ms?: number | null;
};

type GraphMonitorRow = {
  graph_name: string;
  status: string;
  flags: string[];
  last_kind?: string | null;
  last_message?: string | null;
  last_timestamp_ms?: number | null;
  last_write_age_seconds?: number | null;
  tail_errors?: number;
  tail_warnings?: number;
  size_bytes?: number;
};

type AlertRow = {
  timestamp_ms?: number | null;
  kind?: string;
  level?: string;
  source?: string;
  graph_name?: string | null;
  message?: string | null;
};

type LogSummary = {
  ok: boolean;
  central?: FileSummary;
  graph_logs?: FileSummary[];
  recent_alerts?: AlertRow[];
  registered_graphs?: string[];
  monitoring?: {
    status?: string;
    checked_at_ms?: number;
    graphs?: GraphMonitorRow[];
    definitions?: Record<string, string>;
  };
  policy?: { max_file_bytes?: number; rotation?: string };
};

type RecordsBlock = {
  exists?: boolean;
  records?: LogRecord[];
  error?: string;
  requested_graph_name?: string;
  resolved_graph_name?: string | null;
  path?: string;
};

type LogPayload = {
  ok: boolean;
  central?: RecordsBlock;
  graph?: RecordsBlock;
};

const BASE_FIELDS = new Set([
  "v", "kind", "timestamp_ms", "level", "source", "message",
  "graph_name", "graph_names", "pid",
]);

function iranTime(timestamp?: number | null): string {
  if (!Number.isFinite(Number(timestamp))) return "—";
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Tehran",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  }).format(new Date(Number(timestamp)));
}

function bytesLabel(value?: number): string {
  const size = Number(value || 0);
  if (!Number.isFinite(size) || size <= 0) return "0 B";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(2)} MB`;
}

function ageLabel(seconds?: number | null): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return "—";
  const value = Math.max(0, Number(seconds));
  if (value < 60) return `${Math.round(value)}s ago`;
  if (value < 3600) return `${Math.round(value / 60)}m ago`;
  return `${(value / 3600).toFixed(1)}h ago`;
}

function detailText(record: LogRecord): string {
  const extra: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(record)) {
    if (!BASE_FIELDS.has(key) && value !== null && value !== undefined && value !== "") extra[key] = value;
  }
  return Object.keys(extra).length ? JSON.stringify(extra) : "";
}

function statusClass(status?: string): string {
  if (status === "critical") return "logs-status is-critical";
  if (status === "degraded") return "logs-status is-degraded";
  if (status === "healthy") return "logs-status is-healthy";
  return "logs-status is-unknown";
}

export function SystemLogsPage() {
  const [summary, setSummary] = useState<LogSummary | null>(null);
  const [summaryError, setSummaryError] = useState("");
  const [selected, setSelected] = useState("");
  const [kind, setKind] = useState("");
  const [level, setLevel] = useState("");
  const [payload, setPayload] = useState<LogPayload | null>(null);
  const [logError, setLogError] = useState("");
  const [loading, setLoading] = useState(false);
  const [updatedAt, setUpdatedAt] = useState<number | null>(null);
  const summaryController = useRef<AbortController | null>(null);
  const logsController = useRef<AbortController | null>(null);

  const loadSummary = useCallback(async () => {
    summaryController.current?.abort();
    const controller = new AbortController();
    summaryController.current = controller;
    try {
      const result = await fetchJson<LogSummary>("/api/logs/summary", controller.signal);
      if (controller.signal.aborted) return;
      setSummary(result);
      setSummaryError("");
    } catch (reason) {
      if (!controller.signal.aborted) setSummaryError(errorMessage(reason));
    }
  }, []);

  const loadLogs = useCallback(async () => {
    logsController.current?.abort();
    const controller = new AbortController();
    logsController.current = controller;
    setLoading(true);
    try {
      const query = new URLSearchParams({ limit: "200" });
      if (selected) query.set("graph_name", selected);
      if (kind.trim()) query.set("kind", kind.trim());
      if (level) query.set("level", level);
      const result = await fetchJson<LogPayload>(`/api/logs?${query.toString()}`, controller.signal);
      if (controller.signal.aborted) return;
      setPayload(result);
      setLogError("");
      setUpdatedAt(Date.now());
    } catch (reason) {
      if (!controller.signal.aborted) setLogError(errorMessage(reason));
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }, [selected, kind, level]);

  useEffect(() => {
    const first = window.setTimeout(() => void loadSummary(), 0);
    return () => { window.clearTimeout(first); summaryController.current?.abort(); };
  }, [loadSummary]);

  useEffect(() => {
    const first = window.setTimeout(() => void loadLogs(), 0);
    return () => { window.clearTimeout(first); logsController.current?.abort(); };
  }, [loadLogs]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.hidden) return;
      void loadSummary();
      void loadLogs();
    }, 30_000);
    return () => window.clearInterval(timer);
  }, [loadSummary, loadLogs]);

  const graphOptions = useMemo(() => {
    const names = new Set<string>();
    for (const name of summary?.registered_graphs || []) if (name) names.add(name);
    for (const item of summary?.graph_logs || []) if (item.graph_name) names.add(String(item.graph_name));
    return [...names].sort((a, b) => a.localeCompare(b));
  }, [summary]);

  const monitoringByGraph = useMemo(() => {
    const map: Record<string, GraphMonitorRow> = {};
    for (const row of summary?.monitoring?.graphs || []) map[row.graph_name] = row;
    return map;
  }, [summary]);

  const block = selected ? payload?.graph : payload?.central;
  const records = block?.records || [];
  const blockError = block?.error || "";
  const overallStatus = summary?.monitoring?.status || "unknown";

  return (
    <section className="system-logs-page" aria-label="System logs and monitoring">
      <header className="logs-heading">
        <div className="logs-heading-icon"><FileText size={22} /></div>
        <div className="logs-heading-copy">
          <h2>System Logs &amp; Monitoring</h2>
          <p>
            Central operational log plus one bounded file per exact graph name. Inspection reads only bounded file tails;
            it never scans full history or executes services.
          </p>
        </div>
        <div className="logs-heading-actions">
          <span className={statusClass(overallStatus)}>{overallStatus.toUpperCase()}</span>
          <button type="button" className="logs-refresh" onClick={() => { void loadSummary(); void loadLogs(); }} disabled={loading}>
            <RefreshCw size={15} className={loading ? "logs-spin" : ""} /> Refresh
          </button>
        </div>
      </header>

      {summaryError && <p className="logs-error" role="alert"><AlertCircle size={15} /> {summaryError}</p>}
      {logError && <p className="logs-error" role="alert"><AlertCircle size={15} /> {logError}</p>}

      <div className="logs-summary-strip">
        <div className="logs-summary-card">
          <span>CENTRAL SYSTEM LOG</span>
          <strong dir="ltr">{summary?.central?.path || "data/logs/system.jsonl"}</strong>
          <small>
            {summary?.central?.exists ? `${bytesLabel(summary.central.size_bytes)} · ${summary.central.records_in_tail ?? 0} records in tail` : "not created yet"}
          </small>
        </div>
        <div className="logs-summary-card">
          <span>PER-GRAPH LOG FILES</span>
          <strong>{graphOptions.length}</strong>
          <small>one JSONL file per exact graph_name</small>
        </div>
        <div className="logs-summary-card">
          <span>RECENT ALERTS (CENTRAL TAIL)</span>
          <strong>{summary?.recent_alerts?.length ?? 0}</strong>
          <small>warnings, errors and incident events</small>
        </div>
        <div className="logs-summary-card">
          <span>LAST REFRESH</span>
          <strong>{updatedAt ? iranTime(updatedAt) : "—"}</strong>
          <small>manual or 30s while tab is visible · Tehran time</small>
        </div>
      </div>

      <div className="logs-grid">
        <div className="logs-card">
          <h3>Graph monitoring</h3>
          <div className="logs-graph-list">
            {graphOptions.length === 0 && <p className="logs-muted">No registered graph was reported yet.</p>}
            {graphOptions.map((name) => {
              const row = monitoringByGraph[name];
              const file = (summary?.graph_logs || []).find((item) => item.graph_name === name);
              const status = row?.status || "unknown";
              return (
                <button
                  type="button"
                  key={name}
                  className={"logs-graph-row" + (selected === name ? " is-selected" : "")}
                  onClick={() => setSelected(selected === name ? "" : name)}
                >
                  <span className={statusClass(status)}>{status.toUpperCase()}</span>
                  <strong dir="ltr">{name}</strong>
                  <small>
                    {file?.exists === false ? "log file missing" : `${bytesLabel(file?.size_bytes)} · ${file?.records_in_tail ?? 0} tail records`}
                    {" · "}
                    {(row?.flags || []).length ? (row?.flags || []).join(", ") : "no flags"}
                  </small>
                  <small>
                    last: {file?.last_kind || "—"} · {ageLabel(file?.last_write_age_seconds)}
                    {file?.last_message ? ` · ${String(file.last_message).slice(0, 140)}` : ""}
                  </small>
                </button>
              );
            })}
          </div>
        </div>

        <div className="logs-card logs-card-wide">
          <div className="logs-toolbar">
            <label>
              <span>LOG FILE</span>
              <select value={selected} onChange={(event) => setSelected(event.target.value)}>
                <option value="">Central system log (all events)</option>
                {graphOptions.map((name) => <option key={name} value={name}>{name}</option>)}
              </select>
            </label>
            <label>
              <span>KIND</span>
              <input value={kind} onChange={(event) => setKind(event.target.value)} placeholder="e.g. training_started" />
            </label>
            <label>
              <span>LEVEL</span>
              <select value={level} onChange={(event) => setLevel(event.target.value)}>
                <option value="">all levels</option>
                <option value="info">info</option>
                <option value="warning">warning</option>
                <option value="error">error</option>
                <option value="critical">critical</option>
              </select>
            </label>
          </div>
          <p className="logs-muted" dir="ltr">
            {block?.path || (selected ? `data/logs/graphs/${selected}.jsonl` : "data/logs/system.jsonl")}
            {" · "}newest 200 matching records from the bounded tail
          </p>
          {blockError && <p className="logs-error" role="alert"><AlertCircle size={15} /> {blockError}</p>}
          <div className="logs-records">
            {records.length === 0 && !blockError && (
              <p className="logs-muted">
                {block?.exists === false ? "This log file does not exist yet." : "No records match the current filter."}
              </p>
            )}
            {records.map((record, index) => {
              const recordLevel = String(record.level || "info").toLowerCase();
              const details = detailText(record);
              const graphs = record.graph_name
                ? String(record.graph_name)
                : Array.isArray(record.graph_names) ? record.graph_names.join(", ") : "";
              return (
                <article key={`${record.timestamp_ms || 0}-${index}`} className={`logs-record is-${recordLevel}`}>
                  <div className="logs-record-head">
                    <span className="logs-record-level">{recordLevel}</span>
                    <strong>{record.kind || "event"}</strong>
                    {graphs && <bdi dir="ltr" className="logs-record-graph">{graphs}</bdi>}
                    <time>{iranTime(record.timestamp_ms)}</time>
                  </div>
                  {record.message && <p>{String(record.message)}</p>}
                  {details && <pre dir="ltr">{details}</pre>}
                </article>
              );
            })}
          </div>
        </div>
      </div>

      <div className="logs-card">
        <h3>Recent alerts from central log tail</h3>
        {(summary?.recent_alerts || []).length === 0 && <p className="logs-muted">No warning/error/incident records in the inspected tail.</p>}
        <div className="logs-alerts">
          {(summary?.recent_alerts || []).map((alert, index) => (
            <div key={`${alert.timestamp_ms || 0}-${index}`} className={`logs-alert is-${String(alert.level || "info").toLowerCase()}`}>
              <span>{iranTime(alert.timestamp_ms)}</span>
              <strong dir="ltr">{alert.graph_name || alert.source || "system"}</strong>
              <code>{alert.kind || "event"}</code>
              <bdi>{alert.message || alert.level || ""}</bdi>
            </div>
          ))}
        </div>
        {summary?.monitoring?.definitions && (
          <details className="logs-definitions">
            <summary><CheckCircle2 size={14} /> Monitoring definitions &amp; log policy</summary>
            <ul>
              {Object.entries(summary.monitoring.definitions).map(([key, value]) => (
                <li key={key}><strong>{key}</strong>: {value}</li>
              ))}
              <li><strong>max_file_bytes</strong>: {bytesLabel(summary.policy?.max_file_bytes)}</li>
              <li><strong>rotation</strong>: {summary.policy?.rotation}</li>
            </ul>
          </details>
        )}
      </div>
    </section>
  );
}
