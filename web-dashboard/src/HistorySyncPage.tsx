import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Database, FileUp, RefreshCw, ShieldCheck, Waves } from "lucide-react";
import { fetchHistorySyncPreview, fetchHistorySyncStatus, startHistorySync, stopHistorySync, errorMessage } from "./api/client";
import "./HistorySyncPage.css";

type Query = { graph_id: string; graph_name?: string; series_id: string; display_name: string };
type SyncReport = {
  max_sample_gap_seconds?: number | null;
  status?: string; phase?: string; percent?: number; message?: string;
  graph_id?: string; graph_name?: string; mode?: string; days?: number; task_count?: number;
  completed_tasks?: number; missing_before?: number; missing_after?: number;
  eligible_before?: number; eligible_after?: number; expected_slots?: number;
  inserted_raw_points?: number; moved_to_cold?: number; failed_requests?: number;
  unusable_before?: number; unusable_after?: number; error?: string;
  csv_audit?: Record<string, number> | null; failed_ranges?: Array<{start_ms: number;end_ms: number;error: string}>;
  completed_at_ms?: number;
};
type SyncResponse = { queries: Query[]; running: boolean; progress: SyncReport; started_at_ms?: number };
type GapRange = { start_ms: number; end_ms: number; missing_slots: number; unusable_slots: number; repair_method: string };
type SyncPreview = {
  max_sample_gap_seconds?: number | null;
  ok: boolean; read_only: boolean; graph_id: string; graph_name?: string; series_id: string; display_name: string;
  days: number; window_from_ms: number; first_expected_slot_ms: number; window_to_exclusive_ms: number;
  last_expected_slot_ms: number; maturity_lag_seconds: number;
  scanned_at_ms: number; expected_slots: number; eligible_slots: number; missing_slots: number;
  unusable_slots: number; coverage_pct: number; missing_pct: number; gap_range_count: number;
  gap_ranges: GapRange[]; has_more_gaps: boolean; next_gap_offset: number; gap_limit: number;
};

function formatIranTime(timestamp?: number): string {
  if (!timestamp) return "—";
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Tehran", year: "numeric", month: "short", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).format(new Date(timestamp)) + " IRST";
}

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read the selected CSV"));
    reader.onload = () => {
      const result = String(reader.result || "");
      resolve(result.includes(",") ? result.split(",", 2)[1] : result);
    };
    reader.readAsDataURL(file);
  });
}

const fmt = (value: number | undefined) => typeof value === "number" ? value.toLocaleString("en-US") : "—";

export function HistorySyncPage() {
  const [snapshot, setSnapshot] = useState<SyncResponse | null>(null);
  const [storedPreview, setPreview] = useState<SyncPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [loadingMoreGaps, setLoadingMoreGaps] = useState(false);
  const [graphId, setGraphId] = useState("");
  const [days, setDays] = useState(7);
  const [mode, setMode] = useState<"grafana" | "csv">("grafana");
  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const alive = useRef(true);

  const load = useCallback(async () => {
    try {
      const result = await fetchHistorySyncStatus() as SyncResponse;
      if (!alive.current) return;
      setSnapshot(result);
      setGraphId(old => old || result.queries?.[0]?.graph_id || "");
    } catch (reason) {
      if (alive.current) setError(errorMessage(reason));
    }
  }, []);
  useEffect(() => {
    alive.current = true;
    const first = window.setTimeout(() => void load(), 0);
    // Only poll frequently while a sync is actually running; otherwise check
    // rarely so an idle open tab does not hammer the backend or the CPU.
    const timer = window.setInterval(() => {
      if (snapshot?.running) void load();
    }, 30_000);
    return () => { alive.current = false; window.clearTimeout(first); window.clearInterval(timer); };
  }, [load, snapshot?.running]);

  const begin = async () => {
    if (!graphId || busy || snapshot?.running) return;
    if (mode === "csv" && !csvFile) {
      setError("Choose a CSV file first."); return;
    }
    if (mode === "csv" && csvFile && csvFile.size > 16 * 1024 * 1024) {
      setError("CSV file must be 16 MiB or smaller."); return;
    }
    const selectedName = snapshot?.queries?.find(query => query.graph_id === graphId)?.graph_name || graphId;
    if (!window.confirm(`Scan ${days} days of ${selectedName} and insert only missing valid 2-minute slots from ${mode === "csv" ? "CSV" : "Grafana"}? Existing values will not be overwritten.`)) return;
    setBusy(true); setError(""); setNotice("");
    try {
      const csvBase64 = mode === "csv" && csvFile ? await fileToBase64(csvFile) : undefined;
      await startHistorySync({ graph_id: graphId, days, mode, ...(csvBase64 ? {csv_base64: csvBase64} : {}) });
      setNotice("History Sync started. Scan and insertion progress will appear below.");
      await load();
    } catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  };
  const stop = async () => {
    if (!window.confirm("Stop History Sync? All committed points are retained; unfinished gaps can be retried.")) return;
    setBusy(true); setError("");
    try { await stopHistorySync(); await load(); }
    catch (reason) { setError(errorMessage(reason)); }
    finally { setBusy(false); }
  };
  const completedAt = snapshot?.progress?.completed_at_ms || 0;
  const hasSelectedQuery = Boolean(snapshot?.queries?.some(query => query.graph_id === graphId));
  const preview = hasSelectedQuery && storedPreview?.graph_id === graphId && storedPreview.days === days ? storedPreview : null;
  useEffect(() => {
    if (!graphId || !hasSelectedQuery) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setPreview(null);
      setPreviewLoading(true);
      setPreviewError("");
      void fetchHistorySyncPreview(graphId, days, 0, 100, controller.signal)
        .then(result => {
          if (!controller.signal.aborted) setPreview(result as SyncPreview);
        })
        .catch(reason => {
          if (!controller.signal.aborted) setPreviewError(errorMessage(reason));
        })
        .finally(() => {
          if (!controller.signal.aborted) setPreviewLoading(false);
        });
    }, 250);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [graphId, days, completedAt, hasSelectedQuery]);

  const loadMoreGaps = async () => {
    if (!preview || loadingMoreGaps || !preview.has_more_gaps) return;
    setLoadingMoreGaps(true);
    setPreviewError("");
    try {
      const result = await fetchHistorySyncPreview(
        graphId, days, preview.next_gap_offset, preview.gap_limit,
      ) as SyncPreview;
      setPreview(current => current && current.graph_id === result.graph_id && current.days === result.days
        ? { ...current, gap_ranges: [...current.gap_ranges, ...result.gap_ranges],
            has_more_gaps: result.has_more_gaps, next_gap_offset: result.next_gap_offset }
        : current);
    } catch (reason) {
      setPreviewError(errorMessage(reason));
    } finally {
      setLoadingMoreGaps(false);
    }
  };

  const p = snapshot?.progress || {};
  const pct = Math.max(0, Math.min(100, Number(p.percent || 0)));
  const working = Boolean(snapshot?.running);
  const successful = p.status === "completed" && p.missing_after === 0;
  return <section className="history-sync-page" aria-label="Collector V4 History Sync">
    <div className="history-sync-heading">
      <div className="history-sync-icon"><Database size={22} /></div>
      <div><small>COLLECTOR V4 · HOT / COLD RECONCILIATION</small><h2>History Sync</h2><p>Check source history and recover missing measurements for the selected graph.</p></div>
    </div>
    <div className="history-sync-layout">
      <section className="history-sync-card">
        <h3><Waves size={16}/> Source and window</h3>
        <label>Collector V4 query
          <select value={graphId} onChange={event => setGraphId(event.target.value)} disabled={working || busy}>
            {(snapshot?.queries || []).map(query => <option key={query.graph_id} value={query.graph_id}>{query.graph_name || query.display_name || query.graph_id}</option>)}
          </select>
        </label>
        <label>Sync history (days)
          <input type="number" min="1" max="365" step="1" value={days} disabled={working || busy} onChange={event => setDays(Math.max(1, Math.min(365, Number(event.target.value) || 1)))} />
        </label>
        <div className="history-sync-modes" role="group" aria-label="History sync source">
          <button type="button" className={mode === "grafana" ? "selected" : ""} disabled={working || busy} onClick={() => setMode("grafana")}>Grafana source</button>
          <button type="button" className={mode === "csv" ? "selected" : ""} disabled={working || busy} onClick={() => setMode("csv")}>CSV import</button>
        </div>
        {mode === "csv" && <label>CSV with timestamp_ms and value columns
          <span className="history-sync-file"><FileUp size={16} /><input type="file" accept=".csv,text/csv" disabled={working || busy} onChange={event => setCsvFile(event.target.files?.[0] || null)} />{csvFile && <small>{csvFile.name} · {(csvFile.size / 1024).toFixed(0)} KiB</small>}</span>
        </label>}
        <div className="history-sync-safety"><ShieldCheck size={18}/><span>Raw timestamps preserved · no overwrite · Hot/Cold verification · missing data never fabricated.</span></div>
        <button className="history-sync-start" type="button" disabled={working || busy || !graphId || (mode === "csv" && !csvFile)} onClick={() => void begin()}>
          <RefreshCw size={17} className={working ? "history-sync-spin" : ""}/>{working ? "Sync running…" : busy ? "Starting…" : "Start history sync"}
        </button>
        {working && <button className="history-sync-stop" type="button" onClick={() => void stop()} disabled={busy}>Stop sync safely</button>}
        <small className="history-sync-hint">CSV supports Unix seconds, milliseconds, or timezone-aware ISO 8601. Use the original measurement units. {preview?.max_sample_gap_seconds ? "Sync checks the entire window for distinct source timestamps." : "An exact midpoint belongs to the earlier odd minute."}</small>
      </section>
      <section className="history-sync-card" aria-live="polite">
        <div className="history-sync-progress-header"><h3>Sync progress</h3><span className={successful ? "history-sync-ready" : ""}>{(p.status || "idle").toUpperCase()}</span></div>
        <div className="history-sync-progress-number">{pct.toFixed(0)}<small>%</small></div>
        <div className="history-sync-progress-track"><div style={{width: `${pct}%`}}/></div>
        <p>{p.message || "No history sync has started yet."}</p>
        <small>Phase: {p.phase || "—"} · Tasks: {fmt(p.completed_tasks)} / {fmt(p.task_count)}</small>
        <div className="history-sync-stats">
          <div><span>Expected slots</span><strong>{fmt(p.expected_slots)}</strong></div>
          <div><span>Missing before</span><strong>{fmt(p.missing_before)}</strong></div>
          <div><span>Raw rows inserted</span><strong>{fmt(p.inserted_raw_points)}</strong></div>
          <div><span>Missing after</span><strong>{fmt(p.missing_after)}</strong></div>
          <div><span>Moved Hot → Cold</span><strong>{fmt(p.moved_to_cold)}</strong></div>
          <div><span>Unusable after</span><strong>{fmt(p.unusable_after)}</strong></div>
          <div><span>Failed source requests</span><strong>{fmt(p.failed_requests)}</strong></div>
          <div><span>Validated before/after</span><strong>{fmt(p.eligible_before)} / {fmt(p.eligible_after)}</strong></div>
        </div>
        {p.csv_audit && <details><summary>CSV validation details</summary><pre>{JSON.stringify(p.csv_audit, null, 2)}</pre></details>}
        {p.failed_ranges?.length ? <details><summary>Failed source ranges ({p.failed_ranges.length})</summary><pre>{JSON.stringify(p.failed_ranges, null, 2)}</pre></details> : null}
        {error && <div className="history-sync-alert" role="alert"><AlertCircle size={16}/>{error}</div>}
        {p.error && <div className="history-sync-alert" role="alert"><AlertCircle size={16}/>{p.error}</div>}
        {notice && <p className="history-sync-notice"><CheckCircle2 size={16}/>{notice}</p>}
        {successful && <p className="history-sync-notice"><CheckCircle2 size={16}/>{p.graph_name || p.graph_id} · No uncovered intervals under the configured sampling policy.</p>}
        {p.status === "partial" && <p className="history-sync-alert"><AlertCircle size={16}/>Review remaining gaps, conflicting values and failed requests.</p>}
      </section>
    </div>
    <section className="history-sync-card history-sync-audit-card" aria-live="polite" aria-label="Selected query history audit">
      <div className="history-sync-audit-heading">
        <div>
          <h3><Waves size={17}/> Selected query · read-only history audit</h3>
          <p>{preview?.max_sample_gap_seconds ? `Audit checkpoints are two minutes apart. Intervals up to ${preview.max_sample_gap_seconds} seconds between samples are normal. Coverage counts checkpoints, not raw samples.` : "Automatic inventory of valid two-minute slots in both Hot and Cold."}</p>
        </div>
        <span className="history-sync-audit-readonly"><ShieldCheck size={14}/> READ ONLY</span>
      </div>
      {previewLoading && !preview ? <div className="history-sync-audit-loading"><RefreshCw className="history-sync-spin" size={18}/> Scanning Hot and Cold history…</div> : null}
      {previewError && <div className="history-sync-alert" role="alert"><AlertCircle size={16}/>{previewError}</div>}
      {preview && <>
        <div className="history-sync-audit-range">
          <div><span>QUERY</span><strong>{preview.graph_name || preview.display_name || preview.graph_id}</strong></div>
          <div><span>REQUESTED WINDOW</span><strong>{preview.days} days</strong></div>
          <div><span>FIRST EXPECTED SLOT</span><strong>{formatIranTime(preview.first_expected_slot_ms)}</strong></div>
          <div><span>LAST EXPECTED SLOT</span><strong>{formatIranTime(preview.last_expected_slot_ms)}</strong></div>
          <div><span>SCANNED AT</span><strong>{formatIranTime(preview.scanned_at_ms)}</strong></div>
        </div>
        <div className="history-sync-audit-stats">
          <div><span>Expected slots</span><strong>{fmt(preview.expected_slots)}</strong></div>
          <div><span>Covered slots</span><strong>{fmt(preview.eligible_slots)}</strong></div>
          <div className={preview.missing_slots ? "is-warning" : "is-good"}><span>Missing slots</span><strong>{fmt(preview.missing_slots)} <small>({preview.missing_pct.toFixed(2)}%)</small></strong></div>
          <div className={preview.unusable_slots ? "is-warning" : ""}><span>Unusable / conflicted</span><strong>{fmt(preview.unusable_slots)}</strong></div>
          <div><span>Coverage</span><strong>{preview.coverage_pct.toFixed(2)}%</strong></div>
          <div><span>Gap ranges</span><strong>{fmt(preview.gap_range_count)}</strong></div>
        </div>
        <div className="history-sync-audit-coverage" role="img" aria-label={`${preview.coverage_pct.toFixed(2)} percent coverage`}>
          <div style={{width: `${Math.max(0, Math.min(100, preview.coverage_pct))}%`}}/>
        </div>
        <div className="history-sync-audit-gap-header">
          <div><strong>Missing ranges and repair plan</strong><small>{fmt(preview.gap_range_count)} bounded gap ranges · up to 90 consecutive slots per displayed range</small></div>
          <span>{preview.gap_ranges.length.toLocaleString("en-US")} / {preview.gap_range_count.toLocaleString("en-US")} shown</span>
        </div>
        {preview.gap_ranges.length ? <div className="history-sync-gap-table-wrap">
          <table className="history-sync-gap-table">
            <thead><tr><th>#</th><th>Gap starts</th><th>Gap ends</th><th>Missing slots</th><th>Unusable</th><th>Repair plan</th></tr></thead>
            <tbody>{preview.gap_ranges.map((gap, index) => <tr key={`${gap.start_ms}-${gap.end_ms}`}>
              <td>{index + 1}</td>
              <td>{formatIranTime(gap.start_ms)}</td>
              <td>{formatIranTime(gap.end_ms)}</td>
              <td><strong>{fmt(gap.missing_slots)}</strong></td>
              <td>{fmt(gap.unusable_slots)}</td>
              <td>{gap.repair_method === "fill-missing-review-unusable" ? "Fill gaps + review unusable" : "Fill missing slots"}</td>
            </tr>)}</tbody>
          </table>
          {preview.has_more_gaps && <button className="history-sync-more" type="button" disabled={loadingMoreGaps} onClick={() => void loadMoreGaps()}>
            {loadingMoreGaps ? "Loading…" : `Load next ${preview.gap_limit} gap ranges`}
          </button>}
        </div> : <div className="history-sync-audit-empty"><CheckCircle2 size={18}/> No uncovered intervals found.</div>}
        <div className="history-sync-audit-how">
          <strong>How will these gaps be repaired?</strong>
          <p>Only mature source data is audited; the newest {Math.ceil(preview.maturity_lag_seconds / 60)} minutes are excluded to avoid flagging source-delay slots as missing. The first and last expected timestamps above are the exact canonical two-minute slots in the selected window.</p>
          {preview.max_sample_gap_seconds
            ? <p>Sync checks all timestamps in the selected window, including intervals with existing measurements. It preserves distinct native timestamps and rejects ambiguous values.</p>
            : mode === "grafana"
            ? <p>Grafana mode fetches only the listed missing intervals in chunks of at most 90 consecutive two-minute slots (3 hours). Immediately before every insert, Hot and Cold are scanned again; a point that arrived from the live collector meanwhile is skipped. Existing valid observations are never overwritten.</p>
            : <p>CSV mode accepts only rows whose timestamps map to these missing canonical slots. Existing valid points are skipped, ambiguous equal-distance values are rejected, and any gap without a matching valid CSV row remains explicitly missing for a later retry.</p>}
          <p>Slots already marked unusable or conflicted are never silently overwritten or counted as valid. They are highlighted for review; a source re-fetch alone does not automatically erase an existing conflict record.</p>
        </div>
      </>}
      {!preview && !previewLoading && !previewError && <p className="history-sync-hint">Choose a registered query to scan its Hot/Cold history.</p>}
    </section>
  </section>;
}
