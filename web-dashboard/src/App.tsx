import { lazy, Suspense, useEffect, useState } from "react";
import { Activity, Gauge, Waves, BrainCircuit, Sparkles, Database } from "lucide-react";
import { postShutdown } from "./api/client";

import "./App.css";
import { NetworkMonitor } from "./NetworkMonitor";

const ShadRubikaDashboardPage = lazy(async () => ({ default: (await import("./ShadRubikaDashboardPage")).ShadRubikaDashboardPage }));
const NetworkWanDashboardPage = lazy(async () => ({ default: (await import("./NetworkWanDashboardPage")).NetworkWanDashboardPage }));
const HistorySyncPage = lazy(async () => ({ default: (await import("./HistorySyncPage")).HistorySyncPage }));
const Synapse = lazy(() => import("./Synapse"));

export default function App() {
  const [activePage, setActivePage] = useState<"monitor" | "dashboard" | "network-wan" | "history" | "soha">("monitor");
  const [shutdownPending, setShutdownPending] = useState(false);
  const [shutdownMessage, setShutdownMessage] = useState("");
  useEffect(() => { document.title = "Shad / Rubika Intelligence"; }, []);
  const requestShutdown = async () => {
    if (shutdownPending || !window.confirm("Stop the Shad/Rubika Collector V4, AI worker and dashboard?")) return;
    setShutdownPending(true);
    setShutdownMessage("");
    try {
      await postShutdown();
      setShutdownMessage("Shutdown accepted. V4 Collector and AI worker are stopping.");
    } catch (reason) {
      setShutdownPending(false);
      setShutdownMessage(reason instanceof Error ? reason.message : "Shutdown request failed.");
    }
  };
  if (activePage === "monitor") return <NetworkMonitor navigate={setActivePage} />;
  return (
    <div className={"app-shell phase-d-shell"+(activePage==="soha" ? " soha-shell" : "")}>
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark"><Activity size={22} strokeWidth={2.4} /></div>
          <div className="sidebar-brand-copy"><strong>TRAFFIC<span>WATCH</span></strong><small>SHAD / RUBIKA INTELLIGENCE</small></div>
        </div>
        <div className="sidebar-section-label">WORKSPACE</div>
        <nav className="sidebar-nav" aria-label="Dashboard sections">
          <button type="button" className={"nav-item soha-link"+(activePage==="soha"?" active":"")} aria-current={activePage==="soha"?"page":undefined} onClick={()=>setActivePage("soha")}>
            <span className="nav-icon"><Sparkles size={19}/></span>
            <span className="nav-copy"><strong>SYNAPSE · سیناپس</strong><small>دستیار صوتی و مرکز هشدار</small></span>
          </button>
          <button type="button" className="nav-item" onClick={() => setActivePage("monitor")}>
            <span className="nav-icon"><Activity size={18} /></span>
            <span className="nav-copy"><strong>Live monitor</strong><small>پایش زنده و خروج از باند</small></span>
          </button>
          <button type="button" className={"nav-item" + (activePage === "dashboard" ? " active" : "")} aria-current={activePage === "dashboard" ? "page" : undefined} onClick={() => setActivePage("dashboard")}>
            <span className="nav-icon"><Waves size={18} strokeWidth={1.9} /></span>
            <span className="nav-copy"><strong>Shad / Rubika</strong><small>Live telemetry · Formula V3 · AI Shadow</small></span>
            <span className="nav-index">01</span>
          </button>
          <button type="button" className={"nav-item" + (activePage === "network-wan" ? " active" : "")} aria-current={activePage === "network-wan" ? "page" : undefined} onClick={() => setActivePage("network-wan")}>
            <span className="nav-icon"><Activity size={18} strokeWidth={1.9} /></span>
            <span className="nav-copy"><strong>Network WAN</strong><small>WAN telemetry · source dashboard</small></span>
            <span className="nav-index">03</span>
          </button>
          <button type="button" className={"nav-item" + (activePage === "history" ? " active" : "")} aria-current={activePage === "history" ? "page" : undefined} onClick={() => setActivePage("history")}>
            <span className="nav-icon"><Database size={18} strokeWidth={1.9} /></span>
            <span className="nav-copy"><strong>History Sync</strong><small>Gap recovery · CSV · Hot / Cold</small></span>
            <span className="nav-index">02</span>
          </button>
        </nav>
        <div className="sidebar-spacer" />
        <div className="sidebar-system-card">
          <div className="system-card-icon"><BrainCircuit size={17} /></div>
          <div><strong>AI Shadow Engine</strong><span>Independent · CPU optimized</span></div>
          <span className="system-card-indicator" role="img" aria-label="See model center for worker status" />
        </div>
        <div className="sidebar-foot"><span>TRAFFICWATCH</span><span>COLLECTOR V4 · AI ENGINE</span></div>
      </aside>
      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb"><span>NETWORK INTELLIGENCE</span><span className="breadcrumb-separator">/</span><strong>{activePage === "soha" ? "SYNAPSE" : activePage === "history" ? "HISTORY SYNC" : activePage === "network-wan" ? "Network WAN" : "SHAD / RUBIKA"}</strong></div>
          <div className="topbar-right">
            <span className="topbar-product"><Gauge size={15} /> COLLECTOR V4 + AI</span>
            <button type="button" className="topbar-shutdown" onClick={() => void requestShutdown()} disabled={shutdownPending} title="Stop Collector V4, AI worker and Dashboard"><span className="topbar-shutdown-icon">Ⅱ</span>{shutdownPending ? "STOPPING…" : "SHUT DOWN"}</button>
            <span className="topbar-divider" /><span className="topbar-mark">AI</span>
          </div>
        </header>
        <div className="page-content">
          {shutdownMessage && <div className="shutdown-feedback" role="status">{shutdownMessage}</div>}
          {activePage === "dashboard" && <section className="intelligence-hero intelligence-hero-immersive intelligence-page-shad-rubika-dashboard" aria-label="Shad and Rubika network intelligence overview">
            <div className="intelligence-grid" aria-hidden="true" />
            <div className="intelligence-copy">
              <div className="intelligence-kicker"><Sparkles size={13} /> SHAD / RUBIKA · TRAFFIC INTELLIGENCE</div>
              <h2>Connect the signals.<br /><span>Reveal the pattern.</span></h2>
              <p>Observe live traffic and sessions, compare Formula V3 with the independent AI predictor, and inspect adaptive anomaly signals.</p>
              <div className="intelligence-tags"><span><Waves size={13} /> LIVE TELEMETRY</span><span><BrainCircuit size={13} /> AI PREDICTION</span><span><Activity size={13} /> WALK-FORWARD VALIDATION</span></div>
            </div>
            <div className="intelligence-orbit" aria-hidden="true"><span /><span /><span /><div className="orbit-core"><BrainCircuit size={30} /></div><i className="orbit-scan" /></div>
            <div className="intelligence-side"><div className="intelligence-side-label">ACTIVE DATA PIPELINE</div><strong>Collector V4</strong><span>SQLite Hot / Cold · read-only AI access</span><div className="intelligence-live-stats"><div><small>SERIES</small><b>02</b></div><div><small>INTERVAL</small><b>2 MIN</b></div><div><small>AI MODE</small><b>SHADOW</b></div></div><div className="intelligence-side-line"><i className="is-connected" /> V4 SOURCE · AUTHORITATIVE</div></div>
          </section>}
          {activePage === "dashboard" && <section className="page-heading">
            <div className="page-heading-icon"><Waves size={22} /></div>
            <div className="page-heading-copy"><div className="eyebrow">SHAD / RUBIKA · TRAFFIC OPERATIONS</div><h1>Shad / Rubika Dashboard</h1><p>Live traffic, sessions, historical baseline and AI prediction comparison.</p></div>
            <div className="page-heading-meta"><span className="meta-label">ENGINE</span><strong>V4 + AI</strong></div>
          </section>}
          <Suspense fallback={<div role="status">Loading…</div>}>
            {activePage === "soha" ? <Synapse /> : activePage === "dashboard" ? <div className="page-view"><ShadRubikaDashboardPage /></div> : activePage === "network-wan" ? <div className="page-view"><NetworkWanDashboardPage /></div> : <div className="page-view"><HistorySyncPage /></div>}
          </Suspense>
          {activePage!=="soha" && <footer className="page-footer"><span>TRAFFICWATCH <i /> SHAD / RUBIKA</span><span>COLLECTOR V4 · FORMULA V3 · AI SHADOW</span></footer>}
        </div>
      </main>
    </div>
  );
}
