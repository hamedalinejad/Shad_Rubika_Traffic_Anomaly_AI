import { SourceDashboardPage } from "./SourceDashboardPage";
import { useEffect, useState } from "react";
import { errorMessage, fetchJson } from "./api/client";
import { registerWanSignals } from "./monitoredSeries";

type WanSeriesPayload = {
  series: string[];
  graph_names?: string[];
  graph_name_by_series?: Record<string, string>;
};

type WanChoice = { id: string; name: string };

export function NetworkWanDashboardPage() {
  const [choices, setChoices] = useState<WanChoice[]>([]);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    const request = new AbortController();
    fetchJson<WanSeriesPayload>("/api/network-wan-series", request.signal).then((payload) => {
      if (request.signal.aborted) return;
      const series = payload.series || [];
      if (!series.length) throw new Error("No WAN interfaces registered");
      const options = series.map((id, index) => ({
        id,
        name: payload.graph_name_by_series?.[id] || payload.graph_names?.[index] || id,
      }));
      // Keep the internal series IDs for compatibility checks and register the
      // canonical graph names too so both identities are recognized as monitored.
      registerWanSignals([...series, ...options.map((option) => option.name)]);
      setChoices(options);
      setSelected(options[0].name);
    }).catch(reason => { if (!request.signal.aborted) setError(errorMessage(reason)); });
    return () => request.abort();
  }, []);
  if (error) return <div role="alert">{error}</div>;
  const active = choices.find((choice) => choice.name === selected);
  if (!active) return <div role="status">Loading interfaces…</div>;
  return <>
    <section className="page-heading">
      <div className="page-heading-copy"><div className="eyebrow">WAN · TRAFFIC INTELLIGENCE</div><h1 dir="ltr" style={{overflowWrap:"anywhere"}}>{active.name}</h1></div>
      {choices.length > 1 && <select aria-label="WAN interface" value={selected} onChange={e=>setSelected(e.target.value)}>
        {choices.map(choice=><option key={choice.id} value={choice.name}>{choice.name}</option>)}
      </select>}
    </section>
    <SourceDashboardPage key={active.id} dashboardType="network-wan" wanSeries={active.name} wanSeriesId={active.id}/>
  </>;
}
