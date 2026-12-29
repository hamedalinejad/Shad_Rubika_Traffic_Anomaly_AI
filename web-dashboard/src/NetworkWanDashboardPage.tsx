import { SourceDashboardPage } from "./SourceDashboardPage";
import { useEffect, useState } from "react";
import { errorMessage, fetchJson } from "./api/client";
import { registerWanSignals } from "./monitoredSeries";

export function NetworkWanDashboardPage() {
  const [ids, setIds] = useState<string[]>([]);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    const request = new AbortController();
    fetchJson<{series:string[]}>("/api/network-wan-series", request.signal).then(({series}) => {
      if (request.signal.aborted) return;
      if (!series.length) throw new Error("No WAN interfaces registered");
      registerWanSignals(series);
      setIds(series);
      setSelected(series[0]);
    }).catch(reason => { if (!request.signal.aborted) setError(errorMessage(reason)); });
    return () => request.abort();
  }, []);
  if (error) return <div role="alert">{error}</div>;
  if (!selected) return <div role="status">Loading interfaces…</div>;
  return <>
    <section className="page-heading">
      <div className="page-heading-copy"><div className="eyebrow">TRAFFIC OPERATIONS</div><h1>{selected}</h1></div>
      {ids.length > 1 && <select aria-label="WAN interface" value={selected} onChange={e=>setSelected(e.target.value)}>
        {ids.map(id=><option key={id} value={id}>{id}</option>)}
      </select>}
    </section>
    <SourceDashboardPage key={selected} dashboardType="network-wan" wanSeries={selected}/>
  </>;
}
