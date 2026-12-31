import { useEffect, useMemo, useRef, useState } from "react";
import { Activity, ArrowDownRight, ArrowUpRight, BrainCircuit, ChevronLeft, ChevronRight, CircleHelp, Database, Download, Pin, Radio, RefreshCw, Users, Waves, X } from "lucide-react";
import { fetchJson, setDashboardApiToken } from "./api/client";
import { ModelEvidence, modelKeys, modelColors, selectModels,
  type ModelBand, type SeriesSelection } from "./ModelEvidence";
import "@fontsource-variable/vazirmatn";
import "./NetworkMonitor.css";
import { changeLabel, MomentCard } from "./ChartInspector";

type Point = {
  referenceSource?:string;
  review?: {change:{side:number;pct:number|null}|null;lastWeek:number|null;weekPct:number|null;models:Record<string,number>;
    bands?:Record<string,ModelBand>;unavailable?:string[]};
  t: number; raw: number | null; value: number | null; mid: number | null;
  lo: number | null; hi: number | null; weeks: number; mode: string;
  state: "inside" | "above" | "below" | "warmup" | "forecast" | "missing"; step: number;
};
type Episode = {
  start: number; last: number; side: "above" | "below"; returned: number | null;
  count: number; peak: number; peak_t: number; kind: string; end: "open" | "gap" | "returned" | "switched";
};
type Feed = {
  id: string; graph_name?: string; semantic?: string | null; unit?: string | null;
  status: string; points: Point[]; events: Episode[]; latest: number | null; error?: string;
  live?:{errors?:Record<string,string>;river?:Record<string,string>;unavailable?:boolean};
  metrics: { coverage: number | null; scored: number; missing: number; outside: number; paired: number;
    wape: number | null; naive_wape: number | null; width_pct: number | null };
};
export type Snapshot = {
  now: number; due: number; start: number; end: number; step: number; lag: number; grace: number;
  historical: boolean; example: boolean; items: Feed[];
  config: { history_weeks: number; minimum_weeks: number; target_coverage: number;
    sustained_slots: number; forecast_slots: number; calibration_days: number };
};
declare global { interface Window { trafficSamples?: Record<number, Snapshot> } }
const demo = window.trafficSamples;
const spans = [1, 3, 6, 12, 24, 48, 168];
const states = { above: "بالای باند", below: "پایین باند", inside: "داخل باند", missing: "داده نرسیده", warmup: "یادگیری اولیه", forecast: "پیش‌بینی" };
const ends = { open: "هنوز خارج", gap: "وقفه در داده", switched: "عبور به سمت دیگر", returned: "بازگشته" };
const digits = new Intl.NumberFormat("fa-IR", { maximumFractionDigits: 1 });
const clock = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Tehran", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
const withSeconds = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Tehran", hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" });
const dateLabel = new Intl.DateTimeFormat("fa-IR", { timeZone: "Asia/Tehran", month: "short", day: "numeric" });
const weekday = new Intl.DateTimeFormat("fa-IR", { timeZone: "Asia/Tehran", weekday: "long", month: "long", day: "numeric" });
const pct = (n: number | null) => n == null ? "—" : n.toFixed(2) + "%";
const traffic = (s: Feed) => s.semantic ? /traffic|bandwidth/i.test(s.semantic) : s.unit === "bps" ? true : /traffic|bandwidth/i.test(s.graph_name || s.id);
const title = (s: Feed) => s.graph_name || (traffic(s) ? "پهنای باند" : "تعداد سشن");
const number = (v: number | null, isTraffic: boolean, precision = 2) => {
  if (v === null) return "—";
  if (!isTraffic) return Math.round(v).toLocaleString("en-US");
  const i = v >= 1e12 ? 4 : v >= 1e9 ? 3 : v >= 1e6 ? 2 : v >= 1e3 ? 1 : 0;
  return (v / 1000 ** i).toFixed(precision) + " " + ["bps", "Kbps", "Mbps", "Gbps", "Tbps"][i];
};
const compact = (v: number, bits: boolean) => {
  const n = v >= 1e12 ? 4 : v >= 1e9 ? 3 : v >= 1e6 ? 2 : v >= 1e3 ? 1 : 0;
  return +(v / 1000 ** n).toPrecision(4) + ["", "K", "M", "G", "T"][n] + (bits ? "b/s" : "");
};
const selectTime = (t: number, s: Snapshot) => s.end - s.start > 23 * 3600000 ? dateLabel.format(t) + " · " + clock.format(t) : clock.format(t);

function useMonitor(hours: number, end: number | null, refresh: number) {
  const [data, setData] = useState<Snapshot | null>(demo?.[hours] ?? null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(!demo);
  useEffect(() => {
    if (demo) return;
    const controller = new AbortController();
    let timer: number;
    let busy = false;
    const run = async () => {
      if (controller.signal.aborted || busy || document.hidden) return;
      busy = true;
      setBusy(true);
      try {
        const result = await fetchJson<Snapshot>("/api/network-monitor?hours=" + hours + (end ? "&end_ms=" + end : ""), controller.signal);
        if (controller.signal.aborted) return;
        setData(result);
        setError("");
      } catch (e) {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e));
      } finally {
        busy = false;
        if (!controller.signal.aborted) {
          setBusy(false);
          if (!end && !document.hidden) timer = window.setTimeout(run, 10000);
        }
      }
    };
    const visibility = () => { clearTimeout(timer); if (!document.hidden) void run(); };
    document.addEventListener("visibilitychange", visibility);
    void run();
    return () => { controller.abort(); clearTimeout(timer); document.removeEventListener("visibilitychange", visibility); };
  }, [hours, end, refresh]);
  return { data: demo?.[hours] ?? data, error, busy };
}

function paths(points: Point[], x: (v: number) => number, y: (v: number) => number) {
  // Contiguous runs only. SVG must never bridge an absent sample.
  const shape = (field: "value" | "mid" | "hi" | "lo", kind: "actual" | "forecast" | "history", area = false) => {
    let path = "";
    let bottom: string[] = [];
    let move = true;
    const finish = () => {
      if (area && bottom.length) path += bottom.reverse().join("") + "Z";
      bottom = [];
      move = true;
    };
    points.forEach((p, i) => {
      if (i && (p.t-points[i-1].t!==120000 ||
          (field!=="value" && p.referenceSource!==points[i-1].referenceSource))) finish();
      const v = p[field];
      if (v === null || p.state === "missing" || (kind === "forecast" && !p.step && !points[i + 1]?.step) || (kind === "history" && p.step)) {
        finish();
        return;
      }
      const left = x(p.t).toFixed(2);
      path += (move ? "M" : "L") + left + "," + y(v).toFixed(2);
      if (area && p.lo !== null) bottom.push("L" + left + "," + y(p.lo).toFixed(2));
      move = false;
    });
    finish();
    return path;
  };
  return {
    area: shape("hi", "history", true), futureArea: shape("hi", "forecast", true),
    hi: shape("hi", "history"), lo: shape("lo", "history"),
    center: shape("mid", "history"), forecast: shape("mid", "forecast"),
    signal: shape("value", "actual"),
  };
}

type Inspect = { focus: number | null; locked: boolean; onHover: (t: number | null) => void; onPin: (t: number | null) => void };
type Layers = { predictions:boolean; centers:boolean; exits:boolean };
function Plot({ s, feed, focus, onHover, onPin, locked, showBand, selection, layers }: Inspect & {
  s: Snapshot; feed: Feed; showBand: boolean; selection:SeriesSelection; layers:Layers }) {
  const container = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(1100);
  useEffect(() => {
    const el = container.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(250, Math.floor(entry.contentRect.width))));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const height = width > 600 ? 232 : 212;
  const g = useMemo(() => {
    const left = width > 550 ? 75 : 60, right = width - 14, top = 12, bottom = height - 25;
    const stop = Math.max(s.end, ...s.items.map(f => f.points.at(-1)?.t ?? 0));
    const step = (right - left) * s.step / Math.max(s.step, stop - s.start);
    const x = (t: number) => left + (t - s.start) / s.step * step;
    const enabled = modelKeys.filter(k=>selection[k]);
    const vals = feed.points.flatMap(p => {
      if (p.state==="missing") return [];
      const bounds = enabled.flatMap(k=>{
        const b=p.review?.bands?.[k];
        return b ? [b.lower,b.upper,layers.predictions?b.mid:null] : [];
      });
      return [p.value,p.mid,...(showBand?[p.lo,p.hi]:[]),...bounds].filter((v):v is number=>v!=null);
    });
    const high = vals.length ? vals.reduce((a,b)=>Math.max(a,b)) : 1;
    const low = vals.length ? vals.reduce((a,b)=>Math.min(a,b)) : 0;
    const pad = Math.max(1, high - low, high * .02) * .095;
    const min = Math.max(0, low - pad), max = high + pad;
    const y = (v: number) => bottom - (v - min) / (max - min) * (bottom - top);
    const yTicks = Array.from({ length: 5 }, (_, i) => min + (max - min) * i / 4);
    const interval = [5, 10, 15, 30, 60, 120, 180, 240, 360, 720, 1440, 2880, 4320, 10080].find(m =>
      (stop - s.start) / (m * 60000) <= Math.max(2, (right - left) / 82)) ?? 10080;
    const tick = interval * 60000, offset = 210 * 60000;
    const times = [];
    for (let t = Math.ceil((s.start + offset) / tick) * tick - offset; t < stop; t += tick)
      if (x(t) < right - 14) times.push(t);
    const points = feed.points;
    const origin = points.find(p => p.step === 1)?.t;
    const latest = points.find(p => p.t === feed.latest);
    const returns = new Set(feed.events.map(e => e.returned));
    const markers = points.filter((p, i) => p.value !== null && (returns.has(p.t) || p.state === "above" || p.state === "below" ||
      (points[i - 1]?.value == null && points[i + 1]?.value == null)));
    const overlays = enabled.map(k=>{
      const curve=points.map(p=>{
        const b=p.review?.bands?.[k];
        return {...p, step:0, referenceSource:b?.origin_context?.reference_source, hi:b?.upper??null, lo:b?.lower??null,
          mid:b?.normal??null, value:layers.predictions ? b?.mid??null : null};
      });
      return {k, path:paths(curve,x,y)};
    });
    return { left, right, top, bottom, step, x, y, yTicks, times, stop, origin, latest, returns, markers, overlays, path: paths(points, x, y) };
  }, [s, feed, width, height, selection, showBand, layers.predictions]);
  const { left, right, top, bottom, step, x, y, yTicks, times, stop, origin, latest, returns, markers, path } = g;
  const byTime = useMemo(()=>new Map(feed.points.map(p=>[p.t,p] as const)),[feed.points]);
  const hovered = focus == null ? undefined : byTime.get(focus);
  const metric = (v:number|null)=>number(v,traffic(feed));
  const target = (clientX: number) => {
    const rect = container.current?.getBoundingClientRect();
    const local = rect?.width ? (clientX-rect.left)*width/rect.width : 0;
    return s.start + Math.round((Math.max(left, Math.min(right, local)) - left) / step) * s.step;
  };
  return <div ref={container} className="nm-plot moment-plot" dir="ltr">
    <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`} tabIndex={0} role="group"
      aria-label={title(feed) + "، با کلیدهای جهت‌دار زمان را تغییر دهید"}
      onPointerMove={e => { if (!locked && e.pointerType !== "touch") onHover(target(e.clientX)); }}
      onPointerLeave={() => { if (!locked) onHover(null); }}
      onClick={e => { e.currentTarget.focus({preventScroll: true}); const t = target(e.clientX); onPin(locked && focus === t ? null : t); }}
      onKeyDown={e => {
        if (e.key === "Escape") onPin(null);
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          onPin(Math.min(stop, Math.max(s.start, (focus ?? s.end) + (e.key === "ArrowLeft" ? -s.step : s.step))));
        }
      }}>
      {origin && <rect x={x(origin - s.step)} width={Math.max(0, right - x(origin - s.step))} y={top} height={bottom-top} fill="#f6f2ff"/>}
      {times.map(t => <g key={t}><line x1={x(t)} x2={x(t)} y1={top} y2={bottom} className="nm-grid"/>
        <text x={x(t)} y={bottom+18} textAnchor="middle">{stop - s.start >= 3 * 86400000 ? dateLabel.format(t) : clock.format(t)}</text></g>)}
      {yTicks.map(v => <g key={v}><line x1={left} x2={right} y1={y(v)} y2={y(v)} className="nm-grid"/>
        <text x={left-10} y={y(v)+3.5} textAnchor="end">{compact(v, traffic(feed))}</text></g>)}
      {feed.points.map(p => p.state === "missing" || p.mode === "event" ?
        <rect key={p.t} x={Math.max(left, x(p.t)-step/2)} y={top} width={Math.max(1, step+.2)} height={bottom-top}
          fill={p.state === "missing" ? "#c4cad3" : "#fde9c7"} opacity=".53"/> : null)}
      {showBand && <><path d={path.area} fill="#cbe4ff" opacity=".77"/><path d={path.hi + path.lo} className="nm-bound"/>
        <path d={path.futureArea} fill="#ddd2ff" opacity=".87"/></>}
      <path d={path.center} fill="none" stroke="#475569" strokeWidth="1.25" strokeDasharray="4 3"/>
      {g.overlays.map(({k,path:curve})=><g key={k} stroke={modelColors[k]} fill="none">
        <path d={curve.lo+curve.hi} strokeWidth="1.35" strokeDasharray="3 2"/>
        {layers.centers && <path d={curve.center} strokeWidth="1.25" strokeDasharray="7 3"/>}
        {layers.predictions && <path d={curve.signal} strokeWidth="1.6"/>}
      </g>)}
      <path d={path.signal} fill="none" stroke="var(--signal)" strokeWidth="1.85" strokeLinejoin="round" strokeLinecap="round"/>
      <path d={path.forecast} fill="none" stroke="#7942df" strokeWidth="2.1" strokeDasharray="5 3"/>
      {origin && <line x1={x(origin-s.step)} x2={x(origin-s.step)} y1={top} y2={bottom} stroke="#8b70c3" strokeDasharray="2 3"/>}
      {latest?.value != null && <circle cx={x(latest.t)} cy={y(latest.value)} r="4.5" fill="var(--signal)" stroke="white" strokeWidth="1.5"/>}
      {markers.map(p => <circle key={p.t} cx={x(p.t)} cy={y(p.value!)} r={step < 1 ? 2.2 : 3.7}
        fill={returns.has(p.t) ? "#fff" : p.state === "above" ? "#df3e4d" : p.state === "below" ? "#e2870a" : "var(--signal)"}
        stroke={returns.has(p.t) ? "#059967" : "white"} strokeWidth={returns.has(p.t) ? 2 : .7}/>)}
      {layers.exits && feed.points.map(p=>{
        if (!p.review || p.value===null) return null;
        const directions=g.overlays.length ? g.overlays.map(({k})=>p.review!.models[k]) : Object.values(p.review.models);
        if (!directions.some(Boolean)) return null;
        return <g key={"event"+p.t}>{[1,-1].map(side=>directions.includes(side) ?
          <circle key={side} cx={x(p.t)} cy={y(p.value!)} r={(step<1?3:5.5)+(side<0 && directions.includes(1)?2:0)}
            fill="none" stroke={side>0?"#dc2626":"#7c3aed"} strokeWidth={1.6}/> : null)}</g>;
      })}
      {feed.points.map(p=>p.review?.change && p.value!==null ?
        <rect key={"change"+p.t} x={x(p.t)-3} y={y(p.value)-3} width={6} height={6}
          fill={p.review.change.side>0?"#f97316":"#0284c7"} stroke="white"/>:null)}
      {focus !== null && focus >= s.start && focus <= stop && <g>
        <line x1={x(focus)} x2={x(focus)} y1={top} y2={bottom} stroke="#263852" strokeDasharray="3 2"/>
        {hovered && (hovered.value ?? hovered.mid) !== null && hovered.state !== "missing" && <circle cx={x(focus)} cy={y((hovered.value ?? hovered.mid)!)} r="5" stroke="#182c46" fill="white" strokeWidth="2"/>}
        <g transform={`translate(${Math.min(right-27, Math.max(left+27, x(focus)))},${bottom+13})`}>
          <rect x="-27" y="-10" width="54" height="21" rx="4" fill="#182c46"/><text textAnchor="middle" y="4" style={{fill:"#fff"}}>{clock.format(focus)}</text>
        </g>
      </g>}
    </svg>
    {focus!=null && focus>=s.start && focus<=stop && <MomentCard time={focus} right={x(focus)<width/2}
      pinned={locked} status={hovered ? states[hovered.state] : "بدون داده"}
      rows={hovered && hovered.state!=="missing" ? [
        {label:"واقعی",value:metric(hovered.value),color:"#3b82f6"},
        {label:"تغییر دو دقیقه‌ای",value:changeLabel(hovered.value,byTime.get(focus-s.step)?.value)},
        {label:"انتظار پایش",value:metric(hovered.mid),color:"#2dd4bf"},
        ...(showBand && hovered.lo!=null && hovered.hi!=null ?
          [{label:"باند پایش",value:`${metric(hovered.lo)} – ${metric(hovered.hi)}`}] : []),
        ...(hovered.review?.lastWeek!=null ?
          [{label:"هفتهٔ قبل",value:metric(hovered.review.lastWeek),note:pct(hovered.review.weekPct)}] : []),
      ] : []}/>}
  </div>;
}

function BandCard({ s, feed, inspect, showBand }: { s: Snapshot; feed: Feed; inspect: Inspect; showBand: boolean }) {
  const [selection,setSelection]=useState<SeriesSelection>({});
  const [layers,setLayers]=useState<Layers>({predictions:true, centers:true, exits:true});
  const scores=useMemo(()=>Object.fromEntries(modelKeys.map(k=>{
    let n=0, inside=0, amount=0, error=0, forecast_n=0;
    for (const point of feed.points) {
      const b=point.review?.bands?.[k];
      if (!b?.published || b.pending || point.value==null) continue;
      forecast_n++;
      if (b.side!=null) {
        n++;
        if (!b.side) inside++;
      }
      amount+=point.value;
      error+=Math.abs(b.mid-point.value);
    }
    return [k,{n,coverage:n?inside/n:null,forecast_n,forecast_wape:amount?100*error/amount:null}];
  })),[feed.points]);
  const current = feed.points.find(p => p.t === feed.latest);
  const p = inspect.focus === null ? current : feed.points.find(p => p.t === inspect.focus);
  const bits = traffic(feed), m = feed.metrics;
  const n = (v: number | null) => number(v, bits);
  const label = feed.status === "late" ? "تأخیر منبع" : feed.status === "waiting" ? "در انتظار نمونه" : current ? states[current.state] : "بدون داده";
  const badge = feed.status === "current" ? current?.state : "waiting";
  return <article className={"nm-card " + (bits ? "nm-traffic" : "nm-sessions")}>
    <header>
      <span className="nm-icon">{bits ? <Waves/> : <Users/>}</span>
      <h2>{title(feed)}</h2>
      <b dir="ltr" className="nm-now">{n(current?.value ?? null)}</b>
      <span className={"nm-status " + badge}>{label}</span>
      {feed.latest && <span className="nm-stamp">آخرین اسلات <bdi>{selectTime(feed.latest,s)}</bdi></span>}
      <div className="nm-metrics">
        <span title="درصد نمونه‌های داخل باند از کل نمونه‌های ارزیابی‌شده">پوشش واقعی <b dir="ltr">{pct(m.coverage)}</b></span>
        <span>خارج از باند <b dir="ltr">{m.outside} / {m.scored}</b></span>
        {m.missing > 0 && <span className="nm-miss">غایب <b>{m.missing}</b></span>}
      </div>
    </header>
    {feed.points.some(pt => pt.value != null) ? <>
      <Plot s={s} feed={feed} {...inspect} showBand={showBand} selection={selection} layers={layers}/>
      <div className="nm-readout">
        {p ? <>
          <bdi>{selectTime(p.t, s)}</bdi><strong className={p.state}>{states[p.state]}</strong>
          {p.raw !== null && <span>زمان منبع <bdi>{withSeconds.format(p.raw)}</bdi></span>}
          {p.value !== null && <span>واقعی <bdi>{n(p.value)}</bdi></span>}
          {p.mid !== null && p.state !== "missing" && <>
            <span>پیش‌بینی <bdi>{n(p.mid)}</bdi></span>
            <span>باند <bdi dir="ltr">{n(p.lo)} – {n(p.hi)}</bdi></span>
            <span>{p.weeks >= s.config.minimum_weeks ? digits.format(p.weeks) + " هفتهٔ مرجع" : "روند اخیر"}</span>
          </>}
          {p.review && p.value!=null && <>
            <span>همین اسلات هفتهٔ قبل <bdi>{n(p.review.lastWeek)}</bdi> · <bdi>{pct(p.review.weekPct)}</bdi></span>
            {p.review.change && <strong>{p.review.change.side>0?"جهش":"افت"} واقعی در یک اسلات · <bdi>{pct(p.review.change.pct)}</bdi></strong>}
          </>}
          {p.value!==null && !p.review && !s.example && <span>وضعیت مدل‌ها در دسترس نیست</span>}
          {p.mode === "adjusted" && <strong>تعدیل سطح</strong>}
          {p.mode === "adapting" || p.mode === "event" ? <strong>سطح موقت</strong> : p.mode === "restored" ? <strong>پایان افزایش</strong> : null}
        </> : "داده‌ای برای این زمان وجود ندارد"}
      </div>
      {!s.example && <div className="model-layers">
        <strong>مدل‌های انتخابی · مرزها با خط‌چین کوتاه</strong>
        <label><input type="checkbox" checked={layers.predictions} onChange={()=>setLayers({...layers,predictions:!layers.predictions})}/>پیش‌بینی · پیوسته</label>
        <label><input type="checkbox" checked={layers.centers} onChange={()=>setLayers({...layers,centers:!layers.centers})}/>مرجع عادی · خط‌چین بلند</label>
        <label><input type="checkbox" checked={layers.exits} onChange={()=>setLayers({...layers,exits:!layers.exits})}/>خروج از باند {modelKeys.some(k=>selection[k])?"مدل‌های منتخب":"همهٔ مدل‌ها"}</label>
      </div>}
      {feed.live?.unavailable && <div role="status" className="nm-readout">اطلاعات وضعیت جاری مدل‌ها در دسترس نیست.</div>}
      {!s.example && <ModelEvidence bands={p?.review?.bands} value={p?.value} scores={scores}
        errors={p===current?feed.live?.errors:undefined} eligibility={p===current?feed.live?.river:undefined}
        format={n} selection={selection} onSelect={setSelection} onFocus={k=>setSelection(selectModels(k))}
        unavailable={p?.review?.unavailable} stale={!s.historical && feed.status==="late"}
        title={`${p?.step===1?"گام بعد":p?.step?"باند رخداد فقط برای گام اول صادر می‌شود":"باند رخداد"} · ${p?selectTime(p.t,s):"بدون مشاهده"} · آمار ${Math.round((s.end-s.start+s.step)/3600000)} ساعت`}/>}
    </> : <div className="nm-blank">نمونه‌ای در این بازه در دسترس نیست. وضعیت جمع‌آوری و تاریخچه را بررسی کنید.
      {feed.error && <details><summary>جزئیات منبع</summary><code dir="ltr">{feed.error}</code></details>}</div>}
  </article>;
}

function download(s: Snapshot) {
  const fields=["mid","normal","lower","upper","side","classification"] as const;
  const lines = ["series,slot_utc,source_utc,actual,forecast,lower,upper,state,mode,reference_weeks,horizon_steps,"+
    modelKeys.flatMap(k=>fields.map(f=>`${k}_${f}`)).join(",")];
  for (const f of s.items) for (const p of f.points) {
    lines.push([f.id, new Date(p.t).toISOString(), p.raw ? new Date(p.raw).toISOString() : "",
      p.value, p.mid, p.lo, p.hi, p.state, p.mode, p.weeks, p.step,
      ...modelKeys.flatMap(k=>fields.map(f=>p.review?.bands?.[k]?.[f]))].join(","));
  }
  const url = URL.createObjectURL(new Blob([lines.join("\r\n")], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url; link.download = (s.example ? "sample" : "monitor") + "-" + s.end + ".csv";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function EventLog({ s, focus }: { s: Snapshot; focus: (t: number) => void }) {
  const [filter, setFilter] = useState("all");
  const [all, setAll] = useState(false);
  const rows = s.items.flatMap(f => f.events.map(event => ({ f, event })))
    .filter(({event: e}) => filter === "all" || (filter === "long" && e.count >= 2) || e.side === filter || e.end === filter)
    .sort((a,b) => b.event.start - a.event.start);
  return <section className="nm-panel">
    <header><h2>خروج و بازگشت به باند مستقل پایش</h2><span>{digits.format(rows.length)} بازه</span>
      <select aria-label="فیلتر خروج" value={filter} onChange={e => {setFilter(e.target.value); setAll(false);}}>
        <option value="all">همهٔ خروج‌ها</option><option value="long">چند اسلاتی</option>
        <option value="above">بالای باند</option><option value="below">پایین باند</option><option value="open">هنوز خارج</option>
      </select>
      <button className="nm-export" onClick={() => download(s)}><Download size={15}/> CSV</button>
    </header>
    {!rows.length ? <p>در این بازه و فیلتر، خروجی ثبت نشده است.</p> :
      <div className="nm-scroll"><table>
        <thead><tr><th>نمودار</th><th>نوع حرکت</th><th>اولین خروج</th><th>اولین بازگشت</th><th>اسلات خارج</th><th>بیشترین فاصله از مرز</th></tr></thead>
        <tbody>{rows.slice(0, all ? rows.length : 8).map(({f,event:e}) => {
          const Icon = e.side === "above" ? ArrowUpRight : ArrowDownRight;
          const desc = e.kind === "sustained" ? "افزایش پایدار" : e.kind === "restored" ? "پایان افزایش" :
            e.side === "above" ? "بالای باند" : "پایین باند";
          return <tr key={f.id + e.start}>
            <td>{title(f)}</td><td><span className={e.side}><Icon size={16}/> {desc}</span></td>
            <td><button onClick={() => focus(Math.max(e.start, s.start))}>{e.start < s.start ? "پیش از بازه · " : ""}{selectTime(e.start,s)}</button></td>
            <td>{e.returned ? <button onClick={() => focus(e.returned!)}>{selectTime(e.returned,s)}</button> : ends[e.end]}</td>
            <td>{digits.format(e.count)}</td>
            <td><button dir="ltr" onClick={() => focus(Math.max(e.peak_t,s.start))}>{number(e.peak, traffic(f))} · {clock.format(e.peak_t)}</button></td>
          </tr>;
        })}</tbody>
      </table></div>}
    {rows.length > 8 && <button className="nm-more" onClick={() => setAll(!all)}>{all ? "نمایش کمتر" : "نمایش همهٔ بازه‌ها"}</button>}
  </section>;
}

export function NetworkMonitor({ navigate }: { navigate: (page: "history" | "dashboard" | "sentra") => void }) {
  const [hours, setHours] = useState(12);
  const [end, setEnd] = useState<number | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  const [requestedPin, setPin] = useState<number | null>(null);
  const [guide, setGuide] = useState(false);
  const [showBand, setShowBand] = useState(true);
  const { data: s, error, busy } = useMonitor(hours, end, refresh);
  const reset = () => { setPin(null); setHover(null); };
  const pin = useMemo(()=>s && requestedPin != null && requestedPin>=s.start &&
    s.items.some(item=>item.points.some(point=>point.t===requestedPin)) ? requestedPin : null,[s,requestedPin]);
  const inspect: Inspect = { focus: pin ?? hover, locked: pin !== null, onHover: setHover, onPin: (t) => {setHover(null); setPin(t);} };
  const move = (direction: number) => {
    if (!s) return;
    const target = s.end + direction * hours * 3600000;
    setEnd(target >= s.due ? null : target);
    reset();
  };
  const mode = demo ? "نمونهٔ آزمایشی" : error ? "خطای اتصال" : s?.historical ? "تاریخچه" :
    !s || !s.items.some(f => f.latest) ? "در انتظار داده" : s.items.some(f => ["late","empty"].includes(f.status)) ? "داده ناقص" : "زنده";
  return <div className="nm" dir="rtl" lang="fa">
    <nav>
      <div className="nm-wrap">
        <div className="nm-brand" dir="ltr"><Activity strokeWidth={2.6} size={24}/><span>TRAFFIC<b>WATCH</b></span></div>
        <strong><Radio size={17}/> پایش شبکه</strong>
        {!demo && <>
          <button className="nm-sentra" onClick={() => navigate("sentra")} title="سنترا · ربات هوشمند پایش دیتاسنتر"><BrainCircuit size={17}/> SENTRA</button>
          <button onClick={() => navigate("dashboard")}><BrainCircuit size={17}/> تحلیل مدل‌ها</button>
          <button onClick={() => navigate("history")}><Database size={16}/> بازیابی داده</button>
        </>}
        <button className="nm-help" onClick={() => setGuide(!guide)} aria-expanded={guide}><CircleHelp size={17}/> راهنما</button>
      </div>
    </nav>
    <main className="nm-wrap">
      <div className="nm-heading">
        <div><div className="nm-title"><h1>شبکهٔ شاد و روبیکا</h1><span className={"nm-live" + (mode === "زنده" ? " on" : "")}>{mode}</span></div>
          {s && <div className="nm-sub">{weekday.format(s.end)} · ساعت تهران · {s.historical ? "پایان بازه" : "زمان بررسی"} <bdi>{withSeconds.format(s.historical ? s.end : s.now)}</bdi>
            {" · "}تأخیر اسمی منبع {digits.format(s.lag/60)} دقیقه {demo && " · داده‌های ساختگی"}</div>}
        </div>
        <div className="nm-controls">
          <div className="nm-tabs" dir="ltr">{spans.map(h => <button key={h} aria-pressed={hours === h} onClick={() => { setHours(h);reset(); }}>
            {h >= 24 ? h/24+"d" : h+"h"}
          </button>)}</div>
          {!demo && <div className="nm-pager" dir="ltr">
            <button aria-label="بازه قبل" disabled={busy || !s || s.end - 3600000 * hours < s.due - 365 * 86400000} onClick={() => move(-1)}><ChevronLeft size={18}/></button>
            <button aria-label="به‌روزرسانی و بازگشت به پخش زنده" onClick={() => {setEnd(null);setRefresh(refresh+1);reset();}}><RefreshCw className={busy ? "nm-refresh" : ""} size={14}/>{end ? " زنده" : ""}</button>
            <button aria-label="بازه بعد" disabled={!end || busy} onClick={() => move(1)}><ChevronRight size={18}/></button>
          </div>}
        </div>
      </div>
      {guide && <aside className="nm-guide">
        <h2>خواندن نمودارها</h2>
        <p>حرکت نشانگر و کلیک، زمان یکسانی را روی هر دو نمودار انتخاب می‌کند. کلیدهای چپ و راست یک اسلات جابه‌جا می‌شوند. با کلید Esc انتخاب را آزاد کنید. روی زمان‌های جدول هم می‌توانید کلیک کنید.</p>
        {s && <><p>هر اسلات دو دقیقه است. ساعت منبع تا {digits.format(s.grace)} ثانیه می‌تواند دیرتر باشد. دادهٔ غایب با صفر جایگزین نمی‌شود. خط‌چین بنفش تا {digits.format(s.config.forecast_slots*2)} دقیقه پس از آخرین نمونه را از همان نقطه پیش‌بینی می‌کند. بخشی از این بازه هنوز در انتظار دریافت داده است.</p>
          <p>باند از روند اخیر و حداکثر {digits.format(s.config.history_weeks)} هفتهٔ قبل در همین روز و همین اسلات ساخته می‌شود. مربع نارنجی یا آبی تغییر سریع خود داده را نشان می‌دهد. حلقه‌های قرمز و بنفش خروج از حد بالا یا پایین باند یک مدل را نشان می‌دهند. نام مدل‌ها با انتخاب نقطه دیده می‌شود. جدول پایین عبور از باند مستقل پایش را ثبت می‌کند. تا رسیدن به {digits.format(s.config.minimum_weeks)} هفتهٔ معتبر، مبنا روند اخیر است. هدف پوشش {digits.format(s.config.target_coverage*100)}٪ است. پوشش واقعی و خطای هر سری جدا محاسبه می‌شوند.</p>
          <p>پس از دست‌کم {digits.format(s.config.sustained_slots)} اسلات افزایش نسبتاً ثابت، مدل سطح موقت را می‌پذیرد. پس‌زمینهٔ کرم این دوره را نشان می‌دهد. خروج‌های اول حفظ می‌شوند. زمان بازگشت، اولین نمونهٔ واقعی داخل باند است. بازسازی تاریخچه با ترمیم داده ممکن است تغییر کند.</p></>}
      </aside>}
      {error && <div role="alert" className="nm-error">به‌روزرسانی ناموفق بود. {s && "آخرین تصویر موفق نمایش داده می‌شود."} <bdi>{error}</bdi>
        {error.toLowerCase().includes("token") && <form onSubmit={e => {
          e.preventDefault(); setDashboardApiToken(String(new FormData(e.currentTarget).get("token") ?? ""));
          e.currentTarget.reset(); setRefresh(refresh+1);
        }}><input aria-label="توکن داشبورد" name="token" type="password" required autoComplete="off"/><button>اتصال</button></form>}
      </div>}
      {busy && s && (s.end - s.start + s.step !== hours * 3600000 || (end ?? s.due) !== s.end)
        && <div role="status" className="nm-guide">در حال دریافت بازهٔ جدید…</div>}
      {s ? <>
        <div className="nm-key">
          <span><i className="nm-line"/>واقعی</span>
          <span><i className="nm-dash"/>مقدار مورد انتظار</span>
          <button aria-pressed={showBand} onClick={() => setShowBand(!showBand)}><i className="nm-fill"/>باند مستقل پایش · هدف {digits.format(s.config.target_coverage*100)}٪</button>
          <span>در جدول هر نمودار، نام مدل برای تمرکز و تیک‌ها برای نمایش هم‌زمان باندها هستند.</span>
          {!s.historical && <span><i className="nm-purple"/>پیش‌بینی</span>}
          <span><i className="nm-red"/>خروج بالا</span><span><i className="nm-orange"/>خروج پایین</span>
          <span><i className="nm-return"/>بازگشت</span><span><i className="nm-gap"/>وقفه</span>
          {pin !== null && <button className="nm-pin" aria-label="آزاد کردن زمان انتخاب شده" onClick={reset}><Pin size={13}/>{selectTime(pin,s)}<X size={15}/></button>}
        </div>
        {s.items.map(f => <BandCard key={f.id} s={s} feed={f} inspect={inspect} showBand={showBand}/>)}
        <EventLog s={s} focus={t => {setPin(t);window.scrollTo({top:0,behavior:"smooth"});}}/>
        <section className="nm-panel nm-quality">
          <h2>ارزیابی پیش‌بینی یک اسلات جلوتر</h2>
          <p>درصد خطای مطلق وزنی (WAPE) کمتر، بهتر است. مقایسه با تکرار آخرین مقدار، فقط روی جفت‌های متوالی همین بازه و با احتساب جهش‌ها انجام می‌شود.</p>
          <div className="nm-scroll"><table><thead><tr><th>نمودار</th><th>جفت نمونه</th><th>خطای مدل</th><th>خطای تکرار آخرین مقدار</th><th>پهنای نسبی باند</th></tr></thead>
            <tbody>{s.items.map(f => <tr key={f.id}><td>{title(f)}</td><td>{digits.format(f.metrics.paired)}</td>
              <td dir="ltr">{pct(f.metrics.wape)}</td><td dir="ltr">{pct(f.metrics.naive_wape)}</td><td dir="ltr">{pct(f.metrics.width_pct)}</td></tr>)}</tbody>
          </table></div>
        </section>
      </> : !error && <div role="status" className="nm-blank">در حال خواندن تاریخچه و محاسبهٔ باندها…</div>}
    </main>
  </div>;
}
