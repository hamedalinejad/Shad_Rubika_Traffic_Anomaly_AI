import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { LineSeries, LineStyle, type IChartApi, type ISeriesApi, type UTCTimestamp } from "lightweight-charts";
import { fetchJson } from "./api/client";
import { ModelEvidence, modelNames as names, modelKeys as keys, modelColors, classes,
  guards, selectModels, type SeriesSelection } from "./ModelEvidence";


const endings = {open:"باز در انتهای بازه",resolved:"بازگشت",gap:"وقفه داده",unknown:"باند در دسترس نیست",reversal:"تغییر جهت",reference_change:"تغییر مبنای پایش"};
const reasons:Record<string,string> = {
  insufficient_reference:"شواهد کافی برای مرجع اسلات بعد وجود ندارد",
  incompatible_weekly_prefix:"برای سطح پیش از تغییر، شواهد هفتگی سازگار کافی نیست",
  missing_previous_slot:"نمونهٔ قبلی در دسترس نبود", weekly_match:"توافق روند و دامنه با تاریخچه",
  inside_band:"داخل باند", severe_deviation:"انحراف شدید از رفتار عادی",
  weekly_match_outside_band:"خروج از باند با روند هفتگی مشابه", persistent_exit:"خروج ادامه‌دار",
  first_exit:"اولین خروج", repeated_exit:"تکرار خروج"
};
export const referenceLabels:Record<string,string> = {
  model:"پیش‌بینی همان مدل", scaled_shape:"روند هفتگی تعدیل‌شده", historical_median:"میانهٔ مستقل هفته‌ها",
  pre_shock:"سطح پیش از شوک", provisional:"در انتظار شواهد",
};
type Evidence = {l:number;u:number;mid:number;lo:number;hi:number;published:boolean;
  normal?:number;classification?:string;anomaly_reason?:string;archived_bounds?:number[];
  origin_context?:{guard_state:string;guard_age_slots:number;weekly_expected:number|null;
    reference_source?:string; weekly_source?:string;
    weekly_confidence:number;weekly_match_count:number;shadow_mid?:number|null;residual_shadow?:number|null};
  side?:number;lower?:number;upper?:number;n?:number;returned?:boolean};
type Change={t:number;side:number;before:number;value:number;pct:number|null;returned:number|null};
export type Sample = {
  change:Change|null;
  t:number;value:number;gap:boolean;lastWeek:number|null;weekPct:number|null;
  weeks:number;weeklyMedian:number|null;bands:Record<string,Evidence>;
};
type Episode = {
  model:string;start:number;end:number|null;direction:number;status:keyof typeof endings;
  peak:number;peakPct:number|null;last:number;peakValue:number;count:number;warm:boolean;
};
type Report = {sid:string;last:number|null;stale:boolean;points:Sample[];events:Episode[];
  unavailable:string[];pending:Record<string,Evidence & {t:number;pending:true}>};
const clock = new Intl.DateTimeFormat("en-GB",{timeZone:"Asia/Tehran",day:"2-digit",month:"2-digit",hour:"2-digit",minute:"2-digit"});
const time = (t:number) => Math.floor(t/1000) as UTCTimestamp;
const pct = (p:number) => (p>0 ? "+" : "") + p.toFixed(1) + "%";
const colors = ["#0f9677","#64748b","#e11d48","#7c3aed","#059669","#f97316","#0284c7"];
const edges=keys.flatMap(key=>(["lower","upper","normal"] as const).map(field=>({key,field})));
function status(b?:Evidence) {
  if (b?.side==null) return "unknown";
  return b.side>0 ? "up" : b.side<0 ? "down" : b.returned ? "resolved" : "normal";
}
const labels = {unknown:"باند رخداد موجود نیست",normal:"داخل باند",up:"رخداد افزایش",down:"رخداد افت",resolved:"بازگشت"};
const ratio=(x:number,total:number)=>total>0 ? (100*x/total).toFixed(2)+"٪" : "—";

function summarize(rows:Sample[],paired:boolean) {
  const compared = paired ? rows.filter(p=>keys.every(k=>p.bands[k]?.side!=null)) : rows;
  const byTime=new Map(compared.map(p=>[p.t,p]));
  return keys.map(k=>{
    let changes=0,hits=0,rapid=0,followed=0;
    let n=0, inside=0, width=0, abs=0, amount=0, loss=0;
    for (const p of compared) {
      const b=p.bands[k];
      if (b?.side==null || b.lower==null || b.upper==null) continue;
      n++;
      if(p.change){
        changes++;
        if(b.side===p.change.side) hits++;
        const next=byTime.get(p.t+120000)?.bands[k];
        const step=p.value-p.change.before;
        if(next?.side!=null && step!==0){
          rapid++;
          if((next.mid-b.mid)/step>=.5) followed++;
        }
      }
      if (b.side===0) inside++;
      amount+=p.value;
      abs+=Math.abs(b.mid-p.value);
      width+=b.upper-b.lower;
      loss+=b.upper-b.lower+200*Math.max(0,b.lower-p.value,p.value-b.upper);
    }
    return {k,n,inside,changes,hits,rapid,followed,coverage:ratio(inside,n),width:ratio(width,amount),
            error:ratio(abs,amount),loss:ratio(loss,amount)};
  });
}

export function useEpisodeData(sid:string|null,historical:boolean,actual:Map<number,number>,
    modelBreak?:(a:number,b:number)=>boolean) {
  const [response,setResponse] = useState<{key:string; data:Report|null}>();
  const [start,end] = useMemo(()=>{
    let first=Infinity, last=0;
    for (const t of actual.keys()) {first=Math.min(first,t);last=Math.max(last,t);}
    return [first,last];
  },[actual]);
  const key = JSON.stringify([sid,start,end,historical]);
  const report = response?.key===key ? response.data : undefined;
  useEffect(()=>{
    if (!sid || !end) return;
    const controller = new AbortController();
    let busy=false;
    const load = async()=>{
      if (busy) return;
      busy=true;
      try {
        const data = await fetchJson<Report>("/api/ai/episodes?sid="+encodeURIComponent(sid)+"&start="+start+"&end="+end,controller.signal);
        if (!controller.signal.aborted) setResponse({key,data:data.sid===sid ? data : null});
      } catch {
        if (!controller.signal.aborted) setResponse({key,data:null});
      } finally {busy=false;}
    };
    void load();
    const timer=historical ? undefined : window.setInterval(() => {
      if (document.visibilityState === "visible") load();
    },60000);
    return ()=>{controller.abort();window.clearInterval(timer);};
  },[key,sid,start,end,historical]);
  const rows = useMemo(()=>report?.points.filter(p=>{
    const v=actual.get(p.t);
    return v!==undefined && Math.abs(v-p.value)<=Math.max(1,Math.abs(v))*1e-6;
  })??[],[report,actual]);
  const index = useMemo(()=>new Map(rows.map(p=>[p.t,p])),[rows]);
  return {start,end,rows,index,report,historical,modelBreak};
}

// The focused family owns details and markers. Every envelope is independent.
export function useReviewLayers(){
  const [model,setModel]=useState("lightgbm");
  const [weekly,setWeekly]=useState(false);
  const [bands,setBands]=useState<SeriesSelection>({});
  const [centers,setCenters]=useState(false);
  const [marks,setMarks]=useState(false);
  const [raw,setRaw]=useState(true);
  return {model,setModel,weekly,setWeekly,bands,setBands,centers,setCenters,marks,setMarks,raw,setRaw};
}

export function useEpisodeReview(layers:ReturnType<typeof useReviewLayers>,chartRef:RefObject<IChartApi|null>,sid:string|null,unit:string|undefined,
    bundle:ReturnType<typeof useEpisodeData>,showObserved:boolean,eventFocus:boolean,selected:number|undefined,
    format:(value:number,unit?:string)=>string,zoom:(from:number,to:number)=>void) {
  const {start,end,rows,index,report,historical,modelBreak}=bundle;
  const {model,setModel,weekly,setWeekly,bands,setBands,centers,setCenters,marks,setMarks,raw,setRaw}=layers;
  const [paired,setPaired] = useState(false);
  const [all,setAll] = useState(false);
  const changes = useMemo(()=>rows.flatMap(p=>p.change?[p.change]:[]).reverse(),[rows]);
  const gaps = useMemo(()=>{
    const ranges:{first:number;last:number;kind:"missing"|"unverified"|"noBounds"}[]=[];
    for (const p of rows) {
      const band=p.bands[model];
      if (band?.published && band.side!=null) continue;
      const kind=!band ? "missing" : !band.published ? "unverified" : "noBounds";
      const previous=ranges.at(-1);
      if (previous?.kind===kind && previous.last+120000===p.t) previous.last=p.t;
      else ranges.push({first:p.t,last:p.t,kind});
    }
    return ranges.reverse();
  },[rows,model]);
  const [expanded,setExpanded]=useState(false);
  const scores = useMemo(()=>summarize(rows,paired),[rows,paired]);
  const lines = useRef<ISeriesApi<"Line">[]>([]);
  const last=index.get(end);
  const stale=!historical && report?.stale;
  const pending=!historical && last && !stale ? report?.pending : undefined;
  useEffect(()=>{
    const chart=chartRef.current;
    if (!chart || !sid) return;
    const palette=[...colors,...edges.map(({key})=>modelColors[key])];
    const layers=palette.map((color,i)=>chart.addSeries(LineSeries,{
      color,lineVisible:i<2 || i>=colors.length,lineWidth:i<2 ? 2 : 1,
      lineStyle:i===0 || edges[i-colors.length]?.field==="normal" ? LineStyle.Dashed : i===1 ? LineStyle.Solid : LineStyle.SparseDotted,
      pointMarkersVisible:i>=2 && i<colors.length,pointMarkersRadius:i>=5?3:5,
      lastValueVisible:false,priceLineVisible:false,crosshairMarkerVisible:false,
      visible:false,priceFormat:{type:"custom",minMove:0.000001,formatter:(p:number)=>format(p,unit)}
    }));
    lines.current=layers;
    return ()=>{
      if (chartRef.current===chart) layers.forEach(l=>chart.removeSeries(l));
      lines.current=[];
    };
  },[sid,unit,chartRef,format]);
  useEffect(()=>{
    lines.current.forEach((line,i)=>{
      const edge=edges[i-colors.length];
      const visible=edge ? !!bands[edge.key] && (edge.field!=="normal" || (centers && !(eventFocus && edge.key===model))) :
        i===0 ? weekly : i===1 ? eventFocus : (i>=5 ? raw : marks) && showObserved;
      const data:{time:UTCTimestamp;value:number;color?:string}[]=[];
      let priorSource:string|undefined;
      const append=(t:number,value:number,color?:string,source?:string)=>{
        const before=data.at(-1);
        if ((edge || i<2) && before && ((modelBreak ? modelBreak(before.time,time(t)) :
            time(t)-before.time!==120) || source!==priorSource)) before.color="transparent";
        priorSource=source;
        data.push({time:time(t),value,...(color ? {color} : {})});
      };
      if (visible) {
        for (const p of rows) {
          const b=p.bands[edge?.key??model];
          const priorLength=data.length;
          if (edge) {
            const v=b?.[edge.field];
            if (b?.side!=null && v!=null) append(p.t,v,undefined,b.origin_context?.reference_source);
          } else if (i>=5) {
            if (p.change?.side===(i===5?1:-1)) append(p.t,p.value);
          } else if (i>=2) {
            if (status(b)===["up","down","resolved"][i-2]) append(p.t,p.value,i===4 ? undefined : classes[b?.classification??""]?.[1]);
          } else {
            const v=i===0 ? p.lastWeek : b?.side!=null ? b.normal??b.mid : null;
            if (v!=null) append(p.t,v,undefined,i===1 ? b?.origin_context?.reference_source : undefined);
          }
          // A real observation with unavailable limits must interrupt the band.
          if (modelBreak && (edge || i<2) && priorLength && (p.gap || priorLength===data.length))
            data[priorLength-1].color="transparent";
        }
        const next=pending?.[edge?.key??model];
        if ((edge || i===1) && next?.t===end+120000) {
          const v=next[edge?.field??"normal"];
          if (v!=null) append(next.t,v,undefined,next.origin_context?.reference_source);
        }
      }
      line.setData(data);
      line.applyOptions({visible});
    });
  },[sid,unit,rows,weekly,bands,centers,marks,raw,showObserved,eventFocus,model,pending,end,format,modelBreak]);
  if (!sid) return null;
  const focus=selected ? index.get(selected) : last;
  const atNext=selected===end+120000 && !!pending;
  const visibleBands=atNext ? pending : focus?.bands;
  const latest=last?.bands[model], chosen=visibleBands?.[model];
  const origin=chosen?.origin_context;
  const category=classes[chosen?.classification??""];
  const describe=(b?:Evidence)=>b?.returned ? labels.resolved : classes[b?.classification??""]?.[0]??labels[status(b)];
  const state=!end ? "بدون مشاهده" : report===undefined ? "در حال بررسی…" : !report ? "خطای دریافت" :
    !last ? "در انتظار تطبیق داده" : stale ? "داده قدیمی" : describe(latest);
  const events=(report?.events??[]).filter(e=>e.model===model &&
    (index.has(e.last) || (e.end!=null && index.has(e.end))) && (e.peak<start || index.has(e.peak))).reverse();
  const bounds=(b:Evidence)=> b.lower==null || b.upper==null ? "—" :
    [b.lower,b.normal??b.mid,b.upper].map(v=>format(v,unit)).join(" / ");
  return <section className="episode-review" dir="rtl" aria-label="بررسی مستقل رخداد هر مدل">
    <div className="episode-summary">
      <strong data-state={stale?"unknown":status(latest)} style={{color:stale?undefined:classes[latest?.classification??""]?.[1]}}><bdi>{names[model]}</bdi> · {historical?"پایان بازه":"آخرین مشاهده"} · {state}</strong>
      {last && <bdi dir="ltr">{clock.format(last.t)}</bdi>}
      <span>{report ? events.length+" دورهٔ خروج از باند" : "—"} · تهران</span>
      <label><input type="checkbox" checked={weekly} onChange={()=>setWeekly(v=>!v)}/> <b className="episode-line"/> واقعی هفتهٔ قبل</label>
      <label><input type="checkbox" checked={centers} onChange={()=>setCenters(v=>!v)}/> مرجع عادی باندهای انتخابی</label>
      <label><input type="checkbox" disabled={!showObserved} checked={marks&&showObserved} onChange={()=>setMarks(v=>!v)}/> خروج و بازگشت {names[model]}</label>
      <label><input type="checkbox" checked={raw&&showObserved} disabled={!showObserved} onChange={()=>setRaw(v=>!v)}/> تغییر سریع واقعی</label>
    </div>
    <ModelEvidence title={selected ? `نشانگر · ${clock.format(selected)}` : "آخرین مشاهده · باند رخداد با هدف ۹۹٪"}
      bands={visibleBands} value={focus?.value} stale={!!stale} unavailable={report?.unavailable}
      format={v=>format(v,unit)} selection={bands} onSelect={setBands} active={model}
      onFocus={k=>{setModel(k);setBands(selectModels(k));setMarks(true);setAll(false);}}/>
    {chosen?.classification==="REFERENCE_UNCERTAIN" && <div role="status">
      {chosen.anomaly_reason==="legacy_reference" ? "مرجع این باند قدیمی تأیید نشده و از محاسبهٔ رخداد کنار گذاشته شده است." :
        chosen.anomaly_reason==="incompatible_weekly_prefix" ? reasons.incompatible_weekly_prefix :
        "شواهد کافی برای مرجع عادی وجود ندارد. برای این زمان باند معتبر صادر نشده است."}
      {chosen.archived_bounds && <span> حدود ثبت‌شده: <bdi dir="ltr">{chosen.archived_bounds.map(v=>format(v,unit)).join(" – ")}</bdi></span>}
    </div>}
    {pending && <details className="event-comparison"><summary>باند گام بعد · {clock.format(end+120000)} تهران</summary>
      <ModelEvidence title="پیش‌بینی‌های صادرشده · در انتظار مقدار واقعی" bands={pending}
        unavailable={report?.unavailable} format={v=>format(v,unit)}/>
    </details>}
    {!!report?.unavailable.length && <span>آرشیو در دسترس نیست · {report.unavailable.map(k=>names[k]).join("، ")}</span>}
    {report && !report.unavailable.includes(model) && gaps.length>0 && <details className="event-comparison">
      <summary>{names[model]} · {gaps.length} بازه با دادهٔ واقعی و بدون ارزیابی معتبر رخداد</summary>
      <p>شکاف در نمودار صدور به معنی عادی بودن وضعیت نیست. تغییرات سریع دادهٔ واقعی جداگانه بررسی می‌شوند.</p>
      <div className="episode-list">{gaps.map(({first,last,kind})=>
        <button type="button" key={first} onClick={()=>zoom(Math.max(start,first-360000),Math.min(end,last+360000))}>
          <bdi dir="ltr">{clock.format(first)}{last!==first && ` – ${clock.format(last)}`}</bdi>
          {" · "}{(last-first)/120000+1} مشاهده · {kind==="missing" ? "پیش‌بینی یک‌گام در آرشیو نیست" :
            kind==="unverified" ? "صدور به‌موقع تأیید نشد" : "پیش‌بینی ثبت شده؛ باند معتبر نیست"}
        </button>)}</div>
    </details>}
    {changes.length>0 && <div className="direct-changes">
      <strong>تغییر سریع در دادهٔ واقعی · {changes.length}</strong>
      <div className="episode-list">
        {changes.slice(0,expanded?changes.length:3).map(c=><button type="button" key={c.t}
          style={{borderInlineStart:"4px solid "+(c.side>0?"#f97316":"#0284c7")}}
          onClick={()=>zoom(Math.max(start,c.t-1200000),Math.min(end,c.t+1200000))}>
          {c.side>0?"↑ جهش":"↓ افت"} <bdi dir="ltr">{clock.format(c.t)} · {c.pct==null?"—":pct(c.pct)}</bdi>
          {" · "}<bdi dir="ltr">{format(c.before,unit)} → {format(c.value,unit)}</bdi>
          {c.returned!=null && <> · بازگشت نزدیک سطح قبلی <bdi>{clock.format(c.returned)}</bdi></>}
        </button>)}
        {changes.length>3 && <button type="button" onClick={()=>setExpanded(v=>!v)}>{expanded?"کمتر":"نمایش همه"}</button>}
      </div>
    </div>}
    {focus ? <div className="episode-details">
      <bdi dir="ltr">{clock.format(focus.t)}</bdi>
      {focus.change && <b>{focus.change.side>0?"جهش":"افت"} در یک اسلات <bdi>{focus.change.pct==null?"—":pct(focus.change.pct)}</bdi></b>}
      {focus.gap && <b>پس از وقفهٔ داده</b>}
      <span>واقعی <bdi>{format(focus.value,unit)}</bdi></span>
      <span>همین اسلات هفتهٔ قبل <bdi>{focus.lastWeek==null?"—":format(focus.lastWeek,unit)}</bdi></span>
      {focus.weekPct!=null && <strong><bdi dir="ltr">{pct(focus.weekPct)}</bdi></strong>}
      {focus.weeklyMedian!=null && <span>میانهٔ {focus.weeks} هفته <bdi>{format(focus.weeklyMedian,unit)}</bdi></span>}
      {chosen?.side!=null && <>
        {category && <strong style={{color:category[1]}}>{describe(chosen)} · {reasons[chosen.anomaly_reason??""]}</strong>}
        <span>پیش‌بینی زندهٔ <bdi>{names[model]}</bdi> · <bdi>{format(chosen.mid,unit)}</bdi></span>
        <span>پایین / مرجع عادی / بالا <bdi dir="ltr">{bounds(chosen)}</bdi></span>
        {origin && <>
          <span>محافظ هنگام صدور: {guards[origin.guard_state]??origin.guard_state} · {origin.guard_age_slots*2} دقیقه</span>
          {origin.reference_source && <span>مبنای باند: {referenceLabels[origin.reference_source]??origin.reference_source}</span>}
          {origin.weekly_expected!=null && <span>مرجع تطبیقی <bdi>{format(origin.weekly_expected,unit)}</bdi> · {origin.weekly_match_count} هفته · اعتبار {Math.round(100*origin.weekly_confidence)}٪</span>}
          {origin.shadow_mid!=null && <span>مقایسه با مسیر قبلی <bdi>{format(origin.shadow_mid,unit)}</bdi></span>}
          {origin.residual_shadow!=null && <span>باقیماندهٔ هفتگی (آزمایشی) <bdi>{format(origin.residual_shadow,unit)}</bdi></span>}
        </>}
        <span>{(chosen.n??0)<360?"کالیبراسیون اولیه":"نمونه‌های کالیبراسیون"} · {chosen.n}</span>
      </>}
    </div> : selected && !atNext && <span>در این زمان مشاهدهٔ متناظر ثبت نشده است.</span>}
    <div className="episode-key">نقاط بزرگ: 🔵 روند هفتگی　🟡 بررسی　🟠 تغییر غیرمنتظره　🔴 افزایش غیرعادی　🟣 افت غیرعادی　🟢 بازگشت　⚪ وقفهٔ داده · نقاط کوچک: جهش یا افت واقعی. خروج از باند به‌تنهایی اختلال تأییدشده نیست.</div>
    <details className="event-comparison">
      <summary>مقایسهٔ مستقل چهار مدل در بازهٔ دریافت‌شده</summary>
      <label><input type="checkbox" checked={paired} onChange={()=>setPaired(v=>!v)}/> فقط زمان‌های مشترک چهار مدل</label>
      <div><table><thead><tr>{["مدل","نمونه","خطای WAPE","پوشش","عرض نسبی","نقاط بیرون","کشف هم‌جهت","تعقیب سریع","امتیاز بازه"].map(k=><th key={k}>{k}</th>)}</tr></thead>
      <tbody>{scores.map(s=><tr key={s.k}><th>{names[s.k]}</th><td>{s.n}</td><td>{s.error}</td><td>{s.coverage}</td>
        <td>{s.width}</td><td>{s.n ? s.n-s.inside : "—"}</td><td dir="ltr">{s.changes?s.hits+" / "+s.changes:"—"}</td>
        <td dir="ltr">{s.rapid?s.followed+" / "+s.rapid:"—"}</td><td>{s.loss}</td></tr>)}</tbody></table></div>
      <p>کشف هم‌جهت، تعداد تغییرهای سریع واقعی با خروج از مرز همان سمت است. تعقیب سریع یعنی مرکز پیش‌بینی دو دقیقه بعد، حداقل نصف تغییر واقعی را در همان جهت طی کرده است. مخرج هر ستون فقط موارد قابل سنجش است. این شاخص‌ها جای تأیید اختلال توسط کارشناس را نمی‌گیرند.</p>
      <p>فقط باندهای رخداد ثبت‌شده پیش از دریافت مقدار واقعی محاسبه می‌شوند. امتیاز کمتر بهتر است. این امتیاز هم پهنای باند و هم فاصلهٔ نقاط بیرون از مرز را در نظر می‌گیرد.</p>
    </details>
    {events.length>0 && <div className="episode-list">
      {events.slice(0,all ? 100 : 3).map(e=><button type="button" key={e.start}
        data-side={e.direction>0 ? "up" : "down"}
        onClick={()=>zoom(Math.max(start,e.start-1200000),Math.min(end,e.last+1200000))}>
        <bdi>{names[model]}</bdi> · {e.direction>0?"↑ افزایش":"↓ افت"} از <bdi>{clock.format(e.start)}</bdi>
        {" · "+e.count+" نقطه · اختلاف با مرکز در اوج "}<bdi dir="ltr">{e.peakPct==null?format(e.peakValue,unit):pct(e.peakPct)} @ {clock.format(e.peak)}</bdi>
        {" · "+endings[e.status]} {e.end && <bdi>{clock.format(e.end)}</bdi>} {e.warm && " · کالیبراسیون اولیه"}
      </button>)}
      {events.length>3 && <button type="button" onClick={()=>setAll(v=>!v)}>{all ? "نمایش کمتر" : "نمایش "+Math.min(events.length,100)+" رخداد اخیر"}</button>}
    </div>}
  </section>;
}
