import { isMonitoredSeries } from "./monitoredSeries";
import { memo, useEffect, useMemo, useRef, useState } from "react";
import { axisTime, modelGapDetector, previousSamples } from "./sampling";
import { createChart, LineSeries, LineStyle, PriceScaleMode, type MouseEventParams, type IChartApi, type Time } from "lightweight-charts";
import { changeLabel, MomentCard, useChartInspector, type DetailRow } from "./ChartInspector";

const numberFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const fmt = (value?: number, unit?: string) => {
  if (value === undefined || !Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  if (unit === "bps") {
    const divisor = magnitude >= 1e12 ? 1e12 : magnitude >= 1e9 ? 1e9 : magnitude >= 1e6 ? 1e6 : magnitude >= 1e3 ? 1e3 : 1;
    const suffix = divisor === 1e12 ? "Tb/s" : divisor === 1e9 ? "Gb/s" : divisor === 1e6 ? "Mb/s" : divisor === 1e3 ? "kb/s" : "b/s";
    return numberFormat.format(value / divisor) + " " + suffix;
  }
  if (unit === "count") {
    const divisor = magnitude >= 1e6 ? 1e6 : magnitude >= 1e3 ? 1e3 : 1;
    const suffix = divisor === 1e6 ? "M sessions" : divisor === 1e3 ? "K sessions" : "sessions";
    return numberFormat.format(value / divisor) + " " + suffix;
  }
  if (unit === "short") {
    return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 }).format(value);
  }
  return numberFormat.format(value);
};
const sourceClock = new Intl.DateTimeFormat("en-GB",{timeZone:"Asia/Tehran",hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"});
const visibleTimeFormatter = (time: Time): string => {
  if (typeof time !== "number") return String(time);
  return axisTime(time);
};

export type TelemetryLineItem = {
  maxGapSeconds?: number | null;
  key: string; label: string; color: string;
  unit?: string; semantic?: string;
  points: Array<{timestamp_ms:number;value:number;sourceTime?:number}>;
  baseline: Array<{timestamp_ms:number;value:number;low?:number|null;high?:number|null;innerLow?:number|null;innerHigh?:number|null}>;
};
type TelemetryProps = {
  series: TelemetryLineItem[];
  bands: { outer: boolean; inner: boolean; median: boolean };
  thresholds: { abovePercent: number | null; belowPercent: number | null };
  label: string;
  onNavigateWindow?: (direction: -1 | 1) => void;
  canNavigateLater?: boolean;
  windowFromMs?: number | null;
  windowToMs?: number | null;
};
function TelemetryPlot({series,bands,thresholds,label,onNavigateWindow,canNavigateLater=false,windowFromMs,windowToMs}:TelemetryProps) {
  const host=useRef<HTMLDivElement>(null), chartRef=useRef<IChartApi|null>(null);
  const visibleRangeRef=useRef<{from:Time;to:Time}|null>(null);
  const followLatestRef=useRef(true);
  const lastDataTimestampRef=useRef<number|null>(null);
  const {time, position, pinned, bind, inspect, keys, hint} = useChartInspector();
  const index = useMemo(()=>series.map(item=>({
    item,
    previous:item.maxGapSeconds ? previousSamples(item.points.map(p=>Math.floor(p.timestamp_ms/1000)*1000),item.maxGapSeconds) : null,
    actual:new Map(item.points.map(p=>[Math.floor(p.timestamp_ms/1000)*1000,p] as const)),
    baseline:new Map(item.baseline.map(p=>[Math.floor(p.timestamp_ms/1000)*1000,p] as const)),
  })),[series]);
  const [logScale,setLogScale]=useState(false);
  const logScaleRef=useRef(false);
  const baselineVisible = bands.outer || bands.inner || bands.median || thresholds.abovePercent !== null || thresholds.belowPercent !== null;
  const allTimes=useMemo(()=>Array.from(new Set([
    ...series.flatMap(s=>[...s.points,...(baselineVisible?s.baseline:[])].map(p=>p.timestamp_ms)),
    ...(typeof windowFromMs === "number" && Number.isFinite(windowFromMs) ? [windowFromMs] : []),
    ...(typeof windowToMs === "number" && Number.isFinite(windowToMs) ? [windowToMs] : []),
  ].filter(Number.isFinite))).sort((a,b)=>a-b),[series,baselineVisible,windowFromMs,windowToMs]);
  const span=allTimes.length>1?allTimes[allTimes.length-1]-allTimes[0]:0;
  const canUseLogScale = useMemo(()=> {
    const values = series.flatMap(item=>[
      ...item.points.map(p=>p.value),
      ...item.baseline.flatMap(p=>[
        ...(baselineVisible ? [p.value] : []),
        ...(bands.outer ? [p.low,p.high] : []),
        ...(bands.inner ? [p.innerLow,p.innerHigh] : []),
      ]),
    ]).filter(v=>v!=null && Number.isFinite(v));
    return values.length>0 && values.every(v=>v!=null && v>0) && (thresholds.belowPercent===null || thresholds.belowPercent<100);
  },[series,baselineVisible,bands.outer,bands.inner,thresholds.belowPercent]);
  useEffect(() => {
    if (canUseLogScale || !logScaleRef.current) return;
    logScaleRef.current = false;
    setLogScale(false);
    chartRef.current?.priceScale("right").applyOptions({ mode: PriceScaleMode.Normal, autoScale: true });
  }, [canUseLogScale]);
  useEffect(()=>{
    if(!host.current||!series.length||!allTimes.length)return;
    const chart=createChart(host.current,{autoSize:true,height:310,layout:{background:{color:"#fff"},textColor:"#52657a",fontFamily:"Inter, Segoe UI, sans-serif",fontSize:11},grid:{vertLines:{color:"#edf2f7"},horzLines:{color:"#e8eef5"}},crosshair:{mode:0,vertLine:{color:"#64748b",width:1,style:LineStyle.Dashed,labelBackgroundColor:"#334155"},horzLine:{color:"#94a3b8",width:1,style:LineStyle.Dotted,labelBackgroundColor:"#334155"}},rightPriceScale:{borderColor:"#dce5ee",autoScale:true,mode:logScaleRef.current?PriceScaleMode.Logarithmic:PriceScaleMode.Normal,scaleMargins:{top:.12,bottom:.12}},timeScale:{borderColor:"#dce5ee",timeVisible:true,secondsVisible:false,rightOffset:2,minBarSpacing:.5,tickMarkFormatter:visibleTimeFormatter},localization:{locale:"en-GB",timeFormatter:visibleTimeFormatter},handleScroll:{mouseWheel:true,pressedMouseMove:true,horzTouchDrag:true,vertTouchDrag:false},handleScale:{axisPressedMouseMove:{price:true,time:true},mouseWheel:true,pinch:true,axisDoubleClickReset:true}});
    chart.applyOptions({layout:{attributionLogo:false}});
    chartRef.current=chart;
    let baselineGap: ReturnType<typeof modelGapDetector> | undefined;
    const gapData=(rows:Array<{timestamp_ms:number;value:number}>,maxGapSeconds?:number|null)=>{
      const sorted=rows.slice().sort((a,b)=>a.timestamp_ms-b.timestamp_ms);
      const ordered=sorted.reduce<Array<{timestamp_ms:number;value:number}>>((acc,p)=>{const second=Math.floor(p.timestamp_ms/1000);if(acc.length&&Math.floor(acc[acc.length-1].timestamp_ms/1000)===second)acc[acc.length-1]=p;else acc.push(p);return acc;},[]);
      const deltas=ordered.slice(1).map((p,i)=>p.timestamp_ms-ordered[i].timestamp_ms).filter(d=>d>0).sort((a,b)=>a-b);
      const typical=deltas.length?deltas[Math.floor((deltas.length-1)/2)]:120000;
      const out:Array<{time:Time; value?:number;color?:string}>=[];
      const maxInterval=maxGapSeconds ? maxGapSeconds*1000 : Math.max(120000,typical*1.5);
      ordered.forEach((p,i)=>{
        const next = ordered[i+1];
        const gap = next && (!maxGapSeconds && baselineGap
          ? baselineGap(p.timestamp_ms,next.timestamp_ms) : next.timestamp_ms-p.timestamp_ms>maxInterval);
        out.push({time:Math.floor(p.timestamp_ms/1000) as Time,value:p.value,...(gap ? {color:"transparent"} : {})});
      });
      // Explicit whitespace anchors preserve the full requested source window.
      // Without them fitContent() compresses a 24h request to the last 5–6h if
      // the earlier portion contains no eligible samples. No values are filled.
      const firstSecond=Math.floor(ordered[0].timestamp_ms/1000);
      const lastSecond=Math.floor(ordered[ordered.length-1].timestamp_ms/1000);
      const fromSecond=typeof windowFromMs === "number" && Number.isFinite(windowFromMs)?Math.floor(windowFromMs/1000):firstSecond;
      const toSecond=typeof windowToMs === "number" && Number.isFinite(windowToMs)?Math.floor(windowToMs/1000):lastSecond;
      if(fromSecond<firstSecond)out.unshift({time:fromSecond as Time});
      if(toSecond>lastSecond)out.push({time:toSecond as Time});
      return out;
    };
    const add=(title:string,color:string,rows:Array<{timestamp_ms:number;value:number}>,width:1|2,style=LineStyle.Solid,showLastValue=false,unit?:string,maxGapSeconds?:number|null)=>{
      const clean=rows.filter(p=>Number.isFinite(p.timestamp_ms)&&Number.isFinite(p.value));
      if(!clean.length)return;
      const line=chart.addSeries(LineSeries,{title,color,lineWidth:width,lineStyle:style,priceLineVisible:false,lastValueVisible:showLastValue,crosshairMarkerVisible:showLastValue,priceFormat:{type:"custom",minMove:0.000001,formatter:(price:number)=>fmt(price,unit)}});
      line.setData(gapData(clean,maxGapSeconds));
    };
    for(const item of series){
      baselineGap = baselineVisible && item.maxGapSeconds
        ? modelGapDetector(item.points.map(p=>p.timestamp_ms),item.maxGapSeconds) : undefined;
      if(bands.outer){
        add(item.label+" 80% lower","#9ac4ee",item.baseline.filter(p=>typeof p.low==="number").map(p=>({timestamp_ms:p.timestamp_ms,value:p.low as number})),1,LineStyle.Dashed,false,item.unit);
        add(item.label+" 80% upper","#9ac4ee",item.baseline.filter(p=>typeof p.high==="number").map(p=>({timestamp_ms:p.timestamp_ms,value:p.high as number})),1,LineStyle.Dashed,false,item.unit);
      }
      if(bands.inner){
        add(item.label+" 50% lower","#4db6ac",item.baseline.filter(p=>typeof p.innerLow==="number").map(p=>({timestamp_ms:p.timestamp_ms,value:p.innerLow as number})),1,LineStyle.Dotted,false,item.unit);
        add(item.label+" 50% upper","#4db6ac",item.baseline.filter(p=>typeof p.innerHigh==="number").map(p=>({timestamp_ms:p.timestamp_ms,value:p.innerHigh as number})),1,LineStyle.Dotted,false,item.unit);
      }
      if(bands.median)add(item.label+" median","#c026d3",item.baseline.map(p=>({timestamp_ms:p.timestamp_ms,value:p.value})),2,LineStyle.Dashed,true,item.unit);
      if(thresholds.abovePercent!==null)add("Upper threshold","#d97706",item.baseline.map(p=>({timestamp_ms:p.timestamp_ms,value:p.value+Math.abs(p.value)*thresholds.abovePercent!/100})),1,LineStyle.LargeDashed,false,item.unit);
      if(thresholds.belowPercent!==null)add("Lower threshold","#dc6b6b",item.baseline.map(p=>({timestamp_ms:p.timestamp_ms,value:p.value-Math.abs(p.value)*thresholds.belowPercent!/100})),1,LineStyle.LargeDashed,false,item.unit);
      // Observed telemetry is deliberately added last so it remains visible
      // when it overlaps the expected curve or prediction-band boundaries.
      add(item.label,item.color,item.points,2,LineStyle.Solid,true,item.unit,item.maxGapSeconds);
    }
    const savedRange=visibleRangeRef.current;
    const previousLastTimestamp=lastDataTimestampRef.current;
    const currentLastTimestamp=allTimes[allTimes.length-1] ?? null;
    const wasFollowingLatest=followLatestRef.current;
    if(savedRange){
      try{
        if(wasFollowingLatest && previousLastTimestamp !== null && currentLastTimestamp !== null && currentLastTimestamp > previousLastTimestamp){
          const shiftSeconds=(currentLastTimestamp-previousLastTimestamp)/1000;
          chart.timeScale().setVisibleRange({
            from:(Number(savedRange.from)+shiftSeconds) as Time,
            to:(Number(savedRange.to)+shiftSeconds) as Time,
          });
          followLatestRef.current=true;
        }else{
          chart.timeScale().setVisibleRange(savedRange);
        }
      }catch{chart.timeScale().fitContent();visibleRangeRef.current=null;followLatestRef.current=true;}
    }else{
      chart.timeScale().fitContent();
      followLatestRef.current=true;
    }
    lastDataTimestampRef.current=currentLastTimestamp;
    const updateFollowState=()=>{
      const visible=chart.timeScale().getVisibleRange();
      const latestSeconds=currentLastTimestamp === null ? null : currentLastTimestamp/1000;
      followLatestRef.current=Boolean(
        visible && latestSeconds !== null && Number(visible.to) >= latestSeconds-240,
      );
    };
    chart.timeScale().subscribeVisibleLogicalRangeChange(updateFollowState);
    const unbind = bind(chart);
    const cross=(p:MouseEventParams<Time>)=>inspect(p.point && typeof p.time==="number" ? p.time*1000 : null);
    chart.subscribeCrosshairMove(cross);
    return()=>{
      const range=chart.timeScale().getVisibleRange();
      if(range)visibleRangeRef.current=range;
      const latestSeconds=currentLastTimestamp === null ? null : currentLastTimestamp/1000;
      followLatestRef.current=Boolean(
        range && latestSeconds !== null && Number(range.to) >= latestSeconds-240,
      );
      lastDataTimestampRef.current=allTimes[allTimes.length-1] ?? lastDataTimestampRef.current;
      chart.timeScale().unsubscribeVisibleLogicalRangeChange(updateFollowState);
      unbind();chart.unsubscribeCrosshairMove(cross);chart.remove();chartRef.current=null;
    };
  },[series,bands,thresholds,baselineVisible,allTimes,windowFromMs,windowToMs,bind,inspect]);
  const toggleLogScale = () => {
    if (!canUseLogScale) return;
    const next = !logScaleRef.current;
    logScaleRef.current = next;
    setLogScale(next);
    chartRef.current?.priceScale("right").applyOptions({
      mode: next ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
      autoScale: true,
    });
  };
  const zoom=(factor:number)=>{const c=chartRef.current,r=c?.timeScale().getVisibleRange();if(!c||!r||typeof r.from!=="number"||typeof r.to!=="number")return;const mid=(r.from+r.to)/2,half=(r.to-r.from)*factor/2;c.timeScale().setVisibleRange({from:Math.max(allTimes[0]/1000,mid-half) as Time,to:Math.min(allTimes[allTimes.length-1]/1000,mid+half) as Time});};
  const rows: DetailRow[] = [];
  if(time!=null) for(const {item,actual,baseline,previous} of index){
    const point = actual.get(time), ref = baseline.get(time);
    const metric = (v?:number|null)=>fmt(v??undefined,item.unit);
    rows.push({label:item.label,color:item.color,value:metric(point?.value)});
    if(point?.sourceTime!=null && point.sourceTime!==time) rows.push({label:"زمان منبع",value:sourceClock.format(point.sourceTime)});
    if(isMonitoredSeries(item.key) && point) {
      const prior = previous ? previous.get(time) : time-120000;
      if (prior != null) rows.push({label:previous ? `تغییر در ${(time-prior)/1000} ثانیه` : "تغییر دو دقیقه‌ای",value:changeLabel(point.value,actual.get(prior)?.value)});
    }
    if(!ref || !baselineVisible) continue;
    rows.push({label:"مبنا",value:metric(ref.value),color:"#c026d3"});
    if(point) rows.push({label:"اختلاف واقعی با مبنا",value:changeLabel(point.value,ref.value)});
    if(bands.inner) rows.push({label:"باند داخلی",color:"#4db6ac",value:`${metric(ref.innerLow)} – ${metric(ref.innerHigh)}`});
    if(bands.outer) rows.push({label:"باند بیرونی",color:"#9ac4ee",value:`${metric(ref.low)} – ${metric(ref.high)}`});
    if(thresholds.abovePercent!=null) rows.push({label:"آستانهٔ بالا",color:"#d97706",value:metric(ref.value+Math.abs(ref.value)*thresholds.abovePercent/100)});
    if(thresholds.belowPercent!=null) rows.push({label:"آستانهٔ پایین",color:"#dc6b6b",value:metric(ref.value-Math.abs(ref.value)*thresholds.belowPercent/100)});
  }
  return <section className="formula-v3-pro-chart" aria-label={"Interactive line chart for "+label}>
    <div className="formula-v3-pro-toolbar"><span className="formula-v3-z-heading">TELEMETRY · LINE SERIES · VISIBLE-RANGE AUTOSCALE</span><div className="formula-v3-chart-actions">{onNavigateWindow&&<><button type="button" onClick={()=>onNavigateWindow(-1)} title="Load the previous full source window">Earlier data</button><button type="button" disabled={!canNavigateLater} onClick={()=>onNavigateWindow(1)} title="Load the next full source window">Later data</button></>}<button type="button" onClick={()=>zoom(.65)}>Time +</button><button type="button" onClick={()=>zoom(1.55)}>Time −</button><button type="button" onClick={()=>chartRef.current?.priceScale("right").applyOptions({autoScale:true})}>Fit Y</button><button type="button" className={logScale?"is-active":""} aria-pressed={logScale} disabled={!canUseLogScale} title={canUseLogScale?"Logarithmic Y scale · equal percentage changes use equal vertical distance":"Log scale requires positive plotted values and a lower threshold below 100%"} onClick={toggleLogScale}>Log Y</button><button type="button" onClick={()=>{followLatestRef.current=true;chartRef.current?.timeScale().fitContent();}}>Reset</button></div></div>
    {hint}
    <div className="moment-plot" tabIndex={0} role="group" aria-label={label}
      onPointerDownCapture={e=>e.currentTarget.focus({preventScroll:true})}
      onKeyDown={e=>keys(e,chartRef.current)}>
      <div ref={host} className="formula-v3-pro-canvas"/>
      {time!=null && position && <>
        {pinned && <div className="moment-pin" style={{left:position.x}}/>}
        <MomentCard time={time} pinned={pinned} right={position.right} rows={rows}/>
      </>}
    </div>
    <small className="formula-v3-pro-foot">{allTimes.length.toLocaleString("en-US")} timestamps · {span>0?(span/3600000).toFixed(2)+" hours loaded":"single timestamp"} · no candle aggregation · line gaps preserved · wheel/pinch zoom · drag pan</small>
  </section>;
}

// Status and AI refreshes rebuild the parent props even when the plot is unchanged.
export const TelemetryLineChart = memo(TelemetryPlot, (a,b) =>
  a.label===b.label && a.onNavigateWindow===b.onNavigateWindow && a.canNavigateLater===b.canNavigateLater &&
  a.windowFromMs===b.windowFromMs && a.windowToMs===b.windowToMs &&
  a.bands.inner===b.bands.inner && a.bands.outer===b.bands.outer && a.bands.median===b.bands.median &&
  a.thresholds.abovePercent===b.thresholds.abovePercent && a.thresholds.belowPercent===b.thresholds.belowPercent &&
  a.series.length===b.series.length && a.series.every((s,i)=>{
    const t=b.series[i];
    return s.key===t.key && s.label===t.label && s.color===t.color && s.unit===t.unit &&
      s.semantic===t.semantic && s.maxGapSeconds===t.maxGapSeconds &&
      s.points.length===t.points.length && s.baseline.length===t.baseline.length &&
      s.points.every((p,j)=>{
        const q=t.points[j];
        return p.timestamp_ms===q.timestamp_ms && p.sourceTime===q.sourceTime && p.value===q.value;
      }) && s.baseline.every((p,j)=>{
        const q=t.baseline[j];
        return p.timestamp_ms===q.timestamp_ms && p.value===q.value && p.low===q.low && p.high===q.high &&
          p.innerLow===q.innerLow && p.innerHigh===q.innerHigh;
      });
  }));
