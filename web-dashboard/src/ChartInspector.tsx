import { useCallback, useRef, useState, type KeyboardEvent } from "react";
import type { IChartApi, Logical, MouseEventParams, Time, UTCTimestamp } from "lightweight-charts";
import "./ChartInspector.css";

const clock = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Tehran", year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});

export function changeLabel(value?: number | null, base?: number | null) {
  if (value == null || base == null || base === 0 || !Number.isFinite(value + base)) return "—";
  const delta = 100 * (value - base) / Math.abs(base);
  return `${delta > 0 ? "+" : ""}${delta.toFixed(2)}%`;
}

export type DetailRow = { label: string; value: string; color?: string; note?: string };

export function MomentCard({ time, right, pinned, rows, status }: {
  time: number; right: boolean; pinned: boolean; rows: DetailRow[]; status?: string;
}) {
  return <div dir="rtl" className={`moment-card ${right ? "at-right" : ""}`} role="tooltip">
    <div className="moment-date"><bdi dir="ltr">{clock.format(time)}</bdi><span>{pinned ? "ثابت · تهران" : "تهران"}</span></div>
    {rows.map(({label, value, color, note}, i) => <div className="moment-row" key={`${label}-${i}`}>
      <i style={{background:color ?? "#94a3b8"}}/><span dir="auto">{label}</span>
      <bdi dir="ltr">{value}</bdi>{note && <small dir="ltr">{note}</small>}
    </div>)}
    {status && <div className="moment-status">{status}</div>}
  </div>;
}

// Keep only the time, never a copy of the values from a previous refresh.
export function useChartInspector() {
  const [hover, setHover] = useState<number | null>(null);
  const [pin, setPin] = useState<number | null>(null);
  const [position, setPosition] = useState<{x:number;right:boolean} | null>(null);
  const fixed = useRef<number | null>(null);
  const move = useRef<(time: number | null) => void>(() => {});
  const select = useCallback((time: number | null) => {
    fixed.current = time;
    setPin(time);
    setHover(null);
    move.current(time);
  }, []);
  const inspect = useCallback((time: number | null) => {
    if (fixed.current != null) return;
    setHover(time);
    move.current(time);
  }, []);
  const click = useCallback((event: MouseEventParams<Time>) => {
    if (typeof event.time !== "number" || !event.point) return;
    const time = event.time * 1000;
    select(fixed.current === time ? null : time);
  }, [select]);
  const bind = useCallback((chart: IChartApi) => {
    const scale = chart.timeScale();
    const place = (time: number | null) => {
      const x = time == null ? null : scale.timeToCoordinate(Math.floor(time / 1000) as UTCTimestamp);
      const width = scale.width();
      const next = x == null || x < 0 || x > width ? null : {x, right:x < width / 2};
      setPosition(old => old?.x === next?.x && old?.right === next?.right ? old : next);
    };
    const reposition = () => {
      if (fixed.current != null) place(fixed.current);
      else inspect(null);
    };
    move.current = place;
    reposition();
    chart.subscribeClick(click);
    scale.subscribeVisibleLogicalRangeChange(reposition);
    scale.subscribeSizeChange(reposition);
    return () => {
      chart.unsubscribeClick(click);
      scale.unsubscribeVisibleLogicalRangeChange(reposition);
      scale.unsubscribeSizeChange(reposition);
      move.current = () => {};
    };
  }, [click, inspect]);
  const time = pin ?? hover;
  const keys = (event: KeyboardEvent, chart: IChartApi | null) => {
    if (event.key === "Escape") { select(null); return; }
    if (!chart || !["ArrowLeft","ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const scale = chart.timeScale();
    const current = time == null ? null : scale.timeToIndex(Math.floor(time/1000) as UTCTimestamp);
    const range = scale.getVisibleLogicalRange();
    if (!range) return;
    const step = event.key === "ArrowLeft" ? -1 : 1;
    const index = current == null || !position ? Math.floor((range.from + range.to)/2) : current + step;
    const coordinate = scale.logicalToCoordinate(index as Logical);
    if (coordinate == null) return;
    const next = scale.coordinateToTime(coordinate);
    if (typeof next === "number" && index >= range.from && index <= range.to) select(next*1000);
  };
  const hint = <div className="moment-hint" dir="rtl">
    {pin == null ? "برای جزئیات روی نمودار حرکت کنید. کلیک یا لمس برای تثبیت · کلیدهای جهت برای جابه‌جایی" :
      <><strong>{position ? "زمان ثابت" : "زمان ثابت خارج از نما"}</strong><bdi dir="ltr">{clock.format(pin)}</bdi>
        <button type="button" onClick={()=>select(null)}>آزاد کردن · Esc</button></>}
  </div>;
  return {time, position, pinned:pin != null, select, inspect, click, bind, keys, hint};
}
