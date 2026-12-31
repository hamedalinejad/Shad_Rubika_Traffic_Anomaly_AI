// A model point represents the last observation of a closed two-minute bin.
// Two such representatives can be >300s apart even with a healthy WAN feed.
export function modelGapDetector(times: number[], seconds: number) {
  const limit = seconds * 1000;
  const ordered = times.slice().sort((a,b)=>a-b);
  const outages = ordered.filter((t,i)=>i>0 && t-ordered[i-1]>limit);
  return (a: number, b: number) => {
    if (b-a <= limit) return false;
    if (b-a > limit+120000 || a < ordered[0] || b > ordered[ordered.length-1]) return true;
    return outages.some(t=>t>a && t<=b);
  };
}

export function previousSamples(times: number[], seconds: number) {
  const previous = new Map<number,number>();
  times.slice().sort((a,b)=>a-b).forEach((t,i,sorted)=>{
    if (i && t-sorted[i-1]<=seconds*1000) previous.set(t,sorted[i-1]);
  });
  return previous;
}

const minute = new Intl.DateTimeFormat("en-GB", {
  timeZone:"Asia/Tehran", day:"2-digit", month:"2-digit", hour:"2-digit", minute:"2-digit", hourCycle:"h23",
});
const second = new Intl.DateTimeFormat("en-GB", {
  timeZone:"Asia/Tehran", hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23",
});
export const axisTime = (time:number) => (time%60 ? second : minute).format(time*1000);
function canonicalSlotTimestamp(timestampMs: number): number {
  const gridMs = 120_000;
  const phaseMs = 60_000;
  const remainder = ((Math.trunc(timestampMs) - phaseMs) % gridMs + gridMs) % gridMs;
  const signedOffset = remainder <= gridMs / 2 ? remainder : remainder - gridMs;
  return Math.trunc(timestampMs) - signedOffset;
}
export function actualChartTimestamp(point: {timestamp_ms:number; baseline_slot_timestamp_ms?:number}): number {
  const slot = Number(point.baseline_slot_timestamp_ms);
  return Number.isSafeInteger(slot) && slot > 0 && slot === canonicalSlotTimestamp(slot)
    ? slot
    : canonicalSlotTimestamp(Number(point.timestamp_ms));
}
