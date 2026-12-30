// Native gaps are measured before rounding to two-minute model closing times.
// Input timestamps are sorted milliseconds. Chart coordinates are seconds.
export function modelGapDetector(stamps: Iterable<number>, limit: number) {
  const breaks = new Set<number>();
  let previous: number | undefined;
  for (const stamp of stamps) {
    if (previous !== undefined && stamp-previous > limit*1000)
      breaks.add(60+120*Math.ceil((stamp/1000-60)/120));
    previous=stamp;
  }
  const maxSpan=120*Math.ceil(limit/120);
  return (a: number,b: number)=>{
    if (b-a>maxSpan) return true;
    for (let t=b;t>a;t-=120) if (breaks.has(t)) return true;
    return false;
  };
}
