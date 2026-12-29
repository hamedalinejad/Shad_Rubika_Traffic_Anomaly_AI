export const shadSignals = ["SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS"];
const wanSignals = new Set<string>();

export function registerWanSignals(ids: string[]) {
  wanSignals.clear();
  for (const id of ids) wanSignals.add(id);
}

export function isMonitoredSeries(id?: string | null) {
  return !!id && (shadSignals.includes(id) || wanSignals.has(id));
}
