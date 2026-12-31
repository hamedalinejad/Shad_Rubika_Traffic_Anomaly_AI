/**
 * Internal series IDs remain the compatibility keys for AI/metrics endpoints,
 * while graph_names are the exact canonical identities shown to operators.
 */
export const shadSignals = ["SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS"];
export const shadGraphNames = ["shad-rubika-traffic", "shad-rubika-sessions"];
const wanSignals = new Set<string>();

export function registerWanSignals(ids: string[]) {
  wanSignals.clear();
  for (const id of ids) wanSignals.add(id);
}

export function isMonitoredSeries(id?: string | null) {
  return !!id && (shadSignals.includes(id) || shadGraphNames.includes(id) || wanSignals.has(id));
}
