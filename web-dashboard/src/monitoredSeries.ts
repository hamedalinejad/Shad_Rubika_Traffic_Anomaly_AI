export const shadSignals = ["SHAD_RUBIKA_TRAFFIC", "SHAD_RUBIKA_SESSIONS"];
export const wanSignals = ["NETWORK_WAN_TRAFFIC"];

export function isMonitoredSeries(id?: string | null) {
  return !!id && (shadSignals.includes(id) || wanSignals.includes(id));
}
