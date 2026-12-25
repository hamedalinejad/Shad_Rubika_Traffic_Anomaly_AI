import { SourceDashboardPage } from "./SourceDashboardPage";

/** Dedicated Shad/Rubika page entrypoint; it shares only the source-dashboard renderer. */
export function ShadRubikaDashboardPage() {
  return <SourceDashboardPage dashboardType="shad-rubika" />;
}
