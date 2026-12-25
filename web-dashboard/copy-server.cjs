const fs = require("node:fs");
const path = require("node:path");

// Resolve all inputs from this script, never from the shell's current directory.
const webDir = __dirname;
const projectRoot = path.resolve(webDir, "..");
const distDir = path.join(webDir, "dist");
const serverSource = path.join(webDir, "server.py");
const apiSource = path.join(webDir, "dashboard_api");

if (!fs.existsSync(serverSource)) throw new Error(`Dashboard server source is missing: ${serverSource}`);
if (!fs.existsSync(apiSource)) throw new Error(`Dashboard API package is missing: ${apiSource}`);
if (!fs.existsSync(path.join(distDir, "index.html"))) throw new Error(`Vite output is missing: ${path.join(distDir, "index.html")}`);

fs.copyFileSync(serverSource, path.join(distDir, "server.py"));
fs.cpSync(apiSource, path.join(distDir, "dashboard_api"), { recursive: true, filter: name => !name.endsWith("__pycache__") && !name.endsWith(".pyc") });

const sourceDashboardFiles = ["grafana-rubika.json"];
const sourceDashboardRoot = path.join(projectRoot, "Other-Data");
const sourceDashboardDir = path.join(distDir, "_server-assets", "source-dashboards");
fs.mkdirSync(sourceDashboardDir, { recursive: true });
for (const name of sourceDashboardFiles) {
  const source = path.join(sourceDashboardRoot, name);
  if (!fs.existsSync(source)) {
    // Collector V4 can render Shad/Rubika panels from registry data without this optional Grafana export.
    // Never ship a stale copy left over from an earlier build.
    fs.rmSync(path.join(sourceDashboardDir, name), { force: true });
    console.warn(`Optional Grafana source dashboard unavailable: ${source}; using Collector V4 panel fallback.`);
    continue;
  }
  const parsed = JSON.parse(fs.readFileSync(source, "utf8"));
  if (!parsed || typeof parsed !== "object" || !parsed.spec || !parsed.spec.elements) {
    throw new Error(`Grafana source dashboard has an invalid dashboard structure: ${source}`);
  }
  fs.copyFileSync(source, path.join(sourceDashboardDir, name));
}
console.log(`Packaged dashboard server API and available validated Grafana exports into ${distDir}`);
