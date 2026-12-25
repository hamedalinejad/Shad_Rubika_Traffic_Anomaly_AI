"""Create an offline interactive HTML snapshot using only synthetic data."""
import base64
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "web-dashboard")]
from dashboard_api.network_monitor import monitor, present


def write_preview(destination):
    sample = monitor(168, example=True)
    if any(f.get("error") for f in sample["items"]):
        raise RuntimeError("Cannot create demo from an incomplete sample")
    views = {}
    for h in (1, 3, 6, 12, 24, 48, 168):
        start = sample["end"] - h * 3600000 + sample["step"]
        views[h] = dict(sample, start=start, items=[
            present(f["id"], f["points"], f["events"], f["latest"], start, sample["end"], False)
            for f in sample["items"]])
    dist = ROOT / "web-dashboard/dist"
    js = next((dist / "assets").glob("index-*.js")).read_text(encoding="utf-8")
    css = next((dist / "assets").glob("index-*.css")).read_text(encoding="utf-8")
    for path in dist.rglob("*.woff2"):
        url = "/" + path.relative_to(dist).as_posix()
        css = css.replace(url, "data:font/woff2;base64," + base64.b64encode(path.read_bytes()).decode())
    license_text = (dist / "fonts/Vazirmatn-OFL.txt").read_text(encoding="utf-8")
    safe = json.dumps(views, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    js = re.sub("</script", lambda _: r"<\/script", js, flags=re.IGNORECASE)
    html = f"""<!doctype html><html lang="fa"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'none'">
    <title>TrafficWatch · نمونهٔ آزمایشی</title><style>{css}</style></head>
    <body><div id="root"></div><!-- {license_text} -->
    <script>window.trafficSamples={safe}</script><script type="module">{js}</script></body></html>"""
    Path(destination).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    write_preview(sys.argv[1] if len(sys.argv) > 1 else ROOT / "TrafficWatch-demo.html")
