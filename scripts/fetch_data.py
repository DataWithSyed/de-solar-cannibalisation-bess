"""Download and cache Energy-Charts data month by month and build the hourly panel (data/cache/panel_hourly.pkl)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solarcap.data import build_panel, quality_report  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2019-01-01")
ap.add_argument("--end", default="2026-11-17")
ap.add_argument("--refresh", action="store_true")
a = ap.parse_args()
df = build_panel(a.start, a.end, a.refresh)
out = Path(__file__).resolve().parents[1] / "data" / "cache" / "panel_hourly.pkl"
df.to_pickle(out)
print(json.dumps(quality_report(df), indent=2))
