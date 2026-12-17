"""DJI .SRT telemetry: parse GPS and interpolate it to frame times."""
import re
from pathlib import Path

import numpy as np
import pandas as pd


def parse_srt(path):
    """Return a table with time_s, lat, lon, rel_alt for every SRT block that has GPS."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    rows = []
    for block in text.strip().split("\n\n"):
        t = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", block)
        lat = re.search(r"latitude\s*:\s*([-\d.]+)", block)
        lon = re.search(r"longitude\s*:\s*([-\d.]+)", block)
        alt = re.search(r"rel_alt\s*:\s*([-\d.]+)", block) or re.search(r"altitude\s*:\s*([-\d.]+)", block)
        if not lat:  # older drones: GPS(lat,lon,alt)
            g = re.search(r"GPS\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,?\s*([-\d.]*)", block)
            if g:
                lat, lon = g.group(1), g.group(2)
                alt = g.group(3) or None
        else:
            lat, lon = lat.group(1), lon.group(1)
            alt = alt.group(1) if alt else None
        if not (t and lat and lon):
            continue
        h, m, s, ms = t.groups()
        rows.append({"time_s": int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 10 ** len(ms),
                     "lat": float(lat), "lon": float(lon),
                     "rel_alt": float(alt) if alt else 0.0})
    return pd.DataFrame(rows)


def gps_for_frames(gps, frame_times):
    """Linear interpolation of lat/lon/alt at each frame time (seconds)."""
    out = pd.DataFrame({"time_s": frame_times})
    for col in ["lat", "lon", "rel_alt"]:
        out[col] = np.interp(frame_times, gps["time_s"], gps[col])
    return out
