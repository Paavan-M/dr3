"""Phase 6: recapture targets and a KML waypoint file."""
import pycolmap

from .quality import grid_to_xyz


def recapture_targets(grid, frame, n=10):
    t = grid[grid["status"] != "good"].sort_values("conf").head(n).copy()
    t[["x", "y", "z"]] = grid_to_xyz(t["cu"], t["cv"], frame)
    t["priority"] = range(1, len(t) + 1)
    return t


def write_kml(targets, sim, gps_ref, path):
    """Convert targets to lat/lon with the GPS alignment and save them as Google Earth pins."""
    enu = sim * targets[["x", "y", "z"]].values
    lla = pycolmap.GPSTransform().enu_to_ellipsoid(enu, *gps_ref)
    marks = "".join(
        f"<Placemark><name>Target {p}</name><Point><coordinates>{lon:.7f},{lat:.7f},{alt:.1f}"
        f"</coordinates></Point></Placemark>\n"
        for p, (lat, lon, alt) in zip(targets["priority"], lla))
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>\n'
                    f"{marks}</Document></kml>", encoding="utf-8")
