"""Phases 4-5: per-point confidence, coverage grid, quality report."""
import numpy as np
import pandas as pd


def point_quality(rec):
    """Reprojection error, track length, triangulation angle and a 0-1 confidence per 3D point."""
    centers = {i: img.projection_center() for i, img in rec.images.items()}
    rows = []
    for pid, pt in rec.points3D.items():
        ids = [el.image_id for el in pt.track.elements]
        rays = np.array([centers[i] - pt.xyz for i in ids])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        angle = np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1).min()))
        rows.append({"point_id": pid, "x": pt.xyz[0], "y": pt.xyz[1], "z": pt.xyz[2],
                     "r": pt.color[0], "g": pt.color[1], "b": pt.color[2],
                     "reproj_error": pt.error, "track_length": pt.track.length(), "tri_angle": angle})
    q = pd.DataFrame(rows)
    err_s = np.clip(1 - q["reproj_error"] / 2, 0, 1)        # 0 px -> 1, 2+ px -> 0
    track_s = np.clip((q["track_length"] - 2) / 8, 0, 1)    # 2 photos -> 0, 10+ -> 1
    angle_s = np.clip(q["tri_angle"] / 10, 0, 1)            # 0 deg -> 0, 10+ deg -> 1
    q["err_score"], q["track_score"], q["angle_score"] = err_s, track_s, angle_s
    q["confidence"] = (err_s + track_s + angle_s) / 3
    return q


def coverage_grid(q, grid_size=40):
    """Top-down grid via PCA; per-cell point count, mean confidence and status."""
    pts = q[["x", "y", "z"]].values
    center = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - center, axis=1)
    d = q[dist < np.percentile(dist, 90)].copy()
    P = d[["x", "y", "z"]].values - center
    _, _, Vt = np.linalg.svd(P, full_matrices=False)
    d["u"], d["v"] = P @ Vt[0], P @ Vt[1]
    cell = max(np.ptp(d["u"]), np.ptp(d["v"])) / grid_size
    u0, v0 = d["u"].min(), d["v"].min()
    d["cu"] = ((d["u"] - u0) // cell).astype(int)
    d["cv"] = ((d["v"] - v0) // cell).astype(int)
    grid = d.groupby(["cu", "cv"]).agg(points=("confidence", "size"),
                                       conf=("confidence", "mean")).reset_index()
    grid["status"] = np.select([(grid["points"] >= 10) & (grid["conf"] >= 0.6), grid["points"] >= 3],
                               ["good", "weak"], default="poor")
    conf_map = np.full((d["cv"].max() + 1, d["cu"].max() + 1), np.nan)
    conf_map[grid["cv"], grid["cu"]] = grid["conf"]
    frame = {"center": center, "axes": Vt[:2], "cell": cell, "u0": u0, "v0": v0}
    return grid, conf_map, frame


def grid_to_xyz(cu, cv, frame):
    """Centre of grid cells back to 3D model coordinates."""
    u = frame["u0"] + (np.asarray(cu) + 0.5) * frame["cell"]
    v = frame["v0"] + (np.asarray(cv) + 0.5) * frame["cell"]
    return frame["center"] + np.outer(u, frame["axes"][0]) + np.outer(v, frame["axes"][1])


def reliable_box(q, conf=0.7):
    good = q[q["confidence"] > conf]
    return good[["x", "y", "z"]].quantile(0.05).values, good[["x", "y", "z"]].quantile(0.95).values


def build_report(rec, q, grid, n_targets, dense_points=None, gps_error_m=None):
    share = grid["status"].value_counts(normalize=True)
    r = {
        "images_used": len(rec.images),
        "sparse_points": rec.num_points3D(),
        "dense_points": dense_points,
        "mean_reprojection_error_px": round(rec.compute_mean_reprojection_error(), 3),
        "mean_track_length": round(q["track_length"].mean(), 2),
        "median_triangulation_angle_deg": round(q["tri_angle"].median(), 2),
        "mean_confidence": round(q["confidence"].mean(), 3),
        "reliable_points_pct": round((q["confidence"] > 0.7).mean() * 100, 1),
        "coverage_good_pct": round(share.get("good", 0) * 100, 1),
        "coverage_weak_pct": round(share.get("weak", 0) * 100, 1),
        "coverage_poor_pct": round(share.get("poor", 0) * 100, 1),
        "gps_alignment_error_m": None if gps_error_m is None else round(gps_error_m, 2),
        "recapture_targets": n_targets,
    }
    score = r["mean_confidence"] * 0.5 + r["coverage_good_pct"] / 100 * 0.5
    r["overall_quality"] = round(score, 3)
    r["grade"] = "Good" if score >= 0.75 else "Fair" if score >= 0.5 else "Poor"
    return r
