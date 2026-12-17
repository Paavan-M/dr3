"""Phase 5: held-out-view validation. Does high confidence really mean accurate 3D?

1. Rebuild the model WITHOUT every 10th frame (the "held-out" frames).
2. Score every point of that training model (confidence).
3. For each held-out frame: link its keypoints to training 3D points through feature matches,
   estimate where that camera was, and project the 3D points into it.
   The distance between projected and actually-seen position = held-out error (pixels).
4. Check that high-confidence points have low held-out error.
5. Pixels cannot show wrong depth, so also rebuild each point from two halves of its photos and
   compare the two 3D positions. Weights fitted to that 3D error barely beat equal ones, so equal stays.
"""
import json
import shutil

import numpy as np
import pandas as pd
import pycolmap

from .quality import point_quality


def build_training_model(database, frames_dir, out_dir, every=10):
    db = pycolmap.Database.open(database)
    names = sorted(img.name for img in db.read_all_images())
    db.close()
    held_out = names[every // 2::every]
    opts = pycolmap.GlobalPipelineOptions()
    opts.image_names = [n for n in names if n not in held_out]
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    models = pycolmap.global_mapping(database, frames_dir, out_dir, opts)
    rec = max(models.values(), key=lambda r: r.num_reg_images())
    return rec, held_out


def held_out_errors(rec, database, held_out, max_error_px=8.0):
    db = pycolmap.Database.open(database)
    name_to_id = {img.name: img.image_id for img in db.read_all_images()}
    camera = next(iter(rec.cameras.values()))
    rows = []
    for name in held_out:
        hid = name_to_id[name]
        kp = db.read_keypoints(hid)[:, :2]
        links = {}                                   # held-out keypoint index -> training 3D point id
        for tid, timg in rec.images.items():
            if not db.exists_matches(hid, tid):
                continue
            pairs = db.read_two_view_geometry(hid, tid).inlier_matches
            for a, b in pairs:
                p2 = timg.points2D[b]
                if p2.has_point3D() and a not in links:
                    links[a] = p2.point3D_id
        if len(links) < 20:
            continue
        idx = np.array(list(links.keys()))
        pids = np.array(list(links.values()))
        p2d = kp[idx].astype(float)
        p3d = np.array([rec.points3D[i].xyz for i in pids])
        est = pycolmap.AbsolutePoseEstimationOptions()
        est.ransac.max_error = max_error_px
        res = pycolmap.estimate_and_refine_absolute_pose(p2d, p3d, camera, est)
        if res is None:
            continue
        err = np.linalg.norm(camera.img_from_cam(res["cam_from_world"] * p3d) - p2d, axis=1)
        rows += [{"held_out_image": name, "point_id": i, "error_px": e} for i, e in zip(pids, err)]
    db.close()
    return pd.DataFrame(rows)


def _triangulate(P, xy):
    """Best 3D point seen at normalised positions xy by cameras with 3x4 matrices P."""
    w = np.ones(len(P))
    for _ in range(3):
        A = np.concatenate([(xy[:, :1] * P[:, 2] - P[:, 0]) * w[:, None],
                            (xy[:, 1:] * P[:, 2] - P[:, 1]) * w[:, None]])
        X = np.linalg.svd(A)[2][-1]
        X = X / X[3]
        w = 1 / np.maximum(np.abs(P[:, 2] @ X), 1e-9)
    return X[:3]


def half_track_errors(rec, min_photos=6):
    """Build each point twice, from alternate photos. error_3d = gap between the two / distance to camera."""
    P = {i: im.cam_from_world().matrix() for i, im in rec.images.items()}
    centers = {i: im.projection_center() for i, im in rec.images.items()}
    norm = {i: rec.cameras[im.camera_id].cam_from_img(np.array([p.xy for p in im.points2D]))
            for i, im in rec.images.items()}
    rows = []
    for pid, pt in rec.points3D.items():
        seen = sorted(((e.image_id, e.point2D_idx) for e in pt.track.elements), key=lambda e: rec.images[e[0]].name)
        if len(seen) < min_photos:
            continue
        a, b = (_triangulate(np.array([P[i] for i, _ in half]), np.array([norm[i][k] for i, k in half]))
                for half in (seen[::2], seen[1::2]))
        dist = min(np.linalg.norm(centers[i] - pt.xyz) for i, _ in seen)
        rows.append({"point_id": pid, "error_3d": np.linalg.norm(a - b) / dist})
    return pd.DataFrame(rows)


def fit_weights(q, errors):
    """Which sub-score best predicts a low 3D error? Returns the weights and the rank correlation."""
    v = q.merge(errors, on="point_id")
    v = v[v["error_3d"] < 1]                         # drop points that fell apart completely
    X = v[["err_score", "track_score", "angle_score"]].values
    w, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(len(X))]), -np.log(v["error_3d"].values + 1e-5), rcond=None)
    w = np.clip(w[:3], 0, None)
    w = w / w.sum() if w.sum() > 0 else np.ones(3) / 3
    return w, float(v["confidence"].rank().corr(v["error_3d"].rank()))


def run_validation(flight, every=10):
    colmap = flight / "colmap"
    rec, held_out = build_training_model(colmap / "database.db", flight / "frames",
                                         colmap / "sparse_train", every)
    q = point_quality(rec)
    errs = held_out_errors(rec, colmap / "database.db", held_out)
    per_point = errs.groupby("point_id")["error_px"].median().reset_index()
    v = q.merge(per_point, on="point_id")
    v = v[v["error_px"] < 50]                         # drop gross mismatches (wrong feature matches)

    v["conf_bin"] = pd.cut(v["confidence"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    table = v.groupby("conf_bin", observed=True)["error_px"].agg(["count", "median", "mean"]).round(2)
    rho = v["confidence"].rank().corr(v["error_px"].rank())   # Spearman = correlation of ranks

    w, rho_3d = fit_weights(q, half_track_errors(rec))

    result = {
        "held_out_images": len(held_out),
        "points_tested": len(v),
        "median_held_out_error_px": round(float(v["error_px"].median()), 3),
        "spearman_conf_vs_error": round(float(rho), 3),
        "spearman_conf_vs_3d_error": round(rho_3d, 3),
        "fitted_weights": {"reprojection": round(float(w[0]), 3), "track_length": round(float(w[1]), 3),
                           "triangulation_angle": round(float(w[2]), 3)},
        "error_by_confidence": {str(k): row.to_dict() for k, row in table.iterrows()},
    }
    (flight / "reports" / "validation.json").write_text(json.dumps(result, indent=2))
    v.to_csv(flight / "reports" / "validation_points.csv", index=False)
    return result, table
