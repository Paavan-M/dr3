"""Disaster layers on top of the reconstruction: debris, people, danger zones, landing zones."""
import os

import numpy as np


def debris_map(ply_in, ply_out, rough_cut=0.05):
    """Rubble is bumpy; walls, roofs and roads are flat. Roughness = how badly the 30
    nearest neighbours fit a flat plane (smallest eigenvalue share of the local covariance)."""
    import open3d as o3d
    pcd = o3d.io.read_point_cloud(str(ply_in))
    size = np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound())
    pcd = pcd.voxel_down_sample(size / 1000)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    eig = np.linalg.eigvalsh(np.asarray(pcd.covariances))
    roughness = eig[:, 0] / eig.sum(axis=1)
    score = np.clip(roughness / (2 * rough_cut), 0, 1)
    pcd.colors = o3d.utility.Vector3dVector(
        np.column_stack([0.2 + 0.7 * score, 0.75 - 0.55 * score, np.full_like(score, 0.25)]))
    o3d.io.write_point_cloud(str(ply_out), pcd)
    return float((roughness > rough_cut).mean()), np.asarray(pcd.points), roughness


def track_people(video, rec, out_csv, conf=0.3):
    """Follow each person through the whole video with YOLO tracking (one ID per person),
    then pin them in 3D at the ground points around their feet."""
    import cv2
    import pandas as pd
    from collections import defaultdict
    from ultralytics import YOLO
    cap = cv2.VideoCapture(str(video))
    fps, vid_w = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    boxes_at, life = defaultdict(list), defaultdict(int)
    stride = max(1, round(fps / 10))                              # 10 looks per second are enough to follow a person
    for i, res in enumerate(YOLO("yolo11n.pt").track(str(video), classes=[0], conf=conf, persist=True,
                                                     stream=True, verbose=False, vid_stride=stride)):
        if i % 100 == 0:
            print(f"       tracking people: video frame {i * stride}")
        if res.boxes.id is None:
            continue
        for tid, box in zip(res.boxes.id.int().tolist(), res.boxes.xyxy.cpu().numpy()):
            boxes_at[i].append((tid, box))
            life[tid] += 1
    real = {t for t, n in life.items() if n >= fps / stride / 2}          # on screen at least half a second
    spots = defaultdict(list)
    for img in rec.images.values():
        idx = int(img.name[6:12])                                 # frame_000123.jpg = video frame 123
        scale = rec.cameras[img.camera_id].width / vid_w
        seen = [p for p in img.points2D if p.has_point3D()]
        if not seen:
            continue
        xy = np.array([p.xy for p in seen])
        ids = np.array([p.point3D_id for p in seen])
        for tid, (x1, y1, x2, y2) in boxes_at.get(round(idx / stride), []):
            if tid in real:
                feet = np.array([(x1 + x2) / 2, y2]) * scale
                near = ids[np.argsort(np.linalg.norm(xy - feet, axis=1))[:5]]
                spots[tid].append(np.median([rec.points3D[k].xyz for k in near], axis=0))
    people = pd.DataFrame([{"id": t, "x": p[0], "y": p[1], "z": p[2], "sightings": len(v)}
                           for t, v in spots.items() for p in [np.median(v, axis=0)]],
                          columns=["id", "x", "y", "z", "sightings"])
    people.to_csv(out_csv, index=False)
    return len(real), people


def zones(dense_ply, people_csv, zones_csv, debris_ply, N=30):
    """Ground grid N x N: danger (lots of rubble), people at risk (rubble + person nearby),
    safe landing (flat, clean, nobody near, no rubble within 2 squares), normal.
    Cut-offs are percentiles of THIS site, so noisy and clean videos both work."""
    import open3d as o3d
    import pandas as pd
    pcd = o3d.io.read_point_cloud(str(dense_ply))
    size = np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound())
    pcd = pcd.voxel_down_sample(size / 1000)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    eig = np.linalg.eigvalsh(np.asarray(pcd.covariances))
    rough = eig[:, 0] / eig.sum(axis=1)
    debris_cut, flat_cut = np.percentile(rough, 75), np.percentile(rough, 40)
    P = np.asarray(pcd.points)

    centre = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - centre, full_matrices=False)
    uv = (P - centre) @ Vt[:2].T
    lo, hi = np.percentile(uv, 2, axis=0), np.percentile(uv, 98, axis=0)
    cell = np.clip(((uv - lo) / (hi - lo) * N).astype(int), 0, N - 1)
    people = pd.read_csv(people_csv) if people_csv and os.path.exists(people_csv) else pd.DataFrame(columns=["x", "y", "z"])
    pcell = (((people[["x", "y", "z"]].values - centre) @ Vt[:2].T - lo) / (hi - lo) * N).astype(int)

    rows = []
    for i in range(N):
        for j in range(N):
            inside = (cell[:, 0] == i) & (cell[:, 1] == j)
            if inside.sum() < 20:
                continue
            cx, cy, cz = P[inside].mean(axis=0)
            near = int(np.sum((np.abs(pcell[:, 0] - i) <= 1) & (np.abs(pcell[:, 1] - j) <= 1)))
            rows.append({"i": i, "j": j, "x": cx, "y": cy, "z": cz,
                         "debris": round(float((rough[inside] > debris_cut).mean()), 2),
                         "flat": bool(np.median(rough[inside]) < flat_cut), "people_near": near})
    z = pd.DataFrame(rows)
    z["zone"] = "normal"
    z.loc[z["debris"] > 0.4, "zone"] = "danger"
    z.loc[(z["zone"] == "danger") & (z["people_near"] > 0), "zone"] = "people at risk"
    heavy = set(zip(z.loc[z["debris"] > 0.4, "i"], z.loc[z["debris"] > 0.4, "j"]))
    clear = z.apply(lambda r: all((r.i + a, r.j + b) not in heavy for a in range(-2, 3) for b in range(-2, 3)), axis=1)
    z.loc[z["flat"] & (z["debris"] < 0.1) & (z["people_near"] == 0) & clear, "zone"] = "safe landing"
    z["size"] = float((hi - lo).mean() / N)
    z[["nx", "ny", "nz"]] = Vt[2]
    z.to_csv(zones_csv, index=False)

    pcd.colors = o3d.utility.Vector3dVector(
        np.where((rough > debris_cut)[:, None], [0.85, 0.25, 0.25], [0.55, 0.57, 0.6]))
    o3d.io.write_point_cloud(str(debris_ply), pcd)

    if len(people):                                   # hide pins that float away from any surface
        tree = o3d.geometry.KDTreeFlann(pcd)
        gap = [np.sqrt(tree.search_knn_vector_3d(p, 1)[2][0]) for p in people[["x", "y", "z"]].values]
        people["on_surface"] = np.array(gap) < 1.5 * z["size"].iloc[0]
        people.to_csv(people_csv, index=False)
    return z["zone"].value_counts().to_dict()
