"""Run the whole DR3 pipeline with one command.

Examples:
    python run_pipeline.py --video data/my_flight/raw/video.mp4
    python run_pipeline.py --photos my_photos --flight data/my_site --kind disaster
    python run_pipeline.py --video video.mp4 --srt video.SRT --mode fast
    python run_pipeline.py --flight data/my_flight --skip-sparse      # redo quality/dashboard only
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap

from dr3.config import FAST, FULL
from dr3 import dashboard, disaster, feedback, preprocess, quality, reconstruct, telemetry, validate


def main():
    ap = argparse.ArgumentParser(description="Drone video -> 3D model + quality report")
    ap.add_argument("--video", help="input video (.mp4)")
    ap.add_argument("--photos", help="folder of overlapping drone photos (.jpg/.png) instead of a video")
    ap.add_argument("--srt", help="DJI .SRT telemetry file (optional)")
    ap.add_argument("--flight", help="flight folder (default: data/<video name>)")
    ap.add_argument("--mode", choices=["fast", "full"], default="full")
    ap.add_argument("--mapper", choices=["incremental", "global"], default="global")
    ap.add_argument("--skip-sparse", action="store_true", help="reuse colmap/sparse_best")
    ap.add_argument("--validate", action="store_true", help="run held-out-view validation only")
    ap.add_argument("--texture", action="store_true", help="also build a photo-textured mesh with OpenMVS (C:\\openmvs)")
    ap.add_argument("--kind", choices=["3d", "disaster"], help="3d = model only, disaster = also people, debris and zones "
                    "(default: what this flight used last time, else disaster)")
    args = ap.parse_args()

    if not (args.skip_sparse or args.validate) and bool(args.video) == bool(args.photos):
        ap.error("give either --video or --photos")

    cfg = FAST if args.mode == "fast" else FULL
    flight = Path(args.flight) if args.flight else Path("data") / Path(args.video or args.photos).stem

    if args.validate:
        print("Held-out-view validation (rebuilds the model without every 10th frame)...")
        result, table = validate.run_validation(flight)
        print(table)
        for k, v in result.items():
            if k != "error_by_confidence":
                print(f"   {k:28s} {v}")
        return
    for sub in ["raw", "frames", "masks", "telemetry", "colmap", "reports"]:
        (flight / sub).mkdir(parents=True, exist_ok=True)
    reports = flight / "reports"
    kind_file = flight / "kind.txt"
    kind = args.kind or (kind_file.read_text().strip() if kind_file.exists() else "disaster")
    kind_file.write_text(kind)

    if not args.skip_sparse:
        video = Path(args.video) if args.video else None
        photos = flight / "raw" / "photos"
        if args.photos and Path(args.photos).resolve() != photos.resolve():
            shutil.rmtree(photos, ignore_errors=True)
            shutil.copytree(args.photos, photos)
        if video and video.parent.resolve() != (flight / "raw").resolve():
            shutil.copy(video, flight / "raw" / video.name)
        print(f"[1/7] Selecting frames ({args.mode} mode)...")
        shutil.rmtree(flight / "frames"); shutil.rmtree(flight / "masks")
        log = preprocess.select_frames(video, flight / "frames", cfg) if video else preprocess.use_photos(photos, flight / "frames", cfg)
        log.to_csv(flight / "telemetry" / "frame_selection.csv", index=False)
        print("      ", log["decision"].value_counts().to_dict())

        if args.srt and video:
            gps = telemetry.parse_srt(args.srt)
            kept = log[log["decision"] == "keep"]
            fg = telemetry.gps_for_frames(gps, kept["time_s"].values)
            fg.insert(0, "image_name", kept["image_name"].values)
            fg.to_csv(flight / "telemetry" / "frames_gps.csv", index=False)
            print(f"       GPS attached to {len(fg)} frames")

        print("[2/7] Building sky / moving-object masks...")
        preprocess.build_masks(flight / "frames", flight / "masks", cfg)

        print(f"[3/7] COLMAP sparse reconstruction ({args.mapper} mapper)...")
        rec = reconstruct.run_sparse(flight / "frames", flight / "masks", flight / "colmap", cfg, args.mapper, ordered=video is not None)
        for sub in ["mvs", "dense"]:                  # dense files of the old model do not fit the new one
            old, kept = flight / "colmap" / sub, flight / "colmap" / f"{sub}_previous"
            if old.exists():
                shutil.rmtree(kept, ignore_errors=True)
                old.rename(kept)
        if not reconstruct.OPENMVS.exists():          # no OpenMVS here: prepare the Colab route (colab_dense.py)
            zip_path = Path("dr3_for_colab.zip")
            with zipfile.ZipFile(zip_path, "w") as z:
                for sub in ["frames", "masks", "colmap/sparse_best"]:
                    for f in (flight / sub).glob("*"):
                        z.write(f, f.relative_to(flight))
            print(f"       Colab upload file ready: {zip_path.resolve()}")
    else:
        rec = pycolmap.Reconstruction(flight / "colmap" / "sparse_best")
    print("      ", rec.summary().replace("\n", " "))

    print("[4/7] Scoring point confidence and coverage...")
    q = quality.point_quality(rec)
    q.to_csv(reports / "point_quality.csv", index=False)
    grid, conf_map, frame = quality.coverage_grid(q, cfg.grid_size)
    targets = feedback.recapture_targets(grid, frame, cfg.num_targets)
    targets.to_csv(reports / "recapture_targets.csv", index=False)

    sim, gps_err, gps_ref = None, None, None
    gps_file = flight / "telemetry" / "frames_gps.csv"
    if gps_file.exists():
        sim, gps_err, gps_ref = reconstruct.align_to_gps(rec, pd.read_csv(gps_file))
        if sim is not None:
            print(f"       GPS alignment: scale {sim.scale:.2f} m/unit, error {gps_err:.2f} m")
            feedback.write_kml(targets, sim, gps_ref, reports / "recapture_targets.kml")
        else:
            (reports / "recapture_targets.kml").unlink(missing_ok=True)   # old map pins would be wrong
            print("       GPS ignored (it does not match the camera path)")

    print("[5/7] Dense points and surface...")
    fused = flight / "colmap" / "dense" / "fused.ply"
    box = quality.reliable_box(q, cfg.reliable_conf)
    dense_points = None
    if fused.exists():
        dense_points = len(reconstruct.read_ply(fused))
        mesh = fused.parent / "mesh.ply"
        if not mesh.exists():
            _, mesh, n = reconstruct.crop_and_mesh(fused, *box, fused.parent)
            print(f"       meshed {n} points -> {mesh}")
    scene_dense = flight / "colmap" / "mvs" / "scene_dense.ply"
    if reconstruct.OPENMVS.exists() and not (fused.exists() or scene_dense.exists()):
        print("       building dense points, surface and photo texture", flush=True)
        reconstruct.texture_with_openmvs(flight, flight / "colmap" / "sparse_best", level=cfg.dense_level)
    if dense_points is None and scene_dense.exists():
        with open(scene_dense, "rb") as f:
            dense_points = next(int(line.split()[-1]) for line in f if line.startswith(b"element vertex"))
    if args.texture and not (scene_dense.parent / "scene_textured.obj").exists():
        obj = reconstruct.texture_with_openmvs(flight, flight / "colmap" / "sparse_best")
        print(f"       textured mesh -> {obj}")

    if kind == "disaster":
        print("[6/7] Disaster layers: people, debris, danger and landing zones...")
        dense_ply = next((p for p in [flight / "colmap/mvs/scene_dense.ply", flight / "colmap/dense/fused.ply"] if p.exists()), None)
        people_csv = flight / "reports" / "people.csv"
        people_csv.unlink(missing_ok=True)            # pins of an older model would be in the wrong place
        video = None if args.photos else Path(args.video) if args.video else next(iter(sorted((flight / "raw").glob("*.[mM][pP]4"))), None)
        if video:
            n_tracked, placed = disaster.track_people(video, rec, people_csv)
            print(f"       {n_tracked} people tracked, {len(placed)} pinned in 3D")
        if dense_ply:
            counts = disaster.zones(dense_ply, people_csv, flight / "reports" / "zones.csv",
                                    dense_ply.parent / "debris_map.ply")
            print("       zones:", counts)
        else:
            print("       no dense cloud yet: zones need colmap/mvs/scene_dense.ply or colmap/dense/fused.ply")
    else:
        print("[6/7] Disaster layers: skipped (3D model only)")

    print("[7/7] Report and dashboard...")
    report = quality.build_report(rec, q, grid, len(targets), dense_points, gps_err)
    (reports / "quality_report.json").write_text(json.dumps(report, indent=2))
    cams = np.array([img.projection_center() for img in rec.images.values()])
    dashboard.build_dashboard(reports / "dashboard.html", report, q, cams, conf_map, targets,
                              fused if fused.exists() else None, box)
    for k, v in report.items():
        print(f"   {k:32s} {v}")
    print("Open:", (reports / "dashboard.html").resolve())


if __name__ == "__main__":
    main()
