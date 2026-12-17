"""Web backend: upload a video, run the pipeline in the background, serve results to the page."""
import json
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pycolmap
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from dr3.preprocess import PHOTO_TYPES

DATA = Path("data")
app = FastAPI(title="DR3")
jobs = {}


def flight_dir(name):
    path = DATA / name
    if not path.exists():
        raise HTTPException(404, f"no flight called {name}")
    return path


def flight_kind(path):
    """"3d" = model only, "disaster" = model + disaster layers. Written by run_pipeline.py."""
    file = path / "kind.txt"
    return file.read_text().strip() if file.exists() else "disaster"


VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


@app.post("/api/upload")
def upload(files: list[UploadFile], name: str = Form(""), mode: Literal["fast", "full"] = "fast",
           kind: Literal["3d", "disaster"] = "3d"):
    """One video (with its .SRT if there is one), or a set of overlapping photos."""
    sent = [(Path(f.filename).name, f) for f in files]            # drop any folders from the names
    by_type = lambda types: [(n, f) for n, f in sent if Path(n).suffix.lower() in types]
    videos, photos, srt = by_type(VIDEO_TYPES), by_type(PHOTO_TYPES), by_type({".srt"})
    if not (len(videos) == 1 and not photos or len(photos) >= 5 and not videos):
        raise HTTPException(400, "Choose one video, or at least 5 JPG or PNG photos")
    name = re.sub(r"[^\w-]+", "_", name.strip() or Path((videos or photos)[0][0]).stem).strip("_") or "flight"
    if name in jobs and jobs[name].poll() is None:
        raise HTTPException(409, f"{name} is still being built")
    raw = DATA / name / "raw"
    folder = raw / "photos" if photos else raw
    if photos:
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    for filename, f in videos + photos + srt[:1]:
        with open(folder / filename, "wb") as out:
            shutil.copyfileobj(f.file, out)
    source = ["--photos", str(folder)] if photos else ["--video", str(raw / videos[0][0])]
    if srt and videos:
        source += ["--srt", str(raw / srt[0][0])]
    log = open(DATA / name / "pipeline.log", "w")
    jobs[name] = subprocess.Popen([sys.executable, "-u", "run_pipeline.py", "--flight", str(DATA / name), *source, "--mode", mode, "--kind", kind],
                                  stdout=log, stderr=subprocess.STDOUT)
    return {"flight": name}


@app.get("/api/flights")
def flights():
    """Flights that already have a report, newest first."""
    done = sorted(DATA.glob("*/reports/quality_report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"name": p.parent.parent.name, "kind": flight_kind(p.parent.parent), **json.loads(p.read_text())} for p in done]


@app.get("/api/status/{name}")
def status(name: str):
    log_file = DATA / name / "pipeline.log"
    last_line = ""
    if log_file.exists():
        lines = [l for l in log_file.read_text(errors="ignore").splitlines() if l.startswith("[")]
        last_line = lines[-1] if lines else ""
    job = jobs.get(name)
    if job is None:
        state = "done" if (DATA / name / "reports" / "quality_report.json").exists() else "unknown"
    elif job.poll() is None:
        state = "running"
    else:
        state = "done" if job.returncode == 0 else "failed"
    return {"state": state, "step": last_line}


@app.get("/api/report/{name}")
def report(name: str):
    return json.loads((flight_dir(name) / "reports" / "quality_report.json").read_text())


@app.get("/api/targets/{name}")
def targets(name: str):
    reports = flight_dir(name) / "reports"
    path = reports / "recapture_plan.csv"
    if not path.exists():
        path = reports / "recapture_targets.csv"
    t = pd.read_csv(path)
    keep = [c for c in ["priority", "points", "conf", "reason", "action"] if c in t.columns]
    return t[keep].round(3).fillna("").to_dict(orient="records")


POINTS = 300_000      # every view is sent with the same number of points, so one can flow into the next


def _newest(paths):
    return max((p.stat().st_mtime for p in paths if p.exists()), default=0)


@lru_cache(maxsize=8)
def _view(name, _stamp):
    """4x4 matrix into viewer space (centred, radius 1, ground flat, looking the way the drone looked)
    and the drone's path there: one row per frame, position then viewing direction."""
    f = DATA / name
    xyz = pd.read_csv(f / "reports/point_quality.csv", usecols=["x", "y", "z"]).values
    centre = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - centre, axis=1)
    radius = np.percentile(dist, 90)
    rec = pycolmap.Reconstruction(f / "colmap/sparse_best")
    images = sorted(rec.images.values(), key=lambda im: im.name)
    cams = [im.cam_from_world().rotation.matrix() for im in images]
    up = -np.mean([c[1] for c in cams], axis=0)              # camera y points down
    up /= np.linalg.norm(up)
    near = xyz[dist < radius] - centre
    normal = np.linalg.svd(near, full_matrices=False)[2][2]  # thinnest direction = ground normal
    normal *= np.sign(normal @ up) or 1
    if normal @ up > 0.5:                                    # only trust it if the cameras roughly agree
        up = normal
    back = -cams[len(cams) // 2][2]
    back = back - (back @ up) * up
    if np.linalg.norm(back) < 1e-3:                          # camera pointing straight down
        back = np.cross(up, cams[len(cams) // 2][0])
    back /= np.linalg.norm(back)
    m = np.eye(4)
    m[:3, :3] = np.array([np.cross(up, back), up, back]) / radius
    m[:3, 3] = -m[:3, :3] @ centre
    spots = np.array([im.projection_center() for im in images]) @ m[:3, :3].T + m[:3, 3]
    looks = np.array([c[2] for c in cams]) @ m[:3, :3].T * radius
    return m, np.hstack([spots, looks]).round(4).tolist()


def view(name):
    f = flight_dir(name)
    return _view(name, _newest([f / "reports/point_quality.csv", f / "colmap/sparse_best/images.bin"]))


def _cloud_file(f, kind):
    """Best file on disk for this view, or None to use the sparse points."""
    options = {"photo": ["colmap/dense/fused_cropped.ply", "colmap/mvs/scene_dense.ply"],
               "debris": ["colmap/mvs/debris_map.ply", "colmap/dense/debris_map.ply"]}.get(kind, [])
    return next((f / p for p in options if (f / p).exists()), None)


@lru_cache(maxsize=12)
def _points(name, kind, _stamp):
    f = DATA / name
    path = _cloud_file(f, kind)
    if path:
        import open3d as o3d
        pcd = o3d.io.read_point_cloud(str(path))
        xyz, rgb = np.asarray(pcd.points), np.asarray(pcd.colors) * 255
    else:
        q = pd.read_csv(f / "reports/point_quality.csv")
        xyz, rgb = q[["x", "y", "z"]].values, q[["r", "g", "b"]].values
        if kind == "confidence":                             # red -> yellow -> green
            c = q["confidence"].clip(0, 1).values
            rgb = np.column_stack([np.where(c < 0.5, 215, 215 - (c - 0.5) * 2 * 175),
                                   np.where(c < 0.5, 48 + c * 2 * 167, 215 - (c - 0.5) * 2 * 40), np.full_like(c, 60)])
    m, _ = view(name)
    xyz = xyz @ m[:3, :3].T + m[:3, 3]
    inside = np.linalg.norm(xyz, axis=1) < 1.3               # leave out far-away stray points
    xyz, rgb = xyz[inside], rgb[inside]
    count = len(xyz)
    if not count:
        raise HTTPException(404, "no points to show")
    pick = np.resize(np.random.default_rng(0).permutation(count), POINTS)
    xyz, rgb = xyz[pick], rgb[pick]
    # sort along a space-filling curve: point i of one view then sits close to point i of the next
    cell = ((xyz + 1.3) / 2.6 * 1023).astype(np.int64).clip(0, 1023)
    code = sum(((cell[:, axis] >> bit) & 1) << (3 * bit + axis) for bit in range(10) for axis in range(3))
    order = np.argsort(code)
    return np.uint32(count).tobytes() + xyz[order].astype("<f4").tobytes() + rgb[order].astype(np.uint8).tobytes()


@app.get("/api/points/{name}/{kind}")
def points(name: str, kind: Literal["photo", "confidence", "debris"]):
    """Binary: real number of points (uint32), POINTS x 3 float32 positions, then POINTS x 3 colour bytes."""
    f = flight_dir(name)
    stamp = _newest([p for p in [_cloud_file(f, kind), f / "reports/point_quality.csv"] if p])
    return Response(_points(name, kind, stamp), media_type="application/octet-stream")


def _mesh_file(f):
    return next((f / p for p in ["colmap/dense/mesh.ply", "colmap/mvs/surface.ply"] if (f / p).exists()), None)


@app.get("/api/mesh/{name}")
def mesh(name: str):
    path = _mesh_file(flight_dir(name))
    if not path:
        raise HTTPException(404, "no mesh")
    return FileResponse(path)


@app.get("/api/thumb/{name}.jpg")
def thumb(name: str):
    """A frame from the middle of the flight."""
    frames = sorted((flight_dir(name) / "frames").glob("*.jpg"))
    if not frames:
        raise HTTPException(404, "no frames")
    return FileResponse(frames[len(frames) // 2])


@app.get("/api/textured/{name}/{file}")
def textured(name: str, file: str):
    """OpenMVS output: the .obj, its .mtl and the texture images, all in colmap/mvs."""
    folder = (flight_dir(name) / "colmap/mvs").resolve()
    path = (folder / file).resolve()
    if path.parent != folder or not path.exists():   # block ../ tricks
        raise HTTPException(404, "not found")
    return FileResponse(path, headers={"Cache-Control": "no-store"})   # always send the newest texture


@app.get("/api/layers/{name}")
def layers(name: str):
    """Disaster layers: people pins and labelled ground squares (normal squares left out)."""
    r = flight_dir(name) / "reports"
    people = pd.read_csv(r / "people.csv") if (r / "people.csv").exists() else pd.DataFrame()
    if "on_surface" in people:
        people = people[people["on_surface"]]
    people = people.to_dict("records")
    zones = pd.read_csv(r / "zones.csv") if (r / "zones.csv").exists() else pd.DataFrame(columns=["zone"])
    return {"people": people, "zones": zones[zones["zone"] != "normal"].to_dict("records")}


@app.get("/api/available/{name}")
def available(name: str):
    f = flight_dir(name)
    matrix, path = view(name)
    return {"path": path,
            "matrix": matrix.T.ravel().tolist(),          # column by column, as three.js wants it
            "photo": True,
            "mesh": _mesh_file(f) is not None,
            "textured": (f / "colmap/mvs/scene_textured.obj").exists(),
            "confidence": True,
            "debris": flight_kind(f) == "disaster" and _cloud_file(f, "debris") is not None}


@app.middleware("http")
async def always_fresh(request, call_next):
    """The browser asks if a file changed before using its saved copy, so updates show on a normal refresh."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.mount("/", StaticFiles(directory="web", html=True), name="web")
