"""Phase 2: pick good frames from the video and build masks."""
import cv2
import numpy as np
import pandas as pd


def _small_gray(img, width=640):
    h, w = img.shape[:2]
    return cv2.cvtColor(cv2.resize(img, (width, round(width * h / w))), cv2.COLOR_BGR2GRAY)


def _motion(gray_a, gray_b):
    """Median optical-flow shift between two frames, as a fraction of image width."""
    pts = cv2.goodFeaturesToTrack(gray_a, maxCorners=400, qualityLevel=0.01, minDistance=8)
    if pts is None or len(pts) < 20:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts, None)
    ok = status.ravel() == 1
    if ok.sum() < 20:
        return None
    return float(np.median(np.linalg.norm((nxt[ok] - pts[ok]).reshape(-1, 2), axis=1)) / gray_a.shape[1])


def select_frames(video, frames_dir, cfg):
    """Adaptive selection: keep a frame once the camera moved enough, if well exposed and sharp."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / cfg.candidate_fps))
    rows, last, last_t, idx = [], None, -1e9, 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:              # only unpack the frames we look at
            ok, img = cap.retrieve()
            if not ok:
                break
            small = _small_gray(img)
            mean = small.mean()
            clipped = ((small < 5) | (small > 250)).mean()
            sharp = cv2.Laplacian(small, cv2.CV_64F).var()
            motion = None if last is None else _motion(last, small)
            if mean < cfg.dark:
                decision = "too dark"
            elif mean > cfg.bright or clipped > cfg.max_clipped:
                decision = "overexposed"
            elif motion is not None and motion < cfg.min_motion and idx / fps - last_t < cfg.max_gap_s:
                decision = "too similar"
            else:
                decision = "keep"
            name = f"frame_{idx:06d}.jpg"
            if decision == "keep":
                h, w = img.shape[:2]
                s = cfg.max_side / max(h, w)
                if s < 1:
                    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(frames_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                last, last_t = small, idx / fps
            rows.append({"image_name": name, "video_frame": idx, "time_s": idx / fps,
                         "brightness": mean, "clipped": clipped, "sharpness": sharp,
                         "motion": motion, "decision": decision})
        idx += 1
    cap.release()
    log = pd.DataFrame(rows)

    # blur filter relative to this video's own sharpness
    kept = log["decision"] == "keep"
    thr = log.loc[kept, "sharpness"].median() * cfg.blur_ratio
    blurry = kept & (log["sharpness"] < thr)
    for name in log.loc[blurry, "image_name"]:
        (frames_dir / name).unlink(missing_ok=True)
    log.loc[blurry, "decision"] = "blurry"
    return log


PHOTO_TYPES = {".jpg", ".jpeg", ".png"}


def photo_files(folder):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in PHOTO_TYPES)


def use_photos(photos_dir, frames_dir, cfg):
    """Drone photos instead of a video: resize every usable photo into frames/.
    COLMAP shares one lens between all images, so photos of another size are left out."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows, sizes = [], []
    files = photo_files(photos_dir)
    for p in files:
        img = cv2.imread(str(p))
        sizes.append(None if img is None else img.shape[:2])
    known = [s for s in sizes if s]
    if not known:
        raise SystemExit(f"no readable JPG or PNG photos in {photos_dir}")
    common = max(set(known), key=known.count)
    for i, (p, size) in enumerate(zip(files, sizes)):
        name = f"frame_{i:06d}.jpg"
        decision = "unreadable" if size is None else "keep" if size == common else "different size"
        if decision == "keep":
            img = cv2.imread(str(p))
            s = min(1, cfg.max_side / max(size))
            img = cv2.resize(img, (round(size[1] * s), round(size[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(frames_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"image_name": name, "photo": p.name, "decision": decision})
    return pd.DataFrame(rows)


def sky_mask(img):
    """True where the pixel looks like sky: blue/bright-grey, smooth, connected to the top edge."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    cand = (((h >= 90) & (h <= 130) & (s >= 40) & (v >= 120)) | ((s < 40) & (v >= 200))).astype(np.uint8)
    edges = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F)
    cand &= (np.abs(edges) < 12).astype(np.uint8)
    _, labels = cv2.connectedComponents(cand)
    top = set(np.unique(labels[0, :])) - {0}
    sky = np.isin(labels, list(top)).astype(np.uint8)
    return cv2.morphologyEx(sky, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool)


def _load_yolo():
    try:
        from ultralytics import YOLO
        return YOLO("yolo11n-seg.pt")
    except Exception as e:  # ultralytics not installed or no internet for weights
        print("YOLO not available, skipping moving-object masks:", e)
        return None


MOVING = [0, 1, 2, 3, 5, 7]  # COCO ids: person, bicycle, car, motorcycle, bus, truck


def build_masks(frames_dir, masks_dir, cfg):
    """One mask per frame (black = ignore): sky + small moving objects."""
    masks_dir.mkdir(parents=True, exist_ok=True)
    model = _load_yolo() if cfg.use_yolo else None
    stats = []
    for p in sorted(frames_dir.glob("*.jpg")):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        ignore = sky_mask(img)
        obj_share = 0.0
        if model is not None:
            res = model(img, classes=MOVING, conf=0.4, verbose=False)[0]
            objects = np.zeros((h, w), np.uint8)
            if res.masks is not None:
                for poly in res.masks.xy:
                    poly = poly.astype(np.int32)
                    if cv2.contourArea(poly) <= cfg.max_object_area * h * w:
                        cv2.fillPoly(objects, [poly], 1)
                objects = cv2.dilate(objects, np.ones((15, 15), np.uint8))
            obj_share = objects.mean()
            ignore |= objects.astype(bool)
        cv2.imwrite(str(masks_dir / (p.name + ".png")), np.where(ignore, 0, 255).astype(np.uint8))
        stats.append({"image_name": p.name, "masked_fraction": ignore.mean(), "object_fraction": obj_share})
    return pd.DataFrame(stats)
