"""Phase 3: COLMAP sparse reconstruction, GPS alignment, PLY tools and meshing."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pycolmap


def run_sparse(frames_dir, masks_dir, colmap_dir, cfg, mapper="global", ordered=True):
    """Features -> matching (neighbours for video, every pair for unordered photos) -> mapping. Returns the largest model (also saved to sparse_best)."""
    colmap_dir.mkdir(parents=True, exist_ok=True)
    database = colmap_dir / "database.db"
    database.unlink(missing_ok=True)
    sparse_dir = colmap_dir / f"sparse_{mapper}"
    shutil.rmtree(sparse_dir, ignore_errors=True)
    sparse_dir.mkdir()

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"   # straight flights cannot pin down the 8-number OPENCV lens
    if masks_dir.exists():
        reader.mask_path = str(masks_dir)
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = cfg.max_features
    pycolmap.extract_features(database, frames_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction)

    if ordered:
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = cfg.sequential_overlap
        pycolmap.match_sequential(database, pairing_options=pairing)
        # a circling drone ends where it began: also compare the first and last frames, so the circle closes
        names = sorted(p.name for p in Path(frames_dir).glob("*.jpg"))
        if len(names) >= 40:
            ends = colmap_dir / "loop_pairs.txt"
            ends.write_text("\n".join(f"{a} {b}" for a in names[:10] for b in names[-10:]))
            loop = pycolmap.ImportedPairingOptions()
            loop.match_list_path = str(ends)
            pycolmap.match_image_pairs(database, pairing_options=loop)
    else:
        pycolmap.match_exhaustive(database)   # shortcut: slow above ~300 photos, use a vocabulary tree then

    if mapper == "global":
        models = pycolmap.global_mapping(database, frames_dir, sparse_dir)
    else:
        models = pycolmap.incremental_mapping(database, frames_dir, sparse_dir)
    if not models:
        raise RuntimeError("COLMAP could not build a model: check the frames overlap and are sharp")
    rec = max(models.values(), key=lambda r: r.num_reg_images())
    best = colmap_dir / "sparse_best"
    best.mkdir(exist_ok=True)
    rec.write(best)
    return rec


def align_to_gps(rec, frames_gps, max_error_m=3.0, reject_above_m=10.0):
    """Similarity transform (scale/rotate/move) from COLMAP cameras onto GPS positions.

    frames_gps: table with image_name, lat, lon, rel_alt.
    Returns (sim, mean_error_m, reference lat/lon/alt) or (None, None, None) if it fails,
    also when the mean error is too big for real GPS (wrong or made-up GPS file).
    """
    gps_tool = pycolmap.GPSTransform()
    names = {img.name for img in rec.images.values()}
    use = frames_gps[frames_gps["image_name"].isin(names)]
    if len(use) < 3:
        return None, None, None
    ref = tuple(use[["lat", "lon", "rel_alt"]].iloc[0])
    enu = gps_tool.ellipsoid_to_enu(use[["lat", "lon", "rel_alt"]].values, *ref)
    ransac = pycolmap.RANSACOptions()
    ransac.max_error = max_error_m
    sim = pycolmap.align_reconstruction_to_locations(rec, use["image_name"].tolist(), enu, 3, ransac)
    if sim is None:
        return None, None, None
    centers = np.array([rec.find_image_with_name(n).projection_center() for n in use["image_name"]])
    err = np.linalg.norm(sim * centers - enu, axis=1).mean()
    if err > reject_above_m:
        return None, None, None
    return sim, float(err), ref


PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}


def read_ply(path):
    """Read a binary point-cloud PLY (as written by COLMAP) into a NumPy structured array."""
    fields, n = [], 0
    with open(path, "rb") as f:
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, kind, name = line.split()
                fields.append((name, PLY_TYPES[kind]))
            elif line == "end_header":
                break
        return np.fromfile(f, dtype=np.dtype(fields), count=n)


def write_ply(path, arr):
    back = {"<f4": "float", "<f8": "double", "|u1": "uchar", "<i4": "int"}
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(arr)}\n"
    header += "".join(f"property {back[arr.dtype[n].str]} {n}\n" for n in arr.dtype.names)
    header += "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(arr.tobytes())


def crop_and_mesh(fused_ply, box_lo, box_hi, out_dir, depth=10, trim=5):
    """Keep dense points inside the reliable box, then Poisson-mesh them."""
    v = read_ply(fused_ply)
    xyz = np.column_stack([v["x"], v["y"], v["z"]])
    inside = np.all((xyz >= box_lo) & (xyz <= box_hi), axis=1)
    cropped = out_dir / "fused_cropped.ply"
    write_ply(cropped, v[inside])
    opts = pycolmap.PoissonMeshingOptions()
    opts.depth, opts.trim = depth, trim
    mesh = out_dir / "mesh.ply"
    pycolmap.poisson_meshing(cropped, mesh, opts)
    return cropped, mesh, int(inside.sum())


OPENMVS = Path(r"C:\openmvs")


def _openmvs(mvs, *steps):
    for name, *args in steps:
        print("       running", name, flush=True)
        subprocess.run([str(OPENMVS / f"{name}.exe"), *args], cwd=mvs, check=True, stdout=subprocess.DEVNULL)


def densify_with_openmvs(flight, sparse_dir, level=1):
    """Dense coloured points with OpenMVS (CPU). Writes colmap/mvs/scene_dense.ply."""
    mvs = Path(flight) / "colmap" / "mvs"
    pycolmap.undistort_images(output_path=str(mvs), input_path=str(sparse_dir), image_path=str(Path(flight) / "frames"))
    pycolmap.Reconstruction(str(mvs / "sparse")).write_text(str(mvs / "sparse"))
    _openmvs(mvs, ["InterfaceCOLMAP", "-i", ".", "-o", "scene.mvs", "--image-folder", "images"],
             ["DensifyPointCloud", "scene.mvs", "--resolution-level", str(level)])
    for depth_map in mvs.glob("*.dmap"):             # only needed while densifying
        depth_map.unlink()
    return mvs / "scene_dense.ply"


def shrink_textures(mvs, side=4096):
    """An 8192 px texture takes about 270 MB of graphics memory and makes a laptop browser crawl."""
    import cv2
    for path in Path(mvs).glob("scene_textured*.jpg"):
        img = cv2.imread(str(path))
        scale = side / max(img.shape[:2])
        if scale < 1:
            cv2.imwrite(str(path), cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])


def colour_surface(mvs):
    """OpenMVS surfaces have no colour: give every vertex the colour of its nearest dense point."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(mvs / "scene_dense_mesh.ply"))
    cloud = o3d.io.read_point_cloud(str(mvs / "scene_dense.ply"))
    tree, colours = o3d.geometry.KDTreeFlann(cloud), np.asarray(cloud.colors)
    nearest = [tree.search_knn_vector_3d(v, 1)[1][0] for v in np.asarray(mesh.vertices)]
    mesh.vertex_colors = o3d.utility.Vector3dVector(colours[nearest])
    o3d.io.write_triangle_mesh(str(mvs / "surface.ply"), mesh)


def texture_with_openmvs(flight, sparse_dir, decimate=0.1, level=1):
    """Photo-textured mesh with OpenMVS (CPU). Writes colmap/mvs/scene_textured.obj.
    Settings that worked on our data: half-res densify, 10% decimation, seam levelling OFF
    (on this data seam levelling painted every patch black)."""
    mvs = Path(flight) / "colmap" / "mvs"
    if not (mvs / "scene_dense.mvs").exists():
        densify_with_openmvs(flight, sparse_dir, level)
    _openmvs(mvs, ["ReconstructMesh", "scene_dense.mvs"],
             ["TextureMesh", "scene.mvs", "-m", "scene_dense_mesh.ply", "-o", "scene_textured.mvs",
              "--export-type", "obj", "--decimate", str(decimate), "--cost-smoothness-ratio", "1",
              "--global-seam-leveling", "0", "--local-seam-leveling", "0",
              "--empty-color", str(0x3A3A3C)])     # parts no photo saw: dark grey instead of bright orange
    shrink_textures(mvs)
    colour_surface(mvs)
    return mvs / "scene_textured.obj"
