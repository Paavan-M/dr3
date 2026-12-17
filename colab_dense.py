# Paste this whole file into ONE Colab cell (Runtime -> T4 GPU first).
# Before running: upload dr3_for_colab.zip (frames + masks + colmap/sparse_best) and wait for it to finish.
import subprocess, sys, shutil
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycolmap-cuda12"], check=True)
subprocess.run(["unzip", "-q", "-o", "dr3_for_colab.zip", "-d", "flight"], check=True)

import pycolmap
from google.colab import drive
drive.mount("/content/drive")

flight = [p for p in Path(".").rglob("frames") if p.is_dir()][0].parent
dense = flight / "colmap" / "dense"
print("GPU build:", pycolmap.has_cuda)

pycolmap.undistort_images(dense, flight / "colmap" / "sparse_best", flight / "frames")
pm = pycolmap.PatchMatchOptions()
pm.max_image_size = 1600
pm.geom_consistency = True
pm.filter_min_triangulation_angle = 5.0
pm.filter_min_num_consistent = 3
pycolmap.patch_match_stereo(dense, options=pm)
pycolmap.stereo_fusion(dense / "fused.ply", dense, output_type="PLY")

out = Path("/content/drive/MyDrive/dr3"); out.mkdir(parents=True, exist_ok=True)
shutil.copy(dense / "fused.ply", out / "fused.ply")
print("Done: fused.ply saved to Google Drive / dr3")
