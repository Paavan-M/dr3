# DR3: drone footage in, disaster map out

DR3 turns one drone video, or a set of overlapping photos, into a 3D model. It then scores how far each part of the model can be trusted, tells the pilot where to fly again, and for disaster sites marks rubble, people and possible landing spots.

**Live viewer:** https://paavan-m.github.io/dr3/

![The front page, its confidence step, and a rubble street as photo texture and as a disaster map](docs/screenshots.jpg)

## What it does

| Step | What happens | Code |
|---|---|---|
| 1. Pick frames | Keeps a frame only when the view has moved enough and it is sharp and well exposed | `dr3/preprocess.py` |
| 2. Mask | Hides sky, people and vehicles so they don't confuse the matching (YOLO11) | `dr3/preprocess.py` |
| 3. Rebuild | Finds camera positions and 3D points with COLMAP's global mapper | `dr3/reconstruct.py` |
| 4. Score | Gives every point a confidence from 0 to 1 and makes a coverage grid | `dr3/quality.py` |
| 5. Surface | Dense points, surface and photo texture with OpenMVS | `dr3/reconstruct.py` |
| 6. Disaster layers | Roughness map, tracked people, danger and landing zones | `dr3/disaster.py` |
| 7. Report | Quality grade, where to fly again, dashboard | `dr3/feedback.py`, `dr3/dashboard.py` |

## Results

Built in Full mode on a laptop without an NVIDIA GPU. Only the sample flight's dense points came from a free Colab GPU (`colab_dense.py`).

| Flight | Frames | Dense points | Reprojection error | Good coverage | Score |
|---|---|---|---|---|---|
| Rubble street | 77 | 889,077 | 0.41 px | 79.1% | **0.76 Good** |
| Sample flight | 120 | 3,240,839 | 0.40 px | 60.7% | 0.66 Fair |
| Wildfire street | 86 | 563,051 | 0.36 px | 45.7% | 0.55 Fair |
| Glass tower | 140 | 1,599,440 | 0.52 px | 41.8% | 0.53 Fair |
| Quake | 102 | 439,158 | 0.38 px | 34.7% | 0.49 Poor |

The quake video is graded Poor because the drone flew one straight pass. Saying so is the point of the score.

**How confidence works:** it is the average of three things: how exactly a point lands back in its photos, how many photos saw it, and how wide the angle between them was. To check it, each point was rebuilt twice from two halves of its photos. Points with higher confidence moved less (rank correlation -0.54 on quake and -0.60 on the sample flight, where -1 is perfect).

## Run it

You need Windows and Python. The surface and photo texture steps also need [OpenMVS](https://github.com/cdcseacave/openMVS/releases) unzipped to `C:\openmvs`. Without it you still get the sparse model, the scores and the report.

```
git clone https://github.com/Paavan-M/dr3.git
cd dr3
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
start_demo.bat
```

The website opens at http://localhost:8000. Upload one video, or at least 5 overlapping JPG or PNG photos.

Or use the command line:

```
python run_pipeline.py --video flight.mp4 --kind disaster --mode fast
python run_pipeline.py --photos my_photos --kind 3d --mode full
python run_pipeline.py --flight data/flight --validate
```

| Mode | Time for a short clip | Rubble street | Glass tower |
|---|---|---|---|
| Fast | 20 to 30 minutes | 0.54 Fair (33 frames) | 0.43 Poor (70 frames) |
| Full | about 1 hour | 0.76 Good (77 frames) | 0.53 Fair (140 frames) |

## Put your own models online

`python export_site.py` writes `site/`, a view-only copy of the website. Pushing it to `main` publishes it through GitHub Pages. Uploading and rebuilding still need a computer running `app.py`, which has no login, so don't expose it to the internet as it is.

## Limits

- Landing spots and danger zones are suggestions from shape alone. They are **not** safe for real rescue decisions.
- "Rubble" means rough ground. Trees and bushes are rough too.
- Glass, water and single straight passes rebuild badly.
- Danger zones are relative to each site, so two sites can't be compared by colour.
- GPS alignment from DJI `.SRT` files is written but not tested with real drone GPS.
- Photo input was tested with video frames, not yet with real drone photos.

## Built with

Python, pycolmap (COLMAP), OpenMVS, Open3D, Ultralytics YOLO11, FastAPI and three.js.    
