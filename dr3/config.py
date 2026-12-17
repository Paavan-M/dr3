"""All tunable settings in one place."""
from dataclasses import dataclass


@dataclass
class Config:
    # frame selection (preprocess.py)
    candidate_fps: float = 6.0      # how many frames per second to look at
    min_motion: float = 0.04        # keep a frame after the view shifts 4% of its width
    max_gap_s: float = 0.5          # but never go longer than this without a frame (slow or forward flight)
    max_side: int = 1600            # resize frames so the longest side is 1600 px
    dark: float = 40                # mean brightness below this = too dark
    bright: float = 220             # mean brightness above this = overexposed
    max_clipped: float = 0.25       # more than 25% pure black/white pixels = bad exposure
    blur_ratio: float = 0.4         # sharpness below 40% of the median = blurry

    # masks
    use_yolo: bool = True           # mask cars/people with YOLO if ultralytics is installed
    max_object_area: float = 0.02   # YOLO objects bigger than 2% of the frame are mistakes

    # reconstruction (reconstruct.py)
    max_features: int = 8000
    sequential_overlap: int = 10     # neighbours each frame is matched with

    dense_level: int = 1             # dense points from photos at 1/2 size; 2 = 1/4 size, about 4x faster

    # quality (quality.py)
    grid_size: int = 40
    reliable_conf: float = 0.7

    # feedback (feedback.py)
    num_targets: int = 10


FAST = Config(min_motion=0.08, max_gap_s=1.0, max_side=1200, max_features=4000, dense_level=2)   # half the frames, smaller
FULL = Config()                                                    # best quality
