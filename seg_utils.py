
import numpy as np
import cv2
from skimage.morphology import skeletonize

CLASS_NAMES = ["Free Space", "Parking Markers", "Other Vehicles", "Curbs/Pillars/Walls", "Ego Vehicle"]
# display palette of the web app: the ego car is orange (not black) so it is never confused with hidden classes
CLASS_COLORS = np.array([[0, 0, 255], [255, 255, 255], [255, 0, 0], [0, 255, 0], [255, 140, 0]], dtype=np.uint8)
# classes whose separate pieces we count
COUNTED = {1: "Parking marker segments", 2: "Vehicles", 3: "Curb/pillar/wall segments"}


def colorize(mask):
    return CLASS_COLORS[np.asarray(mask, dtype=np.uint8)]


def count_objects(binary, min_area):
    """Opening (removes speckle) then connected components larger than min_area."""
    b = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum())


def measure_mask(mask):
    """Percentage of each class (from the raw mask) and object counts (after cleaning)."""
    mask = np.asarray(mask, dtype=np.uint8)
    h, w = mask.shape
    min_area = max(8, int(0.0005 * h * w))
    out = {}
    for c, name in enumerate(CLASS_NAMES):
        out[f"{name} (%)"] = 100.0 * float((mask == c).sum()) / mask.size
    for c, label in COUNTED.items():
        out[f"{label} (count)"] = count_objects(mask == c, min_area)
    # length of the marker lines = number of pixels of their 1-pixel-wide skeleton
    out["Parking marker length (skeleton px)"] = int(skeletonize(mask == 1).sum())
    return out
