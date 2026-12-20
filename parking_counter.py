"""Smart parking occupancy counter.

Watches a fixed camera view of a car park, decides for every bay whether it is
occupied, and logs the occupancy rate over the clip. Each bay is a polygon
region of interest; a bay is called occupied when the edge density inside it is
high (a car body, roof and windows carry far more edges than bare asphalt) or
when the background model sees fresh motion in it (a car arriving). Per-bay
decisions are then smoothed over time so a single noisy frame cannot flip a bay.

Pipeline
--------
1. Define bay ROIs on the fixed camera view (polygons, shrunk to skip the paint).
2. Per frame: Canny edges -> edge density inside each bay's inner polygon.
3. Per frame: MOG2 background subtraction -> motion fraction inside each bay.
4. Fuse the two cues, calibrate the two thresholds on the first half of the clip.
5. Temporal smoothing: per-bay majority vote over a rolling window of frames.
6. Occupancy log: occupied bays per frame, plotted against the truth.

Author: Loay Abdelgayed - ID 220469
Built for the CSE381 Computer Vision capstone (Project 7, Tier 2)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Default decision thresholds (re-calibrated per clip by ``calibrate``).
EDGE_THRESHOLD = 0.06
MOTION_THRESHOLD = 0.03
SMOOTH_WINDOW = 5


# --------------------------------------------------------------------------- #
# Car park geometry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Bay:
    name: str
    rect: Tuple[int, int, int, int]      # x, y, width, height (bounding box)
    quad: Optional[Tuple[Tuple[int, int], ...]] = None   # 4 corners, for a perspective bay

    @classmethod
    def from_quad(cls, name: str, points: Sequence[Sequence[float]]) -> "Bay":
        """Build a bay from four corners; the rect is only its bounding box."""
        pts = [(int(round(float(px))), int(round(float(py)))) for px, py in points]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        rect = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        return cls(name=name, rect=rect, quad=tuple(pts))

    @property
    def polygon(self) -> np.ndarray:
        if self.quad is not None:
            return np.array(self.quad, np.int32)
        x, y, w, h = self.rect
        return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.int32)

    @property
    def centre(self) -> Tuple[float, float]:
        pts = self.polygon.astype(np.float32)
        return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))


@dataclass(frozen=True)
class CarPark:
    width: int
    height: int
    bays: List[Bay]
    lane_y: int = 0
    far_lane_y: int = 0

    @property
    def n_bays(self) -> int:
        return len(self.bays)


def default_car_park(n_bays: int = 6) -> CarPark:
    """Six bays in one row, a near lane and a far lane, 960x540 view."""
    bays = [Bay(f"B{i + 1}", (60 + i * 130, 60, 120, 170)) for i in range(n_bays)]
    return CarPark(width=960, height=540, bays=bays, lane_y=330, far_lane_y=430)


# --------------------------------------------------------------------------- #
# Rendering a synthetic scene
# --------------------------------------------------------------------------- #
def render_background(park: CarPark, seed: int = 0) -> np.ndarray:
    """Asphalt, painted bay lines, kerb. Static for the whole clip."""
    rng = np.random.default_rng(seed)
    small = (78.0 + rng.normal(0.0, 5.0, (park.height // 8, park.width // 8))).astype(np.float32)
    asphalt = cv2.resize(small, (park.width, park.height), interpolation=cv2.INTER_CUBIC)
    img = np.dstack([asphalt, asphalt * 1.01, asphalt * 1.04])
    img = np.clip(img, 0, 255).astype(np.uint8)

    cv2.rectangle(img, (0, 0), (park.width, 40), (52, 52, 58), -1)      # wall
    cv2.line(img, (0, 42), (park.width, 42), (168, 168, 168), 3)        # kerb

    for bay in park.bays:
        x, y, w, h = bay.rect
        cv2.rectangle(img, (x, y), (x + w, y + h), (206, 206, 206), 4)
        cv2.putText(img, bay.name, (x + 4, y + h + 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (215, 215, 215), 2, cv2.LINE_AA)

    # lane markings well away from the bays
    for x in range(20, park.width - 20, 90):
        cv2.line(img, (x, park.lane_y + 55), (x + 45, park.lane_y + 55), (200, 200, 200), 3)
    cv2.putText(img, "P", (park.width - 60, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                (190, 190, 200), 3, cv2.LINE_AA)
    return img


def _car_patch(width: int, height: int, colour: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Top-down car drawn upright (nose at the top) plus its alpha mask.

    The body carries strong internal contrast on purpose (dark glass, bright
    roof and highlights) because the classifier reads a bay by its edge density,
    and a flat colour patch would have almost no edges inside it.
    """
    pad = 8
    patch = np.zeros((height + 2 * pad, width + 2 * pad, 3), np.uint8)
    x0, y0 = pad, pad
    r = max(6, int(width * 0.26))

    # body: a rounded rectangle
    cv2.rectangle(patch, (x0 + r, y0), (x0 + width - r, y0 + height), colour, -1)
    cv2.rectangle(patch, (x0, y0 + r), (x0 + width, y0 + height - r), colour, -1)
    for cx in (x0 + r, x0 + width - r):
        for cy in (y0 + r, y0 + height - r):
            cv2.circle(patch, (cx, cy), r, colour, -1)

    glass = (22, 26, 30)
    # windscreen, roof, rear window: the edges the classifier actually sees
    cv2.rectangle(patch, (x0 + int(width * 0.14), y0 + int(height * 0.14)),
                  (x0 + int(width * 0.86), y0 + int(height * 0.33)), glass, -1)
    cv2.rectangle(patch, (x0 + int(width * 0.18), y0 + int(height * 0.37)),
                  (x0 + int(width * 0.82), y0 + int(height * 0.57)), (198, 198, 204), -1)
    cv2.rectangle(patch, (x0 + int(width * 0.14), y0 + int(height * 0.61)),
                  (x0 + int(width * 0.86), y0 + int(height * 0.80)), glass, -1)
    # roof highlight and side specular lines
    cv2.line(patch, (x0 + int(width * 0.30), y0 + int(height * 0.42)),
             (x0 + int(width * 0.30), y0 + int(height * 0.53)), (255, 255, 255), 2)
    cv2.line(patch, (x0 + 5, y0 + int(height * 0.35)), (x0 + 5, y0 + int(height * 0.85)),
             (232, 232, 238), 2)
    cv2.line(patch, (x0 + width - 5, y0 + int(height * 0.35)),
             (x0 + width - 5, y0 + int(height * 0.85)), (232, 232, 238), 2)
    # headlights
    for fx in (0.22, 0.78):
        cv2.circle(patch, (x0 + int(width * fx), y0 + int(height * 0.08)), 4, (245, 245, 225), -1)
    # outline
    cv2.rectangle(patch, (x0, y0), (x0 + width, y0 + height), (12, 12, 14), 2)
    mask = (patch.sum(axis=2) > 0).astype(np.uint8) * 255
    return patch, mask


def draw_car(img: np.ndarray, centre: Tuple[float, float], size: Tuple[int, int],
             colour: Tuple[int, int, int], angle: float = 0.0) -> np.ndarray:
    """Composite a car onto ``img`` (returns a new image)."""
    width, height = size
    patch, mask = _car_patch(width, height, colour)
    if angle % 180 != 0:
        h, w = patch.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        matrix[0, 2] += nw / 2 - w / 2
        matrix[1, 2] += nh / 2 - h / 2
        patch = cv2.warpAffine(patch, matrix, (nw, nh))
        mask = cv2.warpAffine(mask, matrix, (nw, nh))

    cx, cy = int(round(centre[0])), int(round(centre[1]))
    ph, pw = patch.shape[:2]
    x0, y0 = cx - pw // 2, cy - ph // 2
    x1, y1 = x0 + pw, y0 + ph
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return img
    sub_mask = mask[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    sub_patch = patch[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    out = img.copy()
    roi = out[dy0:dy1, dx0:dx1]
    roi[sub_mask > 0] = sub_patch[sub_mask > 0]
    return out


# --------------------------------------------------------------------------- #
# Vehicle schedules (the scripted ground truth)
# --------------------------------------------------------------------------- #
@dataclass
class Vehicle:
    name: str
    bay: Optional[str]                       # bay it parks in, if any
    size: Tuple[int, int]
    colour: Tuple[int, int, int]
    keyframes: List[Tuple[int, float, float, float]]   # frame, cx, cy, angle
    visible: Tuple[int, int]                 # inclusive frame range

    def pose(self, frame: int) -> Optional[Tuple[float, float, float]]:
        if not self.visible[0] <= frame <= self.visible[1]:
            return None
        keys = self.keyframes
        if frame <= keys[0][0]:
            return keys[0][1], keys[0][2], keys[0][3]
        for (f0, x0, y0, a0), (f1, x1, y1, a1) in zip(keys, keys[1:]):
            if f0 <= frame <= f1:
                t = 0.0 if f1 == f0 else (frame - f0) / (f1 - f0)
                return x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, a0 + (a1 - a0) * t
        return keys[-1][1], keys[-1][2], keys[-1][3]


def demo_vehicles(park: CarPark) -> List[Vehicle]:
    """One clip: two bays occupied from the start, one car leaves, two arrive,
    and one car drives straight through without parking."""
    b = park.bays
    lane = park.lane_y
    out = [
        Vehicle("parked_a", b[0].name, (96, 150), (60, 60, 170),
                [(0, *b[0].centre, 0)], (0, 179)),
        Vehicle("parked_d", b[3].name, (96, 150), (150, 90, 40),
                [(0, *b[3].centre, 0)], (0, 179)),
        # leaves bay 3 (index 2): reverse out, then drive off to the left
        Vehicle("leaver_c", b[2].name, (96, 150), (40, 140, 70),
                [(0, *b[2].centre, 0), (60, *b[2].centre, 0),
                 (82, b[2].centre[0], lane, 0), (104, -90, lane, 90)],
                (0, 104)),
        # arrives from the left, reverses into bay 5 (index 4)
        Vehicle("arriver_e", b[4].name, (96, 150), (170, 170, 60),
                [(18, -90, lane, 90), (54, b[4].centre[0], lane, 90),
                 (78, *b[4].centre, 0)],
                (18, 179)),
        # arrives from the right, reverses into bay 6 (index 5)
        Vehicle("arriver_f", b[5].name, (96, 150), (90, 90, 200),
                [(100, park.width + 90, lane, 270), (130, b[5].centre[0], lane, 270),
                 (152, b[5].centre[0], b[5].centre[1], 360)],   # 270 -> 360, no 180 deg spin
                (100, 179)),
        # drives past in the far lane and never parks
        Vehicle("through_g", None, (96, 150), (140, 140, 140),
                [(112, park.width + 90, park.far_lane_y, 90),
                 (179, -90, park.far_lane_y, 90)],
                (112, 179)),
    ]
    return out


def _aabb(centre: Tuple[float, float], size: Tuple[int, int], angle: float) -> Tuple[float, float, float, float]:
    w, h = size
    if int(round(angle)) % 180 == 90:
        w, h = h, w
    return centre[0] - w / 2, centre[1] - h / 2, w, h


def occupancy_truth(park: CarPark, vehicles: Sequence[Vehicle], frame: int,
                    cover: float = 0.35) -> np.ndarray:
    """A bay is occupied when one car covers at least ``cover`` of its area."""
    truth = np.zeros(park.n_bays, bool)
    for i, bay in enumerate(park.bays):
        bx, by, bw, bh = bay.rect
        for vehicle in vehicles:
            pose = vehicle.pose(frame)
            if pose is None:
                continue
            x, y, w, h = _aabb((pose[0], pose[1]), vehicle.size, pose[2])
            ix = max(0.0, min(bx + bw, x + w) - max(bx, x))
            iy = max(0.0, min(by + bh, y + h) - max(by, y))
            if (ix * iy) / (bw * bh) >= cover:
                truth[i] = True
                break
    return truth


def render_frame(park: CarPark, background: np.ndarray, vehicles: Sequence[Vehicle],
                 frame: int, seed: int = 0) -> np.ndarray:
    """One camera frame: background, every visible car, sensor noise."""
    rng = np.random.default_rng(10_000 + seed * 1_000 + frame)
    img = background.copy()
    for vehicle in vehicles:
        pose = vehicle.pose(frame)
        if pose is None:
            continue
        img = draw_car(img, (pose[0], pose[1]), vehicle.size, vehicle.colour, pose[2])
    flicker = 3.0 * np.sin(frame * 0.21)
    img = img.astype(np.float32) + flicker + rng.normal(0.0, 2.2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def simulate_clip(park: CarPark, n_frames: int = 180, seed: int = 0
                  ) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """Yield (frame index, frame image, ground-truth occupancy)."""
    background = render_background(park, seed=seed)
    vehicles = demo_vehicles(park)
    for frame in range(n_frames):
        yield frame, render_frame(park, background, vehicles, frame, seed), \
            occupancy_truth(park, vehicles, frame)


# --------------------------------------------------------------------------- #
# A bay table for a real camera view
# --------------------------------------------------------------------------- #
@dataclass
class BayTable:
    """A camera view described by a JSON file: image size plus bay quads."""

    park: CarPark
    truth: Dict[str, Optional[bool]]
    source: str = ""

    @property
    def labelled(self) -> bool:
        return any(v is not None for v in self.truth.values())


def load_bay_table(path: Path, image_size: Tuple[int, int]) -> BayTable:
    """Read bay quads from JSON, scaled onto the image actually loaded.

    The table stores pixel corners for the size it was drawn on, so the same
    table still fits if the photo is resized: every corner is scaled by the ratio
    between the table's size and the image's real size.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    img_w, img_h = image_size
    table_w = float(data.get("width") or img_w)
    table_h = float(data.get("height") or img_h)
    sx, sy = img_w / table_w, img_h / table_h

    bays: List[Bay] = []
    truth: Dict[str, Optional[bool]] = {}
    for entry in data["bays"]:
        quad = entry.get("quad")
        if quad is None:
            x, y, w, h = entry["rect"]
            quad = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        points = [(px * sx, py * sy) for px, py in quad]
        bays.append(Bay.from_quad(str(entry["name"]), points))
        occupied = entry.get("occupied")
        truth[str(entry["name"])] = None if occupied is None else bool(occupied)

    park = CarPark(width=img_w, height=img_h, bays=bays)
    return BayTable(park=park, truth=truth, source=str(path))


# --------------------------------------------------------------------------- #
# Per-bay features and classification
# --------------------------------------------------------------------------- #
def inner_polygon(bay: Bay, shrink: float = 0.14) -> np.ndarray:
    """Bay polygon pulled inwards, so painted lines and bay labels are excluded.

    For a rectangular bay each side moves in by ``shrink`` of that side's length.
    A perspective bay is a quad, so the whole polygon is scaled about its own
    centroid by the same fraction instead.
    """
    if bay.quad is not None:
        pts = bay.polygon.astype(np.float32)
        centre = pts.mean(axis=0)
        return np.round(centre + (pts - centre) * (1.0 - 2.0 * shrink)).astype(np.int32)
    x, y, w, h = bay.rect
    dx, dy = int(round(w * shrink)), int(round(h * shrink))
    return np.array([[x + dx, y + dy], [x + w - dx, y + dy],
                     [x + w - dx, y + h - dy], [x + dx, y + h - dy]], np.int32)


def bay_masks(park: CarPark, shrink: float = 0.14) -> List[np.ndarray]:
    masks = []
    for bay in park.bays:
        mask = np.zeros((park.height, park.width), np.uint8)
        cv2.fillPoly(mask, [inner_polygon(bay, shrink)], 255)
        masks.append(mask)
    return masks


def edge_map(gray: np.ndarray, low: int = 50, high: int = 140) -> np.ndarray:
    """Canny edges on a lightly smoothed frame (sensor noise would fire Canny)."""
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.Canny(smooth, low, high)


def edge_density(edges: np.ndarray, masks: Sequence[np.ndarray]) -> np.ndarray:
    return np.array([cv2.mean(edges, mask=m)[0] / 255.0 for m in masks])


def motion_fraction(foreground: np.ndarray, masks: Sequence[np.ndarray]) -> np.ndarray:
    """Share of each bay the background model calls moving (shadow pixels ignored)."""
    moving = (foreground == 255).astype(np.uint8) * 255
    return np.array([cv2.mean(moving, mask=m)[0] / 255.0 for m in masks])


class OccupancyCounter:
    """Per-bay edge + motion fusion with a rolling majority vote."""

    def __init__(self, park: CarPark, edge_threshold: float = EDGE_THRESHOLD,
                 motion_threshold: float = MOTION_THRESHOLD,
                 smooth_window: int = SMOOTH_WINDOW, shrink: float = 0.14) -> None:
        self.park = park
        self.edge_threshold = edge_threshold
        self.motion_threshold = motion_threshold
        self.smooth_window = smooth_window
        self.masks = bay_masks(park, shrink)
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=25, detectShadows=True
        )
        self.history: deque = deque(maxlen=max(1, smooth_window))

    def features(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        foreground = self.subtractor.apply(gray)
        return edge_density(edge_map(gray), self.masks), motion_fraction(foreground, self.masks)

    def decide(self, edge: np.ndarray, motion: np.ndarray) -> np.ndarray:
        return (edge > self.edge_threshold) | (motion > self.motion_threshold)

    def update(self, frame: np.ndarray, smooth: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        edge, motion = self.features(frame)
        raw = self.decide(edge, motion)
        self.history.append(raw)
        if not smooth:
            return raw, edge, motion
        votes = np.array(self.history, dtype=np.uint8)
        return votes.sum(axis=0) * 2 > votes.shape[0], edge, motion


def smooth_decisions(raw: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    """Majority vote over ``window`` frames (works on a recorded decision matrix)."""
    out = np.zeros_like(raw, dtype=bool)
    for i in range(raw.shape[0]):
        lo = max(0, i - window + 1)
        votes = raw[lo:i + 1].astype(np.uint8)
        out[i] = votes.sum(axis=0) * 2 > votes.shape[0]
    return out


def collect_scores(park: CarPark, n_frames: int = 180, seed: int = 0
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Run the clip once, recording per-bay edge and motion scores plus truth."""
    counter = OccupancyCounter(park)
    edge_rows, motion_rows, truth_rows = [], [], []
    frames: List[np.ndarray] = []
    for _, frame, truth in simulate_clip(park, n_frames, seed):
        edge, motion = counter.features(frame)
        edge_rows.append(edge)
        motion_rows.append(motion)
        truth_rows.append(truth)
        frames.append(frame)
    return np.array(edge_rows), np.array(motion_rows), np.array(truth_rows), frames


# --------------------------------------------------------------------------- #
# Calibration and evaluation
# --------------------------------------------------------------------------- #
def frame_accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float((pred == truth).mean())


def per_bay_accuracy(pred: np.ndarray, truth: np.ndarray) -> List[float]:
    return [float((pred[:, i] == truth[:, i]).mean()) for i in range(truth.shape[1])]


def calibrate(edge: np.ndarray, motion: np.ndarray, truth: np.ndarray,
              edge_grid: Optional[Sequence[float]] = None,
              motion_grid: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Grid-search the two thresholds on the frames it is given."""
    edge_grid = edge_grid if edge_grid is not None else np.linspace(0.01, 0.20, 39)
    motion_grid = motion_grid if motion_grid is not None else np.linspace(0.0, 0.20, 21)
    best = {"edge_threshold": EDGE_THRESHOLD, "motion_threshold": MOTION_THRESHOLD,
            "accuracy": -1.0}
    for t_edge in edge_grid:
        for t_motion in motion_grid:
            pred = (edge > t_edge) | (motion > t_motion)
            acc = frame_accuracy(pred, truth)
            if acc > best["accuracy"]:
                best = {"edge_threshold": float(t_edge), "motion_threshold": float(t_motion),
                        "accuracy": acc}
    return best


# --------------------------------------------------------------------------- #
# One still frame: the real-camera path
# --------------------------------------------------------------------------- #
def otsu_threshold(values: Sequence[float], bins: int = 64) -> float:
    """The score that best splits a set of bay measurements into two groups.

    This is the 1-D Otsu criterion (maximise the between-class variance of the
    histogram) rather than anything fitted to the synthetic clip, so on a real
    camera view the decision threshold comes from that view's own bays.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2 or float(v.max() - v.min()) < 1e-9:
        return float(v.mean()) if v.size else 0.0
    hist, edges = np.histogram(v, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(np.float64)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    valid = (w0 > 0) & (w1 > 0)
    between = np.zeros(bins)
    mu0 = m0[valid] / w0[valid]
    mu1 = (m0[-1] - m0[valid]) / w1[valid]
    between[valid] = (mu0 - mu1) ** 2 * w0[valid] * w1[valid]
    return float(centres[int(np.argmax(between))])


def classify_still(park: CarPark, frame: np.ndarray, edge_threshold: float = EDGE_THRESHOLD,
                   shrink: float = 0.14) -> dict:
    """Edge-density occupancy for one still photograph.

    The motion cue is deliberately absent: a background model needs a clip, and
    on the very first frame MOG2 reports the whole image as foreground, which
    would call every bay occupied. A still therefore gets the edge cue only, and
    says so in its output.
    """
    masks = bay_masks(park, shrink)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = edge_map(gray)
    scores = edge_density(edges, masks)
    return {"scores": scores, "occupied": scores > edge_threshold,
            "edges": edges, "masks": masks, "edge_threshold": edge_threshold}


def accuracy_against_truth(names: Sequence[str], decisions: np.ndarray,
                           truth: Dict[str, Optional[bool]]) -> Tuple[float, int, int]:
    """Share of bays the decision got right, over the bays that carry a label."""
    correct = total = 0
    for name, decision in zip(names, decisions):
        label = truth.get(name)
        if label is None:
            continue
        total += 1
        correct += int(bool(decision) == bool(label))
    return (correct / total if total else float("nan")), correct, total


def save_still_figure(park: CarPark, frame: np.ndarray, result: dict, path: Path,
                      title: str) -> None:
    """Annotated still plus the per-bay score bar chart, with the threshold drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    annotated = frame.copy()
    overlay = annotated.copy()
    for bay, occ in zip(park.bays, result["occupied"]):
        colour = (50, 50, 225) if occ else (70, 190, 70)
        cv2.fillPoly(overlay, [inner_polygon(bay)], colour)
    annotated = cv2.addWeighted(overlay, 0.32, annotated, 0.68, 0)
    for bay, occ, score in zip(park.bays, result["occupied"], result["scores"]):
        colour = (50, 50, 225) if occ else (70, 190, 70)
        cv2.polylines(annotated, [inner_polygon(bay)], True, colour, 2)
        cx, cy = bay.centre
        label = f"{bay.name} {score:.3f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(annotated, (int(cx - tw / 2) - 3, int(cy - th / 2) - 3),
                      (int(cx + tw / 2) + 3, int(cy + th / 2) + 3), (20, 20, 22), -1)
        cv2.putText(annotated, label, (int(cx - tw / 2), int(cy + th / 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(15, 5.4),
                                         gridspec_kw={"width_ratios": [2.05, 1]})
    ax_img.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    ax_img.set_title(title, fontsize=11)
    ax_img.axis("off")

    names = [b.name for b in park.bays]
    colours = ["#b03030" if o else "#2b7a2b" for o in result["occupied"]]
    ax_bar.bar(names, result["scores"], color=colours)
    ax_bar.axhline(result["edge_threshold"], color="#333333", linestyle="--", linewidth=1.2,
                   label=f"threshold {result['edge_threshold']:.3f}")
    for i, score in enumerate(result["scores"]):
        ax_bar.text(i, score + 0.002, f"{score:.3f}", ha="center", fontsize=8)
    ax_bar.set_ylabel("Canny edge density inside the bay")
    ax_bar.set_title("per-bay score (red = called occupied)")
    ax_bar.legend(fontsize=9, loc="upper left")
    ax_bar.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_still(image_path: Path, table_path: Path, out_dir: Path,
              edge_threshold: Optional[float] = None, auto_threshold: bool = False,
              max_side: int = 1600) -> dict:
    """Classify one real photograph using a bay table, and write the outputs."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise SystemExit(f"cannot read {image_path}")
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    h, w = frame.shape[:2]

    table = load_bay_table(table_path, (w, h))
    park = table.park
    threshold = EDGE_THRESHOLD if edge_threshold is None else float(edge_threshold)

    result = classify_still(park, frame, threshold)
    names = [b.name for b in park.bays]
    acc, correct, labelled = accuracy_against_truth(names, result["occupied"], table.truth)
    auto = otsu_threshold(result["scores"])
    auto_result = classify_still(park, frame, auto)
    auto_acc, auto_correct, _ = accuracy_against_truth(names, auto_result["occupied"], table.truth)

    summary = {
        "mode": "still",
        "image": str(image_path),
        "bay_table": str(table_path),
        "image_size": [int(w), int(h)],
        "bays": len(park.bays),
        "edge_threshold": round(threshold, 4),
        "motion_cue": "not used on a still (a background model needs a clip)",
        "occupied": [bool(v) for v in result["occupied"]],
        "edge_density": [round(float(s), 4) for s in result["scores"]],
        "labelled_bays": labelled,
        "accuracy": None if not labelled else round(acc, 4),
        "correct": correct,
        "otsu_threshold": round(auto, 4),
        "otsu_accuracy": None if not labelled else round(auto_acc, 4),
        "otsu_correct": auto_correct,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "per_bay.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bay", "edge_density", "occupied", "threshold", "hand_label"])
        for bay, score, occ in zip(park.bays, result["scores"], result["occupied"]):
            writer.writerow([bay.name, round(float(score), 4), int(bool(occ)),
                             round(threshold, 4),
                             "" if table.truth[bay.name] is None else int(table.truth[bay.name])])
    save_still_figure(park, frame, result, out_dir / "real_parking.jpg",
                      f"real still: {Path(image_path).name}, {len(park.bays)} bays, "
                      f"edge density only")
    return summary


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _overlay_bays(img: np.ndarray, park: CarPark, occupied: np.ndarray,
                  labels: bool = True) -> np.ndarray:
    out = img.copy()
    overlay = out.copy()
    for bay, occ in zip(park.bays, occupied):
        colour = (50, 50, 225) if occ else (70, 190, 70)
        cv2.fillPoly(overlay, [inner_polygon(bay)], colour)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for bay, occ in zip(park.bays, occupied):
        colour = (50, 50, 225) if occ else (70, 190, 70)
        cv2.polylines(out, [inner_polygon(bay)], True, colour, 2)
        if labels:
            cv2.putText(out, "OCCUPIED" if occ else "free", (bay.rect[0] + 2, bay.rect[1] + bay.rect[3] + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return out


def save_pipeline_figure(park: CarPark, frame: np.ndarray, edge: np.ndarray,
                         motion: np.ndarray, occupied: np.ndarray, path: Path,
                         frame_no: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    roi_view = frame.copy()
    for bay in park.bays:
        cv2.polylines(roi_view, [inner_polygon(bay)], True, (0, 220, 255), 2)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mid = cv2.cvtColor(edge_map(gray), cv2.COLOR_GRAY2BGR)
    mid[edge > 0] = (255, 255, 255)
    for bay, m in zip(park.bays, motion):
        cv2.putText(mid, f"{m:.2f}", (bay.rect[0] + 6, bay.rect[1] + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    panels = [
        (roi_view, f"1. input frame {frame_no} with bay ROIs"),
        (mid, "2. Canny edges (+ MOG2 motion per bay)"),
        (_overlay_bays(frame, park, occupied),
         f"3. occupied / free after smoothing ({int(occupied.sum())}/{len(occupied)} occupied)"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_occupancy_chart(truth: np.ndarray, pred: np.ndarray, per_bay: Sequence[float],
                         path: Path, split: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rate_true = truth.mean(axis=1)
    rate_pred = pred.mean(axis=1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.4),
                                   gridspec_kw={"height_ratios": [2, 1.2]})
    ax1.plot(rate_true, label="ground truth", color="#2b7a2b", linewidth=2)
    ax1.plot(rate_pred, label="counter (smoothed)", color="#b03030", linewidth=1.6, linestyle="--")
    ax1.axvline(split, color="#888888", linestyle=":", linewidth=1)
    ax1.text(split + 2, 0.05, "calibration | held-out", fontsize=9, color="#555555")
    ax1.set_ylabel("occupancy rate (occupied bays / 6)")
    ax1.set_xlabel("frame")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Occupancy over the clip")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.bar([f"B{i + 1}" for i in range(len(per_bay))], per_bay, color="#3b6ea5")
    ax2.set_ylim(0.5, 1.02)
    ax2.set_ylabel("per-bay accuracy")
    ax2.set_title("Accuracy per bay (whole clip)")
    ax2.grid(axis="y", alpha=0.3)
    for i, value in enumerate(per_bay):
        ax2.text(i, value + 0.004, f"{value:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Demo driver
# --------------------------------------------------------------------------- #
def run_demo(out_dir: Path, n_frames: int = 180, seed: int = 0) -> dict:
    park = default_car_park()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir.parent / "docs").mkdir(exist_ok=True)

    started = time.perf_counter()
    edge, motion, truth, frames = collect_scores(park, n_frames, seed)
    split = n_frames // 2

    best = calibrate(edge[:split], motion[:split], truth[:split])
    t_edge, t_motion = best["edge_threshold"], best["motion_threshold"]

    fused_raw = (edge > t_edge) | (motion > t_motion)
    fused = smooth_decisions(fused_raw)
    edge_only = smooth_decisions(edge > t_edge)
    motion_only = smooth_decisions(motion > t_motion)

    results = {
        "frames": n_frames,
        "split_frame": split,
        "thresholds": {"edge": round(t_edge, 4), "motion": round(t_motion, 4),
                       "smoothing_window": SMOOTH_WINDOW},
        "calibration_accuracy": round(frame_accuracy(fused_raw[:split], truth[:split]), 4),
        "heldout_accuracy": {
            "fused_smoothed": round(frame_accuracy(fused[split:], truth[split:]), 4),
            "edge_only": round(frame_accuracy(edge_only[split:], truth[split:]), 4),
            "motion_only": round(frame_accuracy(motion_only[split:], truth[split:]), 4),
        },
        "whole_clip_accuracy": round(frame_accuracy(fused, truth), 4),
        "per_bay_accuracy": [round(v, 4) for v in per_bay_accuracy(fused, truth)],
        "occupancy_rate_true_end": round(float(truth[-1].mean()), 4),
        "occupancy_rate_pred_end": round(float(fused[-1].mean()), 4),
        "mean_bays_occupied_true": round(float(truth.sum(axis=1).mean()), 3),
        "mean_bays_occupied_pred": round(float(fused.sum(axis=1).mean()), 3),
    }
    results["runtime_seconds"] = round(time.perf_counter() - started, 2)

    # a frame where a car is reversing into a bay: interesting for the figure
    interesting = 0
    for i in range(split, n_frames - 8):
        if truth[i].sum() != truth[i - 1].sum():
            interesting = i + 6          # a few frames after the change, so it has settled
            break
    frame_no = max(0, interesting)
    frame_img = frames[frame_no]
    save_pipeline_figure(park, frame_img, edge_map(cv2.cvtColor(frame_img, cv2.COLOR_BGR2GRAY)),
                         motion[frame_no], fused[frame_no],
                         out_dir.parent / "docs" / "pipeline.png", frame_no)
    save_occupancy_chart(truth, fused, results["per_bay_accuracy"],
                         out_dir.parent / "docs" / "occupancy_chart.png", split)

    with (out_dir / "occupancy_log.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", *[f"{b.name}_true" for b in park.bays],
                         *[f"{b.name}_pred" for b in park.bays]])
        for i in range(n_frames):
            writer.writerow([i, *truth[i].astype(int).tolist(), *fused[i].astype(int).tolist()])

    with (out_dir / "per_bay.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bay", "accuracy", "occupied_frames_true", "occupied_frames_pred"])
        for i, bay in enumerate(park.bays):
            writer.writerow([bay.name, round(results["per_bay_accuracy"][i], 4),
                             int(truth[:, i].sum()), int(fused[:, i].sum())])

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2))
    (out_dir / "sample_frames").mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / "sample_frames" / f"frame_{frame_no:03d}.png"), frame_img)
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Count occupied parking bays in a fixed view.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the synthetic clip end to end")
    demo.add_argument("--out", type=Path, default=Path("outputs"))
    demo.add_argument("--frames", type=int, default=180)
    demo.add_argument("--seed", type=int, default=0)

    one = sub.add_parser("frame", help="classify a single saved frame")
    one.add_argument("--image", type=Path, required=True)
    one.add_argument("--edge", type=float, default=EDGE_THRESHOLD)

    real = sub.add_parser("real", help="classify a real photo using a bay table")
    real.add_argument("--image", type=Path, default=Path("data/real/car_park.jpg"))
    real.add_argument("--bays", type=Path, default=Path("data/real/bays.json"))
    real.add_argument("--out", type=Path, default=Path("outputs/real"))
    real.add_argument("--edge", type=float, default=None,
                      help=f"edge-density threshold (default {EDGE_THRESHOLD})")
    real.add_argument("--auto-threshold", action="store_true",
                      help="also report the Otsu threshold fitted to this image's own bays")
    real.add_argument("--max-side", type=int, default=1600)

    args = parser.parse_args(argv)
    if args.command == "real":
        res = run_still(args.image, args.bays, args.out, args.edge,
                        args.auto_threshold, args.max_side)
        print(f"{res['bays']} bays, threshold {res['edge_threshold']}, "
              f"{sum(res['occupied'])} called occupied")
        for name, score, occ in zip([b for b in res.get('bay_names', [])] or
                                    [f"B{i + 1}" for i in range(res['bays'])],
                                    res["edge_density"], res["occupied"]):
            print(f"  {name}: {'OCCUPIED' if occ else 'free':>8}  edge {score:.4f}")
        if res["accuracy"] is not None:
            print(f"hand-labelled accuracy {res['accuracy']:.3f} "
                  f"({res['correct']}/{res['labelled_bays']})")
            print(f"Otsu threshold {res['otsu_threshold']:.4f} -> accuracy "
                  f"{res['otsu_accuracy']:.3f} ({res['otsu_correct']}/{res['labelled_bays']})")
        print(f"wrote {args.out}/summary.json, per_bay.csv and real_parking.jpg")
        return 0
    if args.command == "demo":
        res = run_demo(args.out, args.frames, args.seed)
        print(f"thresholds edge {res['thresholds']['edge']} motion {res['thresholds']['motion']}")
        print(f"calibration {res['calibration_accuracy']:.3f} | "
              f"held-out fused {res['heldout_accuracy']['fused_smoothed']:.3f} "
              f"edge-only {res['heldout_accuracy']['edge_only']:.3f} "
              f"motion-only {res['heldout_accuracy']['motion_only']:.3f}")
        print(f"per-bay {res['per_bay_accuracy']}")
        return 0

    frame = cv2.imread(str(args.image))
    if frame is None:
        raise SystemExit(f"cannot read {args.image}")
    park = default_car_park()
    result = classify_still(park, frame, args.edge)
    print("single frame: edge density only - a background model needs a clip, and on the "
          "first frame MOG2 reports the whole image as foreground")
    for bay, occ, score in zip(park.bays, result["occupied"], result["scores"]):
        print(f"{bay.name}: {'OCCUPIED' if occ else 'free':>8}  edge {score:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
