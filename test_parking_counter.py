"""Tests for parking_counter: every test builds its own synthetic clip.

Run with ``python3 test_parking_counter.py`` or ``pytest -q``.
"""

from __future__ import annotations

import cv2
import numpy as np

import parking_counter as pc


def test_truth_marks_parked_bays():
    """Ground truth follows the scripted vehicles, not the detector."""
    park = pc.default_car_park()
    vehicles = pc.demo_vehicles(park)

    start = pc.occupancy_truth(park, vehicles, 0)
    assert start.tolist() == [True, False, True, True, False, False]

    end = pc.occupancy_truth(park, vehicles, 179)
    assert end.tolist() == [True, False, False, True, True, True]


def test_vehicle_pose_interpolates_and_hides():
    """A vehicle is drawn between its keyframes and nowhere outside its window."""
    park = pc.default_car_park()
    car = pc.demo_vehicles(park)[3]                      # arrives in bay 5
    assert car.pose(5) is None                           # before it appears
    assert car.pose(179) is not None
    x_start, y_start, _ = car.pose(18)
    x_end, y_end, _ = car.pose(78)
    x_mid, y_mid, _ = car.pose(48)
    assert x_start < x_mid < x_end
    assert min(y_start, y_end) <= y_mid <= max(y_start, y_end)


def test_edge_density_separates_car_from_asphalt():
    """A parked car gives the bay far more edges than bare asphalt does."""
    park = pc.default_car_park()
    masks = pc.bay_masks(park)
    background = pc.render_background(park, seed=0)
    vehicles = pc.demo_vehicles(park)
    frame = pc.render_frame(park, background, vehicles, frame=0, seed=0)

    edges = pc.edge_map(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    density = pc.edge_density(edges, masks)
    assert density[0] > 3 * density[1], density      # bay 1 parked, bay 2 empty
    assert density[1] < 0.005, density               # an empty bay is almost edge-free


def test_counter_recovers_occupancy_on_a_short_clip():
    """Over 40 frames the counter tracks the truth on every bay."""
    park = pc.default_car_park()
    pred, truth = [], []
    counter = pc.OccupancyCounter(park)
    for _, frame, state in pc.simulate_clip(park, n_frames=40, seed=2):
        occupied, _, _ = counter.update(frame)
        pred.append(occupied)
        truth.append(state)
    pred = np.array(pred)
    truth = np.array(truth)
    assert pc.frame_accuracy(pred, truth) > 0.95
    assert min(pc.per_bay_accuracy(pred, truth)) > 0.90


def test_temporal_smoothing_removes_single_frame_flicker():
    """One noisy frame does not flip a bay that is otherwise stable."""
    raw = np.zeros((9, 2), bool)
    raw[:, 0] = True
    raw[4, 0] = False                      # a single-frame dropout
    smoothed = pc.smooth_decisions(raw, window=5)
    assert bool(smoothed[4, 0]) is True     # still occupied
    assert np.array_equal(smoothed[:, 0], np.ones(9, bool))


def test_temporal_smoothing_keeps_a_persistent_change():
    """A real state change survives the majority vote, with a short lag."""
    raw = np.zeros((12, 1), bool)
    raw[6:] = True                          # a car arrives at frame 6
    smoothed = pc.smooth_decisions(raw, window=5)
    assert bool(smoothed[5, 0]) is False    # not yet: only one vote
    assert bool(smoothed[8, 0]) is True     # three votes -> flip
    assert bool(smoothed[11, 0]) is True


def test_accuracy_helpers_are_plain_means():
    truth = np.array([[True, False], [True, False], [False, True]])
    pred = np.array([[True, False], [False, False], [False, True]])
    assert abs(pc.frame_accuracy(pred, truth) - 5 / 6) < 1e-9
    assert pc.per_bay_accuracy(pred, truth) == [2 / 3, 1.0]


def test_inner_polygon_never_leaves_the_bay():
    """The shrunk ROI stays inside its bay, so paint lines are excluded."""
    park = pc.default_car_park()
    for bay in park.bays:
        x, y, w, h = bay.rect
        poly = pc.inner_polygon(bay)
        assert poly[:, 0].min() > x and poly[:, 0].max() < x + w
        assert poly[:, 1].min() > y and poly[:, 1].max() < y + h


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:          # noqa: PERF203 - tiny test file
                failures += 1
                print(f"FAIL {name}: {exc}")
    raise SystemExit(1 if failures else 0)
