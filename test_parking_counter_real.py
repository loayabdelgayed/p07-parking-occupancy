"""Extra self-checks for the real-camera path: bay tables, Otsu, still frames."""

import json

import cv2
import numpy as np
import pytest

import parking_counter as pc


def test_quad_bay_reports_its_bounding_box():
    bay = pc.Bay.from_quad("B1", [[10, 20], [60, 18], [62, 40], [12, 44]])

    assert bay.rect == (10, 18, 52, 26)
    assert bay.polygon.shape == (4, 2)
    assert bay.polygon[0].tolist() == [10, 20]


def test_inner_polygon_of_a_quad_stays_inside_it():
    bay = pc.Bay.from_quad("B1", [[0, 0], [100, 0], [100, 50], [0, 50]])

    inner = pc.inner_polygon(bay, shrink=0.14)

    assert inner[:, 0].min() > 0 and inner[:, 0].max() < 100
    assert inner[:, 1].min() > 0 and inner[:, 1].max() < 50


def test_rectangle_bay_keeps_its_old_geometry():
    # the synthetic path must not move: 14 % off each side of a 120x170 bay
    bay = pc.Bay("B1", (60, 60, 120, 170))

    inner = pc.inner_polygon(bay, shrink=0.14)

    assert inner[0].tolist() == [77, 84]
    assert inner[2].tolist() == [163, 206]


def test_bay_table_scales_onto_the_loaded_image(tmp_path):
    table = {
        "width": 100, "height": 100,
        "bays": [{"name": "A", "quad": [[10, 10], [40, 10], [40, 30], [10, 30]], "occupied": True},
                 {"name": "B", "rect": [50, 50, 20, 20]}],
    }
    path = tmp_path / "bays.json"
    path.write_text(json.dumps(table), encoding="utf-8")

    loaded = pc.load_bay_table(path, (200, 200))

    assert loaded.park.bays[0].quad == ((20, 20), (80, 20), (80, 60), (20, 60))
    assert loaded.truth["A"] is True and loaded.truth["B"] is None
    assert loaded.labelled is True


def test_otsu_threshold_lands_between_two_modes():
    values = [0.010, 0.012, 0.011, 0.013, 0.090, 0.095, 0.100, 0.088]

    threshold = pc.otsu_threshold(values)

    assert 0.013 < threshold < 0.088


def test_otsu_threshold_is_flat_for_one_mode():
    assert pc.otsu_threshold([0.05, 0.05, 0.05]) == pytest.approx(0.05)


def test_still_classification_separates_a_drawn_car():
    park = pc.default_car_park(3)
    background = pc.render_background(park, seed=0)
    vehicles = [pc.Vehicle("car", park.bays[0].name, (96, 150), (60, 60, 170),
                           [(0, *park.bays[0].centre, 0)], (0, 0))]
    frame = pc.render_frame(park, background, vehicles, 0, seed=0)

    result = pc.classify_still(park, frame, edge_threshold=0.04)

    assert result["occupied"][0] is np.True_ or bool(result["occupied"][0]) is True
    assert bool(result["occupied"][1]) is False
    assert bool(result["occupied"][2]) is False


def test_accuracy_against_truth_skips_unlabelled_bays():
    acc, correct, labelled = pc.accuracy_against_truth(
        ["A", "B", "C"], np.array([True, False, True]), {"A": True, "B": True, "C": None})

    assert (correct, labelled) == (1, 2)
    assert acc == pytest.approx(0.5)


def test_shipped_real_photo_is_classified_and_labelled(tmp_path):
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    image = os.path.join(here, "data", "real", "car_park.jpg")
    table = os.path.join(here, "data", "real", "bays.json")
    if not (os.path.exists(image) and os.path.exists(table)):
        pytest.skip("real photo set not present")

    summary = pc.run_still(image, table, tmp_path)

    assert summary["bays"] == 9
    assert summary["motion_cue"].startswith("not used")
    assert sum(summary["occupied"]) == 7
    assert summary["accuracy"] is not None and summary["accuracy"] >= 0.88
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "real_parking.jpg").exists()
