# Smart Parking Occupancy Counter

Author: Loay Abdelgayed - ID 220469
Built for the CSE381 Computer Vision capstone, Project 7 of 18, Tier 2

A counter that watches a fixed camera view of a car park, decides for every bay
whether it is occupied, and logs the occupancy rate over the clip. It runs on a
real photograph as well as on the rendered clip: `python parking_counter.py real`
classifies a real still using a bay table traced on that view, and
`python parking_counter.py demo` runs the whole temporal pipeline on the
synthetic clip. Every number below says which of the two it came from. Each bay is a
polygon region of interest; a bay is called occupied when the edge density inside
it is high (a car body, roof and windows carry far more edges than bare asphalt)
or when the MOG2 background model sees fresh motion in it. The per-bay decisions
are then smoothed with a rolling majority vote, so one noisy frame cannot flip a
bay. The output is a per-frame occupancy log and a chart of the occupancy rate.

![pipeline](docs/pipeline.png)

Left: an input frame with the six bay ROIs. Middle: the Canny edge map the
classifier actually measures, with the MOG2 motion fraction printed per bay.
Right: the smoothed verdict, 4 of 6 bays occupied.

![occupancy chart](docs/occupancy_chart.png)

## How it works

1. **Bay ROIs.** Six bays are polygons on the fixed view. Each is shrunk by 14%
   (`inner_polygon`) so the painted white lines and the bay label never count as
   car evidence.
2. **Edges.** The frame is converted to gray, blurred with a 3x3 kernel (raw
   sensor noise fires Canny on flat asphalt), and passed through
   `cv2.Canny(low=50, high=140)`.
3. **Edge density.** For each bay: the share of pixels inside the inner polygon
   that are edges. Empty asphalt measures about 0.00, a parked car about 0.07.
4. **Motion.** `cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25,
   detectShadows=True)` gives a foreground mask; shadow pixels (value 127) are
   dropped, and the share of each bay that is moving is recorded.
5. **Fusion and calibration.** A bay is occupied when `edge > 0.04` or
   `motion > 0.19`. Both thresholds are grid-searched on the first half of the
   clip only, so the second half is a held-out test.
6. **Temporal smoothing.** Per-bay majority vote over a rolling window of 5
   frames. A single-frame dropout cannot flip a bay; a real arrival flips it
   after three frames.
7. **Occupancy log.** Occupied bays per frame are written to
   `outputs/occupancy_log.csv` and plotted against the truth.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python parking_counter.py demo --out outputs                       # synthetic clip, full pipeline
python parking_counter.py real --auto-threshold                     # real photo, bay table
python parking_counter.py frame --image outputs/sample_frames/frame_148.png
python -m pytest -q test_parking_counter.py test_parking_counter_real.py
```

`real` classifies `data/real/car_park.jpg` with the quads in `data/real/bays.json` and writes
`outputs/real/summary.json`, `outputs/real/per_bay.csv` and `outputs/real/real_parking.jpg`.
`demo` renders the synthetic clip, calibrates, evaluates and writes
`outputs/summary.json`, `outputs/occupancy_log.csv`, `outputs/per_bay.csv` and
both figures in `docs/`. `frame` classifies one saved frame and prints the edge
and motion score of every bay.

## Results

Measured with `python3 parking_counter.py demo --out outputs`: 180 frames,
6 bays, 1080 bay-decisions. Ground truth comes from the scripted vehicle
trajectories (a bay counts as occupied when one car covers at least 35% of it),
not from the detector.

Thresholds picked on frames 0-89: edge 0.04, motion 0.19.

| decision rule | held-out frames 90-179 | whole clip |
|---|---|---|
| edge density only (smoothed) | 99.81% (1/540 cells wrong) | 99.63% (4/1080) |
| MOG2 motion only (smoothed) | 46.85% (287/540) | 50.00% (540/1080) |
| **fused edge + motion (smoothed)** | **99.81% (1/540)** | **98.98% (11/1080)** |

- **Fused counter: 99.81% of bay-decisions correct on the held-out half**, 1
  error in 540, which is the single frame where a car finishes reversing into
  bay 6.
- **Per bay (whole clip):** B1 1.000, B2 1.000, B3 0.950, B4 1.000, B5 0.994,
  B6 0.994. The empty bay (B2) is never once called occupied.
- **Occupancy rate at the end of the clip:** 0.667 measured, 0.667 true (4 of 6
  bays). Mean bays occupied over the clip: 3.27 predicted, 3.23 true.
- **MOG2 on its own fails, and that is the interesting number: 46.85%.** A car
  that is already parked becomes part of the background within a few seconds and
  then reads as motion-free, so a motion-only rule sees an empty bay. Background
  subtraction detects *arrivals*, not *occupancy*.
- **Cost of the motion cue:** 11 wrong cells versus 4 for edge-only, and all 9
  extra errors are frames 71-79, while a car is driving out of bay 3 (motion is
  still high, the car is already mostly gone). On the held-out half the two rules
  are identical (1 error each).
- **Smoothing:** a single-frame dropout in a bay's decision is removed by the
  5-frame majority vote, and a genuine change still flips after 3 frames (both
  covered by tests).
- Runtime: 180 frames of 960x540 in about 7.0 s, roughly 26 fps single-threaded.

## Results on real data

One real photograph of a working car park, downloaded from Wikimedia Commons (see
[CREDITS.md](CREDITS.md)) and resized to 1600 x 900. The nine marked bays in one row of the
photograph were traced by hand into `data/real/bays.json` as quads, because the row is projective:
bays nearer the camera are visibly taller than bays further away. Seven of the nine hold a car and two
are empty; that hand labelling is the ground truth here, and it is the author's visual labelling, not
an independent annotator's.

```bash
python parking_counter.py real --auto-threshold
```

| measurement | value |
| --- | --- |
| bays | 9 quads, hand-traced on the still (7 occupied, 2 empty by eye) |
| decision threshold | 0.06 edge density, the value the synthetic clip calibrated |
| result at 0.06 | **9 of 9 bays correct** |
| edge density, occupied bays | 0.092 - 0.153 (mean 0.113) |
| edge density, empty bays | 0.042 and 0.048 (mean 0.045) |
| separation | lowest occupied score is 1.9x the highest empty score |
| Otsu threshold fitted to this image | 0.0484, also 9 of 9 correct |
| motion cue | **not used on a still** |

![real photo, nine bays](docs/real_parking.jpg)

*Left: the real still with the nine bay quads, the per-bay edge density and the verdict. Right: the
same scores as a bar chart with the threshold drawn.*

What is demonstrated on which data, explicitly:

- **Per-frame detection is demonstrated on the real photo.** The edge-density rule, the bay geometry
  and the threshold all run on camera pixels here, and the scores separate by a factor of about two
  between an empty bay and a parked car.
- **The motion cue and the temporal smoothing are demonstrated on the synthetic clip only.** A single
  photograph cannot show MOG2 background subtraction or a five-frame majority vote: the clip in
  `demo` is what those two stages are measured on. Nothing in this section claims real-video
  performance for them.
- **One still, one lighting condition, nine bays, two of them empty.** Nine decisions with two negatives
  is a small sample: the useful evidence is the score separation, not the 9/9.

A bug the real data exposed: `parking_counter.py frame --image <still>` used to run the MOG2
background model on a single frame, and the first frame of a background model is *entirely
foreground*, so every bay came back OCCUPIED with `motion 1.000`. The still path is now edge-density
only (`classify_still`) and prints why. The fused rule is unchanged for clips.

## The extra: a bay table with perspective quads, and a threshold that fits itself

Two additions that make the counter usable on a camera it was not written for, both of which show up
in the numbers above:

1. **Bays are quads in a JSON table, not rectangles in the source.** `Bay.from_quad` and
   `load_bay_table` take four corners per bay from `data/real/bays.json`, scale them onto whatever
   size the image is loaded at, and carry an optional `occupied` hand label. A real camera sees a bay
   row in perspective, so a rectangle either clips the near bays or overlaps the far ones; the quads
   follow the painted lines. Four corners per bay is also what a person can actually click on a photo,
   which is the difference between "works on my synthetic view" and "works on the user's camera".
2. **`--auto-threshold` fits the decision threshold to the image.** `otsu_threshold` splits the bay
   scores by maximising the between-class variance of their histogram, so a new camera view does not
   have to inherit 0.06 from a rendered clip. On this photograph it lands at 0.0484 and gives the same
   nine verdicts, which is the honest result: the threshold transferred fine here, and the option
   exists because that will not always be true.

## Limitations

- **The clip is synthetic.** It is rendered by this repo: flat asphalt, painted
  bays, top-down cars drawn as shapes, plus a brightness flicker and Gaussian
  noise. There is no real footage, no rain, no long shadows, no headlights, no
  pedestrians, and no camera shake. The real-data section is the counterweight:
  nine real bays, and the two stages it cannot cover (motion, smoothing) are
  named there as synthetic-only.
- **The real result rests on nine hand-traced bays in one photograph.** Two of
  them are empty, so "9 of 9" is nine decisions, not a benchmark. The bay table
  is also the author's tracing, and a bay whose quad sits a few pixels off will
  read a different edge density.
- **One camera view, six bays, fixed geometry.** The ROIs are hard-coded to
  `default_car_park()`; a different camera needs the bay table edited.
- **Ground truth comes from the same generator as the frames.** The cars and the
  truth share one script, so a bug in the drawing code would not show up as a
  disagreement between them.
- **The motion cue does not pay for itself here.** It costs 9 frames of
  false-occupied during a departure and gains nothing measurable. It is kept
  because it is the cue that should rescue a very low-contrast car, which this
  synthetic clip never draws; that rescue is untested.
- **A car that stops half in a bay** is called occupied as soon as it covers 35%
  of the bay, which is a choice, not a truth. A different threshold gives
  different numbers.
- **No identity tracking.** The counter knows a bay is occupied, not which car is
  in it, so it cannot tell a car from a van or from a person standing in a bay
  for long enough to raise the edge density.

## License

MIT. Copyright (c) 2026 Loay Abdelgayed.
