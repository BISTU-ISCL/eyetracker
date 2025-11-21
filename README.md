# eyetracker

Calibration helpers for a bright-pupil gaze tracking pipeline. The code
extracts pupil centers, corneal glints, and maps them to screen
coordinates. It also reports pupil diameter and blink frequency metrics
for quality control.

The implementation assumes a bright-pupil optical setup (coaxial IR
illumination) where the pupil appears brighter than surrounding tissue.
Only a NumPy dependency is required for array math.

## Features

- Bright-pupil detection returning pupil centroid, mask, and estimated
  diameter.
- Corneal reflection (glint) localization on the iris.
- Linear least-squares gaze calibration that ties eye features to screen
  calibration points.
- Pupil size and blink statistics utilities.

## Usage

```python
import numpy as np
from eyetracker import (
    BrightPupilDetector,
    GazeCalibrator,
    blink_frequency,
    detect_blinks_from_trace,
    compute_pupil_diameter,
)

# 1) Detect features from incoming frames (HxW or HxWx3 numpy arrays).
detector = BrightPupilDetector()
frame = np.random.randint(0, 255, (240, 320), dtype=np.uint8)
pupil, glint = detector.process_frame(frame)

# 2) Collect calibration pairs while showing on-screen targets.
calibrator = GazeCalibrator()
if pupil and glint:
    calibrator.add_sample(pupil.center, glint.center, screen_point=(960, 540))

# Repeat collection for several targets, then fit the mapping.
calibrator.fit()

# 3) Predict gaze position for new frames.
new_pupil, new_glint = detector.process_frame(frame)
if new_pupil and new_glint:
    gaze_x, gaze_y = calibrator.predict(new_pupil.center, new_glint.center)
    diameter_px = new_pupil.diameter  # or compute_pupil_diameter(new_pupil.mask)

# 4) Blink statistics.
blink_times = [0.5, 2.3, 3.8]  # seconds
frequency_bpm = blink_frequency(blink_times, duration_s=5.0)

# Or infer blink times from a validity trace (False denotes a blink).
pupil_valid = [True, True, False, False, True]
blink_times = detect_blinks_from_trace(pupil_validity=pupil_valid, frame_rate=60.0)
frequency_bpm = blink_frequency(blink_times, duration_s=5.0)
```

Use ``detect_blinks_from_trace`` from ``eyetracker.metrics`` when you
have a sequence of pupil-valid flags derived from thresholded masks.
