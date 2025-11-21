"""Basic metrics for pupil size and blinking."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def compute_pupil_diameter(mask: np.ndarray, pixel_pitch_mm: float | None = None) -> float:
    """Estimate pupil diameter from a binary mask.

    Parameters
    ----------
    mask:
        Boolean or integer array where non-zero values denote detected
        pupil pixels.
    pixel_pitch_mm:
        Optional physical pixel size in millimetres. When provided the
        returned diameter is converted from pixels to millimetres.
    """

    area_pixels = float(np.count_nonzero(mask))
    if area_pixels == 0:
        return 0.0

    diameter_pixels = 2 * np.sqrt(area_pixels / np.pi)
    if pixel_pitch_mm is None:
        return float(diameter_pixels)
    return float(diameter_pixels * pixel_pitch_mm)


def blink_frequency(blink_timestamps: Sequence[float], duration_s: float) -> float:
    """Compute blink frequency in blinks per minute.

    Parameters
    ----------
    blink_timestamps:
        Iterable of timestamps (in seconds) marking detected blink
        events.
    duration_s:
        Total duration covered by the timestamps in seconds.
    """

    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    return 60.0 * (len(blink_timestamps) / duration_s)


def detect_blinks_from_trace(pupil_validity: Iterable[bool], frame_rate: float) -> list[float]:
    """Infer blink times from a stream of pupil-valid flags.

    The function interprets continuous runs of ``False`` values as a
    closed-eye segment and returns the start time of each run.
    """

    blink_times: list[float] = []
    is_closed = False
    frame_index = 0
    for valid in pupil_validity:
        if not valid and not is_closed:
            blink_times.append(frame_index / frame_rate)
            is_closed = True
        elif valid:
            is_closed = False
        frame_index += 1
    return blink_times
