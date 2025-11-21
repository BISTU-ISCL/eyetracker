"""Lightweight utilities for bright-pupil based gaze tracking."""

from .detectors import BrightPupilDetector
from .calibration import GazeCalibrator
from .metrics import blink_frequency, compute_pupil_diameter, detect_blinks_from_trace

__all__ = [
    "BrightPupilDetector",
    "GazeCalibrator",
    "compute_pupil_diameter",
    "detect_blinks_from_trace",
    "blink_frequency",
]
