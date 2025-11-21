"""Gaze point calibration routines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

Feature = Tuple[float, float, float, float]
Point2D = Tuple[float, float]


def _feature_vector(pupil_center: Point2D, glint_center: Point2D) -> np.ndarray:
    return np.array([pupil_center[0], pupil_center[1], glint_center[0], glint_center[1], 1.0], dtype=float)


@dataclass
class CalibrationSample:
    feature: np.ndarray
    screen_point: np.ndarray


@dataclass
class GazeCalibrator:
    """Map eye features to screen coordinates using linear regression."""

    samples: List[CalibrationSample] = field(default_factory=list)
    weights: np.ndarray | None = None

    def add_sample(
        self, pupil_center: Point2D, glint_center: Point2D, screen_point: Point2D
    ) -> None:
        feature = _feature_vector(pupil_center, glint_center)
        target = np.array(screen_point, dtype=float)
        self.samples.append(CalibrationSample(feature=feature, screen_point=target))

    def fit(self) -> None:
        if not self.samples:
            raise ValueError("No calibration samples available")

        design = np.stack([sample.feature for sample in self.samples])
        targets = np.stack([sample.screen_point for sample in self.samples])
        # Solve for a weight matrix W such that design @ W ~= targets
        self.weights, *_ = np.linalg.lstsq(design, targets, rcond=None)

    @property
    def is_fitted(self) -> bool:
        return self.weights is not None

    def predict(self, pupil_center: Point2D, glint_center: Point2D) -> Point2D:
        if self.weights is None:
            raise ValueError("Calibrator has not been fitted")
        feature = _feature_vector(pupil_center, glint_center)
        prediction = feature @ self.weights
        return float(prediction[0]), float(prediction[1])

    def rms_error(self) -> float:
        if self.weights is None:
            raise ValueError("Calibrator has not been fitted")
        if not self.samples:
            return 0.0
        design = np.stack([sample.feature for sample in self.samples])
        targets = np.stack([sample.screen_point for sample in self.samples])
        residuals = design @ self.weights - targets
        return float(np.sqrt(np.mean(np.square(residuals))))

    def clear(self) -> None:
        self.samples.clear()
        self.weights = None
