"""
Bright-pupil feature extraction utilities.

The functions in this module operate on numpy arrays representing eye
frames and extract the pupil centroid, an approximate diameter, and the
position of the brightest specular reflection (glint) on the iris.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class PupilObservation:
    """Container holding results from bright-pupil detection."""

    center: Tuple[float, float]
    diameter: float
    mask: np.ndarray


@dataclass
class GlintObservation:
    """Container holding results from corneal reflection detection."""

    center: Tuple[float, float]
    mask: np.ndarray


class BrightPupilDetector:
    """Detect bright pupil regions and iris glints from grayscale frames.

    Parameters
    ----------
    pupil_percentile:
        Percentile used to separate the bright pupil pixels from the
        background. Higher values make the detector more conservative.
    glint_percentile:
        Percentile used to find specular reflections on the iris.
    min_pupil_pixels:
        Minimum number of pixels required for the pupil mask to be
        considered valid. This helps ignore noise from eyelashes or
        reflections.
    """

    def __init__(
        self,
        pupil_percentile: float = 98.0,
        glint_percentile: float = 99.8,
        min_pupil_pixels: int = 30,
    ) -> None:
        self.pupil_percentile = pupil_percentile
        self.glint_percentile = glint_percentile
        self.min_pupil_pixels = min_pupil_pixels

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[Optional[PupilObservation], Optional[GlintObservation]]:
        """Extract the pupil center and glint center from an image frame.

        Parameters
        ----------
        frame:
            A grayscale image or BGR/RGB image represented as a numpy
            array. Pixel intensities are expected to be in the range
            ``[0, 255]``.
        """

        gray = self._to_gray(frame)
        pupil = self._detect_pupil(gray)
        glint = self._detect_glint(gray)
        return pupil, glint

    def _detect_pupil(self, gray: np.ndarray) -> Optional[PupilObservation]:
        threshold = np.percentile(gray, self.pupil_percentile)
        pupil_mask = gray >= threshold

        if pupil_mask.sum() < self.min_pupil_pixels:
            return None

        center_y, center_x = self._centroid(pupil_mask)
        area = float(pupil_mask.sum())
        diameter = 2 * np.sqrt(area / np.pi)

        return PupilObservation(center=(center_x, center_y), diameter=diameter, mask=pupil_mask)

    def _detect_glint(self, gray: np.ndarray) -> Optional[GlintObservation]:
        threshold = np.percentile(gray, self.glint_percentile)
        glint_mask = gray >= threshold

        if glint_mask.sum() == 0:
            return None

        center_y, center_x = self._centroid(glint_mask)
        return GlintObservation(center=(center_x, center_y), mask=glint_mask)

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame.astype(np.float32)

        if frame.ndim == 3 and frame.shape[2] in (3, 4):
            # Average RGB/BGR channels to obtain luminance-like intensity.
            return frame[..., :3].mean(axis=2).astype(np.float32)

        raise ValueError("Unsupported frame shape; expected HxW or HxWx3 array")

    @staticmethod
    def _centroid(mask: np.ndarray) -> Tuple[float, float]:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            raise ValueError("Cannot compute centroid of an empty mask")
        return float(ys.mean()), float(xs.mean())
