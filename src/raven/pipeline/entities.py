"""
Entities of the Ingestion & Processing Pipeline (detailed design Figure 6): the data the filters pass along.

- Frame: one video frame with its index, capture time and the drone's telemetry for that moment (FR-06)
- BoundingBox / Detection: one person found by the model, with its confidence score (FR-07)
- DetectionResult: a frame and the people found in it, passed from HumanDetector to ThresholdCheck

Telemetry stays a plain dict ({"latitude", "longitude", "altitude_agl_m", "heading_deg", "camera_depression_deg",
...}), see docs/conflict.md.
"""

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel


class BoundingBox(BaseModel):
    """A person's box in the frame, in pixels."""
    x1: float
    y1: float
    x2: float
    y2: float

    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


class Detection(BaseModel):
    """One person the model found, and how confident it is (FR-07)."""
    box: BoundingBox
    confidence: float

    @classmethod
    def from_xyxy(cls, xyxy, confidence) -> "Detection":
        x1, y1, x2, y2 = (float(value) for value in xyxy)
        return cls(box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2), confidence=float(confidence))

    def to_dict(self) -> dict:
        """The plain form the console's alert list, live view and saved records use."""
        return {"box_xyxy": self.box.as_list(), "confidence": self.confidence}

    @classmethod
    def from_dict(cls, data: dict) -> "Detection":
        return cls.from_xyxy(data["box_xyxy"], data["confidence"])


@dataclass
class Frame:
    """
    A frame read by VideoIngestion. timestamp is RAVEN's wall-clock time (time.time()) when it was read;
    video_time is seconds into a recorded video (None for live streams).
    """
    index: int
    timestamp: float
    image: np.ndarray
    telemetry: dict | None = None
    video_time: float | None = None

    def has_position(self) -> bool:
        return bool(self.telemetry) and "latitude" in self.telemetry and "longitude" in self.telemetry


@dataclass
class DetectionResult:
    """A frame and the people found in it. analyzed is False when the frame failed analysis (FR-14.1)."""
    frame: Frame
    detections: list[Detection] = field(default_factory=list)
    analyzed: bool = True
