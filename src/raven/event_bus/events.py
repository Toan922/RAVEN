"""
Events published on RAVEN's Detection Event Bus (detailed design Figure 7).
Each event is a bubus BaseEvent: subscribers register for an event by its class, which is the topic.

- HumanDetected: published by ThresholdCheck for a frame with people at or above the threshold (FR-10.1)
- PipelineStatus: published by VideoIngestion and HumanDetector when a feed or analysis problem happens or clears
"""

from typing import Literal

from bubus import BaseEvent

from raven.pipeline.entities import Detection

StatusSource = Literal["video_ingestion", "human_detection"]

StatusType = Literal[
    "feed_unsupported",             # FR-04.2: the video can't be decoded
    "feed_missing",                 # FR-13.1: no feed within 10 seconds of starting
    "feed_interrupted",             # FR-13.2: the feed dropped mid-ingestion
    "feed_resumed",                 # FR-13.2: the feed came back
    "frame_skipped",                # FR-14.1: one frame failed analysis (logged only)
    "persistent_frames_skipped",    # FR-14.2: 3 frames in a row failed analysis
    "model_unavailable",            # FR-14.2: the detection model can't be used
]


class HumanDetected(BaseEvent):
    """A sampled frame with people in it at or above the confidence threshold."""

    # the search session the frame belongs to
    session_id: str = ""

    # the frame image ThresholdCheck saved (encrypted when the console turned encryption on)
    frame_path: str

    # index of the frame in the video, counting every frame read, including the ones not sampled
    frame_index: int

    # wall-clock time the frame was read (time.time()), the clock live telemetry is stamped with
    timestamp: float

    # the drone's telemetry for the frame, or None if none was close enough in time (FR-06)
    telemetry: dict[str, float] | None

    # the people found, each at or above the threshold
    detections: list[Detection]

    # beyond the design (several drones at once, review of footage, geotagging downstream), see docs/conflict.md:
    # which drone sent the frame ("" for a single feed), its video file or stream link, seconds into a recorded
    # video, and the frame's size, which the Geotagger needs
    drone: str = ""
    source: str = ""
    video_time: float | None = None
    frame_width: int = 0
    frame_height: int = 0


class PipelineStatus(BaseEvent):
    """A feed or analysis problem happening or clearing."""

    session_id: str = ""
    source: StatusSource
    status: StatusType
    message: str

    # which drone feed the status is about ("" for a single feed)
    drone: str = ""
