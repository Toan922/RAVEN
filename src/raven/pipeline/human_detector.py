"""
HumanDetector and DetectionModel (detailed design Figure 6): Classify IR Frames (FR-07, FR-14).

- DetectionModel: the trained YOLO person detector, isolated so it can be retrained or swapped without changing
  any other class (NFR-08). Loaded once per feed and kept in memory, on the GPU when there is one (NFR-04).
- HumanDetector: runs the model on each sampled frame. A frame that fails analysis is skipped and reported
  (frame_skipped, FR-14.1); 3 failures in a row are reported once (persistent_frames_skipped, FR-14.2), and a model
  that can't be loaded is reported as model_unavailable (FR-14.2).
"""

import hashlib
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from raven.event_bus.events import PipelineStatus
from raven.pipeline.entities import Detection, DetectionResult
from raven.pipeline.filter import Filter
from raven.pipeline.latency import LatencyTracker

# the trained person detector
MODEL_PATH = Path(__file__).resolve().parents[3] / "runs/detect/runs/train/yolov8n_raven/weights/best.pt"

# how many frames in a row can fail analysis before the operator is notified (FR-14.2)
MAX_CONSECUTIVE_FAILED_FRAMES = 3


def loadable_path(model_path) -> str:
    """
    The path to give ultralytics for model_path. Ultralytics removes apostrophes from weight paths before opening
    them (attempt_download_asset), so weights in a folder like "Fall '26" are loaded from a copy in the temp folder,
    made once per version of the file.
    """
    path = Path(model_path)
    if "'" not in str(path) or not path.is_file():
        return str(path)
    stat = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:12]
    copy = Path(tempfile.gettempdir()) / "raven-weights" / key / path.name
    if "'" in str(copy):
        return str(path)   # the temp folder has one too; nothing better to try
    if not copy.is_file():
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
    return str(copy)


class DetectionModel:
    def __init__(self, model_path=MODEL_PATH, min_confidence=0.0, yolo=None):
        """
        min_confidence: the lowest score predict() asks the model for; the pipeline passes the session's threshold,
        so ThresholdCheck never has to throw most boxes away. yolo: an already-loaded model, or anything called like
        ultralytics.YOLO (demo mode's simulated detector).
        """
        self.model_path = Path(model_path)
        self.min_confidence = min_confidence
        self.yolo = yolo

    def load(self):
        """Load the weights and warm the model up with a dummy frame. Raises if they can't be loaded."""
        if self.yolo is not None:
            return
        # imported here so code that never runs the real model (demo mode, tests) doesn't load torch
        from ultralytics import YOLO

        model = YOLO(loadable_path(self.model_path))
        model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
        self.yolo = model

    def is_available(self) -> bool:
        return self.yolo is not None

    def predict(self, image) -> list[Detection]:
        """The people in image with a score of at least min_confidence."""
        result = self.yolo(image, conf=self.min_confidence, verbose=False)[0]
        return [Detection.from_xyxy([float(x) for x in box], float(confidence))
                for box, confidence in zip(result.boxes.xyxy, result.boxes.conf)]


class HumanDetector(Filter):
    def __init__(self, model, bus, drone="", session_id=""):
        """model: a DetectionModel. bus must be safe to call from the caller's thread (a ThreadSafeBus)."""
        self.model = model
        self.bus = bus
        self.drone = drone
        self.session_id = session_id
        # checked frames in a row the model failed on, 0 once one succeeds again
        self.consecutive_failures = 0
        # how long the model takes per frame, for the console (NFR-04)
        self.latency = LatencyTracker()

    def _status(self, status, message):
        self.bus.dispatch(PipelineStatus(source="human_detection", status=status, message=message,
                                         drone=self.drone, session_id=self.session_id))

    def load_model(self):
        """Load the model; if that fails, publish model_unavailable (FR-14.2) and re-raise."""
        try:
            self.model.load()
        except Exception as error:
            self._status("model_unavailable", f"Failed to load model from {self.model.model_path}: "
                                              f"{type(error).__name__}: {error}")
            raise

    def process(self, frames):
        """
        Yield a DetectionResult for every frame. A frame that fails analysis gives a result with analyzed False and
        no detections, after frame_skipped (and, on the 3rd failure in a row, persistent_frames_skipped).
        """
        for frame in frames:
            started = time.monotonic()
            try:
                detections = self.model.predict(frame.image)
            except Exception as error:
                self.latency.record(time.monotonic() - started)
                self.consecutive_failures += 1
                self._status("frame_skipped", f"Failed to process frame {frame.index}: {type(error).__name__}: {error}")
                # notify once per streak, on exactly the MAX_CONSECUTIVE_FAILED_FRAMES-th failure
                if self.consecutive_failures == MAX_CONSECUTIVE_FAILED_FRAMES:
                    self._status("persistent_frames_skipped",
                                 f"{MAX_CONSECUTIVE_FAILED_FRAMES} frames in a row failed analysis, last error: "
                                 f"{type(error).__name__}: {error}. Detection is still running")
                yield DetectionResult(frame=frame, detections=[], analyzed=False)
                continue
            self.latency.record(time.monotonic() - started)
            self.consecutive_failures = 0
            yield DetectionResult(frame=frame, detections=detections)
