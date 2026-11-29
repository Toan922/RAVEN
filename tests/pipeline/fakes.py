"""Stand-ins shared by the pipeline tests: a recording bus, a YOLO-shaped model and a tiny video file."""
from types import SimpleNamespace

import cv2
import numpy as np


class RecordingBus:
    def __init__(self):
        self.events = []

    def dispatch(self, event):
        self.events.append(event)

    def of(self, cls):
        return [event for event in self.events if isinstance(event, cls)]


class FakeYolo:
    """
    Called like ultralytics.YOLO: finds the given (xyxy, confidence) people above conf in every frame, and raises on
    the calls whose 0-based number is in fail_on.
    """
    def __init__(self, people=(([1.0, 1.0, 5.0, 9.0], 0.8),), fail_on=()):
        self.people, self.fail_on, self.calls = list(people), set(fail_on), 0

    def __call__(self, image, conf=0.0, verbose=False):
        self.calls += 1
        if self.calls - 1 in self.fail_on:
            raise ValueError("bad frame")
        kept = [(box, score) for box, score in self.people if score >= conf]
        boxes = SimpleNamespace(xyxy=[box for box, _ in kept], conf=[score for _, score in kept])
        return [SimpleNamespace(boxes=boxes)]


def write_video(path, frames, fps=10, size=(32, 24)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()
    return path
