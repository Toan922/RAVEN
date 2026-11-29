"""Fixtures shared by every test folder."""
import time

import pytest

from raven.console import vault
from raven.event_bus.events import HumanDetected
from raven.pipeline.entities import Detection


@pytest.fixture
def make_event():
    """
    Build a HumanDetected with one person box; keyword arguments replace any field. boxes= takes plain
    {"box_xyxy", "confidence"} dicts instead of detections=.
    """
    def make(boxes=None, **extra):
        fields = dict(frame_path="x.jpg", frame_index=1, timestamp=time.time(), telemetry=None,
                      detections=[Detection.from_xyxy([0, 0, 1, 1], 0.9)])
        if boxes is not None:
            fields["detections"] = [Detection.from_dict(box) for box in boxes]
        fields.update(extra)
        return HumanDetected(**fields)
    return make


@pytest.fixture(autouse=True)
def no_encryption():
    # encryption is a module-wide switch: every test starts and ends with it off
    vault.disable()
    yield
    vault.disable()
