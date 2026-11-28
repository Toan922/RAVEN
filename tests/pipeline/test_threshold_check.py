"""pipeline/threshold_check.py: keep detections at or above the threshold, save the frame, publish (FR-10.1)."""
import numpy as np
from fakes import RecordingBus

from raven.event_bus.events import HumanDetected
from raven.pipeline.entities import Detection, DetectionResult, Frame
from raven.pipeline.threshold_check import ThresholdCheck


def result(index, *scores, video_time=0.0, telemetry=None):
    frame = Frame(index=index, timestamp=50.0 + index, image=np.zeros((24, 32, 3), np.uint8),
                  telemetry=telemetry, video_time=video_time)
    return DetectionResult(frame=frame, detections=[Detection.from_xyxy([1, 1, 5, 9], s) for s in scores])


def test_only_qualifying_people_are_kept_and_published(tmp_path):
    bus = RecordingBus()
    check = ThresholdCheck(0.5, tmp_path, bus, drone="Drone 1", source="flight.mp4", session_id="s1")
    out = list(check.process([result(0, 0.4), result(7, 0.5, 0.2, telemetry={"latitude": 1.0, "longitude": 2.0})]))

    assert [len(r.detections) for r in out] == [0, 1]                 # every result passes through
    [event] = bus.of(HumanDetected)
    assert (event.frame_index, event.timestamp, event.video_time, event.session_id) == (7, 57.0, 0.0, "s1")
    assert [d.confidence for d in event.detections] == [0.5]          # at the threshold counts (FR-10.1)
    assert (event.drone, event.source, event.frame_width, event.frame_height) == ("Drone 1", "flight.mp4", 32, 24)
    assert event.telemetry == {"latitude": 1.0, "longitude": 2.0}
    assert event.frame_path == str(tmp_path / "frame_000007.jpg") and (tmp_path / "frame_000007.jpg").is_file()
    assert check.published == 1


def test_a_stream_frame_is_named_by_capture_time(tmp_path):
    bus = RecordingBus()
    list(ThresholdCheck(0.5, tmp_path, bus).process([result(0, 0.9, video_time=None)]))
    assert bus.events[0].frame_path == str(tmp_path / "frame_50000.jpg")


def test_nothing_is_published_when_the_frame_cannot_be_saved(tmp_path):
    blocked = tmp_path / "not_a_folder"
    blocked.write_text("a file where the frames folder should be")
    bus = RecordingBus()
    check = ThresholdCheck(0.5, blocked, bus)
    assert len(list(check.process([result(0, 0.9)]))[0].detections) == 1
    assert bus.events == [] and check.published == 0
