"""pipeline/human_detector.py: DetectionModel and the HumanDetector filter (FR-07, FR-14)."""
import numpy as np
import pytest
from fakes import FakeYolo, RecordingBus

from raven.event_bus.events import PipelineStatus
from raven.pipeline.entities import Frame
from raven.pipeline.human_detector import DetectionModel, HumanDetector, loadable_path


def test_weights_in_a_folder_with_an_apostrophe_load_from_a_copy(tmp_path):
    # ultralytics drops apostrophes from weight paths, so "Fall '26" would become "Fall 26" and not be found
    folder = tmp_path / "Fall '26"
    folder.mkdir()
    weights = folder / "best.pt"
    weights.write_bytes(b"weights")
    path = loadable_path(weights)
    assert "'" not in path and path.endswith("best.pt")
    assert open(path, "rb").read() == b"weights"
    assert loadable_path(weights) == path                  # copied once, then reused

    plain = tmp_path / "plain.pt"
    plain.write_bytes(b"x")
    assert loadable_path(plain) == str(plain)              # paths without one are used as they are


def frames(count):
    return [Frame(index=i, timestamp=float(i), image=np.zeros((8, 8, 3), np.uint8)) for i in range(count)]


def test_model_returns_detections_at_or_above_its_floor():
    model = DetectionModel(min_confidence=0.5, yolo=FakeYolo(people=[([1, 2, 3, 4], 0.9), ([5, 6, 7, 8], 0.3)]))
    assert model.is_available()
    [person] = model.predict(np.zeros((8, 8, 3), np.uint8))
    assert (person.box.as_list(), person.confidence) == ([1.0, 2.0, 3.0, 4.0], 0.9)


def test_failed_frames_are_skipped_and_a_streak_is_reported_once():
    bus = RecordingBus()
    detector = HumanDetector(DetectionModel(yolo=FakeYolo(fail_on={1, 2, 3, 4, 6, 7, 8})), bus, drone="Drone 1")
    results = list(detector.process(frames(9)))

    assert [r.analyzed for r in results] == [True, False, False, False, False, True, False, False, False]
    assert all(r.detections == [] for r in results if not r.analyzed)            # FR-14.1: skipped, not raised
    statuses = [e.status for e in bus.of(PipelineStatus)]
    assert statuses.count("frame_skipped") == 7
    # FR-14.2: once per streak, on the 3rd failure in a row; recovery re-arms it
    assert statuses.count("persistent_frames_skipped") == 2
    assert statuses.index("persistent_frames_skipped") == 3
    assert all(e.drone == "Drone 1" and e.source == "human_detection" for e in bus.events)
    assert detector.consecutive_failures == 3
    assert detector.latency.p90_ms() >= 0


def test_a_model_that_cannot_load_is_reported_as_unavailable(tmp_path):
    bus = RecordingBus()

    class Broken(DetectionModel):
        def load(self):
            raise FileNotFoundError("no weights")

    detector = HumanDetector(Broken(tmp_path / "missing.pt"), bus)
    with pytest.raises(FileNotFoundError):
        detector.load_model()
    assert [e.status for e in bus.of(PipelineStatus)] == ["model_unavailable"]
