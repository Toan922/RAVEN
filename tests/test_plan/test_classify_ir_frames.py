"""
Test plan §2.4, Classify IR Frames: TC-14 to TC-20 (FR-07, FR-10.1, FR-14).

Recorded footage goes through the real Pipeline; errors are checked in the real Detection Log (SQLite). The
detector is a stand-in with scripted people and failures, except TC-14's second case, which runs the trained model
on HIT-UAV test images with a labelled person (when the dataset is on this machine).
"""
from pathlib import Path

import cv2
import pytest
from fakes import Alerting, FakeYolo, RecordingBus, write_video

from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.detection_log.logger import DetectionLogger
from raven.detection_log.repository import DetectionRepository
from raven.event_bus.events import HumanDetected, PipelineStatus
from raven.pipeline.human_detector import MODEL_PATH, DetectionModel
from raven.pipeline.pipeline import Pipeline

SESSION = SearchSession(name="Cedar Ridge", created=1700000000.0)
HIT_UAV = Path(__file__).resolve().parents[2] / "hit-uav"


def run(tmp_path, model, threshold=0.5, video=None, telemetry="t,latitude,longitude\n0,32.98,-96.75\n"):
    """Run a recorded flight through the Pipeline at 1 fps; returns (bus, stats, Detection Log repository)."""
    video = video or write_video(tmp_path / "flight.avi", 50)                # 5 s at 10 fps: 5 frames analysed
    csv = tmp_path / "flight.csv"
    csv.write_text(telemetry)
    feed = FeedConfig("Drone 1", str(video), str(csv))
    config = SessionConfig(feeds=[feed], session=SESSION, min_confidence=threshold, output_dir=str(tmp_path / "out"))
    bus = RecordingBus()
    stats = Pipeline(config, feed, bus, model=model).run()
    repository = DetectionRepository(tmp_path / "detections.db")
    logger = DetectionLogger(repository)
    for event in bus.events:                                                 # the Detection Log subscriber's work
        logger.handle(event)
    return bus, stats, repository


def statuses(bus):
    return [event.status for event in bus.of(PipelineStatus)]


def test_tc14_a_person_at_or_above_the_threshold_triggers_an_alert(tmp_path):
    bus, stats, repository = run(tmp_path, DetectionModel(yolo=FakeYolo(people=[([4, 4, 12, 20], 0.82)])))
    events = bus.of(HumanDetected)
    assert len(events) == stats["frames_checked"] == 5
    assert all(d.confidence >= 0.5 for e in events for d in e.detections)   # classified human, score >= 0.5
    assert len(repository.find_by_session(SESSION.session_id)) == 5

    alerting = Alerting(tmp_path)
    try:
        for event in events:
            alerting.publish(event)
        assert alerting.settle()
        assert len(alerting.client.posted) == 1                             # an alert is triggered (once, FR-12)
    finally:
        alerting.close()


def labelled_people(limit):
    """(image path, [person boxes in pixels]) for HIT-UAV test images with a reasonably large labelled person."""
    found = []
    for label in sorted((HIT_UAV / "labels" / "test").glob("*.txt")):
        image = HIT_UAV / "images" / "test" / (label.stem + ".jpg")
        frame = cv2.imread(str(image))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        boxes = []
        for line in label.read_text().split("\n"):
            parts = line.split()
            if len(parts) == 5 and parts[0] == "0":                          # class 0: Person
                cx, cy, w, h = (float(v) for v in parts[1:])
                if w * width >= 10 and h * height >= 10:
                    boxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
        if boxes:
            found.append((image, boxes))
        if len(found) == limit:
            break
    return found


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


@pytest.mark.skipif(not (HIT_UAV / "labels" / "test").is_dir(), reason="needs the HIT-UAV dataset (not in git)")
def test_tc14_the_trained_model_finds_a_labelled_person_and_alerts(tmp_path):
    samples = labelled_people(10)
    size = (640, 512)
    video = tmp_path / "people.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    for image, _ in samples:                                                 # 1 s per image, so each is analysed once
        frame = cv2.resize(cv2.imread(str(image)), size)
        for _ in range(10):
            writer.write(frame)
    writer.release()

    bus, stats, _ = run(tmp_path, DetectionModel(MODEL_PATH, min_confidence=0.5), video=video)
    assert stats["frames_checked"] == len(samples)
    matched = 0
    for event in bus.of(HumanDetected):
        image, labels = samples[event.frame_index // 10]
        original = cv2.imread(str(image)).shape
        sx, sy = original[1] / size[0], original[0] / size[1]
        for detection in event.detections:
            x1, y1, x2, y2 = detection.box.as_list()
            box = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            assert detection.confidence >= 0.5
            matched += any(iou(box, label) >= 0.5 for label in labels)
    assert matched >= 1, "the trained model found none of the labelled people at or above 0.5"


def test_tc15_no_person_in_the_frame_triggers_no_alert(tmp_path):
    bus, stats, repository = run(tmp_path, DetectionModel(yolo=FakeYolo(people=[])))
    assert stats["frames_checked"] == 5 and bus.of(HumanDetected) == [] and statuses(bus) == []
    assert repository.find_by_session(SESSION.session_id) == []


def test_tc16_a_person_below_the_threshold_triggers_no_alert(tmp_path):
    model = DetectionModel(min_confidence=0.95, yolo=FakeYolo(people=[([4, 4, 12, 20], 0.82)]))
    bus, stats, _ = run(tmp_path, model, threshold=0.95)
    assert stats["frames_checked"] == 5 and bus.of(HumanDetected) == []


@pytest.mark.xfail(strict=True, reason="TC-15/TC-16 expect every analysed frame to be logged with its result; the "
                                       "Detection Log records only HumanDetected and PipelineStatus (detailed design "
                                       "Figure 9). See docs/conflict.md")
@pytest.mark.parametrize("people", [[], [([4, 4, 12, 20], 0.82)]], ids=["tc15-no-person", "tc16-below-threshold"])
def test_tc15_tc16_frames_without_an_alert_are_logged_with_their_result(tmp_path, people):
    model = DetectionModel(min_confidence=0.95, yolo=FakeYolo(people=people))
    _, stats, repository = run(tmp_path, model, threshold=0.95)
    assert len(repository.find_by_session(SESSION.session_id)) == stats["frames_checked"]


def test_tc17_a_frame_that_cannot_be_analysed_is_logged_and_skipped(tmp_path):
    bus, stats, repository = run(tmp_path, DetectionModel(yolo=FakeYolo(fail_on={1})))
    assert statuses(bus) == ["frame_skipped"]                                # no operator notification
    logged = repository.find_statuses(SESSION.session_id)
    assert [(s.source, s.status) for s in logged] == [("human_detection", "frame_skipped")]
    assert "Failed to process frame 10" in logged[0].message
    assert [e.frame_index for e in bus.of(HumanDetected)] == [0, 20, 30, 40]  # the next frame is analysed
    assert stats["consecutive_failures"] == 0


def test_tc18_three_failures_in_a_row_notify_the_operator(tmp_path, window):
    bus, _, repository = run(tmp_path, DetectionModel(yolo=FakeYolo(fail_on={1, 2, 3})))
    assert statuses(bus) == ["frame_skipped", "frame_skipped", "frame_skipped", "persistent_frames_skipped"]
    assert len(repository.find_statuses(SESSION.session_id)) == 4            # each failure is logged
    for event in bus.of(PipelineStatus):                                     # the console shows it
        window._on_pipeline_status(event.drone, event.status, event.message)
    assert "Frames keep failing analysis" in window.warning_text("Drone 1")


def test_tc19_two_failures_then_a_good_frame_do_not_notify_the_operator(tmp_path):
    bus, stats, repository = run(tmp_path, DetectionModel(yolo=FakeYolo(fail_on={1, 2})))
    assert statuses(bus) == ["frame_skipped", "frame_skipped"]
    assert len(repository.find_statuses(SESSION.session_id)) == 2
    assert [e.frame_index for e in bus.of(HumanDetected)] == [0, 30, 40]
    assert stats["consecutive_failures"] == 0


def test_tc20_missing_model_weights_stop_ingestion_and_tell_the_operator(tmp_path, window):
    pytest.importorskip("ultralytics")
    bus = RecordingBus()
    video = write_video(tmp_path / "flight.avi", 20)
    csv = tmp_path / "flight.csv"
    csv.write_text("t,latitude,longitude\n0,1,2\n")
    feed = FeedConfig("Drone 1", str(video), str(csv))
    config = SessionConfig(feeds=[feed], session=SESSION, output_dir=str(tmp_path / "out"))
    pipeline = Pipeline(config, feed, bus, model=DetectionModel(tmp_path / "missing" / "best.pt"))
    with pytest.raises(Exception):
        pipeline.run()
    assert statuses(bus) == ["model_unavailable"]
    assert pipeline.stats["frames_read"] == 0 and bus.of(HumanDetected) == []   # ingestion does not proceed
    window._on_pipeline_status("Drone 1", "model_unavailable", bus.events[0].message)
    assert "The detection model is unavailable" in window.warning_text("Drone 1")
