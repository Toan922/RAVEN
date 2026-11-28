"""detection_log/repository.py: the SQLite Detection Log (Figure 9), and importing the old JSON Lines log once."""
import json

from raven.detection_log.repository import DetectionRepository, event_record
from raven.event_bus.events import PipelineStatus

TELEMETRY = {"latitude": 32.0, "longitude": -96.0, "altitude_agl_m": 85.0, "heading_deg": 0.0,
             "camera_depression_deg": 50.0}


def test_detections_are_recorded_per_session(tmp_path, make_event):
    repository = DetectionRepository(tmp_path / "detections.db")
    event = make_event(session_id="s1", timestamp=10.0, frame_index=7, telemetry=TELEMETRY,
                       boxes=[{"box_xyxy": [0, 0, 1, 1], "confidence": 0.6}, {"box_xyxy": [2, 2, 3, 3], "confidence": 0.8}])
    record_id = repository.save_detection(event)
    assert repository.save_detection(event) == record_id                 # recorded once
    repository.save_detection(make_event(session_id="s2"))

    [record] = repository.find_by_session("s1")
    assert (record.record_id, record.session_id, record.timestamp, record.frame_index, record.frame_path) == (
        record_id, "s1", 10.0, 7, "x.jpg")
    assert (record.person_count, record.best_confidence) == (2, 0.8)
    assert (record.drone_latitude, record.drone_longitude) == (32.0, -96.0)


def test_statuses_are_recorded(tmp_path):
    # FR-14.1: analysis errors are logged
    repository = DetectionRepository(tmp_path / "detections.db")
    repository.save_status(PipelineStatus(session_id="s1", source="human_detection", status="frame_skipped",
                                          message="Failed to process frame 3"))
    [status] = repository.find_statuses("s1")
    assert (status.source, status.status, status.message) == ("human_detection", "frame_skipped",
                                                              "Failed to process frame 3")


def test_console_records_are_geotagged_and_replayed_newest_last(tmp_path, make_event):
    repository = DetectionRepository(tmp_path / "detections.db")
    for t in (30.0, 10.0, 20.0):
        repository.save_detection(make_event(timestamp=t, telemetry=TELEMETRY, frame_width=640, frame_height=512,
                                             boxes=[{"box_xyxy": [310, 246, 330, 266], "confidence": 0.9}]))
    records, skipped = repository.load_records(limit=2)
    assert [r["time"] for r in records] == [20.0, 30.0] and skipped == 0
    assert records[0]["location_status"] == "estimated" and "location" in records[0]["bounding_boxes"][0]


def test_event_record_without_position_data_is_unavailable(make_event):
    record = event_record(make_event(telemetry=None))
    assert (record["location"], record["location_status"]) == (None, "unavailable")


def test_old_jsonl_log_is_imported_once_and_left_untouched(tmp_path):
    old = tmp_path / "detections.jsonl"
    lines = [{"id": "a", "frame": "a.jpg", "time": 1.0, "bounding_boxes": [{"box_xyxy": [0, 0, 1, 1], "confidence": 0.7}],
              "location": {"latitude": 1.5, "longitude": 2.5}, "location_status": "estimated"},
             {"id": "b", "frame": "b.jpg", "time": 2.0}]
    old.write_text("".join(json.dumps(line) + "\n" for line in lines) + "{cut short")
    before = old.read_text()
    repository = DetectionRepository(tmp_path / "detections.db")
    assert repository.import_jsonl(old) == 2
    assert repository.import_jsonl(old) == 0
    records, _ = repository.load_records()
    assert [r["id"] for r in records] == ["a", "b"]
    assert records[0]["location_status"] == "estimated"                 # kept as the old version worked it out
    assert old.read_text() == before
