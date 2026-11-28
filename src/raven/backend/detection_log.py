"""
Detection Log subsystem: subscribes to HumanDetected on the Detection Event Bus and appends each event to a
JSON Lines file (one JSON object per line), so the alerts of earlier runs can be shown again after a restart.
"""

import json
import threading
from pathlib import Path

from raven.backend import vault
from raven.alert_notification.alert import LocationStatus
from raven.alert_notification.geotagger import Geotagger

# how many of the newest records read_log returns, so a long-lived log doesn't flood the alert list
MAX_REPLAYED = 10000


def event_record(event) -> dict:
    """
    A HumanDetected event as the plain dict the console's alert list, map and log use: "id" (the bubus event_id),
    "frame", "frame_index", "time", "telemetry", "bounding_boxes" ([{"box_xyxy", "confidence", "location"?}]),
    "drone", "source", "video_time", "session_id", plus "location" and "location_status" from the same geotag()
    Alert Notification uses (FR-08, FR-09).
    """
    geotagger = Geotagger()
    boxes, locations = [], []
    for detection in event.detections:
        located = geotagger.locate(event.telemetry, detection, event.frame_width, event.frame_height)
        box = detection.to_dict()
        if located.status == LocationStatus.ESTIMATED:
            box["location"] = located.coordinates()
        boxes.append(box)
        locations.append((detection.confidence, located))
    # the detection's location is the most confident person's (the drone's position when that person can't be placed)
    if locations:
        best = max(locations, key=lambda pair: pair[0])[1]
        location, location_status = best.coordinates(), best.status.value
    else:
        location, location_status = None, LocationStatus.UNAVAILABLE.value
    return {
        "id": str(event.event_id),
        "session_id": event.session_id,
        "frame": event.frame_path,
        "frame_index": event.frame_index,
        "time": event.timestamp,
        "telemetry": event.telemetry,
        "bounding_boxes": boxes,
        "drone": event.drone,
        "source": event.source,
        "video_time": event.video_time,
        "frame_width": event.frame_width,
        "frame_height": event.frame_height,
        "location": location,
        "location_status": location_status,
    }


class DetectionLog:
    """
    Appends every HumanDetected event to the log file at path. The path can be changed between runs.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def on_human_detected(self, event):
        """
        Bus handler for HumanDetected. The write is a single short line, so it runs right on the bus thread.
        """
        # one Fernet token per line when the console turned encryption on (raven.backend.vault)
        line = vault.encode_line(json.dumps(event_record(event)))
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def read_log(path, limit=MAX_REPLAYED) -> tuple[list[dict], int]:
    """
    Read the log at path, oldest first. Returns (records, skipped), where records holds at most the newest limit
    records and skipped counts lines that weren't valid records (e.g. a line cut short by a crash).
    A missing file is an empty log.
    """
    path = Path(path)
    if not path.is_file():
        return [], 0

    records, skipped = [], 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(vault.decode_line(line))
            except (ValueError, vault.VaultError):
                skipped += 1
                continue
            if isinstance(record, dict) and record.get("id") and record.get("frame"):
                records.append(record)
            else:
                skipped += 1
    return records[-limit:], skipped
