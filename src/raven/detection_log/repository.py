"""
DetectionRepository (detailed design Figure 9): the Detection Log's local SQLite file. Records every HumanDetected
and PipelineStatus, so detections and pipeline errors can be reviewed and audited later (architecture §2.2,
FR-14.1), and so the console can show the alerts of earlier runs again after a restart.

The design's columns are kept for what is safe to store in the clear (ids, times, counts, scores, statuses). The
frame path, the drone's coordinates, the status message and the full detection are kept in an encrypted payload
column when the console turned encryption on (raven.console.vault, NFR-02), see docs/conflict.md.
"""

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from raven.alert_notification.alert import LocationStatus
from raven.alert_notification.geotagger import Geotagger
from raven.console import vault

# the JSON Lines log older versions kept in the same folder, imported once (see import_jsonl)
LEGACY_DETECTION_LOG_NAME = "detections.jsonl"

# how many of the newest records load_records returns, so a long-lived log doesn't flood the alert list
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


@dataclass
class DetectionRecord:
    record_id: int
    session_id: str
    timestamp: float
    frame_index: int
    frame_path: str
    person_count: int
    best_confidence: float
    drone_latitude: float | None
    drone_longitude: float | None


@dataclass
class StatusRecord:
    record_id: int
    session_id: str
    timestamp: float
    source: str
    status: str
    message: str


class DetectionRepository:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # written on the bus thread, read by the console's thread
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS detections (record_id INTEGER PRIMARY KEY, event_id TEXT UNIQUE, "
                "session_id TEXT, timestamp REAL, frame_index INTEGER, person_count INTEGER, best_confidence REAL, "
                "payload TEXT NOT NULL)")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS statuses (record_id INTEGER PRIMARY KEY, session_id TEXT, "
                "timestamp REAL, source TEXT, status TEXT, payload TEXT NOT NULL)")
            self._conn.execute("CREATE TABLE IF NOT EXISTS imported_files (path TEXT PRIMARY KEY)")
        # NFR-01: readable only by the operator's OS account (a no-op on file systems without permissions)
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    # ------------------------------------------------------------------ writing

    def save_detection(self, event) -> int:
        """Record a HumanDetected event. Returns the record id (the existing one if it was already recorded)."""
        return self._insert_record(event_record(event))

    def _insert_record(self, record: dict) -> int:
        boxes = record.get("bounding_boxes") or []
        payload = vault.encode_line(json.dumps(record))
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO detections (event_id, session_id, timestamp, frame_index, person_count, "
                "best_confidence, payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (record["id"], record.get("session_id") or "", record.get("time"), record.get("frame_index"),
                 len(boxes), max((box.get("confidence", 0) for box in boxes), default=0.0), payload))
            if cursor.rowcount:
                return cursor.lastrowid
            return self._conn.execute("SELECT record_id FROM detections WHERE event_id = ?",
                                      (record["id"],)).fetchone()[0]

    def save_status(self, event) -> int:
        """Record a PipelineStatus event (FR-14.1: analysis errors are logged). Returns the record id."""
        payload = vault.encode_line(json.dumps({"message": event.message, "drone": event.drone}))
        timestamp = event.event_created_at.timestamp()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO statuses (session_id, timestamp, source, status, payload) VALUES (?, ?, ?, ?, ?)",
                (event.session_id, timestamp, event.source, event.status, payload))
            return cursor.lastrowid

    # ------------------------------------------------------------------ reading

    def find_by_session(self, session_id: str) -> list[DetectionRecord]:
        """The detections of one search session, oldest first."""
        records = []
        for record_id, record in self._rows("WHERE session_id = ?", (session_id,)):
            telemetry = record.get("telemetry") or {}
            boxes = record.get("bounding_boxes") or []
            records.append(DetectionRecord(
                record_id=record_id, session_id=record.get("session_id") or "", timestamp=record["time"],
                frame_index=record.get("frame_index") or 0, frame_path=record["frame"], person_count=len(boxes),
                best_confidence=max((box.get("confidence", 0) for box in boxes), default=0.0),
                drone_latitude=telemetry.get("latitude"), drone_longitude=telemetry.get("longitude")))
        return records

    def find_statuses(self, session_id: str) -> list[StatusRecord]:
        """The pipeline statuses of one search session, oldest first."""
        with self._lock:
            rows = self._conn.execute("SELECT record_id, session_id, timestamp, source, status, payload FROM statuses "
                                      "WHERE session_id = ? ORDER BY timestamp, record_id", (session_id,)).fetchall()
        records = []
        for record_id, session, timestamp, source, status, payload in rows:
            try:
                message = json.loads(vault.decode_line(payload)).get("message", "")
            except (ValueError, vault.VaultError):
                message = ""
            records.append(StatusRecord(record_id, session or "", timestamp, source, status, message))
        return records

    def load_records(self, limit=MAX_REPLAYED) -> tuple[list[dict], int]:
        """
        The newest limit detections as event_record dicts, oldest first, for the console's alert list. Returns
        (records, skipped), where skipped counts rows that can't be read (another encryption key, damage).
        """
        rows, skipped = self._rows("", (), limit=limit, count_skipped=True)
        return [record for _, record in rows], skipped

    def _rows(self, where, args, limit=None, count_skipped=False):
        query = f"SELECT record_id, payload FROM detections {where} ORDER BY timestamp, record_id"
        if limit is not None:
            query = (f"SELECT record_id, payload FROM (SELECT record_id, payload, timestamp FROM detections {where} "
                     f"ORDER BY timestamp DESC, record_id DESC LIMIT {int(limit)}) ORDER BY timestamp, record_id")
        with self._lock:
            rows = self._conn.execute(query, args).fetchall()
        records, skipped = [], 0
        for record_id, payload in rows:
            try:
                record = json.loads(vault.decode_line(payload))
            except (ValueError, vault.VaultError):
                skipped += 1
                continue
            records.append((record_id, record))
        return (records, skipped) if count_skipped else records

    # ------------------------------------------------------------------ older versions

    def import_jsonl(self, log_path) -> int:
        """
        Copy the records of an older version's JSON Lines detection log into this database, once per file.
        The old file is left as it is. Returns how many records were imported.
        """
        path = Path(log_path)
        key = str(path.resolve())
        with self._lock:
            done = self._conn.execute("SELECT 1 FROM imported_files WHERE path = ?", (key,)).fetchone()
        if done or not path.is_file():
            return 0
        imported = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(vault.decode_line(line))
                except (ValueError, vault.VaultError):
                    continue   # a line cut short by a crash
                if isinstance(record, dict) and record.get("id") and record.get("frame") and record.get("time"):
                    self._insert_record(record)
                    imported += 1
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO imported_files (path) VALUES (?)", (key,))
        return imported

    def close(self):
        with self._lock:
            self._conn.close()
