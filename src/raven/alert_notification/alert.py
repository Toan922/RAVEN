"""
Entities of the Alert Notification subsystem (detailed design Figure 8).

- LocationStatus / GeoLocation: where one detected person is, and how that was found (FR-08, FR-09, NFR-06)
- Alert: one alert for Discord, built from a HumanDetected event, with one GeoLocation per detection
"""

from dataclasses import dataclass, field
from enum import Enum

from raven.pipeline.entities import Detection


class LocationStatus(str, Enum):
    ESTIMATED = "estimated"         # the person's own ground position
    APPROXIMATE = "approximate"     # the drone's position, when the person's can't be worked out
    UNAVAILABLE = "unavailable"     # the frame has no position data


@dataclass
class GeoLocation:
    latitude: float | None
    longitude: float | None
    status: LocationStatus

    def to_decimal_degrees(self) -> str:
        """The coordinates in decimal degrees (NFR-06), or "unavailable"."""
        if self.latitude is None or self.longitude is None:
            return "unavailable"
        return f"{self.latitude:.5f}, {self.longitude:.5f}"

    def coordinates(self) -> dict | None:
        """{"latitude", "longitude"}, or None when unavailable."""
        if self.latitude is None or self.longitude is None:
            return None
        return {"latitude": self.latitude, "longitude": self.longitude}

    def to_dict(self) -> dict:
        return {"latitude": self.latitude, "longitude": self.longitude, "status": self.status.value}

    @classmethod
    def from_dict(cls, data: dict) -> "GeoLocation":
        return cls(data.get("latitude"), data.get("longitude"), LocationStatus(data["status"]))


@dataclass
class Alert:
    """
    One alert waiting for, or sent to, Discord. locations[i] is where detections[i] is. Fields after detections go
    beyond the design (several drones, the review player, the Discord title), see docs/conflict.md.
    """
    alert_id: str
    session_id: str
    frame_path: str
    detected_at: float
    confidence: float
    detections: list[Detection]
    locations: list[GeoLocation]
    attempts: int = 0
    drone: str = ""
    source: str = ""
    video_time: float | None = None
    telemetry: dict | None = None
    frame_width: int = 0
    frame_height: int = 0

    @classmethod
    def from_event(cls, event, geotagger) -> "Alert":
        """Build the alert for a HumanDetected event, geotagging each person (FR-08, FR-09)."""
        detections = list(event.detections)
        return cls(
            alert_id=str(event.event_id),
            session_id=event.session_id,
            frame_path=event.frame_path,
            detected_at=event.timestamp,
            confidence=max((d.confidence for d in detections), default=0.0),
            detections=detections,
            locations=[geotagger.locate(event.telemetry, d, event.frame_width, event.frame_height) for d in detections],
            drone=event.drone,
            source=event.source,
            video_time=event.video_time,
            telemetry=event.telemetry,
            frame_width=event.frame_width,
            frame_height=event.frame_height,
        )

    def to_dict(self) -> dict:
        return {
            "alert_id": self.alert_id, "session_id": self.session_id, "frame_path": self.frame_path,
            "detected_at": self.detected_at, "confidence": self.confidence, "attempts": self.attempts,
            "detections": [d.to_dict() for d in self.detections], "locations": [l.to_dict() for l in self.locations],
            "drone": self.drone, "source": self.source, "video_time": self.video_time, "telemetry": self.telemetry,
            "frame_width": self.frame_width, "frame_height": self.frame_height,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Alert":
        return cls(
            alert_id=str(data["alert_id"]), session_id=data.get("session_id", ""), frame_path=data["frame_path"],
            detected_at=float(data["detected_at"]), confidence=float(data["confidence"]),
            detections=[Detection.from_dict(d) for d in data["detections"]],
            locations=[GeoLocation.from_dict(l) for l in data["locations"]],
            attempts=int(data.get("attempts", 0)), drone=data.get("drone", ""), source=data.get("source", ""),
            video_time=data.get("video_time"), telemetry=data.get("telemetry"),
            frame_width=int(data.get("frame_width") or 0), frame_height=int(data.get("frame_height") or 0),
        )

    @classmethod
    def from_record(cls, record: dict, geotagger) -> "Alert":
        """
        An alert from a record saved by an older version (the JSON Lines outbox): {"id", "frame", "time",
        "bounding_boxes", "telemetry", ...}. A box that already carries a "location" was estimated back then.
        """
        boxes = record.get("bounding_boxes") or []
        detections = [Detection.from_dict(box) for box in boxes]
        locations = []
        for box, detection in zip(boxes, detections):
            if box.get("location"):
                locations.append(GeoLocation(box["location"]["latitude"], box["location"]["longitude"],
                                             LocationStatus.ESTIMATED))
            else:
                locations.append(geotagger.locate(record.get("telemetry"), detection,
                                                  record.get("frame_width") or 0, record.get("frame_height") or 0))
        return cls(
            alert_id=str(record["id"]), session_id=record.get("session_id") or "", frame_path=record["frame"],
            detected_at=float(record["time"]), confidence=max((d.confidence for d in detections), default=0.0),
            detections=detections, locations=locations, drone=record.get("drone") or "",
            source=record.get("source") or "", video_time=record.get("video_time"), telemetry=record.get("telemetry"),
        )
