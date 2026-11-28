"""alert_notification/alert_formatter.py: alert contents (FR-10.2, FR-09, NFR-06, NFR-07)."""
import numpy as np

from raven.alert_notification.alert import Alert, GeoLocation, LocationStatus
from raven.alert_notification.alert_formatter import AlertFormatter, alert_people
from raven.console import vault
from raven.pipeline.entities import Detection

DRONE = {"latitude": 32.0, "longitude": -96.0}


def alert(people, drone="", frame_path="x.jpg"):
    """people: (xyxy, confidence, GeoLocation)."""
    return Alert(alert_id="a", session_id="", frame_path=frame_path, detected_at=0.0,
                 confidence=max(p[1] for p in people), detections=[Detection.from_xyxy(p[0], p[1]) for p in people],
                 locations=[p[2] for p in people], drone=drone)


def estimated(lat, lon):
    return GeoLocation(lat, lon, LocationStatus.ESTIMATED)


APPROX = GeoLocation(DRONE["latitude"], DRONE["longitude"], LocationStatus.APPROXIMATE)
NONE = GeoLocation(None, None, LocationStatus.UNAVAILABLE)


def test_alert_has_one_line_per_person_with_a_labelled_location():
    fields = AlertFormatter.embed(alert([([0, 0, 1, 1], 0.84, APPROX), ([5, 5, 6, 6], 0.91, estimated(1.5, 2.5))])).fields
    assert [field.name for field in fields] == ["Person 1 · Human · 0.91", "Person 2 · Human · 0.84"]
    assert fields[0].value == "1.50000, 2.50000 · [Open in Google Maps](https://www.google.com/maps/search/?api=1&query=1.5,2.5)"
    assert fields[1].value.startswith("Approximate (drone position): 32.00000, -96.00000 · [Open in Google Maps](")

    missing = AlertFormatter.embed(alert([([0, 0, 1, 1], 0.9, NONE)])).fields
    assert [(field.name, field.value) for field in missing] == [("Person 1 · Human · 0.90", "Location unavailable")]


def test_title_names_the_drone():
    assert AlertFormatter.embed(alert([([0, 0, 1, 1], 0.9, NONE)], drone="Drone 2")).title == "Drone 2: 1 Human(s) Detected"


def test_crowded_alert_lists_the_most_confident_people_then_a_count():
    # Discord rejects embeds over 25 fields, and a rejected alert would retry forever (FR-11.2)
    fields = AlertFormatter.embed(alert([([i, 0, i + 1, 1], 0.5 + i / 100, NONE) for i in range(30)])).fields
    assert len(fields) == 11
    assert fields[0].name == "Person 1 · Human · 0.79"
    assert (fields[-1].name, fields[-1].value) == ("More people", "+20 more in the image")


def test_people_are_numbered_by_confidence_with_their_own_location():
    a, c = estimated(32.0001, -96.0001), estimated(32.0002, -96.0002)
    assert alert_people(alert([([10, 10, 23, 27], 0.72, a), ([100, 50, 113, 67], 0.91, APPROX),
                               ([200, 90, 213, 107], 0.84, c)])) == [
        {"number": 1, "box": [100, 50, 113, 67], "confidence": 0.91, "location": DRONE, "status": "approximate"},
        {"number": 2, "box": [200, 90, 213, 107], "confidence": 0.84, "location": c.coordinates(),
         "status": "estimated"},
        {"number": 3, "box": [10, 10, 23, 27], "confidence": 0.72, "location": a.coordinates(), "status": "estimated"},
    ]


def test_message_carries_the_frame_with_the_boxes_drawn(tmp_path):
    path = tmp_path / "frame.jpg"
    assert vault.write_image(path, np.zeros((40, 60, 3), np.uint8))
    message = AlertFormatter().format(alert([([10, 10, 30, 30], 0.9, NONE)], frame_path=str(path)))
    assert message.file.filename == "image.png"
    assert message.embed.image.url == "attachment://image.png"
    image = AlertFormatter.render_boxes(alert([([10, 10, 30, 30], 0.9, NONE)], frame_path=str(path)))
    assert image.getpixel((10, 20))[0] > 200                                   # a red box edge
