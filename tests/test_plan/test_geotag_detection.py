"""
Test plan §2.5, Geotag Detection: TC-22 to TC-24 (FR-08, FR-09, NFR-06).
Detections come out of the real Pipeline (or ThresholdCheck) and go through the real bus to Alert Notification,
which geotags them; Discord is a stand-in that records the posted messages.
"""
import math

import numpy as np
from fakes import Alerting, FakeYolo, RecordingBus, write_video

from raven.alert_notification.alert import LocationStatus
from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.event_bus.events import HumanDetected
from raven.pipeline.entities import Detection, DetectionResult, Frame
from raven.pipeline.human_detector import DetectionModel
from raven.pipeline.pipeline import Pipeline
from raven.pipeline.threshold_check import ThresholdCheck

CENTRE_PERSON = [([310.0, 246.0, 330.0, 266.0], 0.9)]          # a person in the middle of a 640x512 frame


def alert_for(tmp_path, telemetry_csv):
    """Run a recorded flight with one person in the middle of the frame; returns (posted message, sent alert)."""
    video = write_video(tmp_path / "flight.avi", 10, size=(640, 512))
    csv = tmp_path / "flight.csv"
    csv.write_text(telemetry_csv)
    feed = FeedConfig("Drone 1", str(video), str(csv))
    config = SessionConfig(feeds=[feed], session=SearchSession(name="S", created=1.0), output_dir=str(tmp_path / "out"))
    bus = RecordingBus()
    Pipeline(config, feed, bus, model=DetectionModel(yolo=FakeYolo(people=CENTRE_PERSON))).run()
    alerting = Alerting(tmp_path)
    try:
        for event in bus.of(HumanDetected):
            alerting.publish(event)
        assert alerting.settle()
        [message] = alerting.client.posted
        [alert] = alerting.sent
        return message, alert
    finally:
        alerting.close()


def test_tc22_full_telemetry_gives_the_persons_ground_position_in_decimal_degrees(tmp_path):
    lat, lon, alt, heading, depression = 32.98, -96.75, 85.0, 90.0, 50.0        # flying east
    message, alert = alert_for(tmp_path, "t,latitude,longitude,altitude_agl_m,heading_deg,camera_depression_deg\n"
                                         f"0,{lat},{lon},{alt},{heading},{depression}\n")
    location = alert.locations[0]
    assert location.status == LocationStatus.ESTIMATED

    # computed independently: the frame centre's ray meets flat ground alt / tan(depression) ahead, here due east
    ahead_m = alt / math.tan(math.radians(depression))
    expected_lon = lon + ahead_m / (111_320 * math.cos(math.radians(lat)))
    assert abs(location.latitude - lat) * 111_320 < 1.0
    assert location.longitude > lon                                             # ahead, along the heading
    assert abs(location.longitude - expected_lon) * 111_320 * math.cos(math.radians(lat)) < 1.0

    value = message.embed.fields[0].value                                       # NFR-06: decimal degrees
    assert value.startswith(f"{location.latitude:.5f}, {location.longitude:.5f} · [Open in Google Maps]")


def test_tc23_position_only_telemetry_uses_the_drones_position_labelled_approximate(tmp_path):
    message, alert = alert_for(tmp_path, "t,latitude,longitude\n0,32.98,-96.75\n")
    location = alert.locations[0]
    assert (location.status, location.latitude, location.longitude) == (LocationStatus.APPROXIMATE, 32.98, -96.75)
    assert message.embed.fields[0].value.startswith("Approximate (drone position): 32.98000, -96.75000")


def test_tc24_no_position_data_still_posts_the_alert_marked_unavailable(tmp_path):
    bus = RecordingBus()
    frame = Frame(index=0, timestamp=1.0, image=np.zeros((512, 640, 3), np.uint8), telemetry=None)   # no telemetry
    list(ThresholdCheck(0.5, tmp_path / "out", bus, drone="Drone 1").process(
        [DetectionResult(frame=frame, detections=[Detection.from_xyxy(*CENTRE_PERSON[0])])]))
    alerting = Alerting(tmp_path)
    try:
        alerting.publish(bus.of(HumanDetected)[0])
        assert alerting.settle()
        [message] = alerting.client.posted
        assert alerting.sent[0].locations[0].status == LocationStatus.UNAVAILABLE
        assert message.embed.fields[0].value == "Location unavailable"
    finally:
        alerting.close()
