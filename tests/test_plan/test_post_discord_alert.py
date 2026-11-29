"""
Test plan §2.6, Post Discord Alert: TC-24 to TC-29 (FR-10.2, FR-11, FR-12, NFR-09).
Detections go through the real bus, AlertNotifier, DuplicateSuppressor, RetryQueue, AlertFormatter and
PendingAlertStore; only Discord is a stand-in, which can fail like a network outage. The test plan numbers two
cases TC-26; they're tc26a and tc26b here.
"""
import io

from fakes import Alerting, FakeDiscordClient, FakeYolo, RecordingBus, write_video
from PIL import Image
from scenes import seen

from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.event_bus.events import HumanDetected
from raven.pipeline.human_detector import DetectionModel
from raven.pipeline.pipeline import Pipeline


def alerts_for(tmp_path, events, **alerting):
    """Publish events in order; returns the Alerting harness after every alert was delivered."""
    harness = Alerting(tmp_path, **alerting)
    for event in events:
        harness.publish(event)
    assert harness.settle(20)
    return harness


def test_tc24_one_alert_with_classification_confidence_image_and_coordinates(tmp_path):
    video = write_video(tmp_path / "flight.avi", 30, size=(640, 512))
    csv = tmp_path / "flight.csv"
    csv.write_text("t,latitude,longitude,altitude_agl_m,heading_deg,camera_depression_deg\n0,32.98,-96.75,85,0,50\n")
    feed = FeedConfig("Drone 1", str(video), str(csv))
    config = SessionConfig(feeds=[feed], session=SearchSession(name="S", created=1.0), output_dir=str(tmp_path / "out"))
    bus = RecordingBus()
    Pipeline(config, feed, bus, model=DetectionModel(yolo=FakeYolo(people=[([300, 240, 316, 262], 0.82)]))).run()

    harness = alerts_for(tmp_path, bus.of(HumanDetected))
    try:
        [message] = harness.client.posted                                    # one alert for the one person
        embed = message.embed
        assert embed.title == "Drone 1: 1 Human(s) Detected"
        [person] = embed.fields
        assert person.name == "Person 1 · Human · 0.82"                       # classification and confidence
        assert person.value.startswith("32.98") and "-96.7500" in person.value  # coordinates
        assert embed.image.url == "attachment://image.png"                     # the frame image
        image = Image.open(io.BytesIO(message.file.fp.read()))
        assert image.size == (640, 512) and image.getpixel((300, 250))[0] > 200   # with the person boxed in red
    finally:
        harness.close()


def test_tc25_alerts_are_retried_until_the_network_is_back(tmp_path):
    harness = alerts_for(tmp_path, [seen(tmp_path, 0, [80])], client=FakeDiscordClient(failures=3))
    try:
        assert len(harness.client.posted) == 1                               # delivered once the network returned
        assert harness.sent[0].attempts == 3
        assert harness.store.load_all() == []                                # nothing lost (NFR-09)
    finally:
        harness.close()


def test_tc26a_an_alert_waiting_when_the_console_closes_is_sent_after_relaunch(tmp_path):
    down = Alerting(tmp_path, client=FakeDiscordClient(failures=10**6))
    down.publish(seen(tmp_path, 0, [80]))
    assert not down.settle(1)                                                # still waiting for Discord
    down.close()                                                             # the console closes

    relaunched = Alerting(tmp_path)
    try:
        assert relaunched.restore() == 1
        assert relaunched.settle()
        assert len(relaunched.client.posted) == 1 and relaunched.store.load_all() == []
    finally:
        relaunched.close()


def test_tc26b_one_person_in_view_for_30_s_while_the_drone_flies_over_gets_one_alert(tmp_path):
    # the drone flies north at 2 m/s, two frames a second, for 30 s; the person stands 130 m north of where it
    # started, so they stay in view (the camera sees about 34 to 138 m ahead) as their box crosses the frame
    events = [seen(tmp_path, t / 2, [130], drone_north_m=t) for t in range(60)]
    assert all(0 <= event.detections[0].box.y1 and event.detections[0].box.y2 <= 512 for event in events)
    harness = alerts_for(tmp_path, events)
    try:
        assert len(harness.client.posted) == 1
    finally:
        harness.close()


def test_tc27_a_person_who_comes_back_after_more_than_10_s_is_alerted_again(tmp_path):
    events = [seen(tmp_path, t, [80]) for t in (0, 1, 2)] + [seen(tmp_path, t, [80]) for t in (13, 14)]
    harness = alerts_for(tmp_path, events)
    try:
        assert [alert.detected_at for alert in harness.sent] == [0, 13]
    finally:
        harness.close()


def test_tc28_a_person_who_comes_back_within_10_s_is_not_alerted_again(tmp_path):
    events = [seen(tmp_path, t, [80]) for t in (0, 1, 2)] + [seen(tmp_path, t, [80]) for t in (7, 8)]
    harness = alerts_for(tmp_path, events)
    try:
        assert [alert.detected_at for alert in harness.sent] == [0]
    finally:
        harness.close()


def test_tc29_a_new_person_gets_their_own_alert_and_the_first_is_not_alerted_again(tmp_path):
    # person A at 80 m from t=0; person B, 30 m further, walks into view at t=3; both stay until t=8
    events = [seen(tmp_path, t, [80] + ([110] if t >= 3 else [])) for t in range(0, 9)]
    harness = alerts_for(tmp_path, events)
    try:
        assert [alert.detected_at for alert in harness.sent] == [0, 3]     # one alert each, none repeated
        assert len(harness.sent[1].detections) == 2                          # B's alert also lists A, see conflict.md
    finally:
        harness.close()
