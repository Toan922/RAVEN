"""
Test plan §2.3, Ingest IR Footage: TC-10 to TC-14 (FR-04.1, FR-04.2, FR-05, FR-06, FR-09, FR-13).

The live cases run RAVEN's Pipeline against the project's simulated ground station (raven.sim.ground_station,
unchanged) over real UDP, with the test video built from HIT-UAV when it's on this machine. They need ffmpeg with
libx264 and are skipped without it. The detector is a stand-in that finds one person in every frame.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import FakeYolo, GroundStation, LiveRun, RecordingBus, can_stream, wait_for

from raven.alert_notification.alert import Alert, LocationStatus
from raven.alert_notification.geotagger import Geotagger
from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.console.config_validator import ConfigValidator
from raven.event_bus.events import HumanDetected, PipelineStatus
from raven.pipeline import video_ingestion
from raven.pipeline.human_detector import DetectionModel
from raven.pipeline.pipeline import Pipeline
from raven.pipeline.telemetry import CsvTelemetry
from raven.pipeline.video_ingestion import VideoIngestion

HIT_UAV_VIDEO = Path(__file__).resolve().parents[2] / "videos" / "hit-uav.mp4"

live = pytest.mark.skipif(not can_stream(), reason="needs ffmpeg with libx264 for the simulated ground station")


@pytest.fixture
def test_video(tmp_path):
    """The HIT-UAV test video when it's here, else a short synthetic IR-like clip."""
    if HIT_UAV_VIDEO.is_file():
        return HIT_UAV_VIDEO
    path = tmp_path / "ir.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 128))
    rng = np.random.default_rng(0)
    for _ in range(50):
        writer.write(rng.integers(40, 90, (128, 160, 3), dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def station(test_video, monkeypatch):
    gs = GroundStation(test_video, monkeypatch)
    yield gs
    gs.close()


def live_pipeline(station, tmp_path, bus, rate=1.0):
    feed = FeedConfig("Drone 1", station.video_url, station.telemetry_url)
    config = SessionConfig(feeds=[feed], session=SearchSession(name="Cedar Ridge", created=1.0),
                           analysis_fps=rate, output_dir=str(tmp_path / "frames"))
    return Pipeline(config, feed, bus, model=DetectionModel(yolo=FakeYolo()))


def statuses(bus):
    return [event.status for event in bus.of(PipelineStatus)]


@live
@pytest.mark.parametrize("rate", [1.0, 2.0])
def test_tc10_live_feed_is_sampled_at_the_rate_with_telemetry(station, tmp_path, rate):
    station.start_telemetry()
    station.start_video()
    bus = RecordingBus()
    run = LiveRun(live_pipeline(station, tmp_path, bus, rate))
    try:
        assert wait_for(lambda: run.checked, 25), "no frame arrived from the ground station"
        first = len(run.checked)
        time.sleep(6)
        frames = [frame for frame, _ in run.checked[first:]]
    finally:
        stats = run.stop()

    assert stats["frames_read"] > stats["frames_checked"]                     # frames are selected, not all used
    gaps = np.diff([frame.timestamp for frame in frames])
    assert np.median(gaps) == pytest.approx(1 / rate, rel=0.25)              # FR-05: about `rate` per second
    assert all(frame.telemetry is not None for frame in frames)              # FR-06
    assert all(frame.timestamp - frame.telemetry["t"] <= 2.0 for frame in frames)   # within 2 s of the frame
    assert bus.of(HumanDetected) and statuses(bus) == []


def test_tc11_unsupported_video_format_is_reported(tmp_path, monkeypatch):
    # a recorded video in a format RAVEN can't read is refused before the session starts (FR-04.2)
    unreadable = tmp_path / "flight.avi"
    unreadable.write_bytes(b"RIFF\x00\x00\x00\x00AVI not really a video")
    csv = tmp_path / "flight.csv"
    csv.write_text("t,latitude,longitude\n0,1,2\n")
    config = SessionConfig(feeds=[FeedConfig("Drone 1", str(unreadable), str(csv))], session=SearchSession(name="S"))
    errors = ConfigValidator().validate(config, send_test_message=False).errors
    assert errors == ["Drone 1: can't open flight.avi: not a video format RAVEN can read"]

    # a stream that connects but never delivers a decodable picture is reported as feed_unsupported
    class NoPicture:
        def isOpened(self):
            return True

        def get(self, prop):
            return 0

        def release(self):
            pass

    monkeypatch.setattr(video_ingestion, "open_stream", lambda url: NoPicture())
    monkeypatch.setattr(video_ingestion, "UNSUPPORTED_AFTER_SECONDS", 0)
    monkeypatch.setattr(video_ingestion.time, "sleep", lambda s: None)
    bus, stop = RecordingBus(), _StopAfter(3)
    assert list(VideoIngestion("udp://127.0.0.1:9", None, bus, drone="Drone 1").frames(stop)) == []
    assert statuses(bus) == ["feed_unsupported"]


class _StopAfter:
    """A stop event that sets itself after being checked n times."""
    def __init__(self, n):
        self.n = n

    def is_set(self):
        self.n -= 1
        return self.n < 0


@live
def test_tc12_no_feed_is_reported_after_10_seconds_and_ingestion_starts_when_it_arrives(station, tmp_path):
    station.start_telemetry()
    bus = RecordingBus()
    run = LiveRun(live_pipeline(station, tmp_path, bus))
    try:
        assert wait_for(lambda: "feed_missing" in statuses(bus), 20)
        missing_after = time.time() - run.started
        assert 9.0 <= missing_after <= 15.0                                  # FR-13.1: within 10 s of starting
        assert run.checked == []
        station.start_video()                                                 # RAVEN kept waiting
        assert wait_for(lambda: run.checked, 30), "ingestion didn't begin once the feed arrived"
        assert "feed_resumed" in statuses(bus)
    finally:
        run.stop()
    assert statuses(bus).count("feed_missing") == 1                           # reported once, not every retry


@live
def test_tc13_an_interrupted_feed_is_reported_and_ingestion_resumes(station, tmp_path):
    station.start_telemetry()
    station.start_video()
    bus = RecordingBus()
    run = LiveRun(live_pipeline(station, tmp_path, bus))
    try:
        assert wait_for(lambda: run.checked, 25)
        station.stop_video()
        assert wait_for(lambda: "feed_interrupted" in statuses(bus), 10)     # FR-13.2: the operator is notified
        before = len(run.checked)
        station.start_video()
        assert wait_for(lambda: "feed_resumed" in statuses(bus), 30)
        assert wait_for(lambda: len(run.checked) > before + 1, 15)            # ingestion resumed
    finally:
        run.stop()
    assert statuses(bus) == ["feed_interrupted", "feed_resumed"]


@live
def test_tc14_frames_without_position_data_are_still_analysed_and_marked(station, tmp_path, window):
    station.start_telemetry()
    station.start_video()
    bus = RecordingBus()
    pipeline = live_pipeline(station, tmp_path, bus)
    run = LiveRun(pipeline)
    try:
        assert wait_for(lambda: run.checked, 25)
        assert run.checked[-1][0].telemetry is not None
        station.telemetry_paused.set()                                        # telemetry stops, video goes on
        lost_at = time.time()
        assert wait_for(lambda: run.checked[-1][0].timestamp > lost_at + 2.5, 15)
        lost = [frame for frame, _ in run.checked if frame.timestamp > lost_at + 2.1]
        live_stats = dict(pipeline.stats)
    finally:
        run.stop()

    assert lost and all(frame.telemetry is None for frame in lost)            # analysed, marked as no position
    assert live_stats["telemetry_lost"]
    unplaced = [e for e in bus.of(HumanDetected) if e.timestamp > lost_at + 2.1]
    assert unplaced and all(e.telemetry is None for e in unplaced)
    alert = Alert.from_event(unplaced[0], Geotagger())                        # FR-09
    assert alert.locations[0].status == LocationStatus.UNAVAILABLE
    window._on_progress("Drone 1", live_stats)                                # the operator is warned
    assert "No telemetry for over 2 s" in window.warning_text("Drone 1")


def test_tc14_recorded_flight_frames_carry_their_telemetry(tmp_path):
    # the same rule for a recorded flight: every frame gets the telemetry row for its moment in the video
    from fakes import write_video

    video = write_video(tmp_path / "f.avi", 30)
    frames = list(VideoIngestion(video, CsvTelemetry([{"t": 0.0, "latitude": 1.0, "longitude": 2.0}]),
                                 RecordingBus()).frames(_StopAfter(10**6)))
    assert all(frame.has_position() for frame in frames)
