"""pipeline/pipeline.py: VideoIngestion -> FrameSampler -> HumanDetector -> ThresholdCheck (Figures 6, 11)."""
import time

from fakes import FakeYolo, RecordingBus, write_video

from raven.console.config import FeedConfig, SessionConfig, SearchSession, drone_folder
from raven.event_bus.events import HumanDetected, PipelineStatus
from raven.pipeline.frame_sampler import FrameSampler
from raven.pipeline.human_detector import DetectionModel, HumanDetector
from raven.pipeline.pipeline import Pipeline
from raven.pipeline.threshold_check import ThresholdCheck


def setup(tmp_path, frames=30, **config):
    video = write_video(tmp_path / "flight.avi", frames)                # 10 fps
    csv = tmp_path / "flight.csv"
    csv.write_text("t,latitude,longitude\n0,1.0,2.0\n")
    feed = FeedConfig(name="Drone 1", source=str(video), telemetry_path=str(csv))
    session = SearchSession(name="Cedar", created=1700000000.5)
    return SessionConfig(feeds=[feed], session=session, output_dir=str(tmp_path / "out"), **config), feed


def test_sampled_frames_with_people_are_published(tmp_path):
    config, feed = setup(tmp_path)
    bus = RecordingBus()
    pipeline = Pipeline(config, feed, bus, model=DetectionModel(yolo=FakeYolo()))
    stats = pipeline.run()

    assert [type(f) for f in pipeline.filters] == [FrameSampler, HumanDetector, ThresholdCheck]
    assert (stats["frames_read"], stats["frames_checked"], stats["events_published"]) == (30, 3, 3)   # FR-05
    events = bus.of(HumanDetected)
    assert [e.frame_index for e in events] == [0, 10, 20]
    assert all(e.drone == "Drone 1" and e.session_id == "1700000000500" for e in events)
    assert events[0].telemetry == {"t": 0.0, "latitude": 1.0, "longitude": 2.0}
    # <frames folder>/<drone>/<video name>, so drones and videos don't overwrite each other
    assert events[0].frame_path == str(tmp_path / "out" / drone_folder("Drone 1") / "flight" / "frame_000000.jpg")


def test_people_below_the_threshold_are_never_published(tmp_path):
    config, feed = setup(tmp_path, min_confidence=0.9)
    bus = RecordingBus()
    stats = Pipeline(config, feed, bus, model=DetectionModel(min_confidence=0.9, yolo=FakeYolo())).run()
    assert stats["frames_checked"] == 3 and bus.of(HumanDetected) == []


def test_a_failed_frame_is_skipped_and_the_run_goes_on(tmp_path):
    config, feed = setup(tmp_path)
    bus = RecordingBus()
    stats = Pipeline(config, feed, bus, model=DetectionModel(yolo=FakeYolo(fail_on={1}))).run()
    assert [e.status for e in bus.of(PipelineStatus)] == ["frame_skipped"]
    assert [e.frame_index for e in bus.of(HumanDetected)] == [0, 20]
    assert stats["consecutive_failures"] == 0


def test_live_view_gets_every_frame_with_the_latest_boxes(tmp_path):
    config, feed = setup(tmp_path, frames=5, analysis_fps=2.0, realtime=True)
    shown, progress = [], []
    Pipeline(config, feed, RecordingBus(), model=DetectionModel(yolo=FakeYolo()), on_progress=progress.append,
             on_frame=lambda frame, boxes, checked, seconds: shown.append((frame.index, checked, len(boxes)))).run()
    # 2 frames per second of a 10 fps video: frame 0 checked, boxes carried over to the frames between checks
    assert shown == [(0, True, 1), (1, False, 1), (2, False, 1), (3, False, 1), (4, False, 1)]
    assert progress[-1]["frames_read"] == 5 and progress[-1]["total_frames"] == 5


def test_stop_before_the_run_reads_nothing(tmp_path):
    config, feed = setup(tmp_path)
    pipeline = Pipeline(config, feed, RecordingBus(), model=DetectionModel(yolo=FakeYolo()))
    pipeline.stop()
    assert pipeline.run()["frames_checked"] == 0
    assert not pipeline.is_running()


def test_loading_the_model_does_not_count_as_lag(tmp_path):
    # a real model takes seconds to load; at real speed that time must not show up as "behind" in the console
    class SlowToLoad(DetectionModel):
        def load(self):
            time.sleep(1.5)

    config, feed = setup(tmp_path, frames=10, realtime=True)
    lags = []
    Pipeline(config, feed, RecordingBus(), model=SlowToLoad(yolo=FakeYolo()),
             on_progress=lambda stats: lags.append(stats["lag_s"])).run()
    assert max(lags) < 0.5
