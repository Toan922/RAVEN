"""pipeline/video_ingestion.py: every frame of a recorded video, with its telemetry (FR-04.1, FR-06)."""
import threading
import time

import pytest
from fakes import RecordingBus, write_video

from raven.pipeline.telemetry import CsvTelemetry
from raven.pipeline.video_ingestion import VideoIngestion, check_decodes, probe_source

TELEMETRY = CsvTelemetry([{"t": 0.0, "latitude": 1.0, "longitude": 2.0}, {"t": 1.0, "latitude": 1.1, "longitude": 2.1}])


def test_every_frame_carries_its_index_video_time_and_telemetry(tmp_path):
    video = write_video(tmp_path / "flight.avi", 15)
    ingestion = VideoIngestion(video, TELEMETRY, RecordingBus())
    frames = list(ingestion.frames(threading.Event()))
    assert [f.index for f in frames] == list(range(15))
    assert frames[12].video_time == pytest.approx(1.2)
    assert frames[12].telemetry["latitude"] == 1.1 and frames[9].telemetry["latitude"] == 1.0
    assert frames[0].has_position()
    assert (ingestion.fps, ingestion.total_frames) == (10.0, 15)


def test_real_speed_keeps_the_video_pace_and_stop_ends_it(tmp_path):
    video = write_video(tmp_path / "flight.avi", 5)
    started = time.monotonic()
    assert len(list(VideoIngestion(video, TELEMETRY, RecordingBus(), realtime=True).frames(threading.Event()))) == 5
    assert time.monotonic() - started >= 0.35                         # frame 4 is due 0.4 s in

    stop = threading.Event()
    stop.set()
    assert list(VideoIngestion(video, TELEMETRY, RecordingBus()).frames(stop)) == []


def test_unreadable_files_are_refused(tmp_path):
    bad = tmp_path / "notes.avi"
    bad.write_text("not a video")
    with pytest.raises(RuntimeError):
        list(VideoIngestion(bad, TELEMETRY, RecordingBus()).frames(threading.Event()))
    with pytest.raises(RuntimeError):
        check_decodes(bad)                                            # FR-04.2, before a run starts
    info = probe_source(write_video(tmp_path / "ok.avi", 3))
    assert (info["width"], info["height"], info["frame_count"]) == (32, 24, 3)
