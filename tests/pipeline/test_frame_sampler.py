"""pipeline/frame_sampler.py: one frame per 1 / rate_fps seconds (FR-05)."""
import numpy as np

from raven.pipeline.entities import Frame
from raven.pipeline.frame_sampler import FrameSampler

IMAGE = np.zeros((2, 2, 3), np.uint8)


def video(count, fps):
    return [Frame(index=i, timestamp=1000.0, image=IMAGE, video_time=i / fps) for i in range(count)]


def test_a_recorded_video_is_sampled_by_its_own_clock():
    assert [f.index for f in FrameSampler(1.0).process(video(91, 30))] == [0, 30, 60, 90]
    assert [f.index for f in FrameSampler(2.0).process(video(26, 25))] == [0, 13, 25]   # every 0.5 s: 0.52, 1.0


def test_a_stream_is_sampled_by_read_time():
    frames = [Frame(index=i, timestamp=100 + i * 0.1, image=IMAGE) for i in range(25)]
    assert [f.index for f in FrameSampler(2.0).process(frames)] == [0, 5, 10, 15, 20]


def test_every_frame_reaches_the_live_view_hook():
    seen = []
    kept = list(FrameSampler(1.0, on_frame=lambda frame, k: seen.append((frame.index, k))).process(video(12, 10)))
    assert [f.index for f in kept] == [0, 10]
    assert seen == [(i, i in (0, 10)) for i in range(12)]
