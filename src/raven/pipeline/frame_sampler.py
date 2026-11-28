"""
FrameSampler (detailed design Figure 6): Sample Frames (FR-05). Passes on one frame per 1 / rate_fps seconds and
drops the rest, so the model sees 1 to 2 frames per second whatever the video's frame rate (NFR-05).

Time is the frame's time in the video for a recorded file (so a file read faster than real time is still sampled
by its own clock), else the time it was read.
"""

from raven.pipeline.filter import Filter

# frames this close to being due count as due, so float rounding never skips one (e.g. 30 fps at 1 fps)
TOLERANCE_S = 1e-6


class FrameSampler(Filter):
    def __init__(self, rate_fps, on_frame=None):
        """on_frame(frame, kept) is called for every frame, kept or not, before a kept one is passed on."""
        self.rate_fps = rate_fps
        self.on_frame = on_frame
        self.last_kept_time = None

    def keep(self, frame) -> bool:
        """
        Whether frame is due. last_kept_time is when the last kept frame was due, so the rate doesn't drift when
        frames don't land exactly on the interval (25 fps at 2 fps keeps frames 0, 13, 25, ...); after a gap
        longer than one interval (or a clock going back), sampling restarts from the frame.
        """
        now = frame.video_time if frame.video_time is not None else frame.timestamp
        interval = 1 / self.rate_fps
        last = self.last_kept_time
        if last is not None and last <= now:
            due = last + interval
            if now < due - TOLERANCE_S:
                return False
            self.last_kept_time = due if now - due < interval else now
            return True
        self.last_kept_time = now
        return True

    def process(self, frames):
        for frame in frames:
            kept = self.keep(frame)
            if self.on_frame is not None:
                self.on_frame(frame, kept)
            if kept:
                yield frame
