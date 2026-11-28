"""
VideoIngestion (detailed design Figure 6): the first filter. Receives the IR video (FR-04.1), pairs every frame
with the drone's telemetry for that moment (FR-06), and reports feed problems as PipelineStatus events (FR-13).

Two kinds of source:
- a live stream from the ground station (e.g. udp://127.0.0.1:5000) with a TelemetryReceiver: waits for the stream
  if it isn't up yet (feed_missing, FR-13.1), reconnects if it drops (feed_interrupted / feed_resumed, FR-13.2),
  and reports a stream it can't decode (feed_unsupported, FR-04.2)
- a recorded video file with its CsvTelemetry, played as fast as possible or at its own speed like a live drone
"""

import time
from pathlib import Path

import cv2

from raven.event_bus.events import PipelineStatus
from raven.pipeline.entities import Frame

# how long to wait for the stream to open before reporting feed_missing (FR-13.1)
STREAM_TIMEOUT_MSEC = 10000

# how long a stream can be stalled for before it's reported as feed_interrupted (FR-13.2)
STREAM_STALL_TIMEOUT_MSEC = 3000

# how long a stream can stay open without a picture before it's reported as feed_unsupported (FR-04.2); a stream
# joined between keyframes has no picture size until the next keyframe, so this allows a few keyframe intervals
UNSUPPORTED_AFTER_SECONDS = 30

# frame rate assumed when a source doesn't report one
DEFAULT_FPS = 30.0


def is_stream(source) -> bool:
    return "://" in str(source)


def open_stream(stream_url):
    """
    Open the video stream at stream_url with FFmpeg, giving up after STREAM_TIMEOUT_MSEC if it doesn't open,
    and making each read() give up after STREAM_STALL_TIMEOUT_MSEC if no frame arrives.
    Returns a cv2.VideoCapture; check isOpened() to see whether it connected.
    """
    return cv2.VideoCapture(
        str(stream_url),
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_TIMEOUT_MSEC,
         cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_STALL_TIMEOUT_MSEC],
    )


def probe_source(video_path):
    """
    Open a video file or stream link and return its basic info without reading it through.
    Returns {"width", "height", "fps", "frame_count"}; frame_count is 0 for live streams.
    Raises RuntimeError if the source can't be opened.
    """
    if is_stream(video_path):
        capture = open_stream(video_path)
        if not capture.isOpened():
            raise RuntimeError(f"No stream at {video_path} within {STREAM_TIMEOUT_MSEC // 1000} s")
    else:
        capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    info = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": capture.get(cv2.CAP_PROP_FPS) or 0.0,
        "frame_count": max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
    }
    capture.release()
    return info


def check_decodes(video_path):
    """
    Make sure a video file opens and its first frame decodes (FR-04.2), so an unsupported file is caught before
    a run starts. Raises RuntimeError naming the problem.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"can't open {Path(str(video_path)).name}: not a video format RAVEN can read")
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError(f"can't decode {Path(str(video_path)).name}: the video codec isn't supported")
    finally:
        capture.release()


class VideoIngestion:
    def __init__(self, stream_url, telemetry, bus, drone="", session_id="", realtime=False):
        """
        stream_url: a stream link or a video file. telemetry: a TelemetryReceiver for a stream, a CsvTelemetry for
        a file. bus must be safe to call from the caller's thread (a ThreadSafeBus). realtime plays a file at its
        own frame rate. drone and session_id tag every PipelineStatus.
        """
        self.stream_url = stream_url
        self.telemetry = telemetry
        self.bus = bus
        self.drone = drone
        self.session_id = session_id
        self.realtime = realtime
        # the source's frame rate and length (0 for a stream), known once frames() opened it
        self.fps = DEFAULT_FPS
        self.total_frames = 0

    def frames(self, stop):
        """
        Yield a Frame for every frame read, until the video ends or stop (a threading.Event) is set.
        A stream is retried until it opens and reconnected whenever it drops, so it only ends on stop.
        Raises RuntimeError if a video file can't be opened.
        """
        if is_stream(self.stream_url):
            yield from self._stream_frames(stop)
        else:
            yield from self._file_frames(stop)

    def _status(self, status, message):
        self.bus.dispatch(PipelineStatus(source="video_ingestion", status=status, message=message,
                                         drone=self.drone, session_id=self.session_id))

    def _file_frames(self, stop):
        capture = cv2.VideoCapture(str(self.stream_url))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {self.stream_url}")
        self.fps = capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
        self.total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        # frame i is due i / fps seconds after the start when playing at real speed
        started = time.monotonic()
        pace = self.realtime and self.total_frames > 0
        index = -1
        try:
            while not stop.is_set():
                ok, image = capture.read()
                if not ok:
                    return
                index += 1
                if pace:
                    delay = started + index / self.fps - time.monotonic()
                    if delay > 0:
                        stop.wait(delay)
                video_time = index / self.fps
                yield Frame(index=index, timestamp=time.time(), image=image,
                            telemetry=self.telemetry.at_video_time(video_time), video_time=video_time)
        finally:
            capture.release()

    def _stream_frames(self, stop):
        # whether a feed problem has been reported and not yet cleared by feed_resumed
        problem_reported = False
        # when the stream first opened without a picture, None while it has one
        undecodable_since = None

        while True:
            capture = open_stream(self.stream_url)

            # keep retrying until the stream opens, reporting feed_missing only on the first failure (FR-13.1)
            while not capture.isOpened():
                if not problem_reported:
                    self._status("feed_missing", f"No feed from {self.stream_url} within "
                                                 f"{STREAM_TIMEOUT_MSEC // 1000} seconds, still waiting")
                    problem_reported = True
                if stop.is_set():
                    return
                capture = open_stream(self.stream_url)

            # a stream that keeps opening without a picture size can't be decoded (FR-04.2): report it once, retry
            if capture.get(cv2.CAP_PROP_FRAME_WIDTH) <= 0 or capture.get(cv2.CAP_PROP_FRAME_HEIGHT) <= 0:
                capture.release()
                if undecodable_since is None:
                    undecodable_since = time.monotonic()
                if not problem_reported and time.monotonic() - undecodable_since >= UNSUPPORTED_AFTER_SECONDS:
                    self._status("feed_unsupported", f"The video from {self.stream_url} can't be decoded, still trying")
                    problem_reported = True
                if stop.is_set():
                    return
                time.sleep(1)
                continue
            undecodable_since = None

            if problem_reported:
                self._status("feed_resumed", f"Feed from {self.stream_url} is now available")
                problem_reported = False

            self.fps = capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
            # frame indexes restart at 0 after a reconnect
            index = -1
            try:
                while True:
                    ok, image = capture.read()
                    if stop.is_set():
                        return
                    if not ok:
                        break
                    index += 1
                    # stamped with RAVEN's clock, the clock the telemetry receiver stamps rows with
                    now = time.time()
                    yield Frame(index=index, timestamp=now, image=image, telemetry=self.telemetry.at_time(now))
            finally:
                capture.release()

            # only reached when reading frames failed: the feed stalled or dropped (FR-13.2)
            self._status("feed_interrupted", f"Failed to read frames from {self.stream_url}")
            problem_reported = True
