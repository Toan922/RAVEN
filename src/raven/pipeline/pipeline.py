"""
Pipeline (detailed design Figures 6 and 11): the Ingestion & Processing Pipeline for one drone feed, built and started
by the Operator Console. Pipe-and-filter (architecture §2.1):

    VideoIngestion.frames() -> FrameSampler -> HumanDetector -> ThresholdCheck -> HumanDetected on the bus

For a live stream, ingestion and sampling run on their own thread, which hands over only the newest sampled frame:
if the model is slower than the analysis rate, older samples are dropped instead of queueing up, so alerts stay
close to real time (NFR-05).
"""

import threading
import time
from pathlib import Path

from raven.console.config import drone_folder, parse_udp_address, stride_for
from raven.pipeline.frame_sampler import FrameSampler
from raven.pipeline.human_detector import DetectionModel, HumanDetector
from raven.pipeline.telemetry import CsvTelemetry, TelemetryReceiver, load_telemetry
from raven.pipeline.threshold_check import ThresholdCheck
from raven.pipeline.video_ingestion import VideoIngestion, is_stream


class Pipeline:
    def __init__(self, config, feed, bus, model=None, telemetry_rows=None, on_progress=None, on_frame=None):
        """
        config: the session's SessionConfig; feed: the FeedConfig of the drone this pipeline runs.
        bus: a ThreadSafeBus. model: a DetectionModel (None loads config.model_path).
        telemetry_rows: a recorded video's telemetry from load_telemetry, if already loaded.

        Optional hooks for the console:
        - on_progress(stats): after every analysed frame, and once at the end
        - on_frame(frame, boxes, checked, seconds): for every frame read, for the live view; boxes are the latest
          qualifying detections as {"box_xyxy", "confidence"} dicts (from this frame when checked), and seconds
          counts from the start of the video (or of the run, for a stream)
        """
        self.config = config
        self.feed = feed
        self.bus = bus
        self.model = model or DetectionModel(config.model_path, config.min_confidence)
        self.telemetry_rows = telemetry_rows
        self.on_progress = on_progress
        self.on_frame = on_frame
        self.stop_event = threading.Event()
        self.worker = None
        # the three filters after VideoIngestion, in order, once run() built them
        self.filters = []
        self.stats = {
            "frames_read": 0, "frames_checked": 0, "detections": 0, "events_published": 0,
            "total_frames": 0, "fps": 0.0, "frame_stride": 1, "time": 0.0,
            # checked frames in a row the model failed on, 0 once one succeeds again
            "consecutive_failures": 0,
            # True while a stream's newest telemetry row is more than 2 s old (or none has arrived)
            "telemetry_lost": False,
            # 90th percentile of the recent model times; seconds behind real time; stream samples dropped
            # because the model was still busy
            "inference_p90_ms": 0.0, "lag_s": 0.0, "samples_dropped": 0,
        }

    # ------------------------------------------------------------------ control

    def start(self):
        """Run the pipeline on its own thread."""
        self.worker = threading.Thread(target=self.run, name=f"pipeline {self.feed.name}", daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    # ------------------------------------------------------------------ the run

    def run(self) -> dict:
        """
        Run until a recorded video ends or stop() is called (a stream only ends on stop()). Returns the final stats.
        Raises if the model can't be loaded (model_unavailable is published first), the video can't be opened, or
        a stream's telemetry port can't be opened (OSError).
        """
        config, feed = self.config, self.feed
        session_id = config.session.session_id
        live = is_stream(feed.source)
        receiver = None
        if live:
            # opened first, so a port already in use fails right away
            receiver = TelemetryReceiver(parse_udp_address(feed.telemetry_path))
            threading.Thread(target=receiver.run, name=f"telemetry {feed.name}", daemon=True).start()
            telemetry = receiver
        else:
            telemetry = CsvTelemetry(self.telemetry_rows or load_telemetry(feed.telemetry_path))

        try:
            ingestion = VideoIngestion(feed.source, telemetry, self.bus, feed.name, session_id, config.realtime)
            sampler = FrameSampler(config.analysis_fps, on_frame=self._frame_read)
            detector = HumanDetector(self.model, self.bus, feed.name, session_id)
            threshold = ThresholdCheck(config.min_confidence, self._frames_dir(live), self.bus, feed.name,
                                       feed.source, session_id)
            self.filters = [sampler, detector, threshold]
            self._ingestion, self._live = ingestion, live
            self._last_boxes = []

            detector.load_model()
            # the clocks start once the model is ready, so loading it never counts as lag (VideoIngestion's
            # real-speed pacing starts then too)
            self._started, self._started_mono = time.time(), time.monotonic()
            if live:
                sampled, finish = self._newest_samples(sampler.process(ingestion.frames(self._halt())))
            else:
                sampled, finish = sampler.process(ingestion.frames(self.stop_event)), None
            try:
                for result in threshold.process(detector.process(sampled)):
                    self._analysed(result, detector, threshold)
            finally:
                if finish is not None:
                    finish()
        finally:
            if receiver is not None:
                receiver.close()

        if self.on_progress is not None:
            self.on_progress(dict(self.stats))
        return dict(self.stats)

    def _frames_dir(self, live) -> Path:
        """<frames folder>/<drone>/<video name>, or .../<drone>/live_<start time> for a stream."""
        root = Path(self.config.output_dir)
        name = self.feed.name
        if live:
            folder = root / drone_folder(name or "drone") / time.strftime("live_%Y%m%d_%H%M%S")
        else:
            stem = Path(str(self.feed.source)).stem
            folder = root / drone_folder(name) / stem if name else root / stem
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _seconds(self, frame) -> float:
        return frame.video_time if frame.video_time is not None else frame.timestamp - self._started

    def _frame_read(self, frame, kept):
        """Every frame read: count it, and pass the ones not sampled straight to the live view."""
        stats = self.stats
        stats["frames_read"] += 1
        stats["time"] = self._seconds(frame)
        if not self._live:
            stats["fps"] = self._ingestion.fps
            stats["total_frames"] = self._ingestion.total_frames
            stats["frame_stride"] = stride_for(self._ingestion.fps, self.config.analysis_fps)
        if self.on_frame is not None and not kept:
            self.on_frame(frame, self._last_boxes, False, stats["time"])

    def _analysed(self, result, detector, threshold):
        """A sampled frame came out of ThresholdCheck."""
        stats, frame = self.stats, result.frame
        boxes = [detection.to_dict() for detection in result.detections]
        self._last_boxes = boxes
        stats["frames_checked"] += 1
        stats["detections"] += len(boxes)
        stats["events_published"] = threshold.published
        stats["consecutive_failures"] = detector.consecutive_failures
        stats["inference_p90_ms"] = detector.latency.p90_ms()
        if self._live:
            stats["lag_s"] = max(0.0, time.time() - frame.timestamp)
            stats["telemetry_lost"] = frame.telemetry is None
            elapsed = frame.timestamp - self._started
            if elapsed > 0:
                stats["fps"] = stats["frames_read"] / elapsed
        elif self.config.realtime and stats["total_frames"] > 0:
            stats["lag_s"] = max(0.0, time.monotonic() - (self._started_mono + frame.video_time))
        if self.on_frame is not None:
            self.on_frame(frame, boxes, True, self._seconds(frame))
        if self.on_progress is not None:
            self.on_progress(dict(stats))

    # ------------------------------------------------------------------ live streams

    def _halt(self):
        """The event the stream reader stops on: set on stop(), or when the analysis loop ends on an error."""
        self._reader_halt = threading.Event()
        stop, halt = self.stop_event, self._reader_halt

        class Either:
            @staticmethod
            def is_set():
                return stop.is_set() or halt.is_set()

            @staticmethod
            def wait(timeout):
                return stop.wait(timeout)

        return Either()

    def _newest_samples(self, samples):
        """
        Read samples on a thread of its own and yield only the newest one each time the detector is ready.
        Returns (iterator, finish), where finish() stops the reader and waits for it.
        """
        newest = {"frame": None, "done": False, "error": None}
        handoff = threading.Condition()

        def read():
            try:
                for frame in samples:
                    with handoff:
                        if newest["frame"] is not None:
                            self.stats["samples_dropped"] += 1
                        newest["frame"] = frame
                        handoff.notify()
            except Exception as error:   # handed to the analysis loop, which raises it
                newest["error"] = error
            finally:
                with handoff:
                    newest["done"] = True
                    handoff.notify()

        reader = threading.Thread(target=read, name=f"stream {self.feed.name}", daemon=True)
        reader.start()

        def take():
            while True:
                with handoff:
                    while newest["frame"] is None and not newest["done"]:
                        handoff.wait(0.5)
                    frame, newest["frame"] = newest["frame"], None
                if frame is None:
                    if newest["error"] is not None:
                        raise newest["error"]
                    return
                yield frame

        def finish():
            self._reader_halt.set()
            reader.join(timeout=15)

        return take(), finish
