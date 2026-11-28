"""
Background work for the GUI, so model inference and the event bus never freeze the window.

The console runs one Detection Event Bus (a bubus EventBus on its own thread, see raven.event_bus.bus):
each drone feed's IngestWorker publishes HumanDetected and PipelineStatus events on it, and the
subscribers here (the alert list, Discord) plus the Detection Log react to them.
Everything reports back to the GUI thread through Qt signals, which are safe to emit from any thread.
"""
import asyncio
import threading
import time

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from raven.backend.config import FeedConfig, RavenConfig, parse_udp_address, stride_for
from raven.backend.detection_log import event_record
from raven.event_bus.events import HumanDetected, PipelineStatus

# how long stopping Discord waits for queued alerts to send
DISCORD_SHUTDOWN_TIMEOUT_S = 5.0


class FunctionWorker(QThread):
    """
    Run one function off the GUI thread and report its return value or error message.
    """
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            self.succeeded.emit(self._fn())
        except Exception as error:  # report every failure to the operator instead of crashing the thread
            self.failed.emit(str(error) or type(error).__name__)


class JobRunner(QObject):
    """
    Keep short background jobs alive until they finish, and let the window wait for them on close.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._jobs = set()

    def run(self, fn, on_success=None, on_failure=None):
        job = FunctionWorker(fn)
        if on_success is not None:
            job.succeeded.connect(on_success)
        if on_failure is not None:
            job.failed.connect(on_failure)
        job.finished.connect(lambda: self._jobs.discard(job))
        self._jobs.add(job)
        job.start()
        return job

    def wait_all(self, timeout_ms=3000):
        for job in list(self._jobs):
            job.wait(timeout_ms)


class AlertFeed(QObject):
    """
    The operator console's subscriber on the event bus: passes every HumanDetected event to the alert list,
    and every PipelineStatus (feed and detection problems) to the log.
    """
    events = Signal(list)   # list of (event id, event record dict), oldest first, see detection_log.event_record
    status = Signal(str)    # a readable PipelineStatus line for the log
    pipeline_status = Signal(str, str, str)  # drone, status (e.g. "feed_interrupted"), message

    def __init__(self, bus, parent=None):
        super().__init__(parent)
        bus.on(HumanDetected, self._on_human_detected)
        bus.on(PipelineStatus, self._on_status)

    def _on_human_detected(self, event):
        record = event_record(event)
        self.events.emit([(record["id"], record)])

    def _on_status(self, event):
        drone = f"[{event.drone}] " if event.drone else ""
        self.status.emit(f"{drone}{event.status.replace('_', ' ')} ({event.source}): {event.message}")
        self.pipeline_status.emit(event.drone, event.status, event.message)


# how many frames a second each feed sends to the Live view
LIVE_FPS = 15


class IngestWorker(QThread):
    """
    Run raven.backend.file_ingest on one drone feed with the shared settings: load telemetry, open the source,
    load the model, then process the video until it ends or the operator presses Stop. Detections are published
    on the event bus; every signal here carries the drone name.
    """
    progress = Signal(str, dict)          # drone, stats
    frame_ready = Signal(str, object, dict)  # drone, QImage, {"frame_index", "time", "fps", "total_frames", ...}
    source_info = Signal(str, str, dict)  # drone, source, info
    log = Signal(str)
    failed = Signal(str, str)             # drone, message

    def __init__(self, config: RavenConfig, feed: FeedConfig, bus, model_factory=None, parent=None):
        """
        bus: the console's event bus (a ThreadSafeBus, so this thread can publish to it).
        model_factory(model_path) returns the detector; None loads the YOLO model with raven.backend.detection.
        """
        super().__init__(parent)
        self._config = config
        self.feed = feed
        self.name = feed.name
        self._bus = bus
        self._model_factory = model_factory
        self._stop = threading.Event()
        self._last_frame_sent = 0.0
        self._sent_source_info = False

    def stop(self):
        self._stop.set()

    def stopped_by_operator(self) -> bool:
        return self._stop.is_set()

    def _send_frame(self, telemetry, info, frame_index, frame, boxes, checked):
        """
        A frame from a recorded video: its telemetry row comes from the CSV at its time in the video.
        """
        if not self._frame_due(checked):
            return
        from raven.backend.file_ingest import telemetry_at_time

        fps = info["fps"] or 30.0
        seconds = frame_index / fps
        self._emit_frame(frame_index, frame, boxes, checked, telemetry_at_time(telemetry, seconds), seconds,
                         fps, info["frame_count"])

    def _send_live_frame(self, frame_index, frame, boxes, checked, row, seconds):
        """
        A frame from a live stream: its telemetry is the newest UDP row, or None while telemetry is lost.
        """
        if not self._sent_source_info:
            # a stream isn't probed before it starts (opening it can take seconds), so report its size here
            self._sent_source_info = True
            height, width = frame.shape[:2]
            self.source_info.emit(self.name, self.feed.source,
                                  {"width": width, "height": height, "fps": 0.0, "frame_count": 0})
        if self._frame_due(checked):
            self._emit_frame(frame_index, frame, boxes, checked, row or {}, seconds, 0.0, 0)

    def _frame_due(self, checked) -> bool:
        """
        Pass frames to the live view at most LIVE_FPS times a second (a checked frame always goes through
        when it's been at least half that long, so new detections show up promptly).
        """
        now = time.monotonic()
        gap = now - self._last_frame_sent
        if gap < 1 / LIVE_FPS and not (checked and gap >= 0.5 / LIVE_FPS):
            return False
        self._last_frame_sent = now
        return True

    def _emit_frame(self, frame_index, frame, boxes, checked, row, seconds, fps, total_frames):
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format_BGR888).copy()
        self.frame_ready.emit(self.name, image, {
            "frame_index": frame_index, "time": seconds, "fps": fps, "total_frames": total_frames,
            "boxes": boxes, "checked": checked, "lat": row.get("latitude"), "lon": row.get("longitude"),
            "battery": row.get("battery_percent"), "source": self.feed.source, "live": self.feed.is_live(),
        })

    def _log(self, message: str):
        self.log.emit(f"[{self.name}] {message}")

    def _load_model(self):
        config = self._config
        if self._model_factory is not None:
            return self._model_factory(config.model_path)
        try:
            import ultralytics  # noqa: F401  (only checks that it's installed)
        except ImportError:
            raise RuntimeError("The ultralytics package is not installed. Run: pip install ultralytics") from None
        from raven.backend.detection import load_model

        # each feed loads its own copy: a YOLO model isn't safe to share between threads
        return load_model(self._bus, config.model_path)

    def run(self):
        try:
            if self.feed.is_live():
                self._run_live()
            else:
                self._run_file()
        except Exception as error:  # surface every failure in the GUI instead of killing the thread silently
            self.failed.emit(self.name, str(error) or type(error).__name__)

    def _run_live(self):
        from raven.backend.stream_ingest import ingest_stream

        config, feed = self._config, self.feed
        address = parse_udp_address(feed.telemetry_path)
        self._log(f"Loading model {config.model_path} ...")
        model = self._load_model()
        if self._stop.is_set():
            self._log("Ingest cancelled before it started")
            return
        self._log(f"Live ingest started: {feed.source} with telemetry on {feed.telemetry_path}, "
                  f"confidence >= {config.min_confidence:.2f}, checking {config.analysis_fps:g} frame(s)/sec")
        try:
            stats = ingest_stream(
                feed.source, address, model, self._bus, config.min_confidence, config.analysis_fps,
                config.output_dir, self._stop,
                on_progress=lambda stats: self.progress.emit(self.name, stats),
                drone=self.name,
                on_frame=self._send_live_frame,
            )
        except OSError as error:
            raise RuntimeError(f"Could not listen for telemetry on {feed.telemetry_path}: {error}") from None
        self._log(f"Live ingest stopped: {stats['frames_read']} frames read, {stats['frames_checked']} checked, "
                  f"{stats['events_published']} alerts published")

    def _run_file(self):
        from raven.backend import file_ingest

        config, feed = self._config, self.feed
        telemetry = file_ingest.load_telemetry(feed.telemetry_path)
        self._log(f"Loaded {len(telemetry)} telemetry rows from {feed.telemetry_path}")

        info = file_ingest.probe_source(feed.source)
        self.source_info.emit(self.name, feed.source, info)
        self._log(f"Opened {feed.source} ({info['width']}x{info['height']}, {info['fps']:.1f} fps)")

        self._log(f"Loading model {config.model_path} ...")
        model = self._load_model()

        if self._stop.is_set():
            self._log("Ingest cancelled before it started")
            return

        stride = stride_for(info["fps"] or 30.0, config.analysis_fps)
        self._log(f"Ingest started: confidence >= {config.min_confidence:.2f}, "
                  f"checking {config.analysis_fps:g} frame(s)/sec (every {stride} frame(s))")
        stats = file_ingest.ingest_video(
            feed.source, telemetry, model, self._bus,
            config.min_confidence, config.analysis_fps, config.output_dir,
            stop_event=self._stop,
            on_progress=lambda stats: self.progress.emit(self.name, stats),
            drone=self.name,
            on_frame=lambda *args: self._send_frame(telemetry, info, *args),
            realtime=config.realtime,
        )

        reason = "stopped by operator" if self._stop.is_set() else "end of video"
        self._log(f"Ingest finished ({reason}): {stats['frames_read']} frames read, "
                  f"{stats['frames_checked']} checked, {stats['events_published']} alerts published")


class DiscordAlerts(QObject):
    """
    The console's switch for the Alert Notification subsystem (raven.alert_notification): while on, an AlertNotifier
    receives HumanDetected from the bus with the operator's webhook and cooldown, and its RetryQueue posts alerts
    from its own task on the bus thread, retrying failed posts until they go through.

    Every alert queued is first saved in the PendingAlertStore in the saved frames folder and removed once delivered,
    so alerts that didn't go out before the console closed are sent the next time Discord starts.
    """
    state_changed = Signal(str, str)   # status light color, detail
    log = Signal(str)

    def __init__(self, bus, parent=None):
        super().__init__(parent)
        self._bus = bus
        self._running = False
        # only used on the bus thread
        self._notifier = None
        self._retry_queue = None
        self._tasks = []
        self._store = None
        # bubus has no way to remove a handler, so one handler stays registered and forwards while Discord is on
        bus.on(HumanDetected, self._on_human_detected)

    async def _on_human_detected(self, event):
        notifier = self._notifier
        if notifier is not None:
            await notifier.on_event(event)

    def is_running(self) -> bool:
        return self._running

    @staticmethod
    def store_for(config: RavenConfig):
        """
        The PendingAlertStore in config's saved frames folder, with the alerts an older version left in its JSON
        Lines outbox there imported once.
        """
        from pathlib import Path

        from raven.alert_notification.geotagger import Geotagger
        from raven.alert_notification.pending_alert_store import (LEGACY_OUTBOX_NAME, PENDING_ALERTS_NAME,
                                                                   PendingAlertStore)

        folder = Path(config.output_dir)
        store = PendingAlertStore(folder / PENDING_ALERTS_NAME)
        store.import_outbox(folder / LEGACY_OUTBOX_NAME, Geotagger())
        return store

    def unsent(self) -> int:
        """
        Alerts queued for Discord that haven't been delivered yet (0 before Discord was first started).
        """
        return len(self._store.load_all()) if self._store is not None else 0

    def start(self, config: RavenConfig):
        if self._running:
            return
        from raven.alert_notification.alert_formatter import AlertFormatter
        from raven.alert_notification.alert_notifier import AlertNotifier
        from raven.alert_notification.duplicate_suppressor import DuplicateSuppressor
        from raven.alert_notification.geotagger import Geotagger
        from raven.alert_notification.retry_queue import RetryQueue
        from raven.alert_notification.webhook_client import DiscordWebhookClient

        try:
            client = DiscordWebhookClient(config.webhook_url)
        except Exception as error:  # a malformed URL
            message = str(error) or type(error).__name__
            self.state_changed.emit("red", message)
            self.log.emit(f"Discord alerts not started: {message}")
            return
        if self._store is not None:
            self._store.close()
        store = self.store_for(config)
        self._store = store

        def sent(alert):
            people = len(alert.detections)
            drone = alert.drone or "unnamed drone"
            when = f"video {alert.video_time:.1f} s" if alert.video_time is not None else time.strftime(
                "%H:%M:%S", time.localtime(alert.detected_at))
            self.state_changed.emit("green", "Sending alerts (cooldown per drone)")
            self.log.emit(f"Sent Discord alert for {drone}: {people} person(s) at {when}")

        def failed(alert, error):
            self.state_changed.emit("amber", f"Retrying: {error}")
            self.log.emit(f"Discord alert for {alert.drone or 'unnamed drone'} failed ({error}), retrying")

        def install():
            retry_queue = RetryQueue(store, client, AlertFormatter(), on_sent=sent, on_error=failed)
            self._retry_queue = retry_queue
            self._notifier = AlertNotifier(Geotagger(), DuplicateSuppressor(cooldown=config.alert_cooldown_s),
                                           retry_queue)
            loop = asyncio.get_running_loop()
            self._tasks = [loop.create_task(self._notifier.run()), loop.create_task(retry_queue.run())]
            # alerts from an earlier launch that never went out are sent first, without a cooldown
            return retry_queue.restore()

        restored = self._bus.call(install)
        self._running = True
        self.state_changed.emit("green", "Sending alerts (cooldown per drone)")
        self.log.emit(f"Discord alerts on (cooldown {config.alert_cooldown_s:g} s per drone)")
        if restored:
            self.log.emit(f"Sending {restored} Discord alert(s) left over from earlier")

    def stop(self, timeout=DISCORD_SHUTDOWN_TIMEOUT_S, wait=False):
        """
        Hand the events still on the bus to Discord, give queued alerts up to timeout seconds to send, then turn
        Discord off. Returns right away unless wait is True; the log says which alerts could not be sent.
        """
        if not self._running:
            return
        self._running = False

        async def shut_down():
            notifier, retry_queue, tasks = self._notifier, self._retry_queue, self._tasks
            try:
                await self._bus.event_bus.wait_until_idle(timeout)
            except (TimeoutError, asyncio.TimeoutError):
                pass
            await notifier.drain(timeout)
            await retry_queue.drain(timeout)
            unsent = retry_queue.unsent()
            for task in tasks:
                task.cancel()
            # a new run may have turned Discord back on meanwhile, with its own notifier
            if self._notifier is notifier:
                self._notifier = None
                self._retry_queue = None
                self._tasks = []
            return unsent

        def finished(future):
            try:
                unsent = future.result()
            except Exception as error:  # report it instead of losing it in the bus thread
                self.log.emit(f"Stopping Discord alerts failed: {error}")
                unsent = []
            for alert in unsent:
                # it stays in the PendingAlertStore, so a later start (or launch) sends it
                self.log.emit(f"Discord alert not sent yet, kept for later: {alert.drone or 'unnamed drone'}, "
                              f"{alert.frame_path}")
            if not self._running:
                self.state_changed.emit("gray", "Off")
                self.log.emit("Discord alerts off")

        future = self._bus.submit(shut_down())
        future.add_done_callback(finished)
        if wait:
            try:
                future.result(timeout * 3 + 2)
            except Exception:
                pass


def send_test_alert(webhook_url: str) -> str:
    """
    Post a short test message to the Discord webhook. Raises if it can't be sent.
    """
    from raven.alert_notification.webhook_client import DiscordWebhookClient

    client = DiscordWebhookClient(webhook_url)
    if not client.send_test_message():
        raise RuntimeError(client.last_error)
    return "Test alert sent"
