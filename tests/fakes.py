"""
Stand-ins shared by the tests: a recording bus, a YOLO-shaped model, tiny video files, a Discord client, the Alert
Notification subsystem wired up on a real bus, and a simulated ground station.
"""
import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


class RecordingBus:
    def __init__(self):
        self.events = []

    def dispatch(self, event):
        self.events.append(event)

    def of(self, cls):
        return [event for event in self.events if isinstance(event, cls)]


class FakeYolo:
    """
    Called like ultralytics.YOLO: finds the given (xyxy, confidence) people above conf in every frame, and raises on
    the calls whose 0-based number is in fail_on. people may instead be a function of the call number, for people
    who move or leave; delay_s makes every call take that long, like a slow model.
    """
    def __init__(self, people=(([1.0, 1.0, 5.0, 9.0], 0.8),), fail_on=(), delay_s=0.0):
        self.people, self.fail_on, self.delay_s, self.calls = people, set(fail_on), delay_s, 0

    def __call__(self, image, conf=0.0, verbose=False):
        call = self.calls
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        if call in self.fail_on:
            raise ValueError("bad frame")
        people = self.people(call) if callable(self.people) else self.people
        kept = [(box, score) for box, score in people if score >= conf]
        boxes = SimpleNamespace(xyxy=[box for box, _ in kept], conf=[score for _, score in kept])
        return [SimpleNamespace(boxes=boxes)]


def write_video(path, frames, fps=10, size=(32, 24)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()
    return path


# ---------------------------------------------------------------- Discord

class FakeDiscordClient:
    """Stands in for DiscordWebhookClient: records each posted message and when, failing the first `failures` posts."""
    def __init__(self, failures=0):
        self.failures, self.posted, self.posted_at = failures, [], []
        self.last_error = ""

    def post(self, message):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("network unreachable")
        self.posted.append(message)
        self.posted_at.append(time.time())

    def send_test_message(self):
        return True


class Alerting:
    """
    The Alert Notification subsystem wired as the console wires it, on a real BackgroundBus: AlertNotifier ->
    DuplicateSuppressor -> RetryQueue -> FakeDiscordClient, with a PendingAlertStore in folder.
    """
    def __init__(self, folder, client=None, cooldown=2.0, retry_seconds=0.05):
        import asyncio

        from raven.alert_notification import retry_queue
        from raven.alert_notification.alert_formatter import AlertFormatter
        from raven.alert_notification.alert_notifier import AlertNotifier
        from raven.alert_notification.duplicate_suppressor import DuplicateSuppressor
        from raven.alert_notification.geotagger import Geotagger
        from raven.alert_notification.pending_alert_store import PendingAlertStore
        from raven.event_bus.bus import BackgroundBus
        from raven.event_bus.events import HumanDetected

        retry_queue.RETRY_SECONDS = retry_seconds
        self.client = client or FakeDiscordClient()
        self.bus = BackgroundBus(name=f"alerting_{id(self)}")
        self.store = PendingAlertStore(Path(folder) / "pending_alerts.db")
        self.sent = []

        def install():
            queue = retry_queue.RetryQueue(self.store, self.client, AlertFormatter(), on_sent=self.sent.append)
            notifier = AlertNotifier(Geotagger(), DuplicateSuppressor(cooldown=cooldown), queue)
            loop = asyncio.get_running_loop()
            return queue, notifier, [loop.create_task(notifier.run()), loop.create_task(queue.run())]

        self.queue, self.notifier, self._tasks = self.bus.call(install)
        self.bus.on(HumanDetected, self.notifier.on_event)

    def publish(self, event):
        self.bus.dispatch(event)

    def restore(self):
        """What the console does when Discord starts: queue the alerts an earlier launch left unsent."""
        return self.bus.call(self.queue.restore)

    def settle(self, timeout=10.0):
        """Wait until every event was handled and every queued alert delivered (or timeout)."""
        self.bus.submit(self.bus.event_bus.wait_until_idle(timeout)).result(timeout + 2)
        self.bus.submit(self.notifier.drain(timeout)).result(timeout + 2)
        return self.bus.submit(self.queue.drain(timeout)).result(timeout + 2)

    def close(self):
        async def stop():
            for task in self._tasks:
                task.cancel()
        self.bus.submit(stop()).result(5)
        self.bus.close()
        self.store.close()


# ---------------------------------------------------------------- a simulated ground station

def free_udp_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def can_stream():
    """ffmpeg with the H.264 encoder the simulated ground station uses."""
    if not shutil.which("ffmpeg"):
        return False
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx264" in encoders


class GroundStation:
    """
    The project's simulated ground station (raven.sim.ground_station, unchanged) streaming `video` on its own
    ports, plus a telemetry sender that can be paused like a lost telemetry link.
    """
    TELEMETRY = {"latitude": 32.98, "longitude": -96.75, "altitude_agl_m": 85.0, "heading_deg": 90.0,
                 "camera_depression_deg": 50.0}

    def __init__(self, video, monkeypatch):
        from raven.sim import ground_station

        self.sim = ground_station
        self.video_port, self.telemetry_port = free_udp_port(), free_udp_port()
        monkeypatch.setattr(ground_station, "VIDEO_PATH", Path(video))
        monkeypatch.setattr(ground_station, "VIDEO_URL", f"udp://127.0.0.1:{self.video_port}")
        self.process = None
        self.telemetry_paused = threading.Event()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._send_telemetry, daemon=True)

    @property
    def video_url(self):
        return f"udp://127.0.0.1:{self.video_port}"

    @property
    def telemetry_url(self):
        return f"udp://127.0.0.1:{self.telemetry_port}"

    def start_video(self):
        self.process = self.sim.start_video_stream()

    def stop_video(self):
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
            self.process = None

    def start_telemetry(self):
        self._thread.start()

    def _send_telemetry(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        while not self._closed.is_set():
            if not self.telemetry_paused.is_set():
                sock.sendto(json.dumps(self.TELEMETRY).encode(), ("127.0.0.1", self.telemetry_port))
            time.sleep(0.1)    # 10 Hz, like the simulator
        sock.close()

    def close(self):
        self._closed.set()
        self.stop_video()


class LiveRun:
    """A Pipeline running on its own thread, recording every analysed frame (frame, boxes) and the final stats."""
    def __init__(self, pipeline):
        self.pipeline, self.checked, self.stats, self.error = pipeline, [], None, None
        pipeline.on_frame = self._frame
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.started = time.time()
        self._thread.start()

    def _frame(self, frame, boxes, checked, seconds):
        if checked:
            self.checked.append((frame, boxes))

    def _run(self):
        try:
            self.stats = self.pipeline.run()
        except Exception as error:   # reported to the test
            self.error = error

    def stop(self, timeout=30):
        self.pipeline.stop()
        self._thread.join(timeout)
        if self.error is not None:
            raise self.error
        return self.stats


def wait_for(condition, timeout, step=0.1):
    """Poll condition() until it's true; returns whether it became true within timeout seconds."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(step)
    return condition()
