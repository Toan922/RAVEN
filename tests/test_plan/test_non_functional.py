"""
Test plan §2.7, Non-functional Requirements: TC-30 to TC-37 (NFR-01 to NFR-10), the parts that can be automated.
The test plan numbers two cases TC-33; they're tc33a (alert latency) and tc33b (classification time) here.

Not automated: TC-35 (a person reads the alerts), TC-36 (the docs set no numeric recall/precision targets), and
TC-37 (installing a release on the ground computer; RAVEN against the unchanged simulator is TC-09).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fakes import Alerting, FakeDiscordClient, FakeYolo, RecordingBus, write_video

from raven.console import vault
from raven.console.accounts import LOCKOUT_SECONDS, MAX_FAILED_ATTEMPTS, OperatorAuthenticator, User, UserStore
from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.event_bus.events import HumanDetected
from raven.pipeline.human_detector import MODEL_PATH, DetectionModel
from raven.pipeline.pipeline import Pipeline

HIT_UAV_VIDEO = Path(__file__).resolve().parents[2] / "videos" / "hit-uav.mp4"


def feed_config(tmp_path, video, telemetry_csv, **changes):
    csv = tmp_path / "flight.csv"
    csv.write_text(telemetry_csv)
    feed = FeedConfig("Drone 1", str(video), str(csv))
    config = SessionConfig(feeds=[feed], session=SearchSession(name="S", created=1.0), output_dir=str(tmp_path / "out"))
    for name, value in changes.items():
        setattr(config, name, value)
    return config, feed


# ---------------------------------------------------------------- NFR-01 access control

def test_tc30_no_session_data_is_shown_before_sign_in(app, tmp_path, monkeypatch):
    import PySide6.QtWidgets

    from raven.console import accounts
    from raven.gui import app as entry
    from raven.gui import main_window, sign_in

    opened = []

    class Cancelled:                                      # the operator closes the sign-in screen
        user = None

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return PySide6.QtWidgets.QDialog.Rejected

    monkeypatch.setattr(sys, "argv", ["raven"])
    monkeypatch.setattr(PySide6.QtWidgets, "QApplication", lambda argv: app)
    monkeypatch.setattr(vault, "enable", lambda key=None: None)
    monkeypatch.setattr(accounts, "UserStore", lambda: UserStore(tmp_path / "accounts.dat"))
    monkeypatch.setattr(sign_in, "SignInDialog", Cancelled)
    monkeypatch.setattr(main_window, "MainWindow", lambda *a, **k: opened.append(k))
    name = app.applicationName()
    try:
        with pytest.raises(SystemExit) as exit_:
            entry.main()
    finally:
        app.setApplicationName(name)
    assert exit_.value.code == 0 and opened == []        # the console (alerts, map, feeds) never opened


def test_tc30_each_role_sees_only_what_it_may(window, dialogs):
    from raven.gui.main_window import PAGE_NAMES

    def sign_in(role):
        window.user = User(username=role, name=role.title(), role=role)
        window.apply_role()

    manage = PAGE_NAMES.index("Manage")
    sign_in("admin")
    assert window.header.is_page_visible(manage) and window.video_bar.start_button.isEnabled()
    sign_in("operator")
    assert window.header.is_page_visible(manage) and window.video_bar.start_button.isEnabled()

    sign_in("reviewer")                                   # reviewers can't open Manage, but can review footage
    assert not window.header.is_page_visible(manage) and window.feed_tab.review_allowed()

    sign_in("viewer")                                     # viewers can't start feeds or review footage
    dialogs.clear()
    window.start_ingest()
    assert not window._ingests and "can't start the feeds" in dialogs[-1]
    assert window.feed_tab.review_tab_button.isHidden()


def test_tc31_five_wrong_passwords_lock_the_account_until_the_lock_expires(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "accounts.dat")
    store.create("ada", "Ada", "operator", "correct-horse-1")
    authenticator = OperatorAuthenticator(store)
    assert MAX_FAILED_ATTEMPTS == 5
    for _ in range(5):
        assert not authenticator.authenticate("ada", "wrong-horse-1")
    assert "locked" in authenticator.last_error                          # locked on the 5th failure
    assert not authenticator.authenticate("ada", "correct-horse-1")      # the right password is refused too
    assert "Try again" in authenticator.last_error

    later = time.time() + LOCKOUT_SECONDS + 1
    monkeypatch.setattr(time, "time", lambda: later)
    assert authenticator.authenticate("ada", "correct-horse-1")          # until the lock expires


# ---------------------------------------------------------------- NFR-02 data protection

def test_tc32_saved_data_is_encrypted_and_alerts_go_over_https(tmp_path):
    from cryptography.fernet import Fernet

    from raven.alert_notification.webhook_client import DiscordWebhookClient
    from raven.detection_log.logger import DetectionLogger
    from raven.detection_log.repository import DetectionRepository

    vault.enable(Fernet.generate_key())
    store = UserStore(tmp_path / "accounts.dat")
    store.create("ada", "Ada Lovelace", "admin", "correct-horse-1")
    config, feed = feed_config(tmp_path, write_video(tmp_path / "f.avi", 20),
                               "t,latitude,longitude\n0,32.123456,-96.654321\n")
    bus = RecordingBus()
    Pipeline(config, feed, bus, model=DetectionModel(yolo=FakeYolo())).run()
    repository = DetectionRepository(tmp_path / "out" / "detections.db")
    logger = DetectionLogger(repository)
    for event in bus.events:
        logger.handle(event)
    alerting = Alerting(tmp_path / "out", client=FakeDiscordClient(failures=10**6))   # Discord is down
    alerting.publish(bus.of(HumanDetected)[0])
    alerting.settle(1)                                                    # so the alert waits on disk
    alerting.close()
    repository.close()

    frames = list((tmp_path / "out").rglob("*.jpg"))
    assert frames and all(path.read_bytes().startswith(vault.TOKEN_PREFIX) for path in frames)
    for path, secrets in ((tmp_path / "out" / "detections.db", [b"32.123456", b"-96.654321", b".jpg"]),
                          (tmp_path / "out" / "pending_alerts.db", [b"32.123456", b"-96.654321", b".jpg"]),
                          (tmp_path / "accounts.dat", [b"ada", b"Lovelace", b"correct-horse-1"])):
        raw = path.read_bytes()
        assert not any(secret in raw for secret in secrets), path.name
    vault.enable(Fernet.generate_key())                                   # without RAVEN's key nothing opens
    with pytest.raises(vault.VaultError):
        vault.read_bytes(frames[0])

    client = DiscordWebhookClient("http://discord.com/api/webhooks/123456789012345678/" + "a" * 68)
    assert client.webhook.url.startswith("https://discord.com/api/webhooks/")   # posted over HTTPS only


# ---------------------------------------------------------------- NFR-03 to NFR-05 performance

def test_tc33a_every_alert_is_posted_within_5_s_of_its_frame_being_classified(tmp_path):
    # 20 qualifying detections, each a different person: the drone flies north 30 m a second over a person in
    # the middle of every frame, so no alert is a duplicate (FR-12); cooldown 0 so none is held back
    rows = "".join(f"{t},{32.98 + 30 * t / 111_320},-96.75,85,0,50\n" for t in range(21))
    config, feed = feed_config(tmp_path, write_video(tmp_path / "f.avi", 200, size=(640, 512)),
                               "t,latitude,longitude,altitude_agl_m,heading_deg,camera_depression_deg\n" + rows)
    alerting = Alerting(tmp_path, cooldown=0)
    try:
        model = DetectionModel(yolo=FakeYolo(people=[([310, 246, 330, 266], 0.9)]))
        stats = Pipeline(config, feed, alerting.bus, model=model).run()   # publishes on the real bus
        assert alerting.settle(30)
        assert stats["events_published"] == 20 and len(alerting.client.posted) == 20
        latencies = [posted - alert.detected_at for posted, alert in zip(alerting.client.posted_at, alerting.sent)]
        assert max(latencies) <= 5.0, f"slowest alert took {max(latencies):.2f} s"   # NFR-03
    finally:
        alerting.close()


class TimedModel(DetectionModel):
    """The trained model, timing every prediction."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.times = []

    def predict(self, image):
        started = time.perf_counter()
        try:
            return super().predict(image)
        finally:
            self.times.append(time.perf_counter() - started)


@pytest.mark.skipif(not HIT_UAV_VIDEO.is_file(), reason="needs the 110 s test video videos/hit-uav.mp4 (not in git)")
@pytest.mark.parametrize("rate", [1.0, 2.0])
def test_tc33b_90_percent_of_frames_are_classified_within_500_ms(tmp_path, rate):
    config, feed = feed_config(tmp_path, HIT_UAV_VIDEO, "t,latitude,longitude\n0,32.98,-96.75\n", analysis_fps=rate)
    model = TimedModel(MODEL_PATH, min_confidence=config.min_confidence)
    stats = Pipeline(config, feed, RecordingBus(), model=model).run()
    assert stats["frames_checked"] == pytest.approx(110 * rate, abs=2)
    p90_ms = float(np.percentile(model.times, 90)) * 1000
    assert p90_ms <= 500, f"p90 classification time {p90_ms:.0f} ms"     # NFR-04


def keeps_pace(window, config, feed, model):
    """Run at real speed, showing every progress report in the console; returns the worst lag and p90 seen."""
    worst = {"lag_s": 0.0, "inference_p90_ms": 0.0}

    def progress(stats):
        worst["lag_s"] = max(worst["lag_s"], stats["lag_s"])
        worst["inference_p90_ms"] = max(worst["inference_p90_ms"], stats["inference_p90_ms"])
        window._on_progress("Drone 1", stats)
        assert "Falling behind" not in window.warning_text("Drone 1"), stats

    Pipeline(config, feed, RecordingBus(), model=model, on_progress=progress).run()
    return worst


@pytest.mark.parametrize("rate", [1.0, 2.0])
def test_tc34_a_slow_model_still_keeps_pace_with_a_real_speed_feed(window, tmp_path, rate):
    from raven.gui.main_window import LAG_LIMIT_S, P90_LIMIT_MS

    # 6 s of video at its real speed, and a model that takes 300 ms a frame
    config, feed = feed_config(tmp_path, write_video(tmp_path / "f.avi", 60), "t,latitude,longitude\n0,1,2\n",
                               analysis_fps=rate, realtime=True)
    started = time.monotonic()
    worst = keeps_pace(window, config, feed, DetectionModel(yolo=FakeYolo(delay_s=0.3)))
    assert time.monotonic() - started < 6 + LAG_LIMIT_S                  # finished close to the video's own length
    assert worst["lag_s"] < LAG_LIMIT_S and worst["inference_p90_ms"] < P90_LIMIT_MS   # NFR-05


@pytest.mark.skipif(not (HIT_UAV_VIDEO.is_file() and os.environ.get("RAVEN_LONG_TESTS")),
                    reason="the full 110 s test video at real speed takes about 4 minutes: set RAVEN_LONG_TESTS=1")
@pytest.mark.parametrize("rate", [1.0, 2.0])
def test_tc34_the_trained_model_keeps_pace_with_the_full_test_video(window, tmp_path, rate):
    from raven.gui.main_window import LAG_LIMIT_S

    config, feed = feed_config(tmp_path, HIT_UAV_VIDEO, "t,latitude,longitude\n0,1,2\n", analysis_fps=rate,
                               realtime=True)
    worst = keeps_pace(window, config, feed, DetectionModel(MODEL_PATH, min_confidence=config.min_confidence))
    assert worst["lag_s"] < LAG_LIMIT_S


# ---------------------------------------------------------------- not automated

def test_tc36_recall_and_precision():
    pytest.skip("TC-36: the evaluation success criteria give no numeric recall/precision targets to test against; "
                "the model's metrics on the held-out split are in runs/detect/")
