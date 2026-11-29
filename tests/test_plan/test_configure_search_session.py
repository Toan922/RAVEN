"""
Test plan §2.2, Configure Search Session: TC-01 to TC-08 (FR-01, FR-02, FR-03, FR-05).
Run against the real operator console window (headless), ConfigValidator, SessionManager and ConfigStore; only
Discord is a stand-in.
"""
import pytest
from fakes import FakeDiscordClient, write_video

from raven.console.config import FeedConfig, SessionConfig, SessionState
from raven.console.config_validator import ConfigValidator

WEBHOOK = "https://discord.com/api/webhooks/12345678901234567/" + "a" * 68


class CountingClient(FakeDiscordClient):
    """A webhook client that counts test messages; works unless the URL ends in "gone"."""
    tests_sent = 0

    def __init__(self, webhook_url):
        super().__init__()
        self.works = not webhook_url.endswith("gone")
        self.last_error = "" if self.works else "404 Not Found (error code: 10015): Unknown Webhook"

    def send_test_message(self):
        CountingClient.tests_sent += 1
        return self.works


def flight(tmp_path, name="flight"):
    video = write_video(tmp_path / f"{name}.avi", 20)
    telemetry = tmp_path / f"{name}.csv"
    telemetry.write_text("t,latitude,longitude\n0,32.98,-96.75\n")
    return str(video), str(telemetry)


def configure(window, tmp_path, *feeds):
    """Fill the Settings tab like an operator: session name, feeds, a webhook whose test alert went through."""
    tab = window.settings_tab
    config = tab.config()
    config.feeds = list(feeds) or [FeedConfig("Drone 1", *flight(tmp_path))]
    config.session.name, config.session.area = "Cedar Ridge", "Grid B2"
    config.discord_enabled, config.webhook_url = True, WEBHOOK
    tab.set_config(config)
    tab.webhook_edit.setText(WEBHOOK)
    tab._set_verified(WEBHOOK)            # the Settings tab's "Send test alert" succeeded
    window._apply_config(tab.config())
    return tab.config()


def state(window):
    window._update_session_state()
    return window.header.state_label.text()


def test_tc01_valid_session_is_tested_saved_and_ready(window, tmp_path):
    config = configure(window, tmp_path)
    assert state(window) == "Ready for footage"

    window.session_manager.validator = ConfigValidator(CountingClient)
    CountingClient.tests_sent = 0
    result = window.session_manager.create_session(config)            # validate, send the test message, save
    assert result.is_valid and result.errors == []
    assert CountingClient.tests_sent == 1                             # the test message reached the channel
    assert window.session_manager.state == SessionState.READY
    saved = window.config_store.load()
    assert (saved.session.name, saved.feeds[0].source, saved.min_confidence) == (
        "Cedar Ridge", config.feeds[0].source, 0.5)


def test_tc02_a_video_source_that_cannot_be_opened_is_rejected(window, tmp_path, dialogs):
    video, telemetry = flight(tmp_path)
    configure(window, tmp_path, FeedConfig("Drone 1", str(tmp_path / "missing.mp4"), telemetry))
    assert state(window) == "Not ready"
    assert any("video file not found" in p for p in window.start_blockers(window.settings_tab.config()))

    unreadable = tmp_path / "notes.mp4"
    unreadable.write_text("this is not a video")
    configure(window, tmp_path, FeedConfig("Drone 1", str(unreadable), telemetry))
    window.start_ingest()
    assert not window._ingests                                        # nothing started
    assert "can't open notes.mp4" in dialogs[-1]
    assert state(window) != "Running"


def test_tc03_live_telemetry_needs_a_stream_link(window, tmp_path):
    video, _ = flight(tmp_path)
    configure(window, tmp_path, FeedConfig("Drone 1", video, "udp://127.0.0.1:5001"))
    assert state(window) == "Not ready"
    assert any("live UDP telemetry needs a stream link" in p for p in window.start_blockers(window.settings_tab.config()))


def test_tc04_the_same_port_cannot_be_used_twice(window, tmp_path):
    configure(window, tmp_path,
              FeedConfig("Drone 1", "udp://127.0.0.1:5000", "udp://127.0.0.1:5001"),
              FeedConfig("Drone 2", "udp://127.0.0.1:5002", "udp://127.0.0.1:5001"))
    assert state(window) == "Not ready"
    problems = window.start_blockers(window.settings_tab.config())
    assert any("5001" in p and "Drone 1" in p and "Drone 2" in p for p in problems)


def valid(tmp_path, **changes):
    config = SessionConfig(feeds=[FeedConfig("Drone 1", *flight(tmp_path))])
    config.session.name = "Cedar Ridge"
    for name, value in changes.items():
        setattr(config, name, value)
    return config


@pytest.mark.parametrize("threshold, accepted", [(-0.01, False), (0.0, True), (1.0, True), (1.01, False)])
def test_tc05_confidence_threshold_boundaries(tmp_path, threshold, accepted):
    result = ConfigValidator(CountingClient).validate(valid(tmp_path, min_confidence=threshold), check_videos=False)
    assert result.is_valid is accepted
    if not accepted:   # the operator is told the valid range
        assert result.errors == ["Confidence threshold must be between 0 and 1."]


@pytest.mark.parametrize("rate, accepted", [(0.9, False), (1.0, True), (2.0, True), (2.1, False)])
def test_tc06_frame_analysis_rate(tmp_path, rate, accepted):
    result = ConfigValidator(CountingClient).validate(valid(tmp_path, analysis_fps=rate), check_videos=False)
    assert result.is_valid is accepted
    if not accepted:
        assert result.errors == ["Analysis rate must be between 1 and 2 frames per second."]


def test_tc07_an_unreachable_discord_channel_stops_the_session(window, tmp_path):
    config = configure(window, tmp_path)
    config.webhook_url = WEBHOOK + "gone"                             # deleted webhook
    window.session_manager.validator = ConfigValidator(CountingClient)
    result = window.session_manager.create_session(config, check_videos=False)
    assert not result.is_valid
    assert result.errors == ["Discord channel unreachable: 404 Not Found (error code: 10015): Unknown Webhook"]
    assert window.session_manager.state == SessionState.CONFIGURED
    # the console: a webhook without a successful test alert keeps Start blocked
    window.settings_tab.webhook_edit.setText(WEBHOOK + "gone")
    assert state(window) == "Not ready"
    assert any("test alert" in p for p in window.start_blockers(window.settings_tab.config()))


def test_tc08_configuration_persists_after_an_unexpected_close(window, tmp_path, dialogs):
    config = configure(window, tmp_path)
    config.analysis_fps = 2.0
    window.settings_tab.set_config(config)
    window._begin_session(window.settings_tab.config())               # what Start does once the checks pass
    # the console is killed: nothing ends the session

    from raven.gui.main_window import MainWindow

    relaunched = MainWindow()
    try:
        relaunched._offer_resume()
        assert "Resume search session Cedar Ridge?" in dialogs[-1]
        restored = relaunched.settings_tab.config()
        assert (restored.session.name, restored.session.area) == ("Cedar Ridge", "Grid B2")
        assert (restored.feeds[0].source, restored.feeds[0].telemetry_path) == (
            config.feeds[0].source, config.feeds[0].telemetry_path)
        assert (restored.analysis_fps, restored.min_confidence) == (2.0, 0.5)
    finally:
        relaunched._closing = True
        relaunched.bus.close()
