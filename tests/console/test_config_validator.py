"""console/config_validator.py: Validate Search Configuration (FR-02, Figure 10)."""
from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.console.config_validator import ConfigValidator


class FakeClient:
    sent = 0

    def __init__(self, webhook_url, works=True):
        if not webhook_url.startswith("https://"):
            raise ValueError("not a webhook URL")
        self.works = webhook_url.endswith("ok")
        self.last_error = "" if self.works else "404 Unknown Webhook"

    def send_test_message(self):
        FakeClient.sent += 1
        return self.works


def valid_config(tmp_path, **changes):
    video, csv, weights = tmp_path / "v.avi", tmp_path / "t.csv", tmp_path / "best.pt"
    for path in (video, csv, weights):
        path.write_text("x")
    config = SessionConfig(feeds=[FeedConfig(name="D1", source=str(video), telemetry_path=str(csv))],
                           session=SearchSession(name="Cedar"), model_path=str(weights))
    for name, value in changes.items():
        setattr(config, name, value)
    return config


def test_an_unnamed_session_and_bad_connection_details_are_rejected(tmp_path):
    config = valid_config(tmp_path)
    config.session.name = ""
    config.feeds[0].telemetry_path = str(tmp_path / "missing.csv")
    errors = ConfigValidator(FakeClient).validate(config, check_videos=False).errors
    assert any("Name the search session" in e for e in errors) and any("telemetry file not found" in e for e in errors)


def test_a_video_that_does_not_decode_is_rejected(tmp_path):
    errors = ConfigValidator(FakeClient).validate(valid_config(tmp_path)).errors   # v.avi holds text, not video
    assert any("D1:" in e and "v.avi" in e for e in errors)


def test_the_discord_test_message_must_reach_the_channel(tmp_path):
    validator = ConfigValidator(FakeClient)
    ok = valid_config(tmp_path, discord_enabled=True, webhook_url="https://discord.test/ok")
    FakeClient.sent = 0
    assert validator.validate(ok, check_videos=False).is_valid and FakeClient.sent == 1
    unreachable = valid_config(tmp_path, discord_enabled=True, webhook_url="https://discord.test/gone")
    assert validator.validate(unreachable, check_videos=False).errors == [
        "Discord channel unreachable: 404 Unknown Webhook"]
    malformed = valid_config(tmp_path, discord_enabled=True, webhook_url="nonsense")
    assert "isn't valid" in validator.validate(malformed, check_videos=False).errors[0]
    FakeClient.sent = 0
    assert validator.validate(ok, send_test_message=False, check_videos=False).is_valid and FakeClient.sent == 0
