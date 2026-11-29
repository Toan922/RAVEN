"""
ConfigValidator (detailed design Figures 5 and 10): Validate Search Configuration (FR-02). Checks a SessionConfig
before a session can start: the session's name, the feed and telemetry connection details (and that recorded videos
decode, FR-04.2), the confidence threshold, the frame analysis rate, and that the Discord channel takes a test
message.
"""

from dataclasses import dataclass, field


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)


class ConfigValidator:
    MIN_THRESHOLD = 0.0
    MAX_THRESHOLD = 1.0
    MIN_RATE_FPS = 1.0
    MAX_RATE_FPS = 2.0

    def __init__(self, discord_client=None):
        """discord_client(webhook_url) returns a DiscordWebhookClient (None: the real one)."""
        if discord_client is None:
            from raven.alert_notification.webhook_client import DiscordWebhookClient
            discord_client = DiscordWebhookClient
        self.discord_client = discord_client

    def validate(self, config, send_test_message=True, check_videos=True) -> ValidationResult:
        """
        Every problem with config. The Discord test message is only sent once everything else is valid.
        The console sends its test message from the Settings tab instead (send_test_message=False), and checks
        that recorded videos decode only when Start is pressed (check_videos).
        """
        errors = (self.check_session(config) + self.check_connection(config, check_videos)
                  + self.check_threshold(config) + self.check_frame_rate(config))
        if not errors and send_test_message and config.discord_enabled:
            errors += self.check_discord(config)
        return ValidationResult(is_valid=not errors, errors=errors)

    def check_session(self, config) -> list[str]:
        if not config.session.name.strip():
            return ["Name the search session (Manage > Search Sessions)."]
        return []

    def check_connection(self, config, check_videos=True) -> list[str]:
        """The feeds' video and telemetry details, the model and Discord settings (SessionConfig.problems)."""
        errors = config.problems()
        if check_videos and not errors:
            from raven.pipeline.video_ingestion import check_decodes, is_stream

            for feed in config.enabled_feeds():
                if is_stream(feed.source):
                    continue   # a stream is checked as it runs (feed_unsupported)
                try:
                    check_decodes(feed.source)
                except RuntimeError as error:
                    errors.append(f"{feed.name}: {error}")
        return errors

    def check_threshold(self, config) -> list[str]:
        if not self.MIN_THRESHOLD <= config.min_confidence <= self.MAX_THRESHOLD:
            return [f"Confidence threshold must be between {self.MIN_THRESHOLD:g} and {self.MAX_THRESHOLD:g}."]
        return []

    def check_frame_rate(self, config) -> list[str]:
        if not self.MIN_RATE_FPS <= config.analysis_fps <= self.MAX_RATE_FPS:
            return [f"Analysis rate must be between {self.MIN_RATE_FPS:g} and {self.MAX_RATE_FPS:g} "
                    "frames per second."]
        return []

    def check_discord(self, config) -> list[str]:
        """Send the test message (Configure Search Session step 7); an unreachable channel stops the session."""
        try:
            client = self.discord_client(config.webhook_url)
        except Exception as error:   # a malformed webhook URL
            return [f"Discord webhook isn't valid: {error}"]
        if not client.send_test_message():
            return [f"Discord channel unreachable: {client.last_error}"]
        return []
