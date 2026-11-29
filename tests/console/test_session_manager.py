"""console/session_manager.py: Configure Search Session and running the feeds (FR-01 to FR-03, Figure 10)."""
from test_config_store import MemorySettings

from raven.console.config import FeedConfig, SearchSession, SessionConfig, SessionState
from raven.console.config_store import ConfigStore
from raven.console.config_validator import ValidationResult
from raven.console.session_manager import SessionManager


class Validator:
    def __init__(self, errors=()):
        self.errors = list(errors)

    def validate(self, config, send_test_message=True, check_videos=True):
        return ValidationResult(not self.errors, self.errors)


class FakePipeline:
    def __init__(self, config, feed):
        self.feed, self.started, self.stopped = feed, False, False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


def config():
    return SessionConfig(feeds=[FeedConfig(name="A"), FeedConfig(name="B"), FeedConfig(name="C", enabled=False)],
                         session=SearchSession(name="Cedar"))


def test_an_invalid_configuration_is_not_saved():
    settings = MemorySettings()
    manager = SessionManager(ConfigStore(settings), Validator(["Confidence threshold must be between 0 and 1."]),
                             FakePipeline)
    result = manager.create_session(config())
    assert not result.is_valid and manager.state == SessionState.CONFIGURED and settings.values == {}


def test_a_valid_session_is_saved_run_and_stopped():
    settings = MemorySettings()
    manager = SessionManager(ConfigStore(settings), Validator(), FakePipeline)
    session_config = config()
    assert manager.create_session(session_config).is_valid
    assert manager.state == SessionState.READY and session_config.session.created > 0
    assert ConfigStore(settings).load().session.name == "Cedar"

    pipelines = manager.start_ingestion(session_config)
    assert sorted(pipelines) == ["A", "B"] and all(p.started for p in pipelines.values())   # enabled feeds only
    assert manager.state == SessionState.INGESTING and manager.resume_session() == "Cedar"   # resumable (FR-03)

    manager.stop_ingestion()
    assert all(p.stopped for p in pipelines.values()) and manager.resume_session() is None
    manager.pipeline_finished("A")
    assert manager.is_ingesting()
    manager.pipeline_finished("B")
    assert manager.state == SessionState.STOPPED and not manager.is_ingesting()
