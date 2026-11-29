"""console/config_store.py: Persist Search Configuration (FR-03)."""
from raven.console.config import FeedConfig, SearchSession, SessionConfig
from raven.console.config_store import ConfigStore


class MemorySettings:
    """The part of QSettings ConfigStore uses."""
    def __init__(self):
        self.values = {}

    def value(self, key, default=None):
        return self.values.get(key, default)

    def setValue(self, key, value):
        self.values[key] = value

    def remove(self, key):
        self.values.pop(key, None)

    def sync(self):
        pass


def test_configuration_and_session_survive_a_restart_without_the_webhook():
    settings = MemorySettings()
    config = SessionConfig(feeds=[FeedConfig(name="D1", source="v.mp4")], analysis_fps=2.0,
                           session=SearchSession(name="Cedar", area="B2", created=5.0), webhook_url="https://secret")
    ConfigStore(settings).save(config)

    loaded = ConfigStore(settings).load()
    assert (loaded.analysis_fps, loaded.feeds[0].source, loaded.min_confidence) == (2.0, "v.mp4", 0.5)
    assert (loaded.session.name, loaded.session.area, loaded.session.created) == ("Cedar", "B2", 5.0)
    assert loaded.webhook_url == "" and "secret" not in str(settings.values)
    assert ConfigStore(MemorySettings()).load() is None


def test_session_saves_only_when_changed_and_the_running_session_is_remembered():
    store = ConfigStore(MemorySettings())
    assert store.save_session(SearchSession(name="Cedar")) and not store.save_session(SearchSession(name="Cedar"))
    assert store.load_session().name == "Cedar"
    store.mark_active("Cedar")
    assert store.active_session() == "Cedar"
    assert store.clear_active() and not store.clear_active() and store.active_session() == ""
