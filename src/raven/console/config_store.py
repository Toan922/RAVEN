"""
ConfigStore (detailed design Figure 5): Persist Search Configuration (FR-03). Saves the session's configuration so
a session can be resumed after RAVEN restarts, and remembers which session was running.

Kept in the console's settings store (QSettings, or anything with value / setValue / remove / sync), see
docs/conflict.md. The webhook URL is a secret and is never saved: it always comes from the environment (.env).
"""

import json

from raven.console.config import SearchSession, SessionConfig


class ConfigStore:
    def __init__(self, settings):
        self.settings = settings

    # ------------------------------------------------------------------ the configuration

    def save(self, config: SessionConfig, include_session=True):
        """Save the settings (without the webhook) and, unless include_session is False, the search session."""
        self.settings.setValue("config", json.dumps(config.to_dict()))
        self.settings.sync()
        if include_session:
            self.save_session(config.session)

    def load(self) -> SessionConfig | None:
        """The saved settings with the saved search session, or None if nothing (readable) was saved."""
        raw = self.settings.value("config")
        try:
            config = SessionConfig.from_dict(json.loads(raw)) if raw else None
        except (ValueError, TypeError):
            config = None
        if config is not None:
            config.session = self.load_session() or config.session
        return config

    def saved_settings(self) -> dict | None:
        """The settings as saved (to_dict form), to tell whether the console has unsaved changes."""
        raw = self.settings.value("config")
        try:
            return json.loads(raw) if raw else None
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------ the search session

    def save_session(self, session: SearchSession) -> bool:
        """Save the session's name, area and creation time. Returns False if they were already saved."""
        raw = json.dumps({"name": session.name, "area": session.area, "created": session.created})
        if raw == self.settings.value("session", ""):
            return False
        self.settings.setValue("session", raw)
        self.settings.sync()
        return True

    def load_session(self) -> SearchSession | None:
        raw = self.settings.value("session", "")
        try:
            return SearchSession.from_dict(json.loads(raw)) if raw else None
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------ the running session

    def mark_active(self, name: str):
        """The session is running: offer to resume it if the console closes before it stops."""
        self.settings.setValue("active_session", name)
        self.settings.sync()

    def active_session(self) -> str:
        return self.settings.value("active_session", "") or ""

    def clear_active(self) -> bool:
        """The session stopped. Returns False if none was active."""
        if not self.active_session():
            return False
        self.settings.remove("active_session")
        self.settings.sync()
        return True
