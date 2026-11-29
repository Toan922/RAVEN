"""
SessionManager (detailed design Figures 5 and 10): Configure Search Session (FR-01 to FR-03). Validates and saves a
session's configuration, starts and stops one pipeline per drone feed, and remembers a running session so it can be
resumed after RAVEN restarts.

Qt-free: the console passes pipeline_factory(config, feed), which returns the object running that feed's Pipeline
(anything with start() and stop(); the console's IngestWorker thread).
"""

import time

from raven.console.config import SessionState


class SessionManager:
    def __init__(self, store, validator, pipeline_factory):
        """store: a ConfigStore. validator: a ConfigValidator."""
        self.store = store
        self.validator = validator
        self.pipeline_factory = pipeline_factory
        self.state = SessionState.CONFIGURED
        self.active_session = None
        # drone name -> the running pipeline for that feed
        self.pipelines: dict = {}

    def create_session(self, config, send_test_message=True, check_videos=True):
        """
        Validate config (FR-02) and, if it's valid, save it (FR-03) so the session is ready for footage.
        Nothing is saved when it isn't. Returns the ValidationResult.
        """
        result = self.validator.validate(config, send_test_message=send_test_message, check_videos=check_videos)
        if not result.is_valid:
            self.state = SessionState.CONFIGURED
            return result
        if not config.session.created:
            config.session.created = time.time()
        self.store.save(config)
        self.active_session = config.session
        self.state = SessionState.READY
        return result

    def resume_session(self):
        """The name of the session that was still running when RAVEN last closed, or None (FR-03)."""
        return self.store.active_session() or None

    def start_ingestion(self, config) -> dict:
        """Start one pipeline per enabled feed and mark the session running. Returns {drone: pipeline}."""
        if self.pipelines:
            return self.pipelines
        self.store.mark_active(config.session.name)
        self.pipelines = {feed.name: self.pipeline_factory(config, feed) for feed in config.enabled_feeds()}
        self.state = SessionState.INGESTING
        for pipeline in self.pipelines.values():
            pipeline.start()
        return self.pipelines

    def stop_ingestion(self):
        """Ask every feed to stop (the operator pressed Stop); the session is no longer resumable."""
        self.end_session()
        for pipeline in self.pipelines.values():
            pipeline.stop()

    def pipeline_finished(self, name):
        """A feed's pipeline ended. Returns it (None if unknown); once none are left the session is stopped."""
        pipeline = self.pipelines.pop(name, None)
        if not self.pipelines:
            self.state = SessionState.STOPPED
        return pipeline

    def end_session(self) -> bool:
        """The session isn't running any more. Returns False if it wasn't marked running."""
        self.state = SessionState.STOPPED if not self.pipelines else self.state
        return self.store.clear_active()

    def is_ingesting(self) -> bool:
        return bool(self.pipelines)
