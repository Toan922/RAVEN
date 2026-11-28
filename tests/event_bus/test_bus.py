"""event_bus/bus.py: publishing from worker threads, and subscribe() for queued subscribers."""
import threading

from raven.event_bus.bus import BackgroundBus
from raven.event_bus.events import PipelineStatus
from raven.event_bus.subscriber import QueuedSubscriber


class Collector(QueuedSubscriber):
    def __init__(self):
        super().__init__()
        self.statuses = []

    def handle(self, event):
        self.statuses.append(event.status)


def test_a_worker_thread_publishes_and_a_queued_subscriber_receives_in_order():
    bus = BackgroundBus(name="test_bus")
    collector = Collector()
    bus.subscribe(collector, PipelineStatus)

    def worker():
        for status in ("feed_missing", "feed_resumed"):
            bus.dispatch(PipelineStatus(source="video_ingestion", status=status, message=""))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    bus.close()                                        # handles what's still queued, then stops the subscriber
    assert collector.statuses == ["feed_missing", "feed_resumed"]
    assert bus._subscribers == []
