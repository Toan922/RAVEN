"""
AlertNotifier (detailed design Figures 8 and 12): the Alert Notification subscriber on the Detection Event Bus
(architecture §2.2). For each HumanDetected it builds an Alert, geotagging every person (FR-08, FR-09), drops it if
it's a duplicate (FR-12), and otherwise hands it to the RetryQueue, which posts it to Discord (FR-11).
It has its own queue and task, so alerts never wait on the pipeline or other subscribers (NFR-03, NFR-05).
"""

from raven.alert_notification.alert import Alert
from raven.event_bus.subscriber import QueuedSubscriber


class AlertNotifier(QueuedSubscriber):
    def __init__(self, geotagger, suppressor, retry_queue):
        super().__init__()
        self.geotagger = geotagger
        self.suppressor = suppressor
        self.retry_queue = retry_queue

    def handle(self, event):
        alert = Alert.from_event(event, self.geotagger)
        if self.suppressor.is_duplicate(alert):
            return
        # recorded only once it's queued: if saving it failed, its people stay new and the next frame retries (NFR-09)
        self.retry_queue.enqueue(alert)
        self.suppressor.record(alert)
