"""alert_notification/alert_notifier.py: HumanDetected -> Alert -> duplicate check -> RetryQueue (Figure 12)."""
import asyncio

from raven.alert_notification.alert import LocationStatus
from raven.alert_notification.alert_notifier import AlertNotifier
from raven.alert_notification.duplicate_suppressor import DuplicateSuppressor
from raven.alert_notification.geotagger import Geotagger

TELEMETRY = {"latitude": 32.0, "longitude": -96.0, "altitude_agl_m": 85.0, "heading_deg": 0.0,
             "camera_depression_deg": 50.0}


class RecordingQueue:
    def __init__(self, failures=0):
        self.alerts, self.failures = [], failures

    def enqueue(self, alert):
        if self.failures:
            self.failures -= 1
            raise OSError("disk full")
        self.alerts.append(alert)


def notifier(queue):
    return AlertNotifier(Geotagger(), DuplicateSuppressor(), queue)


def test_alert_is_built_from_the_event_and_geotagged(make_event):
    queue = RecordingQueue()
    event = make_event(telemetry=TELEMETRY, frame_width=640, frame_height=512, drone="Drone 1", session_id="s1",
                       boxes=[{"box_xyxy": [310, 246, 330, 266], "confidence": 0.8},
                              {"box_xyxy": [0, 0, 10, 10], "confidence": 0.95}])
    notifier(queue).handle(event)
    [alert] = queue.alerts
    assert (alert.alert_id, alert.session_id, alert.drone, alert.frame_path) == (
        str(event.event_id), "s1", "Drone 1", "x.jpg")
    assert alert.confidence == 0.95
    assert [l.status for l in alert.locations] == [LocationStatus.ESTIMATED, LocationStatus.ESTIMATED]


def test_only_alerts_that_pass_the_duplicate_check_are_queued(make_event):
    queue = RecordingQueue()
    subscriber = notifier(queue)
    for t in range(25):                       # the same scene, no telemetry: one alert per window at most
        subscriber.handle(make_event(timestamp=float(t)))
    assert [a.detected_at for a in queue.alerts] == [0.0]


def test_failed_save_does_not_mark_people_as_alerted(make_event):
    # if queueing raises (the store write failed), the person stays new so the next frame retries (NFR-09)
    queue = RecordingQueue(failures=1)
    subscriber = notifier(queue)
    event = dict(telemetry=TELEMETRY, frame_width=640, frame_height=512,
                 boxes=[{"box_xyxy": [310, 246, 330, 266], "confidence": 0.9}])
    try:
        subscriber.handle(make_event(timestamp=0.0, **event))
    except OSError:
        pass
    subscriber.handle(make_event(timestamp=1.0, **event))
    subscriber.handle(make_event(timestamp=2.0, **event))
    assert [a.detected_at for a in queue.alerts] == [1.0]


def test_events_are_queued_and_handled_in_order_off_the_bus(make_event):
    async def scenario():
        queue = RecordingQueue()
        subscriber = notifier(queue)
        task = asyncio.get_running_loop().create_task(subscriber.run())
        await subscriber.on_event(make_event(timestamp=0.0))
        assert queue.alerts == []                         # on_event only queues it
        assert await subscriber.drain(1.0)
        task.cancel()
        return queue.alerts

    assert len(asyncio.run(scenario())) == 1
