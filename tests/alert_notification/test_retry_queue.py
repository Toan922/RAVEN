"""alert_notification/retry_queue.py: post in order, retry until delivered, restore after a restart (FR-11, NFR-09)."""
import asyncio

import pytest

from raven.alert_notification import retry_queue as rq
from raven.alert_notification.alert import Alert
from raven.alert_notification.geotagger import Geotagger
from raven.alert_notification.pending_alert_store import PendingAlertStore
from raven.alert_notification.retry_queue import RetryQueue


class FlakyClient:
    def __init__(self, failures=0):
        self.failures, self.posted = failures, []

    def post(self, message):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("Discord unreachable")
        self.posted.append(message)


class EchoFormatter:
    def format(self, alert):
        return alert.alert_id


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(rq, "RETRY_SECONDS", 0.01)


def alerts(make_event, count):
    return [Alert.from_event(make_event(timestamp=float(i)), Geotagger()) for i in range(count)]


def test_failed_posts_are_retried_until_delivered_in_order(tmp_path, make_event):
    async def scenario():
        store = PendingAlertStore(tmp_path / "pending.db")
        client, errors, sent = FlakyClient(failures=2), [], []
        queue = RetryQueue(store, client, EchoFormatter(), on_sent=sent.append,
                           on_error=lambda alert, error: errors.append(alert.alert_id))
        first, second = alerts(make_event, 2)
        queue.enqueue(first)
        queue.enqueue(second)
        assert [a.alert_id for a in store.load_all()] == [first.alert_id, second.alert_id]   # saved before posting
        task = asyncio.get_running_loop().create_task(queue.run())
        assert await queue.drain(2.0)
        task.cancel()
        assert client.posted == [first.alert_id, second.alert_id]
        assert errors == [first.alert_id, first.alert_id] and first.attempts == 2
        assert store.load_all() == [] and [a.alert_id for a in sent] == client.posted

    asyncio.run(scenario())


def test_unsent_alerts_survive_a_restart(tmp_path, make_event):
    async def first_launch():
        queue = RetryQueue(PendingAlertStore(tmp_path / "pending.db"), FlakyClient(failures=10**6), EchoFormatter())
        for alert in alerts(make_event, 2):
            queue.enqueue(alert)
        task = asyncio.get_running_loop().create_task(queue.run())
        assert not await queue.drain(0.05)                  # Discord is down
        assert len(queue.unsent()) == 2                     # the one being retried and the one waiting
        task.cancel()

    async def second_launch():
        client = FlakyClient()
        queue = RetryQueue(PendingAlertStore(tmp_path / "pending.db"), client, EchoFormatter())
        assert queue.restore() == 2 and queue.restore() == 0          # never queued twice
        task = asyncio.get_running_loop().create_task(queue.run())
        assert await queue.drain(2.0)
        task.cancel()
        return client.posted

    asyncio.run(first_launch())
    assert len(asyncio.run(second_launch())) == 2
