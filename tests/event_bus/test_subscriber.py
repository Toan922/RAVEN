"""event_bus/subscriber.py: QueuedSubscriber queues events and handles them one at a time, in order."""
import asyncio

from raven.event_bus.subscriber import QueuedSubscriber


class Recorder(QueuedSubscriber):
    def __init__(self, fail_on=()):
        super().__init__()
        self.handled, self.fail_on = [], set(fail_on)

    async def handle(self, event):
        if event in self.fail_on:
            raise ValueError("bad event")
        self.handled.append(event)


def test_events_are_handled_in_order_and_a_failure_does_not_stop_the_rest():
    async def scenario():
        recorder = Recorder(fail_on={2})
        task = asyncio.get_running_loop().create_task(recorder.run())
        for event in range(5):
            await recorder.on_event(event)
        assert await recorder.drain(1.0)
        task.cancel()
        return recorder.handled

    assert asyncio.run(scenario()) == [0, 1, 3, 4]


def test_drain_reports_a_backlog_it_could_not_clear():
    async def scenario():
        recorder = Recorder()
        await recorder.on_event("waiting")            # nothing is running the queue
        return await recorder.drain(0.05)

    assert asyncio.run(scenario()) is False
