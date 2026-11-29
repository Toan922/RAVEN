"""
Subscribers on the Detection Event Bus (detailed design Figure 7).

- EventSubscriber: anything registered with bus.on(EventClass, subscriber.on_event)
- QueuedSubscriber: puts every event on its own queue and handles them one at a time in run(), so a slow
  subscriber (Discord, the database) never holds up the bus or the pipeline (architecture §4.1, NFR-05).
  AlertNotifier and DetectionLogger are QueuedSubscribers.
"""

import asyncio
import inspect
from abc import ABC, abstractmethod


class EventSubscriber(ABC):
    @abstractmethod
    def on_event(self, event):
        """Called by the bus for each event of a class the subscriber registered for."""


class QueuedSubscriber(EventSubscriber):
    def __init__(self):
        self.queue = asyncio.Queue()

    async def on_event(self, event):
        self.queue.put_nowait(event)

    async def run(self):
        """
        Handle queued events one at a time, in order, until cancelled. A handler error is reported and the
        next event is handled, so one bad event can't stop the subscriber.
        """
        while True:
            event = await self.queue.get()
            try:
                result = self.handle(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as error:
                print(f"{type(self).__name__} failed on {type(event).__name__}: {type(error).__name__}: {error}",
                      flush=True)
            finally:
                self.queue.task_done()

    async def drain(self, timeout_sec: float) -> bool:
        """Wait up to timeout_sec for every queued event to be handled. Returns True if the queue emptied."""
        try:
            await asyncio.wait_for(self.queue.join(), timeout_sec)
            return True
        except (TimeoutError, asyncio.TimeoutError):
            return False

    @abstractmethod
    def handle(self, event):
        """Handle one event; may be a coroutine function."""
