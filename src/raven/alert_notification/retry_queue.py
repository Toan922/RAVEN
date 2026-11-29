"""
RetryQueue (detailed design Figure 8): posts queued alerts to Discord in order, retrying each until it goes through
(FR-11.1, FR-11.2, NFR-09). Every alert is saved in the PendingAlertStore before it's queued and removed once
delivered, so restore() can send what an earlier launch left behind.
"""

import asyncio

# FR-11.2: seconds to wait before trying a failed alert again
RETRY_SECONDS = 3


class RetryQueue:
    def __init__(self, store, client, formatter, on_sent=None, on_error=None):
        """
        on_sent(alert) and on_error(alert, error) are optional callbacks (the console's status light uses them).
        """
        self.store = store
        self.client = client
        self.formatter = formatter
        self.on_sent = on_sent
        self.on_error = on_error
        self.queue = asyncio.Queue()
        # the alert being posted or waiting to be retried, which is no longer in the queue
        self.sending = None
        self._queued: set[str] = set()

    def enqueue(self, alert):
        """Save the alert, then queue it. If saving raises, nothing is queued and the error reaches the caller."""
        self.store.save(alert)
        self._put(alert)

    def restore(self) -> int:
        """Queue the alerts saved but not delivered yet (from an earlier launch). Returns how many."""
        restored = 0
        for alert in self.store.load_all():
            if alert.alert_id not in self._queued:
                self._put(alert)
                restored += 1
        return restored

    def _put(self, alert):
        self._queued.add(alert.alert_id)
        self.queue.put_nowait(alert)

    async def run(self):
        """
        Post alerts one at a time until cancelled. Each post runs in a worker thread so an upload never freezes
        the event loop (NFR-03, NFR-05). One that keeps failing holds up those behind it, in order.
        """
        while True:
            alert = await self.queue.get()
            self.sending = alert
            try:
                while True:
                    try:
                        message = self.formatter.format(alert)
                        await asyncio.to_thread(self.client.post, message)
                        break
                    except Exception as error:
                        alert.attempts += 1
                        print(f"Failed to send alert: {error}. Retrying in {RETRY_SECONDS} seconds...", flush=True)
                        if self.on_error is not None:
                            self.on_error(alert, error)
                        await asyncio.sleep(RETRY_SECONDS)
                self.store.remove(alert.alert_id)
                self._queued.discard(alert.alert_id)
                self.sending = None
                if self.on_sent is not None:
                    self.on_sent(alert)
            finally:
                self.queue.task_done()

    async def drain(self, timeout_sec: float) -> bool:
        """Wait up to timeout_sec for every queued alert to be delivered. Returns True if they all were."""
        try:
            await asyncio.wait_for(self.queue.join(), timeout_sec)
            return True
        except (TimeoutError, asyncio.TimeoutError):
            return False

    def unsent(self) -> list:
        """The alerts not delivered yet: the one being retried, then the queue. They stay in the store."""
        waiting = list(self.queue._queue)   # asyncio.Queue has no public peek
        return ([self.sending] if self.sending is not None else []) + waiting
