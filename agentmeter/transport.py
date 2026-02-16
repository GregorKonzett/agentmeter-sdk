import threading
import queue
import time
import logging

import requests

from agentmeter.types import Event

logger = logging.getLogger("agentmeter")


class BatchTransport:
    def __init__(
        self,
        api_key: str,
        endpoint: str,
        flush_interval: float = 5.0,
        max_batch_size: int = 100,
        debug: bool = False,
    ):
        self._api_key = api_key
        self._endpoint = endpoint.rstrip("/")
        self._flush_interval = flush_interval
        self._max_batch_size = max_batch_size
        self._debug = debug
        self._queue: queue.Queue[Event] = queue.Queue()
        self._shutdown_event = threading.Event()
        self._flush_trigger = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="agentmeter-transport"
        )
        self._thread.start()

    def enqueue(self, event: Event) -> None:
        """Non-blocking. Never raises."""
        try:
            self._queue.put_nowait(event)
            if self._queue.qsize() >= self._max_batch_size:
                self._flush_trigger.set()
        except Exception:
            logger.warning("agentmeter: failed to enqueue event, dropping")

    def flush(self) -> None:
        self._send_batch(self._drain_queue())

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self._flush_trigger.set()
        self._thread.join(timeout=5.0)
        self.flush()

    def _run(self) -> None:
        while not self._shutdown_event.is_set():
            # Wait for either the flush interval or a trigger
            triggered = self._flush_trigger.wait(timeout=self._flush_interval)
            if triggered:
                self._flush_trigger.clear()
            batch = self._drain_queue()
            if batch:
                self._send_batch(batch)

    def _drain_queue(self) -> list[Event]:
        batch = []
        while len(batch) < self._max_batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _send_batch(self, batch: list[Event]) -> None:
        if not batch:
            return

        if self._debug:
            for e in batch:
                print(f"[agentmeter] {e}")
            return

        payload = [e.to_dict() for e in batch]

        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{self._endpoint}/v1/events",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "agentmeter-python/0.1.0",
                    },
                    timeout=10,
                )
                if resp.status_code < 500:
                    if resp.status_code >= 400:
                        logger.warning(
                            f"agentmeter: server returned {resp.status_code}: {resp.text}"
                        )
                    return
            except requests.RequestException as e:
                logger.warning(f"agentmeter: request failed (attempt {attempt + 1}/3): {e}")

            if attempt < 2:
                time.sleep(2**attempt)

        logger.warning(f"agentmeter: dropped {len(batch)} events after 3 retries")
