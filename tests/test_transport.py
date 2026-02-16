"""Tests for agentmeter.transport -- Batched HTTP transport."""

import time
import json

import responses

from agentmeter.types import Event
from agentmeter.transport import BatchTransport


def _make_event(**overrides) -> Event:
    defaults = dict(
        provider="openai",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=50,
    )
    defaults.update(overrides)
    return Event(**defaults)


class TestEnqueue:
    def test_enqueue_adds_event_to_queue(self):
        transport = BatchTransport(
            api_key="am_test_123",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,  # long so no auto-flush
            max_batch_size=100,
        )
        try:
            transport.enqueue(_make_event())
            assert transport._queue.qsize() == 1
        finally:
            transport.shutdown()

    def test_enqueue_never_blocks_caller(self):
        transport = BatchTransport(
            api_key="am_test_123",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        try:
            start = time.monotonic()
            transport.enqueue(_make_event())
            elapsed = time.monotonic() - start
            assert elapsed < 0.01  # should be nearly instant
        finally:
            transport.shutdown()


class TestFlush:
    @responses.activate
    def test_flush_sends_batch_post(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 3, "rejected": 0},
            status=202,
        )

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        try:
            for _ in range(3):
                transport.enqueue(_make_event())

            transport.flush()

            assert len(responses.calls) == 1
            req = responses.calls[0].request
            assert req.url == "https://api.agentmeter.com/v1/events"
            assert req.headers["Authorization"] == "Bearer am_test_key"
            body = json.loads(req.body)
            assert len(body) == 3
            # Queue should be empty after flush
            assert transport._queue.qsize() == 0
        finally:
            transport.shutdown()

    @responses.activate
    def test_flush_empty_queue_is_noop(self):
        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        try:
            transport.flush()
            assert len(responses.calls) == 0
        finally:
            transport.shutdown()


class TestAutoFlush:
    @responses.activate
    def test_auto_flush_at_interval(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 1},
            status=202,
        )

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=0.1,
            max_batch_size=100,
        )
        try:
            transport.enqueue(_make_event())
            time.sleep(0.3)  # wait for auto-flush
            assert len(responses.calls) >= 1
        finally:
            transport.shutdown()

    @responses.activate
    def test_auto_flush_at_max_batch_size(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 5},
            status=202,
        )

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,  # long interval
            max_batch_size=5,
        )
        try:
            for _ in range(5):
                transport.enqueue(_make_event())
            time.sleep(0.2)  # small wait for the batch trigger
            assert len(responses.calls) >= 1
            body = json.loads(responses.calls[0].request.body)
            assert len(body) == 5
        finally:
            transport.shutdown()


class TestRetry:
    @responses.activate
    def test_retry_on_5xx(self):
        responses.add(responses.POST, "https://api.agentmeter.com/v1/events", status=500)
        responses.add(responses.POST, "https://api.agentmeter.com/v1/events", status=500)
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 1},
            status=202,
        )

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        try:
            transport.enqueue(_make_event())
            transport.flush()
            assert len(responses.calls) == 3
            assert transport._queue.qsize() == 0
        finally:
            transport.shutdown()

    @responses.activate
    def test_drop_events_after_3_retries(self):
        for _ in range(3):
            responses.add(responses.POST, "https://api.agentmeter.com/v1/events", status=500)

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        try:
            transport.enqueue(_make_event())
            transport.flush()
            assert len(responses.calls) == 3
            assert transport._queue.qsize() == 0  # events dropped, not re-queued
        finally:
            transport.shutdown()

    @responses.activate
    def test_no_retry_on_4xx(self):
        responses.add(responses.POST, "https://api.agentmeter.com/v1/events", status=400)

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        try:
            transport.enqueue(_make_event())
            transport.flush()
            assert len(responses.calls) == 1  # no retry for client error
        finally:
            transport.shutdown()


class TestShutdown:
    @responses.activate
    def test_shutdown_flushes_remaining_events(self):
        responses.add(
            responses.POST,
            "https://api.agentmeter.com/v1/events",
            json={"accepted": 2},
            status=202,
        )

        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
        )
        transport.enqueue(_make_event())
        transport.enqueue(_make_event())
        transport.shutdown()

        # Should have flushed the 2 events
        assert len(responses.calls) >= 1
        total_events = sum(
            len(json.loads(c.request.body)) for c in responses.calls
        )
        assert total_events == 2


class TestDebugMode:
    def test_debug_mode_prints_instead_of_sending(self, capsys):
        transport = BatchTransport(
            api_key="am_test_key",
            endpoint="https://api.agentmeter.com",
            flush_interval=60,
            max_batch_size=100,
            debug=True,
        )
        try:
            transport.enqueue(_make_event(model="gpt-4o"))
            transport.flush()
            captured = capsys.readouterr()
            assert "[agentmeter]" in captured.out
            assert "gpt-4o" in captured.out
        finally:
            transport.shutdown()
