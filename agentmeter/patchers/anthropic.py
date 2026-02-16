import time
import functools
from agentmeter.types import Event
from agentmeter.identify import get_current_identity
from agentmeter.transport import BatchTransport

_originals = {}
_transport: BatchTransport | None = None


def patch_anthropic(transport: BatchTransport) -> None:
    global _transport
    _transport = transport

    try:
        from anthropic.resources.messages import Messages, AsyncMessages
    except ImportError:
        return

    if "create" not in _originals:
        _originals["create"] = Messages.create
    if "async_create" not in _originals:
        _originals["async_create"] = AsyncMessages.create

    @functools.wraps(_originals["create"])
    def patched_create(self, *args, **kwargs):
        stream = kwargs.get("stream", False)

        if stream:
            start = time.monotonic()
            response = _originals["create"](self, *args, **kwargs)
            return _wrap_anthropic_stream(response, start)

        start = time.monotonic()
        response = _originals["create"](self, *args, **kwargs)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        _capture_event(response, elapsed_ms)
        return response

    @functools.wraps(_originals["async_create"])
    async def patched_async_create(self, *args, **kwargs):
        stream = kwargs.get("stream", False)

        if stream:
            start = time.monotonic()
            response = await _originals["async_create"](self, *args, **kwargs)
            return _wrap_anthropic_async_stream(response, start)

        start = time.monotonic()
        response = await _originals["async_create"](self, *args, **kwargs)
        elapsed_ms = int((time.monotonic() - start) * 1000)
        _capture_event(response, elapsed_ms)
        return response

    Messages.create = patched_create
    AsyncMessages.create = patched_async_create


def unpatch_anthropic() -> None:
    if not _originals:
        return

    from anthropic.resources.messages import Messages, AsyncMessages
    Messages.create = _originals["create"]
    AsyncMessages.create = _originals["async_create"]
    _originals.clear()


def _wrap_anthropic_stream(stream, start):
    identity = get_current_identity()
    model = "unknown"
    input_tokens = 0
    output_tokens = 0

    for event in stream:
        if hasattr(event, "type"):
            if event.type == "message_start" and hasattr(event, "message"):
                model = getattr(event.message, "model", model)
                usage = getattr(event.message, "usage", None)
                if usage:
                    input_tokens = getattr(usage, "input_tokens", 0) or 0
            elif event.type == "message_delta":
                usage = getattr(event, "usage", None)
                if usage:
                    output_tokens = getattr(usage, "output_tokens", 0) or 0
        yield event

    total_ms = int((time.monotonic() - start) * 1000)
    if _transport and (input_tokens or output_tokens):
        _transport.enqueue(Event(
            provider="anthropic",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            user_id_tag=identity.user_id if identity else None,
            session_id_tag=identity.session_id if identity else None,
            metadata=identity.metadata if identity else {},
            latency_ms=total_ms,
        ))


async def _wrap_anthropic_async_stream(stream, start):
    identity = get_current_identity()
    model = "unknown"
    input_tokens = 0
    output_tokens = 0

    async for event in stream:
        if hasattr(event, "type"):
            if event.type == "message_start" and hasattr(event, "message"):
                model = getattr(event.message, "model", model)
                usage = getattr(event.message, "usage", None)
                if usage:
                    input_tokens = getattr(usage, "input_tokens", 0) or 0
            elif event.type == "message_delta":
                usage = getattr(event, "usage", None)
                if usage:
                    output_tokens = getattr(usage, "output_tokens", 0) or 0
        yield event

    total_ms = int((time.monotonic() - start) * 1000)
    if _transport and (input_tokens or output_tokens):
        _transport.enqueue(Event(
            provider="anthropic",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            user_id_tag=identity.user_id if identity else None,
            session_id_tag=identity.session_id if identity else None,
            metadata=identity.metadata if identity else {},
            latency_ms=total_ms,
        ))


def _capture_event(response, elapsed_ms: int) -> None:
    if _transport is None:
        return

    usage = getattr(response, "usage", None)
    if usage is None:
        return

    identity = get_current_identity()
    _transport.enqueue(Event(
        provider="anthropic",
        model=getattr(response, "model", "unknown"),
        input_tokens=getattr(usage, "input_tokens", 0),
        output_tokens=getattr(usage, "output_tokens", 0),
        user_id_tag=identity.user_id if identity else None,
        session_id_tag=identity.session_id if identity else None,
        metadata=identity.metadata if identity else {},
        latency_ms=elapsed_ms,
    ))
