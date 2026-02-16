import time
import functools
from agentmeter.types import Event
from agentmeter.identify import get_current_identity
from agentmeter.transport import BatchTransport

_originals = {}
_transport: BatchTransport | None = None


def patch_openai(transport: BatchTransport) -> None:
    global _transport
    _transport = transport

    try:
        import openai  # noqa: F401
    except ImportError:
        return

    from openai.resources.chat.completions import Completions, AsyncCompletions
    if "chat_create" not in _originals:
        _originals["chat_create"] = Completions.create
    if "chat_async_create" not in _originals:
        _originals["chat_async_create"] = AsyncCompletions.create

    Completions.create = _wrap_sync(_originals["chat_create"], "openai", _extract_chat_usage)
    AsyncCompletions.create = _wrap_async(_originals["chat_async_create"], "openai", _extract_chat_usage)


def unpatch_openai() -> None:
    if not _originals:
        return

    from openai.resources.chat.completions import Completions, AsyncCompletions
    Completions.create = _originals["chat_create"]
    AsyncCompletions.create = _originals["chat_async_create"]
    _originals.clear()


def _wrap_sync(original, provider, usage_extractor):
    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        start = time.monotonic()
        response = original(self, *args, **kwargs)
        elapsed_ms = int((time.monotonic() - start) * 1000)

        is_stream = kwargs.get("stream", False)
        if is_stream:
            return _wrap_stream(response, provider, start)

        _emit_event(response, provider, elapsed_ms, usage_extractor)
        return response
    return wrapper


def _wrap_async(original, provider, usage_extractor):
    @functools.wraps(original)
    async def wrapper(self, *args, **kwargs):
        start = time.monotonic()
        response = await original(self, *args, **kwargs)
        elapsed_ms = int((time.monotonic() - start) * 1000)

        is_stream = kwargs.get("stream", False)
        if is_stream:
            return _wrap_async_stream(response, provider, start)

        _emit_event(response, provider, elapsed_ms, usage_extractor)
        return response
    return wrapper


def _wrap_stream(stream, provider, start):
    identity = get_current_identity()
    last_chunk = None

    for chunk in stream:
        last_chunk = chunk
        yield chunk

    total_ms = int((time.monotonic() - start) * 1000)

    usage = getattr(last_chunk, "usage", None) if last_chunk else None
    if usage and _transport:
        event = Event(
            provider=provider,
            model=getattr(last_chunk, "model", "unknown"),
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            user_id_tag=identity.user_id if identity else None,
            session_id_tag=identity.session_id if identity else None,
            metadata=identity.metadata if identity else {},
            latency_ms=total_ms,
        )
        _transport.enqueue(event)


async def _wrap_async_stream(stream, provider, start):
    identity = get_current_identity()
    last_chunk = None

    async for chunk in stream:
        last_chunk = chunk
        yield chunk

    total_ms = int((time.monotonic() - start) * 1000)

    usage = getattr(last_chunk, "usage", None) if last_chunk else None
    if usage and _transport:
        event = Event(
            provider=provider,
            model=getattr(last_chunk, "model", "unknown"),
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            user_id_tag=identity.user_id if identity else None,
            session_id_tag=identity.session_id if identity else None,
            metadata=identity.metadata if identity else {},
            latency_ms=total_ms,
        )
        _transport.enqueue(event)


def _extract_chat_usage(response):
    usage = getattr(response, "usage", None)
    if not usage:
        return None
    return {
        "model": getattr(response, "model", "unknown"),
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
    }


def _emit_event(response, provider, elapsed_ms, usage_extractor):
    if _transport is None:
        return

    extracted = usage_extractor(response)
    if not extracted:
        return

    identity = get_current_identity()
    event = Event(
        provider=provider,
        model=extracted["model"],
        input_tokens=extracted["input_tokens"],
        output_tokens=extracted["output_tokens"],
        user_id_tag=identity.user_id if identity else None,
        session_id_tag=identity.session_id if identity else None,
        metadata=identity.metadata if identity else {},
        latency_ms=elapsed_ms,
    )
    _transport.enqueue(event)
