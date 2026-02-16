import asyncio
import contextvars
import functools
from dataclasses import dataclass
from typing import Optional

_current_identity: contextvars.ContextVar[Optional["Identity"]] = (
    contextvars.ContextVar("agentmeter_identity", default=None)
)


@dataclass
class Identity:
    user_id: str
    session_id: str | None = None
    metadata: dict | None = None


class identify:
    """
    Works as both context manager and decorator.

    Context manager:
        with agentmeter.identify(user_id="u_1"):
            ...

    Decorator:
        @agentmeter.identify(user_id="u_1")
        def my_func():
            ...
    """

    def __init__(
        self,
        user_id: str,
        session_id: str | None = None,
        metadata: dict | None = None,
    ):
        self._identity = Identity(
            user_id=user_id,
            session_id=session_id,
            metadata=metadata or {},
        )
        self._token: contextvars.Token | None = None

    def __enter__(self):
        self._token = _current_identity.set(self._identity)
        return self

    def __exit__(self, *args):
        if self._token is not None:
            _current_identity.reset(self._token)

    def __call__(self, func):
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                with self:
                    return await func(*args, **kwargs)
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                with self:
                    return func(*args, **kwargs)
            return sync_wrapper


def get_current_identity() -> Identity | None:
    return _current_identity.get()
