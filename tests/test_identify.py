"""Tests for agentmeter.identify -- Context manager for user attribution."""

import asyncio
import threading

from agentmeter.identify import identify, get_current_identity, Identity


class TestIdentifyContextManager:
    def test_sets_identity_within_context(self):
        with identify(user_id="u_1"):
            identity_obj = get_current_identity()
            assert identity_obj is not None
            assert identity_obj.user_id == "u_1"

    def test_clears_identity_after_context(self):
        with identify(user_id="u_1"):
            pass
        assert get_current_identity() is None

    def test_sets_session_id_and_metadata(self):
        with identify(user_id="u_1", session_id="s_7", metadata={"role": "admin"}):
            identity_obj = get_current_identity()
            assert identity_obj.session_id == "s_7"
            assert identity_obj.metadata == {"role": "admin"}

    def test_no_context_returns_none(self):
        assert get_current_identity() is None


class TestIdentifyDecorator:
    def test_sets_identity_for_function_scope(self):
        captured = {}

        @identify(user_id="u_2")
        def my_func():
            captured["identity"] = get_current_identity()

        my_func()
        assert captured["identity"].user_id == "u_2"

    def test_clears_identity_after_function(self):
        @identify(user_id="u_2")
        def my_func():
            pass

        my_func()
        assert get_current_identity() is None

    def test_decorator_preserves_return_value(self):
        @identify(user_id="u_3")
        def my_func():
            return 42

        assert my_func() == 42


class TestIdentifyNesting:
    def test_nested_uses_innermost(self):
        with identify(user_id="u_outer"):
            with identify(user_id="u_inner"):
                assert get_current_identity().user_id == "u_inner"
            assert get_current_identity().user_id == "u_outer"

    def test_deeply_nested(self):
        with identify(user_id="a"):
            with identify(user_id="b"):
                with identify(user_id="c"):
                    assert get_current_identity().user_id == "c"
                assert get_current_identity().user_id == "b"
            assert get_current_identity().user_id == "a"


class TestIdentifyThreadSafety:
    def test_threads_see_own_identity(self):
        results = {}
        barrier = threading.Barrier(2)

        def worker(name):
            with identify(user_id=name):
                barrier.wait(timeout=2)
                results[name] = get_current_identity().user_id

        t1 = threading.Thread(target=worker, args=("a",))
        t2 = threading.Thread(target=worker, args=("b",))
        t1.start()
        t2.start()
        t1.join(timeout=3)
        t2.join(timeout=3)

        assert results["a"] == "a"
        assert results["b"] == "b"


class TestIdentifyAsync:
    async def test_async_decorator(self):
        captured = {}

        @identify(user_id="async_u")
        async def my_async_func():
            captured["identity"] = get_current_identity()

        await my_async_func()
        assert captured["identity"].user_id == "async_u"

    async def test_async_context_manager(self):
        # identify as context manager works in async code too
        with identify(user_id="async_cm"):
            assert get_current_identity().user_id == "async_cm"

    async def test_concurrent_coroutines_isolated(self):
        results = {}

        async def worker(name):
            with identify(user_id=name):
                await asyncio.sleep(0.01)
                results[name] = get_current_identity().user_id

        await asyncio.gather(worker("x"), worker("y"), worker("z"))
        assert results["x"] == "x"
        assert results["y"] == "y"
        assert results["z"] == "z"
