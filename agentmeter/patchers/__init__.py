from agentmeter.transport import BatchTransport

_patched = False


def patch_all(transport: BatchTransport) -> None:
    global _patched
    from agentmeter.patchers.openai import patch_openai
    from agentmeter.patchers.anthropic import patch_anthropic

    patch_openai(transport)
    patch_anthropic(transport)
    _patched = True


def unpatch_all() -> None:
    global _patched
    from agentmeter.patchers.openai import unpatch_openai
    from agentmeter.patchers.anthropic import unpatch_anthropic

    unpatch_openai()
    unpatch_anthropic()
    _patched = False
