"""
Test script for AgentMeter SDK — tests all call patterns for OpenAI and Anthropic.

Covers: sync, async, sync streaming, async streaming for both providers.

Prerequisites:
  - OPENAI_API_KEY env var set
  - ANTHROPIC_API_KEY env var set
  - AGENTMETER_API_KEY env var set (from dashboard Settings > API Keys)
  - Backend running at http://localhost:8000

Usage:
  cd sdk
  pip install -e .
  python examples/test_live.py
"""

import asyncio
import os
import sys

# --- Check env vars ---
agentmeter_key = os.environ.get("AGENTMETER_API_KEY")
openai_key = os.environ.get("OPENAI_API_KEY")
anthropic_key = os.environ.get("ANTHROPIC_API_KEY")

missing = []
if not agentmeter_key:
    missing.append("AGENTMETER_API_KEY")
if not openai_key:
    missing.append("OPENAI_API_KEY")
if not anthropic_key:
    missing.append("ANTHROPIC_API_KEY")

if missing:
    print(f"Missing environment variables: {', '.join(missing)}")
    sys.exit(1)

# --- Initialize AgentMeter BEFORE creating LLM clients ---
import agentmeter

agentmeter.init(
    api_key=agentmeter_key,
    endpoint="http://localhost:8000",
)
print("[agentmeter] SDK initialized\n")

# --- Create LLM clients ---
from openai import OpenAI, AsyncOpenAI
from anthropic import Anthropic, AsyncAnthropic

openai_client = OpenAI(api_key=openai_key)
async_openai_client = AsyncOpenAI(api_key=openai_key)
anthropic_client = Anthropic(api_key=anthropic_key)
async_anthropic_client = AsyncAnthropic(api_key=anthropic_key)

PROMPT = "What is 2 + 2? Answer in one sentence."
test_num = 0


def header(title):
    global test_num
    test_num += 1
    print(f"\n{'=' * 60}")
    print(f"  Test {test_num}: {title}")
    print(f"{'=' * 60}")

user_id = "test-user-long"

# ----------------------------------------------------------------
# 1. OpenAI — Sync
# ----------------------------------------------------------------
header("OpenAI gpt-4o — sync")
with agentmeter.identify(user_id=user_id, session_id="test-session"):
    resp = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=50,
    )
print(f"Response: {resp.choices[0].message.content}")
print(f"Tokens:   {resp.usage.prompt_tokens} in / {resp.usage.completion_tokens} out")

# ----------------------------------------------------------------
# 2. OpenAI — Sync Streaming
# ----------------------------------------------------------------
header("OpenAI gpt-4o — sync streaming")
with agentmeter.identify(user_id=user_id, session_id="test-session"):
    stream = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=50,
        stream=True,
        stream_options={"include_usage": True},
    )
    print("Response: ", end="")
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print()

# ----------------------------------------------------------------
# 3. OpenAI — Async
# ----------------------------------------------------------------
header("OpenAI gpt-4o — async")


async def test_openai_async():
    with agentmeter.identify(user_id=user_id, session_id="test-session"):
        resp = await async_openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=50,
        )
    print(f"Response: {resp.choices[0].message.content}")
    print(f"Tokens:   {resp.usage.prompt_tokens} in / {resp.usage.completion_tokens} out")


asyncio.run(test_openai_async())

# ----------------------------------------------------------------
# 4. OpenAI — Async Streaming
# ----------------------------------------------------------------
header("OpenAI gpt-4o — async streaming")


async def test_openai_async_stream():
    with agentmeter.identify(user_id=user_id, session_id="test-session"):
        stream = await async_openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=50,
            stream=True,
            stream_options={"include_usage": True},
        )
        print("Response: ", end="")
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print()


asyncio.run(test_openai_async_stream())

# ----------------------------------------------------------------
# 5. Anthropic — Sync
# ----------------------------------------------------------------
header("Anthropic claude-sonnet-4-5-20250929 — sync")
with agentmeter.identify(user_id=user_id, session_id="test-session"):
    resp = anthropic_client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=50,
        messages=[{"role": "user", "content": PROMPT}],
    )
print(f"Response: {resp.content[0].text}")
print(f"Tokens:   {resp.usage.input_tokens} in / {resp.usage.output_tokens} out")

# ----------------------------------------------------------------
# 6. Anthropic — Sync Streaming
# ----------------------------------------------------------------
header("Anthropic claude-sonnet-4-5-20250929 — sync streaming")
with agentmeter.identify(user_id=user_id, session_id="test-session"):
    stream = anthropic_client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=50,
        messages=[{"role": "user", "content": PROMPT}],
        stream=True,
    )
    print("Response: ", end="")
    for event in stream:
        if hasattr(event, "type") and event.type == "content_block_delta":
            print(event.delta.text, end="", flush=True)
    print()

# ----------------------------------------------------------------
# 7. Anthropic — Async
# ----------------------------------------------------------------
header("Anthropic claude-sonnet-4-5-20250929 — async")


async def test_anthropic_async():
    with agentmeter.identify(user_id=user_id, session_id="test-session"):
        resp = await async_anthropic_client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=50,
            messages=[{"role": "user", "content": PROMPT}],
        )
    print(f"Response: {resp.content[0].text}")
    print(f"Tokens:   {resp.usage.input_tokens} in / {resp.usage.output_tokens} out")


asyncio.run(test_anthropic_async())

# ----------------------------------------------------------------
# 8. Anthropic — Async Streaming
# ----------------------------------------------------------------
header("Anthropic claude-sonnet-4-5-20250929 — async streaming")


async def test_anthropic_async_stream():
    with agentmeter.identify(user_id=user_id, session_id="test-session"):
        stream = await async_anthropic_client.messages.create(
            model="claude-sonnet-4-5-20250929",
            max_tokens=50,
            messages=[{"role": "user", "content": PROMPT}],
            stream=True,
        )
        print("Response: ", end="")
        async for event in stream:
            if hasattr(event, "type") and event.type == "content_block_delta":
                print(event.delta.text, end="", flush=True)
        print()


asyncio.run(test_anthropic_async_stream())

# ----------------------------------------------------------------
# 9. OpenAI — 50k input tokens (cost test)
# ----------------------------------------------------------------
# ~50k tokens: "word " is ~1 token, so repeat a sentence many times
BIG_PROMPT = ("The quick brown fox jumps over the lazy dog. " * 5000
              + "\n\nSummarize the above text in one sentence.")
header("OpenAI gpt-5 — 50k input tokens")
print(f"Sending ~50k input tokens...")
with agentmeter.identify(user_id=user_id, session_id="test-session"):
    resp = openai_client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "user", "content": BIG_PROMPT}],
    )
print(f"Response: {resp.choices[0].message.content}")
print(f"Tokens:   {resp.usage.prompt_tokens} in / {resp.usage.completion_tokens} out")
print(f"Cost will appear on dashboard based on {resp.usage.prompt_tokens} input tokens")

# ----------------------------------------------------------------
# 10. Anthropic — 50k input tokens (cost test)
# ----------------------------------------------------------------
header("Anthropic claude-sonnet-4-5-20250929 — 50k input tokens")
print(f"Sending ~50k input tokens...")
with agentmeter.identify(user_id=user_id, session_id="test-session"):
    resp = anthropic_client.messages.create(
        model="claude-sonnet-4-5-20250929",
        messages=[{"role": "user", "content": BIG_PROMPT}],
        max_tokens=50,
    )
print(f"Response: {resp.content[0].text}")
print(f"Tokens:   {resp.usage.input_tokens} in / {resp.usage.output_tokens} out")
print(f"Cost will appear on dashboard based on {resp.usage.input_tokens} input tokens")

# ----------------------------------------------------------------
# Flush and shutdown
# ----------------------------------------------------------------
print(f"\n{'=' * 60}")
print(f"  Flushing {test_num} events to backend...")
print(f"{'=' * 60}")
agentmeter.shutdown()
print(f"Done! Check your dashboard for {test_num} new events.")
