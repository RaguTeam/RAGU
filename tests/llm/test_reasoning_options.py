from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import omit
from pydantic import BaseModel

from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI


class _Schema(BaseModel):
    value: str
    count: int


_MSG = [{"role": "user", "content": "hello"}]


def _text_response(content="answer"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_client(**kwargs):
    sdk_client = MagicMock()
    sdk_client.chat.completions.create = AsyncMock(return_value=_text_response())
    sdk_client.beta.chat.completions.parse = AsyncMock()
    client = CachedAsyncOpenAI(
        client=sdk_client,
        retry_times_sec=None,
        cache={},
        **kwargs,
    )
    return client, sdk_client


async def test_plain_text_forwards_reasoning_options():
    client, sdk_client = _make_client(max_completion_tokens=256)
    extra_body = {
        "chat_template_kwargs": {"enable_thinking": True},
        "seed": 7,
    }

    result = await client.chat_completion(
        model_name="mock",
        conversation=_MSG,
        temperature=0.2,
        top_p=0.8,
        reasoning_effort="high",
        extra_body=extra_body,
    )

    request = sdk_client.chat.completions.create.await_args.kwargs
    assert result == "answer"
    assert request["temperature"] == 0.2
    assert request["top_p"] == 0.8
    assert request["max_completion_tokens"] == 256
    assert request["reasoning_effort"] == "high"
    assert request["extra_body"] == extra_body
    assert request["extra_body"] is not extra_body
    assert extra_body == {
        "chat_template_kwargs": {"enable_thinking": True},
        "seed": 7,
    }


async def test_plain_text_omits_reasoning_options_by_default():
    client, sdk_client = _make_client()

    await client.chat_completion(model_name="mock", conversation=_MSG)

    request = sdk_client.chat.completions.create.await_args.kwargs
    assert request["temperature"] is omit
    assert request["top_p"] is omit
    assert request["reasoning_effort"] is omit
    assert "extra_body" not in request
    assert "max_completion_tokens" not in request


async def test_parse_forwards_reasoning_options():
    client, sdk_client = _make_client()
    parsed = _Schema(value="ok", count=1)
    sdk_client.beta.chat.completions.parse.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))]
    )
    extra_body = {"chat_template_kwargs": {"enable_thinking": True}}

    result = await client.chat_completion(
        model_name="mock",
        conversation=_MSG,
        output_schema=_Schema,
        reasoning_effort="medium",
        extra_body=extra_body,
    )

    request = sdk_client.beta.chat.completions.parse.await_args.kwargs
    assert result == parsed
    assert request["response_format"] is _Schema
    assert request["reasoning_effort"] == "medium"
    assert request["extra_body"] == extra_body


async def test_tool_calling_forwards_reasoning_options():
    client, sdk_client = _make_client()
    parsed = _Schema(value="ok", count=2)
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                arguments=parsed.model_dump_json()
                            )
                        )
                    ]
                )
            )
        ]
    )
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    result = await client.chat_completion(
        model_name="mock",
        conversation=_MSG,
        output_schema=_Schema,
        as_tool=True,
        reasoning_effort="low",
        extra_body=extra_body,
    )

    request = sdk_client.chat.completions.create.await_args.kwargs
    assert result == parsed
    assert request["reasoning_effort"] == "low"
    assert request["extra_body"] == extra_body
    assert request["tools"][0]["function"]["name"] == "_Schema"
    assert request["tools"][0]["function"]["parameters"] == _Schema.model_json_schema()
    assert request["tool_choice"] == {
        "type": "function",
        "function": {"name": "_Schema"},
    }


async def test_streaming_forwards_reasoning_options_and_returns_content():
    client, sdk_client = _make_client()

    async def events():
        yield SimpleNamespace(choices=[])
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Hel"))]
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]
        )
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="lo"))]
        )

    sdk_client.chat.completions.create.return_value = events()
    extra_body = {"chat_template_kwargs": {"enable_thinking": True}}

    chunks = [
        chunk
        async for chunk in client.stream_chat_completion(
            model_name="mock",
            conversation=_MSG,
            reasoning_effort="high",
            extra_body=extra_body,
        )
    ]

    request = sdk_client.chat.completions.create.await_args.kwargs
    assert chunks == ["Hel", "lo"]
    assert request["stream"] is True
    assert request["reasoning_effort"] == "high"
    assert request["extra_body"] == extra_body


async def test_unknown_argument_is_rejected_before_non_streaming_request():
    client, sdk_client = _make_client()

    with pytest.raises(TypeError) as error:
        await client.chat_completion(
            model_name="mock",
            conversation=_MSG,
            unknown_option=True,
        )

    message = str(error.value)
    assert "unknown_option" in message
    assert "reasoning_effort" in message
    assert "extra_body" in message
    sdk_client.chat.completions.create.assert_not_awaited()


async def test_unknown_argument_is_rejected_before_streaming_request():
    client, sdk_client = _make_client()

    with pytest.raises(TypeError) as error:
        [
            chunk
            async for chunk in client.stream_chat_completion(
                model_name="mock",
                conversation=_MSG,
                unknown_option=True,
            )
        ]

    message = str(error.value)
    assert "unknown_option" in message
    assert "reasoning_effort" in message
    assert "extra_body" in message
    sdk_client.chat.completions.create.assert_not_awaited()


@pytest.mark.parametrize("extra_body", [None, "invalid", ["invalid"]])
async def test_extra_body_must_be_mapping(extra_body):
    client, sdk_client = _make_client()

    with pytest.raises(TypeError, match="extra_body must be a mapping"):
        await client.chat_completion(
            model_name="mock",
            conversation=_MSG,
            extra_body=extra_body,
        )

    sdk_client.chat.completions.create.assert_not_awaited()


@pytest.mark.parametrize("mode", ["plain", "parse", "tool", "stream"])
@pytest.mark.parametrize("field", ["response_format", "tools", "tool_choice"])
async def test_extra_body_rejects_ragu_managed_fields(mode, field):
    client, sdk_client = _make_client()
    extra_body = {field: "invalid"}

    with pytest.raises(ValueError, match=field):
        if mode == "stream":
            [
                chunk
                async for chunk in client.stream_chat_completion(
                    model_name="mock",
                    conversation=_MSG,
                    extra_body=extra_body,
                )
            ]
        else:
            await client.chat_completion(
                model_name="mock",
                conversation=_MSG,
                output_schema=str if mode == "plain" else _Schema,
                as_tool=mode == "tool",
                extra_body=extra_body,
            )

    sdk_client.chat.completions.create.assert_not_awaited()
    sdk_client.beta.chat.completions.parse.assert_not_awaited()


async def test_same_reasoning_options_use_cached_response():
    client, sdk_client = _make_client()
    sdk_client.chat.completions.create.side_effect = [
        _text_response("first"),
        _text_response("second"),
    ]
    options = {
        "reasoning_effort": "high",
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
    }

    first = await client.chat_completion(
        model_name="mock",
        conversation=_MSG,
        **options,
    )
    second = await client.chat_completion(
        model_name="mock",
        conversation=_MSG,
        **options,
    )

    assert first == second == "first"
    assert sdk_client.chat.completions.create.await_count == 1


async def test_different_reasoning_options_use_different_cache_entries():
    client, sdk_client = _make_client()
    sdk_client.chat.completions.create.side_effect = [
        _text_response("high-enabled"),
        _text_response("low-enabled"),
        _text_response("high-disabled"),
    ]

    responses = []
    for effort, enabled in [
        ("high", True),
        ("low", True),
        ("high", False),
        ("low", True),
    ]:
        responses.append(
            await client.chat_completion(
                model_name="mock",
                conversation=_MSG,
                reasoning_effort=effort,
                extra_body={"chat_template_kwargs": {"enable_thinking": enabled}},
            )
        )

    assert responses == [
        "high-enabled",
        "low-enabled",
        "high-disabled",
        "low-enabled",
    ]
    assert sdk_client.chat.completions.create.await_count == 3


async def test_llm_constructor_defaults_and_per_call_overrides():
    client = MagicMock(spec=CachedAsyncOpenAI)
    client.chat_completion = AsyncMock(return_value="ok")
    default_extra_body = {
        "chat_template_kwargs": {"enable_thinking": True},
        "seed": 7,
    }
    call_extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    llm = LLMOpenAI(
        client=client,
        model_name="mock",
        temperature=0.4,
        reasoning_effort="high",
        extra_body=default_extra_body,
    )

    await llm.chat_completion(_MSG)
    await llm.chat_completion(
        _MSG,
        reasoning_effort="low",
        extra_body=call_extra_body,
    )

    default_call, override_call = client.chat_completion.await_args_list
    assert default_call.kwargs["temperature"] == 0.4
    assert default_call.kwargs["reasoning_effort"] == "high"
    assert default_call.kwargs["extra_body"] == default_extra_body
    assert override_call.kwargs["temperature"] == 0.4
    assert override_call.kwargs["reasoning_effort"] == "low"
    assert override_call.kwargs["extra_body"] == call_extra_body
    assert "seed" not in override_call.kwargs["extra_body"]


async def test_batch_forwards_same_reasoning_options_to_every_call():
    client = MagicMock(spec=CachedAsyncOpenAI)
    client.chat_completion = AsyncMock(return_value="ok")
    llm = LLMOpenAI(client=client, model_name="mock")
    extra_body = {"chat_template_kwargs": {"enable_thinking": True}}

    results = await llm.batch_chat_completion(
        conversations=[_MSG, _MSG, _MSG],
        reasoning_effort="medium",
        extra_body=extra_body,
    )

    assert results == ["ok", "ok", "ok"]
    assert client.chat_completion.await_count == 3
    for batch_call in client.chat_completion.await_args_list:
        assert batch_call.kwargs["reasoning_effort"] == "medium"
        assert batch_call.kwargs["extra_body"] == extra_body


async def test_debug_storage_preserves_reasoning_options():
    debug_storage = {}
    client, sdk_client = _make_client(debug_errors_storage=debug_storage)
    sdk_client.chat.completions.create.side_effect = ValueError("boom")
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    with pytest.raises(ValueError, match="boom"):
        await client.chat_completion(
            model_name="mock",
            conversation=_MSG,
            reasoning_effort="low",
            extra_body=extra_body,
        )

    assert len(debug_storage) == 1
    info = next(iter(debug_storage.values()))
    assert info["kwargs"]["reasoning_effort"] == "low"
    assert info["kwargs"]["extra_body"] == extra_body
