import asyncio
import json
import logging
import math
import time
from copy import deepcopy
from collections.abc import AsyncIterator, MutableMapping, Sequence
from dataclasses import asdict, dataclass
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from pathlib import Path
from typing import Any, cast, overload
import httpx
from pydantic import BaseModel
from typing_extensions import override

from openai import NOT_GIVEN, AsyncOpenAI, NotGiven, omit
from openai import Timeout as OpenAITimeout
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
    ParsedChatCompletion,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_chain, wait_fixed, before_sleep_log
from aiolimiter import AsyncLimiter

from ragu.models.caching import ModelT, OutputSchema, ResponseCachingMixin
from ragu.models.decisions.types import (
    ChoiceQuestion,
    DecisionQuestion,
    DecisionResult,
    DecisionState,
    ScoreQuestion,
)
from ragu.models.decisions._schemas import _Request
from ragu.models.decisions.openai import _parse_openai
from ragu.utils.ragu_utils import FLOATS, LoguruAdapter, attach_async_contexts, get_disk_cache, save_args_on_exception
from ragu.common.global_parameters import Settings
from ragu.common.logger import logger


DEFAULT_RETRY_TIMES_SEC: Sequence[float] = (2, 4, 8)


def _is_retryable_exception(exc: BaseException) -> bool:
    from openai import APITimeoutError, InternalServerError, RateLimitError, APIConnectionError
    return isinstance(exc, (APITimeoutError, InternalServerError, RateLimitError, APIConnectionError))


@dataclass
class CachedAsyncOpenAI(ResponseCachingMixin):
    """
    OpenAI client able to respond with structured outputs and
    embeddings, with response caching, rate limiting and request retrying.

    If `client` is provided, the arguments `base_url` and `api_key`
    are not used. Otherwise, a new `AsyncOpenAI` client is constructed.

    ### Schema handling

    If `output_schema == str`, runs `client.chat.completions.create`
    and returns the `response.choices[0].message.content`.

    If `output_schema != str`, then an additional parameter `as_tool`
    offers two different ways to handle the `output_schema`. The
    correctness and quality of the responses is model-dependent and
    provider-dependent:
    
    - If `as_tool=True`: calls `client.chat.completions.create` and
      passed `tool_definition` that contain the output format schema.
    - If `as_tool=False`: calls `client.beta.chat.completions.parse` and
      passed the `response_format` argument.

    ### Rate limits and retrying
    
    Rates can be controlled by:
    - `rate_min_delay`: min delay in seconds between requests
    - `rate_max_per_minute`: max requests per minute
    - `rate_max_simultaneous`: max simultaneous requests

    Allows retrying: for example, if `retry_times_sec=(2, 4, 8)`, will
    retry in 2, then 4, then 8 seconds on a retryable exception, and
    finally raise it. Only transient errors (APITimeoutError,
    InternalServerError, RateLimitError, APIConnectionError) are
    retried. Non-retryable errors (ContentFilterFinishReasonError,
    ValueError, BadRequestError, etc.) are raised immediately.
    In rate limiting, each retrying attempt is considered a new request.

    NOTE: This class sets max_retries=0 in AsyncOpenAI, because
    it uses its own `retry_times_sec` mechanism.

    So, these mechanisms are independent: rate limiting delays
    requests, and retrying handles exceptions.

    ### Response caching

    Typically, pass `cache="my_cache_dir/"` to enable caching. For
    details see the base class.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        client: AsyncOpenAI | None = None,
        rate_min_delay: float | None = None,
        rate_max_per_minute: int | None = None,
        rate_max_simultaneous: int | None = None,
        retry_times_sec: Sequence[float] | None = DEFAULT_RETRY_TIMES_SEC,
        max_completion_tokens: int | None = None,
        cache: MutableMapping[str, Any] | str | Path | None = None,
        cache_prefix: str = 'openai',
        debug_errors_storage: MutableMapping[str, Any] | str | Path | None = None,
        embed_timeout: float | None = 60.0,
        *,
        timeout: float | None | NotGiven = NOT_GIVEN,
    ):
        """
        Initializes backend client.

        :param base_url: Base URL for OpenAI-compatible provider.
        :param api_key: API key for provider authentication.
        :param client: Preconfigured AsyncOpenAI client. If provided, ``base_url``
            and ``api_key`` are ignored.
        :param rate_min_delay: Minimum delay in seconds between request starts.
        :param rate_max_per_minute: Maximum number of requests per minute.
        :param rate_max_simultaneous: Maximum number of concurrent requests.
        :param retry_times_sec: Retry wait schedule in seconds, e.g. ``(4, 8)``.
            Defaults to ``(2, 4, 8)`` (3 retries with exponential backoff).
            Set to ``None`` to disable retries. Only retryable exceptions
            (APITimeoutError, InternalServerError, RateLimitError,
            APIConnectionError) are retried.
        :param max_completion_tokens: Maximum number of tokens in the completion.
            Passed to ``max_completion_tokens`` in API calls. Useful when
            structured output parsing fails due to length limits.
        :param cache: Optional cache mapping or path accepted by
            :class:`ResponseCachingMixin`. When ``None``, falls back to
            ``Settings.cache_path`` (also ``None`` by default, i.e. caching
            disabled). An explicit value (including an in-memory ``{}``)
            always takes precedence.
        :param cache_prefix: Prefix included in cache keys.
        :param debug_errors_storage: Optional mapping/path to store failing call
            arguments for debugging. When ``None``, falls back to
            ``Settings.debug_errors_path`` (also ``None`` by default).
        :param timeout: Shared per-request timeout in seconds for chat, streaming,
            embeddings, Decisions and scoring. Defaults to ``60.0`` through the
            legacy ``embed_timeout`` argument. ``None`` preserves the SDK timeout.
            An explicit value takes precedence over ``embed_timeout``.
        :param embed_timeout: Backward-compatible alias for ``timeout``. Its
            positional argument remains supported. Defaults to ``60.0``.
        """
        self._owns_client = client is None
        self._closed = False
        self.max_completion_tokens = max_completion_tokens
        self.timeout = embed_timeout if isinstance(timeout, NotGiven) else timeout
        self.client = client or AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            max_retries=0,
        )

        # saving successuful responses
        # Per-instance `cache` overrides `Settings.cache_path`; both default to None (caching disabled).
        effective_cache = cache if cache is not None else Settings.cache_path
        ResponseCachingMixin.__init__(self, cache=effective_cache, cache_prefix=cache_prefix)

        # storing original unwrapped medthods to be able to call them for debugging
        self._uncached_raw_chat_completion = self._uncached_chat_completion
        self._uncached_raw_embed_text = self._uncached_embed_text
        self._uncached_raw_embed_texts = self._uncached_embed_texts
        self._uncached_raw_score = self._uncached_score
        self._uncached_raw_decide = self._uncached_decide
        self._uncached_raw_option_probabilities = self._uncached_option_probabilities

        # saving errors to debug
        # Per-instance `debug_errors_storage` overrides `Settings.debug_errors_path`; both default to None.
        effective_debug_errors_storage = (
            debug_errors_storage if debug_errors_storage is not None else Settings.debug_errors_path
        )
        self.debug_errors_storage: MutableMapping[str, Any] | None
        match effective_debug_errors_storage:
            case None:
                self.debug_errors_storage = None
            case str() | Path():
                self.debug_errors_storage = get_disk_cache(effective_debug_errors_storage)
            case _:
                self.debug_errors_storage = effective_debug_errors_storage
        if self.debug_errors_storage is not None:
            async def debug_decide(
                model_name: str, *, request: dict[str, Any], questions: Sequence[DecisionQuestion],
            ) -> DecisionResult:
                try:
                    return await self._uncached_raw_decide(model_name, request=request, questions=questions)
                except Exception as exc:
                    # SafeDisk accepts builtins, not arbitrary question dataclasses.
                    assert self.debug_errors_storage is not None
                    try:
                        self.debug_errors_storage[str(time.time_ns())] = {
                            'function_name': self._uncached_raw_decide.__qualname__,
                            'args': (), 'kwargs': {
                                'model_name': model_name, 'request': request,
                                'questions': [asdict(q) for q in questions],
                            },
                            'exception': repr(exc),
                        }
                    except TypeError:
                        logger.warning('OpenAI Decisions: failed to save error arguments')
                    raise
            self._uncached_decide = debug_decide
            self._uncached_chat_completion = save_args_on_exception(
                self._uncached_chat_completion, self.debug_errors_storage)
            self._uncached_embed_text = save_args_on_exception(
                self._uncached_embed_text, self.debug_errors_storage)
            self._uncached_embed_texts = save_args_on_exception(
                self._uncached_embed_texts, self.debug_errors_storage)
            self._uncached_score = save_args_on_exception(
                self._uncached_score, self.debug_errors_storage)
            self._uncached_option_probabilities = save_args_on_exception(
                self._uncached_option_probabilities, self.debug_errors_storage)

        # Handlers/wrappers will be called in this order:
        # 1. Caching
        # 2. Retrying
        # 3. Rate limiting

        # add rate limiter contexts
        contexts: list[AbstractAsyncContextManager[Any]] = []
        if rate_max_per_minute:
            contexts.append(AsyncLimiter(rate_max_per_minute, time_period=60))
        if rate_max_simultaneous:
            contexts.append(asyncio.Semaphore(rate_max_simultaneous))
        if rate_min_delay:
            contexts.append(AsyncLimiter(1, time_period=rate_min_delay))
        self._rate_limit_contexts = contexts
        if contexts:
            self._uncached_decide = attach_async_contexts(self._uncached_decide, *contexts)
            self._uncached_chat_completion = attach_async_contexts(
                self._uncached_chat_completion, *contexts)
            self._uncached_embed_text = attach_async_contexts(
                self._uncached_embed_text, *contexts)
            self._uncached_embed_texts = attach_async_contexts(
                self._uncached_embed_texts, *contexts)
            self._uncached_score = attach_async_contexts(
                self._uncached_score, *contexts)
            self._uncached_option_probabilities = attach_async_contexts(
                self._uncached_option_probabilities, *contexts)

        # add retrying decorators
        if retry_times_sec:
            retrying_decorator = retry(
                retry=retry_if_exception(_is_retryable_exception),
                stop=stop_after_attempt(len(retry_times_sec) + 1),
                wait=wait_chain(*[wait_fixed(t) for t in retry_times_sec]),
                before_sleep=before_sleep_log(
                    LoguruAdapter('logger'), logging.WARNING
                ),
                reraise=True
            )
            self._uncached_chat_completion = retrying_decorator(self._uncached_chat_completion)
            self._uncached_embed_text = retrying_decorator(self._uncached_embed_text)
            self._uncached_embed_texts = retrying_decorator(self._uncached_embed_texts)
            self._uncached_score = retrying_decorator(self._uncached_score)
            self._uncached_option_probabilities = retrying_decorator(
                self._uncached_option_probabilities)
            # Do not log SDK exception bodies, which may echo the supplied state.
            self._uncached_decide = retry(
                retry=retry_if_exception(_is_retryable_exception),
                stop=stop_after_attempt(len(retry_times_sec) + 1),
                wait=wait_chain(*[wait_fixed(t) for t in retry_times_sec]),
                before_sleep=lambda state: logger.warning(
                    'OpenAI Decisions: retrying after attempt {}', state.attempt_number,
                ),
                reraise=True,
            )(self._uncached_decide)

    @property
    def embed_timeout(self) -> float | None:
        """Backward-compatible alias for the shared request timeout."""
        return self.timeout

    @embed_timeout.setter
    def embed_timeout(self, value: float | None) -> None:
        self.timeout = value

    async def __aenter__(self) -> 'CachedAsyncOpenAI':
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the SDK client only when this wrapper created it."""
        if not self._closed:
            if self._owns_client:
                await self.client.close()
            self._closed = True

    async def decide(
        self, model_name: str, *, state: DecisionState, questions: Sequence[DecisionQuestion],
    ) -> DecisionResult:
        """Evaluate named questions using OpenAI Decisions.

        :param model_name: Decisions model identifier.
        :param state: Text or structured JSON context.
        :param questions: Ordered questions with unique names.
        :return: Validated answers and available usage metadata.
        """
        _Request.model_validate(
            {'model_name': model_name, 'state': state, 'questions': questions},
            context={'protocol': 'openai'},
        )
        decision_questions = []
        for question in questions:
            item: dict[str, Any] = {
                'name': question.name, 'instructions': question.instructions, 'type': 'predicate',
            }
            if isinstance(question, ChoiceQuestion):
                item.update(type='choice', choices=[asdict(option) for option in question.choices])
            elif isinstance(question, ScoreQuestion):
                item.update(type='score', levels=[asdict(level) for level in question.levels])
            decision_questions.append(item)
        decision_input = state if isinstance(state, str) else [
            {'role': 'user', 'content': [{'type': 'input_json', 'data': state}]},
        ]
        request = deepcopy({'model': model_name, 'input': decision_input, 'questions': decision_questions})
        questions = deepcopy(questions)
        url = str(self.client.base_url).rstrip('/') + '/decisions'
        return await self._cached_decide(
            model_name, request=request, questions=questions, protocol='openai', url=url,
        )

    @override
    async def _uncached_decide(
        self, model_name: str, *, request: dict[str, Any], questions: Sequence[DecisionQuestion],
    ) -> DecisionResult:
        options: dict[str, Any] = {'max_retries': 0}
        if self.timeout is not None:
            options['timeout'] = self.timeout
        client = self.client.with_options(**options)
        start = time.monotonic()
        status: int | str = 'error'
        try:
            try:
                response = await client.decisions.create(
                    model=model_name,
                    input=request['input'],
                    questions=request['questions'],
                )
            except json.JSONDecodeError:
                raise ValueError('OpenAI response JSON: invalid JSON') from None
            status = 200
            raw = response.model_dump(mode='json') if hasattr(response, 'model_dump') else response
            return _parse_openai(raw, model_name, questions)
        except Exception as exc:
            status = getattr(exc, 'status_code', status)
            raise
        finally:
            logger.debug(
                'OpenAI Decisions: model={}, questions={}, status={}, duration={:.3f} s',
                model_name, len(questions), status, time.monotonic() - start,
            )

    @overload
    async def chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: type[str] = ...,
        **kwargs: Any,
    ) -> str: ...

    @overload
    async def chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: type[ModelT],
        **kwargs: Any,
    ) -> ModelT: ...

    @overload
    async def chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: OutputSchema,
        **kwargs: Any,
    ) -> BaseModel | str: ...

    async def chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: OutputSchema = str,
        **kwargs: Any,
    ) -> Any:
        """
        Returns chat completion result with caching.

        :param model_name: Provider model name.
        :param conversation: OpenAI-format chat messages.
        :param output_schema: ``str`` for text output or ``BaseModel`` subclass
            for structured output.
        :param kwargs: Forwarded generation options (for example temperature).
        :returns: Model response as ``str`` or validated schema instance.
        """
        return await self._cached_chat_completion(
            model_name=model_name,
            conversation=conversation,
            output_schema=output_schema,
            **kwargs
        )

    async def stream_chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """
        Stream a plain-text chat completion response.

        Streaming bypasses the response cache because cached chat completions
        store complete responses, not incremental deltas. Rate limiting is
        applied for the lifetime of the stream.

        :param model_name: Provider model name.
        :param conversation: OpenAI-format chat messages.
        :param kwargs: Supported generation options.
        :returns: Async iterator of text deltas.
        """
        logger.debug(f'Sending stream_chat_completion API request to {model_name}...')
        recognized_kwargs = {
            k: kwargs.pop(k, omit)
            for k in ['temperature', 'top_p']
        }
        if kwargs:
            raise TypeError(
                f'Unsupported stream_chat_completion arguments: {sorted(kwargs)}. '
                f'Supported extra arguments: temperature, top_p.'
            )
        if self.max_completion_tokens is not None:
            recognized_kwargs['max_completion_tokens'] = self.max_completion_tokens
        if self.timeout is not None:
            recognized_kwargs['timeout'] = self.timeout

        async with AsyncExitStack() as stack:
            for manager in self._rate_limit_contexts:
                await stack.enter_async_context(manager)

            stream = await self.client.chat.completions.create(
                model=model_name,
                messages=conversation,
                stream=True,
                **recognized_kwargs,
            )
            async for event in stream:
                if not event.choices:
                    continue
                delta = event.choices[0].delta.content
                if delta:
                    yield delta
    
    async def embed_text(  # with caching
        self,
        model_name: str,
        text: str,
        **kwargs: Any,
    ) -> list[float] | FLOATS:
        """
        Returns text embedding with caching.

        :param model_name: Provider embedding model name.
        :param text: Input text to embed.
        :param kwargs: Extra backend-specific options.
        :returns: Vector embedding.
        """
        return await self._cached_embed_text(
            model_name=model_name,
            text=text,
            **kwargs,
        )
    
    async def embed_texts(
        self,
        model_name: str,
        texts: list[str],
        **kwargs: Any,
    ) -> list[list[float] | FLOATS]:
        """
        Returns batch text embeddings with caching.

        Sends multiple texts in a single API call (when cache misses
        occur) for significantly better throughput than calling
        :meth:`embed_text` per text.

        :param model_name: Provider embedding model name.
        :param texts: Input texts to embed.
        :param kwargs: Extra backend-specific options.
        :returns: List of vector embeddings in the same order as input.
        """
        return await self._cached_embed_texts(
            model_name=model_name,
            texts=texts,
            **kwargs,
        )
    
    async def score(
        self,
        model_name: str,
        text_1: str,
        text_2: list[str],
        **kwargs: Any,
    ) -> list[tuple[int, float]]:
        """
        Returns rerank scores.

        :param model_name: Provider reranker model name.
        :param text_1: Source or query text.
        :param text_2: Candidate texts to score against ``text_1``.
        :param kwargs: Extra backend-specific options.
        :returns: ``(index, score)`` tuples sorted by score descending.
        """
        return await self._cached_score(
            model_name=model_name,
            text_1=text_1,
            text_2=text_2,
            **kwargs,
        )

    async def option_probabilities(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        options: list[str],
        **kwargs: Any,
    ) -> dict[str, float]:
        """
        Returns the first-token probability mass of each option, with caching.

        Asks for exactly one output token with ``logprobs`` and sums the
        probabilities of the ``top_logprobs`` alternatives whose text,
        stripped of whitespace, equals an option (so ``"Y"`` and ``" Y"``
        count together). The masses are not renormalized: options absent
        from ``top_logprobs`` get ``0.0`` and the values may sum to less
        than 1. Requires a backend that returns logprobs (OpenAI, vLLM);
        reasoning models that spend the first token on a reasoning channel
        are not supported.

        :param model_name: Provider model name.
        :param conversation: OpenAI-format chat messages.
        :param options: Option labels; each should be a single token.
        :param kwargs: Supported options: ``top_logprobs`` (default 20),
            ``logit_bias`` (``{token_id: bias}``, string keys are fine) and
            ``extra_body`` (backend-specific fields such as vLLM's
            ``allowed_token_ids``).
        :returns: Mapping ``option -> probability mass`` in ``[0, 1]``.
        """
        return await self._cached_option_probabilities(
            model_name=model_name,
            conversation=conversation,
            options=options,
            **kwargs,
        )

    @override
    async def _uncached_chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: OutputSchema = str,
        as_tool: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Performs uncached chat completion call.

        :param model_name: Provider model name.
        :param conversation: OpenAI-format chat messages.
        :param output_schema: ``str`` for text output or ``BaseModel`` subclass.
        :param as_tool: If ``True``, enforces schema via tool-calling API.
            If ``False``, uses ``beta.chat.completions.parse``.
        :param kwargs: Supported generation options.
        :returns: Raw text or parsed schema instance.
        """
        logger.debug(f'Sending chat_completion API request with schema {output_schema.__name__}...')
        recognized_kwargs = {
            k: kwargs.pop(k, omit)
            for k in ['temperature', 'top_p']
        }
        if kwargs:
            raise TypeError(
                f'Unsupported chat_completion arguments: {sorted(kwargs)}. '
                f'Supported extra arguments: temperature, top_p.'
            )
        if self.max_completion_tokens is not None:
            recognized_kwargs['max_completion_tokens'] = self.max_completion_tokens
        if self.timeout is not None:
            recognized_kwargs['timeout'] = self.timeout
        if issubclass(output_schema, str):
            response = cast(ChatCompletion, await self.client.chat.completions.create(
                model=model_name,
                messages=conversation,
                **recognized_kwargs,
            ))
            content = response.choices[0].message.content
            return content if content is not None else ''

        model_schema = output_schema
        
        if not as_tool:
            # use response_format param
            parsed_completion = cast(
                ParsedChatCompletion[BaseModel],
                await self.client.beta.chat.completions.parse(
                    model=model_name,
                    messages=conversation,
                    response_format=model_schema,
                    **recognized_kwargs,
                )
            )
            
            parsed_result = parsed_completion.choices[0].message.parsed
            
            if parsed_result is None:
                raise ValueError('OpenAI refused to output structured data.')
            return parsed_result

        else:
            # use tool calling to define schema, as in pydantic_ai
            function_name = model_schema.__name__
            tool_definition: ChatCompletionFunctionToolParam = {
                "type": "function",
                "function": {
                    "name": function_name,
                    "description": f"Output data in the structure of {function_name}",
                    "parameters": model_schema.model_json_schema(), # type: ignore
                },
            }

            response = cast(ChatCompletion, await self.client.chat.completions.create(
                model=model_name,
                messages=conversation,
                tools=[tool_definition],
                tool_choice={"type": "function", "function": {"name": function_name}},
                **recognized_kwargs,
            ))

            message = response.choices[0].message
            
            if not message.tool_calls:
                raise ValueError('Model did not call the expected tool.')
            
            # Parse the arguments from the tool call back into the Pydantic model
            arguments_json = cast(str, message.tool_calls[0].function.arguments) # type: ignore
            return model_schema.model_validate_json(arguments_json)

    @override
    async def _uncached_embed_text(
        self,
        model_name: str,
        text: str,
        **kwargs: Any,
    ) -> list[float] | FLOATS:
        """
        Performs uncached embedding call.

        :param model_name: Provider embedding model name.
        :param text: Input text to embed.
        :param kwargs: Supported backend options.
        :returns: Vector embedding.
        """
        debug_text = text[:20].replace("\n", "\\n")
        logger.debug(f'Sending embed_text API request with text {debug_text}...')
        if kwargs:
            raise TypeError(f'Unsupported embed_text arguments: {sorted(kwargs)}')
        timeout_kwarg: dict[str, Any] = (
            {'timeout': self.timeout} if self.timeout is not None else {}
        )
        response = await self.client.embeddings.create(
            model=model_name, input=text, **timeout_kwarg,
        )
        return response.data[0].embedding

    @override
    async def _uncached_embed_texts(
        self,
        model_name: str,
        texts: list[str],
        **kwargs: Any,
    ) -> list[list[float] | FLOATS]:
        """
        Performs uncached batch embedding call.

        Sends all texts in a single ``embeddings.create`` request.  The
        OpenAI-compatible API accepts ``input`` as a list of strings.

        :param model_name: Provider embedding model name.
        :param texts: Input texts to embed.
        :param kwargs: Supported backend options.
        :returns: List of vector embeddings in input order.
        """
        logger.debug(
            f'Sending embed_texts API request with {len(texts)} texts...'
        )
        if kwargs:
            raise TypeError(f'Unsupported embed_texts arguments: {sorted(kwargs)}')
        timeout_kwarg: dict[str, Any] = (
            {'timeout': self.timeout} if self.timeout is not None else {}
        )
        response = await self.client.embeddings.create(
            model=model_name, input=texts, **timeout_kwarg,
        )
        return [item.embedding for item in response.data]

    @override
    async def _uncached_score(
        self,
        model_name: str,
        text_1: str,
        text_2: list[str],
        **kwargs: Any,
    ) -> list[tuple[int, float]]:
        """
        Performs uncached rerank scoring call.

        :param model_name: Provider reranker model name.
        :param text_1: Source or query text.
        :param text_2: Candidate texts.
        :param kwargs: Supported backend options.
        :returns: ``(index, score)`` tuples sorted by score descending.
        """
        debug_text = text_1[:20].replace("\n", "\\n")
        logger.debug(f'Sending score API request with text {debug_text}...')
        if kwargs:
            raise TypeError(f'Unsupported score arguments: {sorted(kwargs)}')
        
        headers = {"Content-Type": "application/json"}
        if self.client.api_key:
            headers["Authorization"] = f"Bearer {self.client.api_key}"

        payload: dict[str, Any] = {
            "model": model_name,
            "text_1": text_1,
            "text_2": text_2,
        }

        source_timeout = self.timeout if self.timeout is not None else self.client.timeout
        request_timeout: float | httpx.Timeout | None
        if isinstance(source_timeout, OpenAITimeout):
            request_timeout = httpx.Timeout(
                connect=source_timeout.connect,
                read=source_timeout.read,
                write=source_timeout.write,
                pool=source_timeout.pool,
            )
        else:
            request_timeout = source_timeout
        async with httpx.AsyncClient(timeout=request_timeout) as http_client:
            response = await http_client.post(
                f"{self.client.base_url!s}score",
                headers=headers,
                json=payload,
            )
        response.raise_for_status()
        data = response.json()

        results = [(int(item["index"]), float(item["score"])) for item in data["data"]]
        results.sort(key=lambda x: x[1], reverse=True)

        return results

    @override
    async def _uncached_option_probabilities(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        options: list[str],
        top_logprobs: int = 20,
        logit_bias: dict[str, int] | dict[int, int] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """
        Performs uncached single-token logprobs call.

        :param model_name: Provider model name.
        :param conversation: OpenAI-format chat messages.
        :param options: Option labels to collect probability mass for.
        :param top_logprobs: Number of first-token alternatives to request.
        :param logit_bias: Optional ``{token_id: bias}`` mapping.
        :param extra_body: Optional backend-specific request fields.
        :param kwargs: Unsupported; raises ``TypeError`` if not empty.
        :returns: Mapping ``option -> probability mass`` in ``[0, 1]``.
        :raises ValueError: If the backend returned no logprobs.
        """
        logger.debug(f'Sending option_probabilities API request with {len(options)} options...')
        if kwargs:
            raise TypeError(
                f'Unsupported option_probabilities arguments: {sorted(kwargs)}. '
                f'Supported extra arguments: top_logprobs, logit_bias, extra_body.'
            )
        response = await self.client.chat.completions.create(
            model=model_name,
            messages=conversation,
            max_completion_tokens=1,
            temperature=0.0,
            logprobs=True,
            top_logprobs=top_logprobs,
            logit_bias=(
                {str(token_id): bias for token_id, bias in logit_bias.items()}
                if logit_bias else omit
            ),
            extra_body=extra_body,
        )

        choice_logprobs = response.choices[0].logprobs
        if choice_logprobs is None or not choice_logprobs.content:
            raise ValueError(
                f'Model {model_name!r} returned no logprobs; option scoring '
                f'needs a backend that supports logprobs/top_logprobs.'
            )
        first = choice_logprobs.content[0]
        alternatives = [(alt.token, alt.logprob) for alt in first.top_logprobs]
        if not alternatives:
            alternatives = [(first.token, first.logprob)]

        masses = {option: 0.0 for option in options}
        for token, logprob in alternatives:
            key = token.strip()
            if key in masses:
                masses[key] += math.exp(logprob)
        return {option: min(mass, 1.0) for option, mass in masses.items()}
