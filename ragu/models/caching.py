import hashlib
import json
from collections.abc import MutableMapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar, Union

from pydantic import BaseModel
from openai.types.chat import ChatCompletionMessageParam

from ragu.common.logger import logger
from ragu.models.decisions.types import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionQuestion,
    DecisionResult,
    PredicateAnswer,
    RefusalAnswer,
    ScoreAnswer,
)
from ragu.utils.ragu_utils import FLOATS, get_disk_cache


#: Schema a chat completion can be asked for: ``str`` for plain text, or a
#: ``BaseModel`` subclass for structured output.
OutputSchema = Union[type[BaseModel], type[str]]

#: Used by overloads to carry the concrete model class through to the return type.
ModelT = TypeVar('ModelT', bound=BaseModel)

class ResponseCachingMixin:
    """
    Implements caching wrappers for abstract methods:

    - `_cached_chat_completion` (wrapper)
      and `_uncached_chat_completion` (abstract)
    - `_cached_embed_text` (wrapper)
      and `_uncached_embed_text` (abstract)
    - `_cached_option_probabilities` (wrapper)
      and `_uncached_option_probabilities` (abstract)

    ### How caching works

    This class uses abstract dict (str -> Any) as cache, typically this may
    be a dict() for in-memory caching, or diskcache.Index for disk
    caching.

    Caching key is calculated by combining method arguments
    and `cache_prefix`.

    Optionally subclasses may add more keyword arguments to
    `_cached_chat_completion`, or `_cached_embed_text`, such as `temperature`,
    `tools` etc, they will also be added in the caching key calculation. If
    you have object-level parameters, such as `temperature`, consider moving
    them into `_cached_chat_completion` or `_cached_embed_text` call arguments,
    so that temperature value is cached cofrrectly, or add them as `cache_prefix`.
    """
    def __init__(
        self,
        cache: MutableMapping[str, Any] | str | Path | None = None,
        cache_prefix: str = '',
    ):
        self.cache_prefix = cache_prefix
        self.decision_and_chat_cache_hits = 0
        match cache:
            case None:
                self.cache = None
            case str() | Path():
                self.cache = get_disk_cache(cache)
            case _:
                self.cache = cache

    async def _cached_decide(
        self, model_name: str, *, request: dict[str, Any],
        questions: Sequence[DecisionQuestion], protocol: str, url: str,
    ) -> DecisionResult:
        """Cache a complete validated decision independently of other operations."""
        if self.cache is None:
            return await self._uncached_decide(
                model_name,
                request=request,
                questions=questions
            )
        # Jev represents ordered questions and choices as objects. Preserve their
        # order explicitly while canonicalizing ordinary JSON object keys.
        identity = {
            'version': 1,
            'cache_prefix': self.cache_prefix,
            'protocol': protocol,
            'url': url,
            'model': model_name,
            'request': request,
            'order': [
                [q.name, [o.value for o in q.choices] if isinstance(q, ChoiceQuestion) else None]
                for q in questions
            ],
        }
        key = 'decision:' + hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(',', ':'),
            )
            .encode()
        ).hexdigest()

        if key in self.cache:
            self.decision_and_chat_cache_hits += 1
            data = json.loads(self.cache[key])
            answer_types = {cls.__name__: cls for cls in (
                PredicateAnswer,
                ChoiceAnswer,
                ScoreAnswer,
                RefusalAnswer,
            )}
            answers = {}
            for name, item in data.pop('answers').items():
                cls = answer_types[item['type']]
                fields = item['fields']
                if cls is ScoreAnswer:
                    fields['probabilities'] = {int(k): v for k, v in fields['probabilities'].items()}
                answers[name] = cls(**fields)
            data['cache_hit'] = True
            return DecisionResult(answers=answers, **data)

        result = await self._uncached_decide(
            model_name,
            request=request,
            questions=questions
        )
        data = asdict(result)
        data['answers'] = {
            name: {'type': type(answer).__name__, 'fields': asdict(answer)}
            for name, answer in result.answers.items()
        }
        self.cache[key] = json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False
        )
        return result

    async def _uncached_decide(
        self, model_name: str, *, request: dict[str, Any], questions: Sequence[DecisionQuestion],
    ) -> DecisionResult:
        """Execute a decision request; implemented by each concrete transport."""
        raise NotImplementedError

    async def _cached_chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: OutputSchema = str,
        **kwargs: Any,
    ) -> Any:
        """Caching wrapper for _uncached_chat_completion"""
        if self.cache is None:
            return await self._uncached_chat_completion(
                model_name=model_name,
                conversation=conversation,
                output_schema=output_schema,
                **kwargs,
            )

        args: dict[str, Any] = {
            'cache_prefix': self.cache_prefix,
            'model_name': model_name,
            'method': 'chat_completion',
            'conversation': conversation,
            'output_schema': (
                'str' if issubclass(output_schema, str) else output_schema.model_json_schema()
            ),
            'kwargs': kwargs,
        }
        key = json.dumps(args, sort_keys=True)

        if value := self.cache.get(key, None):
            self.decision_and_chat_cache_hits += 1
            logger.debug(f'Cache hit for {model_name}!')
            cached: str | dict[str, Any]
            _args, cached = value
            if issubclass(output_schema, str):
                return cached
            return output_schema.model_validate(cached)

        response = await self._uncached_chat_completion(
            model_name=model_name,
            conversation=conversation,
            output_schema=output_schema,
            **kwargs,
        )

        cached = response if issubclass(output_schema, str) else response.model_dump(mode='json')

        self.cache[key] = args, cached

        return response

    async def _uncached_chat_completion(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        output_schema: OutputSchema = str,
        **kwargs: Any,
    ) -> Any:
        """Abstract method to cache.

        kwargs are here to add custom arguments that will also be cached
        """
        raise NotImplementedError

    async def _cached_option_probabilities(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        options: list[str],
        **kwargs: Any,
    ) -> dict[str, float]:
        """Caching wrapper for _uncached_option_probabilities"""
        if self.cache is None:
            return await self._uncached_option_probabilities(
                model_name=model_name,
                conversation=conversation,
                options=options,
                **kwargs,
            )

        args: dict[str, Any] = {
            'cache_prefix': self.cache_prefix,
            'model_name': model_name,
            'method': 'option_probabilities',
            'conversation': conversation,
            'options': options,
            'kwargs': kwargs,
        }
        key = json.dumps(args, sort_keys=True)

        if value := self.cache.get(key, None):
            self.decision_and_chat_cache_hits += 1
            logger.debug(f'Cache hit for {model_name}!')
            cached: dict[str, float]
            _args, cached = value
            return dict(cached)

        response = await self._uncached_option_probabilities(
            model_name=model_name,
            conversation=conversation,
            options=options,
            **kwargs,
        )

        self.cache[key] = args, response

        return response

    async def _uncached_option_probabilities(
        self,
        model_name: str,
        conversation: list[ChatCompletionMessageParam],
        options: list[str],
        **kwargs: Any,
    ) -> dict[str, float]:
        """
        Abstract method to cache.

        kwargs are here to add custom arguments that will also be cached
        """
        raise NotImplementedError

    async def _cached_embed_text(
        self,
        model_name: str,
        text: str,
        **kwargs: Any,
    ) -> list[float] | FLOATS:
        """Caching wrapper for _uncached_embed_text"""
        if self.cache is None:
            return await self._uncached_embed_text(
                model_name=model_name,
                text=text,
                **kwargs,
            )

        args: dict[str, Any] = {
            'cache_prefix': self.cache_prefix,
            'model_name': model_name,
            'method': 'embed_text',
            'text': text,
            'kwargs': kwargs,
        }
        key = json.dumps(args, sort_keys=True)

        if value := self.cache.get(key, None):
            logger.debug(f'Cache hit for {model_name}!')
            cached: list[float] | FLOATS
            _args, cached = value
            return cached

        response = await self._uncached_embed_text(
            model_name=model_name,
            text=text,
            **kwargs,
        )

        self.cache[key] = args, response

        return response

    async def _uncached_embed_text(
        self,
        model_name: str,
        text: str,
        **kwargs: Any,
    ) -> list[float] | FLOATS:
        """
        Abstract method to cache.

        kwargs are here to add custom arguments that will also be cached
        """
        raise NotImplementedError

    async def _cached_embed_texts(
        self,
        model_name: str,
        texts: list[str],
        **kwargs: Any,
    ) -> list[list[float] | FLOATS]:
        """Batch-aware caching wrapper for _uncached_embed_texts.

        Checks the cache individually for each text, sends only cache
        misses to the API, then stores and returns the full result list
        in the original order.
        """
        if self.cache is None:
            return await self._uncached_embed_texts(
                model_name=model_name, texts=texts, **kwargs
            )

        results: list[list[float] | FLOATS | None] = [None] * len(texts)
        miss_indices: list[int] = []
        miss_keys: list[str] = []
        for i, text in enumerate(texts):
            args: dict[str, Any] = {
                'cache_prefix': self.cache_prefix,
                'model_name': model_name,
                'method': 'embed_text',
                'text': text,
                'kwargs': kwargs,
            }
            key = json.dumps(args, sort_keys=True)
            if value := self.cache.get(key, None):
                _, cached = value
                results[i] = cached
            else:
                miss_indices.append(i)
                miss_keys.append(key)

        if miss_indices:
            miss_texts = [texts[i] for i in miss_indices]
            embeddings = await self._uncached_embed_texts(
                model_name=model_name, texts=miss_texts, **kwargs
            )
            for idx, key, embedding in zip(miss_indices, miss_keys, embeddings):
                results[idx] = embedding
                self.cache[key] = args, embedding

        return results  # type: ignore[return-value]

    async def _uncached_embed_texts(
        self,
        model_name: str,
        texts: list[str],
        **kwargs: Any,
    ) -> list[list[float] | FLOATS]:
        """
        Abstract batch embedding method.

        Subclasses must implement this to send multiple texts in a single
        API call.  kwargs are included for cache-key consistency.
        """
        raise NotImplementedError

    async def _cached_score(
        self,
        model_name: str,
        text_1: str,
        text_2: list[str],
        **kwargs: Any,
    ) -> list[tuple[int, float]]:
        """Caching wrapper for _uncached__score"""
        args: dict[str, Any] = {
            'cache_prefix': self.cache_prefix,
            'model_name': model_name,
            'method': 'score',
            'text_1': text_1,
            'text_2': text_2,
            'kwargs': kwargs,
        }
        key = json.dumps(args, sort_keys=True)

        if self.cache is not None and (value := self.cache.get(key, None)):
            logger.debug(f'Cache hit for {model_name}!')
            cached: list[tuple[int, float]]
            _args, cached = value
            return cached

        # if self.cache is not None:
        #     logger.debug(f'Cache miss for {model_name}!')

        response = await self._uncached_score(
            model_name=model_name,
            text_1=text_1,
            text_2=text_2,
            **kwargs,
        )

        if self.cache is not None:
            self.cache[key] = args, response

        return response

    async def _uncached_score(
        self,
        model_name: str,
        text_1: str,
        text_2: list[str],
        **kwargs: Any,
    ) -> list[tuple[int, float]]:
        """
        Abstract method to cache.

        kwargs are here to add custom arguments that will also be cached
        """
        raise NotImplementedError
