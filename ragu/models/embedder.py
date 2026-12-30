from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Literal, TypeVar, cast

from typing_extensions import override
from pydantic import BaseModel
from tqdm.asyncio import tqdm_asyncio

from ragu.common.global_parameters import Settings
from ragu.common.logger import logger
from ragu.models.openai import CachedAsyncOpenAI
from ragu.utils.ragu_utils import FLOATS
from ragu.utils.token_truncation import TokenTruncation


T = TypeVar('T', BaseModel, str)

DEFAULT_EMBED_BATCH_SIZE = 500
DEFAULT_MAX_CONCURRENT_EMBED_BATCHES = 5


class Embedder(ABC):
    """Embedder interface to support various backends (openai, transformers etc.)."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Embedding dimension."""

    @abstractmethod
    async def embed_text(
        self,
        text: str,
        **kwargs: Any,
    ) -> list[float] | FLOATS:
        """
        Calculates embedding for a single text.

        :param text: Input text to embed.
        :param kwargs: Backend-specific options.
        :returns: Embedding vector.
        """

    async def batch_embed_text(
        self,
        texts: list[str],
        desc: str | None = None,
        **kwargs: Any,
    ) -> list[list[float]] | FLOATS:
        """
        Runs multiple :meth:`embed_text` calls concurrently.

        :param texts: List of input texts.
        :param desc: Optional tqdm progress description.
        :param kwargs: Extra kwargs forwarded to each call.
        :returns: Embeddings in the same order as input texts.
        """
        logger.debug(f'Calling batch_embed_text with size {len(texts)}')
        return await tqdm_asyncio.gather(*[ # type: ignore
            self.embed_text(
                text=text,
                **kwargs,
            )
            for text in texts
        ], desc=desc)


class RemoteTokenTruncator:
    """
    Truncates text to a maximum number of tokens using a remote vLLM tokenizer API.

    Uses the OpenAI-compatible ``/v1/tokenize`` and ``/v1/detokenize``
    endpoints served by vLLM (reached through the client's ``base_url``)
    instead of a local tiktoken or HuggingFace tokenizer, so no tokenizer
    download is required on the client side.

    Usage::

        truncator = RemoteTokenTruncator(client, model_name='bge-m3', max_tokens=8192)
        text = await truncator(text)
    """

    def __init__(self, client: CachedAsyncOpenAI, model_name: str, max_tokens: int):
        self._client = client.client
        self.model_name = model_name
        self.max_tokens = max_tokens

    async def _tokenize(self, text: str, add_special_tokens: bool) -> list[int]:
        data = await self._client.post(
            '/tokenize',
            cast_to=dict[str, Any],
            body={
                'model': self.model_name,
                'prompt': text,
                'add_special_tokens': add_special_tokens,
            },
        )
        return [int(token) for token in data['tokens']]

    async def _detokenize(self, tokens: list[int]) -> str:
        data = await self._client.post(
            '/detokenize',
            cast_to=dict,
            body={
                'model': self.model_name,
                'tokens': list(tokens),
            },
        )
        return str(data['prompt'])

    async def __call__(self, text: str) -> str:
        """
        Truncates text to ``max_tokens`` using the remote tokenizer.

        Texts already within the limit are returned unchanged (one
        ``/v1/tokenize`` call); longer texts are truncated to
        ``max_tokens`` tokens including special tokens and the truncated
        slice is re-encoded with ``/v1/detokenize``.

        :param text: Input text.
        :returns: Text with at most ``max_tokens`` tokens.
        """
        if not text:
            return ''
        with_special = await self._tokenize(text, add_special_tokens=True)
        if len(with_special) <= self.max_tokens:
            return text
        plain = await self._tokenize(text, add_special_tokens=False)
        num_special_tokens = len(with_special) - len(plain)
        text_budget = self.max_tokens - num_special_tokens
        if text_budget <= 0:
            return ''
        truncated = await self._detokenize(plain[:text_budget])
        logger.debug(
            f"Remote tokenizer '{self.model_name}' truncated text "
            f"from {len(plain)} to {text_budget} tokens"
        )
        return truncated


class EmbedderOpenAI(Embedder):
    """
    Adapts :class:`CachedAsyncOpenAI` to the :class:`Embedder` interface.
    
    Supports API-level batching: texts are grouped into sub-batches and
    sent to the ``/embeddings`` endpoint as ``input=[text1, text2, ...]``,
    dramatically reducing the number of HTTP requests compared to one
    request per text.
    
    All input texts are automatically truncated to the embedding model's
    context window before being sent to the API.  The token limit and
    tokenizer are configured via constructor parameters (per-instance
    override) or :class:`GlobalSettings` defaults.

    :param client: OpenAI-compatible backend client.
    :param model_name: Embedding model identifier.
    :param dim: Embedding dimension. If ``None``, it is auto-detected on the
        first call to :meth:`initialize` by sending a probe request.
    :param batch_size: Maximum number of texts per single API call.
        The OpenAI ``/embeddings`` endpoint accepts up to 2048 inputs.
        Defaults to 500.
    :param max_concurrent_batches: Maximum number of batch API calls in
        flight simultaneously.  Controls peak concurrency and prevents
        connection-pool exhaustion.  Defaults to 5.
    :param embedder_token_limit: Maximum number of tokens per input text.
        Overrides ``Settings.embedder_token_limit`` when provided.
    :param tokenizer_backend: Tokenizer backend (``"tiktoken"``,
        ``"local"`` or ``"vllm"``).  ``"vllm"`` tokenizes through the
        vLLM server's ``/v1/tokenize`` and ``/v1/detokenize`` endpoints
        instead of a local tokenizer.  Overrides
        ``Settings.tokenizer_embedder_backend`` when provided.
    :param tokenizer_name: Tokenizer model identifier (e.g.
        ``"text-embedding-3-large"``).  For the ``"vllm"`` backend the
        served model name is used when omitted.  Overrides
        ``Settings.tokenizer_embedder_name`` when provided.
    :param kwargs: Default kwargs merged into each ``embed_text`` call.
    
    Example:
    ```
    embedder = EmbedderOpenAI(
        client=CachedAsyncOpenAI(),
        model_name='my-embedding-model',
        batch_size=500,
        max_concurrent_batches=5,
    )
    await embedder.initialize()  # auto-detects dim if not provided

    # Embedding model served by vLLM (OpenAI-compatible API)
    vllm_embedder = EmbedderOpenAI(
        client=CachedAsyncOpenAI(base_url='http://127.0.0.1:8000/v1'),
        model_name='BAAI/bge-m3',
        dim=1024,
        embedder_token_limit=8192,
        tokenizer_backend='vllm',
    )
    ```
    """
    
    def __init__(
        self,
        client: CachedAsyncOpenAI,
        model_name: str,
        dim: int | None = None,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        max_concurrent_batches: int = DEFAULT_MAX_CONCURRENT_EMBED_BATCHES,
        embedder_token_limit: int | None = None,
        tokenizer_backend: Literal["tiktoken", "local", "vllm"] | None = None,
        tokenizer_name: str | None = None,
        **kwargs: Any,
    ):
        self.client = client
        self.model_name = model_name
        self.kwargs = kwargs
        self._dim = dim
        self.batch_size = batch_size
        self.max_concurrent_batches = max_concurrent_batches
        self._semaphore = asyncio.Semaphore(max_concurrent_batches)
        max_tokens = embedder_token_limit if embedder_token_limit is not None else Settings.embedder_token_limit
        backend = tokenizer_backend or Settings.tokenizer_embedder_backend
        if backend == 'vllm':
            self._truncator: TokenTruncation | RemoteTokenTruncator = RemoteTokenTruncator(
                client=client,
                model_name=tokenizer_name or model_name,
                max_tokens=max_tokens,
            )
        else:
            self._truncator = TokenTruncation(
                model_id=tokenizer_name or Settings.tokenizer_embedder_name,
                tokenizer_type=backend,
                max_tokens=max_tokens,
            )

    async def initialize(self) -> None:
        """
        Auto-detect embedding dimension if not explicitly provided.

        Sends a single probe request and stores the resulting vector length
        as ``self._dim``.  Safe to call multiple times — subsequent calls are
        no-ops when ``dim`` is already known.
        """
        if self._dim is not None:
            return
        probe = await self.embed_text("probe")
        self._dim = len(probe)
        logger.debug(
            f"Auto-detected embedding dim={self._dim} "
            f"for model '{self.model_name}'"
        )
    
    async def _truncated(self, text: str) -> str:
        truncator = self._truncator
        if isinstance(truncator, RemoteTokenTruncator):
            return await truncator(text)
        return truncator(text)

    @override
    async def embed_text(
        self,
        text: str,
        **kwargs: Any,
    ) -> list[float] | FLOATS:
        """
        Forwards embedding request.

        :param text: Input text to embed.
        :param kwargs: Per-call kwargs merged with constructor kwargs.
            Per-call values override constructor defaults on conflicts.
        :returns: Embedding vector.
        """
        text = await self._truncated(text)
        return await self.client.embed_text(
            model_name=self.model_name,
            text=text,
            **(self.kwargs | kwargs),
        )

    @override
    async def batch_embed_text(
        self,
        texts: list[str],
        desc: str | None = None,
        **kwargs: Any,
    ) -> list[list[float]] | FLOATS:
        """
        Computes embeddings for multiple texts using API-level batching.

        Texts are split into sub-batches of ``batch_size`` and sent to
        the ``/embeddings`` endpoint as ``input=[t1, t2, ...]``.  A
        semaphore limits the number of concurrent batch API calls to
        ``max_concurrent_batches``.

        If a sub-batch fails after all retries, its texts are logged and
        the remaining sub-batches continue to be processed.  At the end,
        the first encountered exception is re-raised so that callers are
        aware of partial failure.

        :param texts: List of input texts.
        :param desc: Optional tqdm progress description.
        :param kwargs: Extra kwargs forwarded to each API call.
        :returns: Embeddings in the same order as input texts.
        """
        logger.debug(f'Calling batch_embed_text with size {len(texts)}')
        merged_kwargs = self.kwargs | kwargs

        async def _trunc_one(text: str) -> str:
            async with self._semaphore:
                return await self._truncated(text)

        truncated = await asyncio.gather(*(_trunc_one(t) for t in texts))

        sub_batches: list[list[str]] = [
            truncated[i:i + self.batch_size]
            for i in range(0, len(truncated), self.batch_size)
        ]

        first_error: Exception | None = None

        async def _process_batch(batch: list[str]) -> list[list[float] | FLOATS]:
            nonlocal first_error
            async with self._semaphore:
                try:
                    return await self.client.embed_texts(
                        model_name=self.model_name,
                        texts=batch,
                        **merged_kwargs,
                    )
                except Exception as e:
                    logger.warning(
                        f'Embedding sub-batch of {len(batch)} texts failed: '
                        f'{e.__class__.__name__}: {e}'
                    )
                    if first_error is None:
                        first_error = e
                    return [[] for _ in batch]

        batch_results = await tqdm_asyncio.gather(*[
            _process_batch(batch)
            for batch in sub_batches
        ], desc=desc)

        results: list[list[float] | FLOATS] = []
        for batch_result in batch_results:
            results.extend(batch_result)

        if first_error is not None:
            raise first_error

        return cast("list[list[float]] | FLOATS", results)
    
    @property
    @override
    def dim(self) -> int:
        """
        Returns embedding dimension.

        :raises RuntimeError: If ``dim`` was not provided and
            :meth:`initialize` has not been called yet.
        """
        if self._dim is None:
            raise RuntimeError(
                "Embedding dimension is not set. "
                "Either pass dim= to the constructor or call "
                "await embedder.initialize() first."
            )
        return self._dim
