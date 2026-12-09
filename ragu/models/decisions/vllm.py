"""One-token predicate decisions using vLLM Chat Completions."""

import asyncio
import math
from collections.abc import Sequence

from openai import AsyncOpenAI

from ragu.models.decisions._schemas import _Request
from ragu.models.decisions.types import (
    DecisionQuestion,
    DecisionResult,
    DecisionState,
    PredicateAnswer,
    PredicateQuestion,
)


class VLLMDecisionClient:
    """Evaluate one predicate per call using explicit Yes/No token logprobs.

    The caller owns the supplied OpenAI client and configures its base URL,
    timeouts, and retries. The server must support targeted chat logprobs and
    serve raw log probabilities. Token IDs must identify the two answer labels
    at the first response position in the served model's chat template.

    :param client: Caller-owned SDK client targeting vLLM's ``/v1`` API.
    :param yes_token_id: Vocabulary ID for the one-token answer ``Yes``.
    :param no_token_id: Vocabulary ID for the one-token answer ``No``.
    :param max_concurrent: Maximum number of concurrent requests.
    """

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        yes_token_id: int,
        no_token_id: int,
        max_concurrent: int = 32,
    ) -> None:
        token_ids = (yes_token_id, no_token_id)
        if any(type(token_id) is not int or token_id < 0 for token_id in token_ids):
            raise ValueError('Yes and No token IDs must be non-negative integers')
        if yes_token_id == no_token_id:
            raise ValueError('Yes and No token IDs must be distinct')
        if type(max_concurrent) is not int or max_concurrent < 1:
            raise ValueError('max_concurrent must be a positive integer')
        self.client = client
        self._token_ids = token_ids
        self._slots = asyncio.Semaphore(max_concurrent)

    async def decide(
        self,
        model_name: str,
        *,
        state: DecisionState,
        questions: Sequence[DecisionQuestion],
    ) -> DecisionResult:
        """Return the probability of Yes normalized over the two answer tokens.

        :param model_name: Generation model name served by vLLM.
        :param state: Non-empty text. Structured state can be serialized as JSON.
        :param questions: A sequence containing exactly one predicate question.
        :return: Typed predicate answer and available Chat Completions metadata.
        :raises ValueError: If the input or targeted logprobs are invalid.
        """
        if not isinstance(state, str):
            raise ValueError('vLLM Decisions state must be a text string')
        if len(questions) != 1 or not isinstance(questions[0], PredicateQuestion):
            raise ValueError('vLLM Decisions requires exactly one PredicateQuestion')
        _Request.model_validate(
            {'model_name': model_name, 'state': state, 'questions': questions},
            context={'protocol': 'vllm'},
        )
        question = questions[0]
        prompt = (
            f'State:\n{state}\n\nQuestion:\n{question.instructions}\n\n'
            'Answer with exactly one word: Yes or No.'
        )
        async with self._slots:
            response = await self.client.chat.completions.create(
                model=model_name,
                messages=[{'role': 'user', 'content': prompt}],
                max_completion_tokens=1,
                n=1,
                temperature=0.0,
                logprobs=True,
                extra_body={
                    'logprob_token_ids': list(self._token_ids),
                    'allowed_token_ids': list(self._token_ids),
                    'return_tokens_as_token_ids': True,
                    'chat_template_kwargs': {'enable_thinking': False},
                },
            )

        logprobs = response.choices[0].logprobs if len(response.choices) == 1 else None
        content = logprobs.content if logprobs is not None else None
        if content is None or len(content) != 1:
            raise ValueError('vLLM Decisions expected logprobs for one generated token')
        probabilities = {entry.token: entry.logprob for entry in content[0].top_logprobs}
        yes_label, no_label = (f'token_id:{token_id}' for token_id in self._token_ids)
        if yes_label not in probabilities or no_label not in probabilities:
            raise ValueError('vLLM Decisions response is missing targeted Yes/No logprobs')
        yes, no = probabilities[yes_label], probabilities[no_label]
        if not (math.isfinite(yes) and math.isfinite(no)) or max(yes, no) > 0:
            raise ValueError('vLLM Decisions requires finite Yes/No log probabilities')
        shift = max(yes, no)
        yes_weight, no_weight = math.exp(yes - shift), math.exp(no - shift)
        return DecisionResult(
            answers={question.name: PredicateAnswer(yes_weight / (yes_weight + no_weight))},
            requested_model=model_name,
            resolved_model=response.model,
            provider='vllm',
            id=response.id,
            usage=response.usage.model_dump(mode='json', exclude_none=True) if response.usage else None,
        )
