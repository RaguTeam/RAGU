"""Exercise vLLM predicate requests and targeted token logprob responses."""

import json

import pytest
from openai import AsyncOpenAI

from ragu.models.decisions.types import ChoiceQuestion, PredicateAnswer, PredicateQuestion
from ragu.models.decisions.vllm import VLLMDecisionClient


@pytest.fixture
def sdk_http():
    return pytest.importorskip('httpx2')


def completion(scores):
    return {
        'id': 'chatcmpl-test',
        'model': 'served-gemma',
        'created': 0,
        'object': 'chat.completion',
        'choices': [{
            'index': 0,
            'finish_reason': 'length',
            'message': {'role': 'assistant', 'content': 'Yes'},
            'logprobs': {'content': [{
                'token': 'token_id:10',
                'logprob': -2.0,
                'top_logprobs': [
                    {'token': token, 'logprob': score} for token, score in scores.items()
                ],
            }]},
        }],
        'usage': {'prompt_tokens': 90, 'completion_tokens': 1, 'total_tokens': 91},
    }


@pytest.mark.parametrize(('yes', 'no', 'expected'), [
    (-1000.0, -1001.0, 0.7310585786),
    (-1000.0, -1000.0, 0.5),
    (-1.0, -1001.0, 1.0),
    (-1001.0, -1.0, 0.0),
])
async def test_targeted_chat_request_and_stable_probability(sdk_http, yes, no, expected):
    state = '{"query":"What is insulin?","summary":"Insulin is a hormone."}'

    def handle(request):
        assert request.url.path == '/prefix/v1/chat/completions'
        body = json.loads(request.content)
        assert body['model'] == 'gemma'
        assert body['max_completion_tokens'] == body['n'] == 1
        assert body['temperature'] == 0.0
        assert body['logprobs'] is True
        assert body['logprob_token_ids'] == body['allowed_token_ids'] == [10, 20]
        assert body['return_tokens_as_token_ids'] is True
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        assert body['messages'] == [{
            'role': 'user',
            'content': f'State:\n{state}\n\nQuestion:\nIs the report useful?\n\n'
            'Answer with exactly one word: Yes or No.',
        }]
        return sdk_http.Response(200, json=completion({'token_id:20': no, 'token_id:10': yes}))

    async with AsyncOpenAI(
        api_key='test',
        base_url='https://vllm.example/prefix/v1',
        http_client=sdk_http.AsyncClient(transport=sdk_http.MockTransport(handle)),
    ) as sdk:
        client = VLLMDecisionClient(sdk, yes_token_id=10, no_token_id=20)
        result = await client.decide(
            'gemma', state=state, questions=[PredicateQuestion('relevant', 'Is the report useful?')],
        )
        assert result.requested_model == 'gemma'
        assert result.resolved_model == 'served-gemma'
        assert result.provider == 'vllm'
        assert result.id == 'chatcmpl-test'
        assert result.usage is not None and result.usage['completion_tokens'] == 1
        assert list(result.answers) == ['relevant']
        answer = result.answers['relevant']
        assert isinstance(answer, PredicateAnswer)
        assert answer.probability == pytest.approx(expected)
        assert not sdk.is_closed()


@pytest.mark.parametrize(('scores', 'error'), [
    ({'token_id:10': -1.0}, 'missing targeted Yes/No logprobs'),
    ({'token_id:10': 1.0, 'token_id:20': -1.0}, 'finite Yes/No log probabilities'),
])
async def test_invalid_targeted_logprobs_fail(sdk_http, scores, error):
    def handle(request):
        return sdk_http.Response(200, json=completion(scores))

    async with AsyncOpenAI(
        api_key='test', http_client=sdk_http.AsyncClient(transport=sdk_http.MockTransport(handle)),
    ) as sdk:
        client = VLLMDecisionClient(sdk, yes_token_id=10, no_token_id=20)
        with pytest.raises(ValueError, match=error):
            await client.decide('gemma', state='a report', questions=[PredicateQuestion('q', 'True?')])


async def test_adapter_rejects_unsupported_inputs(sdk_http):
    def handle(request):
        pytest.fail('invalid input reached vLLM')

    async with AsyncOpenAI(
        api_key='test', http_client=sdk_http.AsyncClient(transport=sdk_http.MockTransport(handle)),
    ) as sdk:
        with pytest.raises(ValueError, match='distinct'):
            VLLMDecisionClient(sdk, yes_token_id=10, no_token_id=10)
        with pytest.raises(ValueError, match='max_concurrent'):
            VLLMDecisionClient(sdk, yes_token_id=10, no_token_id=20, max_concurrent=0)
        client = VLLMDecisionClient(sdk, yes_token_id=10, no_token_id=20)
        predicate = PredicateQuestion('q', 'True?')
        with pytest.raises(ValueError, match='exactly one PredicateQuestion'):
            await client.decide('gemma', state='a report', questions=[predicate, predicate])
        with pytest.raises(ValueError, match='exactly one PredicateQuestion'):
            await client.decide('gemma', state='a report', questions=[ChoiceQuestion('q', 'Which?', [])])
        with pytest.raises(ValueError, match='text string'):
            await client.decide('gemma', state={'report': 'text'}, questions=[predicate])
