import json

import httpx
import pytest

from ragu import JevDecisionModel, TypeSafeClient


async def test_pointwise_with_refusal_and_cache():
    requests = []

    def respond(request):
        state = json.loads(request.content)["state"]
        assert state["facts"] == "facts" and state["query"] == "query"
        text = state["candidate"]
        requests.append(text)
        answer = {"type": "refusal"} if text == "refuse" else {"type": "noul", "noul": float(text)}
        return httpx.Response(200, json={"answers": {"useful": answer}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        client = TypeSafeClient("test", http_client=http, cache={})
        model = JevDecisionModel(client, "jev")
        assert (await model.a_score_pointwise("query", [])).n_calls == 0
        for _ in range(2):
            result = await model.a_score_pointwise("query", ["0", "refuse", "1"], state_context="facts", threshold=0)
            assert result.selected == ["1", "0"]
            assert [c.index for c in result.scored] == [2, 0, 1]
            assert result.degraded_count == 1 and result.n_calls == 3
        assert len(requests) == 3 and client.decision_and_chat_cache_hits == 3


async def test_network_failure_propagates():
    def fail(request):
        raise httpx.ConnectError("offline")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as http:
        client = TypeSafeClient("test", http_client=http, retry_times_sec=None)
        with pytest.raises(httpx.ConnectError):
            await JevDecisionModel(client, "jev").a_score_pointwise("query", ["candidate"])
