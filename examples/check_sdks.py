"""Offline adapter smoke test using real SDK entry points and an in-memory HTTP transport."""

import json

import httpx
from evidroute.demo import EXAMPLES, POLICY, SPACE, embed
from evidroute.integrations import guard_langchain, guard_llamaindex, guard_openai
from langchain_core.runnables import RunnableLambda
from llama_index.core.base.base_query_engine import BaseQueryEngine
from llama_index.core.base.response.schema import Response
from llama_index.core.callbacks import CallbackManager
from openai import OpenAI


class Echo(BaseQueryEngine):
    def _get_prompt_modules(self):
        return {}

    def _query(self, query_bundle):
        return Response(response=query_bundle.query_str)

    async def _aquery(self, query_bundle):
        return self._query(query_bundle)


def verify():
    requests = []

    def handle(request):
        requests.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"id": "test", "object": "response", "output": []})

    with OpenAI(
        api_key="offline",
        base_url="https://example.invalid/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        ask = guard_openai(client, POLICY, SPACE, embed)
        assert ask(EXAMPLES[-1], model="offline").abstain
        assert ask(EXAMPLES[0], model="offline").id == "test"
        assert requests == [EXAMPLES[0]]
    for ask in [
        guard_langchain(RunnableLambda(str), POLICY, SPACE, embed),
        guard_llamaindex(Echo(CallbackManager([])), POLICY, SPACE, embed),
    ]:
        assert ask(EXAMPLES[-1]).abstain
        assert str(ask(EXAMPLES[0])) == EXAMPLES[0]
    print("OpenAI Responses, LangChain Runnable and LlamaIndex BaseQueryEngine passed offline")


if __name__ == "__main__":
    verify()
