# Use your existing client

Install EvidRoute first. The adapters import no provider SDK. Each synchronous call embeds one text query, checks the fixed authorized space and returns a `Decision` with `state == "NoEvidence"` if blocked. Otherwise it returns the client result unchanged. A passed check can trigger network traffic and provider charges. Embedding itself can also involve a network request if you use a remote encoder.

With your own initialized clients, `guard`, `space` and `embed`, construct one adapter per access scope.

```python
from evidroute.integrations import guard_openai
ask = guard_openai(client, guard, space, embed)
```

Call `ask(question, model=model_name)` to use OpenAI Responses.

```python
from evidroute.integrations import guard_langchain
ask = guard_langchain(runnable, guard, space, embed)
```

Call `ask(question)` for a text-input LangChain Runnable.

```python
from evidroute.integrations import guard_llamaindex
ask = guard_llamaindex(engine, guard, space, embed)
```

Call `ask(question)` for a LlamaIndex query engine. Treat errors as blocked calls. Use the same retrieval scope as your model and validate the output separately. These adapters do not inject context, validate client kwargs or authorize tools. Do not use them as a security boundary for arbitrary SDK calls.

To exercise the three interfaces with local test doubles and real SDK classes on Python 3.12, run `python -m pip install '.[sdk-tests]'` and `python examples/check_sdks.py`. The OpenAI test uses an in-memory HTTP transport.

## Interactive demo

```sh
python examples/quickstart_demo.py
python -m pip install -r examples/demo-requirements.txt '.[demo]'
python examples/app.py
```

The optional web stack builds a [pinned Pillow security fix](../SECURITY.md#optional-components) from source. Install a C compiler, zlib and JPEG development headers first. Use a separate Python 3.12 environment.

Try “Day ticket price?” and “Student discount on monthly pass?”. The fixed word vectors make the decision inspectable. This fixture has no LLM and no financial or travel data feed.

For a [Gradio Space](https://huggingface.co/docs/hub/spaces-sdks-gradio), extract the Linux CI artifact named `transit-desk`, then unpack `evidroute-space.zip` into a new Space repository. It includes the Linux wheel, text-only app, SDK metadata and local dependency entry. To build that ZIP on Linux x86_64, use `python examples/space.py target/wheels/evidroute-1.1.0-*.whl evidroute-space.zip`. Private prompts must stay out of public demos.
