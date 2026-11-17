# EdgeKV client decorator

`edgekv_client` is a framework-agnostic package for annotating plain sync and
async tool functions. It has no vLLM imports.

```python
from edgekv_client import EdgeKVClient, edgekv_request_args, edgekv_session, edgekv_tool

client = EdgeKVClient(base_url="http://localhost:8000")


@edgekv_tool(duration_s=lambda url, **kwargs: 2.0 if "cache" in url else 30.0)
async def fetch(url: str, **kwargs): ...


with edgekv_session("session-42", client=client):
    # Run the agent loop. Each decorated tool emits start and end events.
    ...
    extra_body = edgekv_request_args()
    # Pass extra_body to the next OpenAI-compatible request.
```

`vllm_xargs` contains only flat scalar values: session ID, turn index, count of
tools in the preceding wait, and declared/actual wait durations. Duration
callables and optional bucket functions run locally; raw tool arguments are
never sent to the engine.

`RecordingEventSink` supports local tests. `HttpEventSink` posts to
`/edgekv/tool_start` and `/edgekv/tool_end` on the vLLM API server, using a
bounded worker queue and waiting up to two seconds for the start-event response
before invoking the tool. Run vLLM with `--scheduling-policy edgekv`; the
scheduler records tool start/end events and the declared return estimate. If
event delivery fails or times out, the decorator logs the failure and proceeds
with the tool call.

The event path records timing for the scheduler. KV offload and prefetch are not
triggered by these events yet; no KV connector is involved.

The session context propagates to asyncio tasks and `asyncio.to_thread`. A
plain `threading.Thread` or `ThreadPoolExecutor` does not inherit context
automatically; create its target with `copy_context_callable(...)`:

```python
thread = threading.Thread(target=copy_context_callable(tool, arg))
thread.start()
```

If the duration declaration is missing, the client can use an in-process
per-tool exponential moving average. Declared values always take precedence.

## Driving the EdgeKV plugin (fork-free vLLM, `src/edgekv/vllm_ext`)

`edgekv_client.kv_transfer` speaks the plugin's own request contract instead of
`vllm_xargs`:

```python
from edgekv_client import DeclarationSink, edgekv_kv_transfer_params, edgekv_session, edgekv_tool

sink = DeclarationSink("http://localhost:8000", model="qwen")     # see the caveat below
with edgekv_session("lab-42", sink):
    body = {"model": "qwen", "prompt": prompt, **edgekv_kv_transfer_params(next_wait_s=None)}
    ...                                                           # the LLM call
    run_instrument()                                              # @edgekv_tool(duration_s=...)
```

- `edgekv_kv_transfer_params()` returns `{"kv_transfer_params": {session_id, ordinal,
  declared_duration_s, final, launch_wave, n_tokens, declaration_source}}` for the next
  request. The declared duration is the wait that *follows* the request, which the agent
  usually cannot know yet; it is the explicit `next_wait_s`, else the session's EMA of
  completed waits, else `EdgeKVConfig.default_wait_s` (0 = "next request follows at once",
  which the plugin treats as *retain*).
- `DeclarationSink` sends the real declaration when the decorator learns it, at `tool_start`:
  a one-token completion whose `kv_transfer_params` carries `declare: true`, the duration and
  the ordinal of the request the wait follows. It forwards every event to an `inner` sink.

**Caveat:** the plugin does not handle `declare` yet (the manager would read the control
request as the session's next request). Until that lands in `edgekv.vllm_ext.manager`, use the
request-time channel only; the sink is tested against a stub server.
