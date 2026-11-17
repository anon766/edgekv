"""A stand-in for vLLM's OpenAI-compatible server, for tests without a GPU.

Implements just what the runner uses: POST /v1/chat/completions (SSE stream with
return_token_ids and a final usage block carrying prompt_tokens_details.cached_tokens),
POST /tokenize (messages), GET /v1/models, GET /metrics. Tokens are whitespace words hashed to
ints; the prefix cache is `edgekv.calib.apc_sim.VllmPrefixCache` (16-token blocks, LRU), so the
cached-token numbers obey the same rules the real engine does. Structured outputs are
answered by a tiny rule: channel decisions -> continue unless an anomaly string is present
(-> flag) or soh < 80 (-> stop); round plans -> first n candidates; checkpoints -> fixed."""
from __future__ import annotations

import json
import re
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from edgekv.calib.apc_sim import VllmPrefixCache
from edgekv.traces.hashing import block_hashes


def _ids(text: str) -> list[int]:
    return [zlib.crc32(w.encode()) & 0x7FFFFFFF for w in text.split()]


def render_messages(messages: list[dict]) -> str:
    # a deterministic chat template; each turn adds a header token so prefixes are stable
    return "".join(f"<|{m['role']}|> {m['content']} <|end|> " for m in messages) + "<|assistant|> "


def _decide(messages: list[dict], schema_name: str) -> str:
    last = messages[-1]["content"] if messages else ""
    if schema_name == "channel_decision":
        m = re.search(r'"anomalies":\[([^\]]*)\]', last)
        if m and m.group(1).strip():
            return json.dumps({"action": "flag", "reason": "anomaly reported", "confidence": 0.9})
        m = re.search(r'"soh_pct":([0-9.]+)', last)
        if m and float(m.group(1)) < 80.0:
            return json.dumps({"action": "stop", "reason": "end of life", "confidence": 0.95})
        return json.dumps({"action": "continue", "reason": "normal ageing", "confidence": 0.8})
    if schema_name == "round_plan":
        m = re.search(r"BO candidates \(sampled lifetimes\): (\[.*?\])\nChoose (\d+)", last, re.DOTALL)
        if m:
            cands = json.loads(m.group(1))
            n = int(m.group(2))
            return json.dumps({"protocols": [c["protocol"] for c in cands][:n], "justification": "top sampled lifetimes"})
        return json.dumps({"protocols": [], "justification": "none"})
    return json.dumps({"summary": "campaign proceeding", "channels_of_concern": []})


class FakeVLLM:
    def __init__(self, port: int = 0, num_blocks: int = 4096, block_size: int = 16, latency_s: float = 0.0,
                 per_token_s: float = 0.0):
        self.cache = VllmPrefixCache(num_blocks, block_size)
        self.bs = block_size
        self.latency_s = latency_s
        self.per_token_s = per_token_s
        self.queries = 0
        self.hits = 0
        self.requests = 0
        self.kv_transfer_params: list[dict] = []     # what each /v1/completions request declared (simdrive)
        self.lock = threading.Lock()
        srv = self
        model_name = "fake"

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self._json(200, {"data": [{"id": model_name}]})
                if self.path == "/metrics":
                    body = (f'vllm:prefix_cache_queries_total{{model_name="{model_name}"}} {srv.queries}\n'
                            f'vllm:prefix_cache_hits_total{{model_name="{model_name}"}} {srv.hits}\n'
                            f'vllm:num_preemptions_total{{model_name="{model_name}"}} 0\n'
                            f'vllm:gpu_cache_usage_perc{{model_name="{model_name}"}} {srv.cache_usage()}\n'
                            f'vllm:num_requests_running{{model_name="{model_name}"}} 0\n').encode()
                    self.send_response(200); self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                    return
                self._json(404, {"error": "no"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/tokenize":
                    return self._json(200, {"tokens": _ids(render_messages(body["messages"])), "count": 0})
                if self.path == "/v1/completions" and isinstance(body.get("prompt"), list):
                    # token-id prompt (the open-loop replay): echo max_tokens synthetic tokens
                    prompt_ids = list(body["prompt"])
                    n_out = int(body.get("max_tokens", 1))
                    with srv.lock:
                        srv.kv_transfer_params.append({"request_id": self.headers.get("X-Request-Id"),
                                                       "t": time.time(), "max_tokens": n_out, "prompt_len": len(prompt_ids),
                                                       **(body.get("kv_transfer_params") or {})})
                    out_ids = [900_000 + (sum(prompt_ids) + i) % 1000 for i in range(n_out)]
                    text = " ".join(f"t{i}" for i in range(n_out))
                    completion = True
                elif self.path != "/v1/chat/completions":
                    return self._json(404, {"error": "no"})
                else:
                    completion = False
                    messages = body["messages"]
                    prompt_ids = _ids(render_messages(messages))
                    schema_name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
                    text = _decide(messages, schema_name)
                    out_ids = _ids(text)
                with srv.lock:
                    cached = srv.lookup_and_insert(prompt_ids, out_ids)
                    srv.queries += len(prompt_ids) // srv.bs
                    srv.hits += cached // srv.bs
                    srv.requests += 1
                time.sleep(srv.latency_s + srv.per_token_s * (len(prompt_ids) - cached))
                rid = f"chatcmpl-{srv.requests}"
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()

                def send(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n"); self.wfile.flush()
                if completion:
                    for i, (w, tid) in enumerate(zip(text.split(), out_ids)):
                        send({"id": rid, "object": "text_completion",
                              "choices": [{"index": 0, "text": (" " if i else "") + w, "token_ids": [tid], "finish_reason": None}]})
                    send({"id": rid, "object": "text_completion", "choices": [{"index": 0, "text": "", "finish_reason": "length"}]})
                else:
                    send({"id": rid, "object": "chat.completion.chunk", "prompt_token_ids": prompt_ids,
                          "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
                    for i, (w, tid) in enumerate(zip(text.split(), out_ids)):
                        send({"id": rid, "object": "chat.completion.chunk",
                              "choices": [{"index": 0, "delta": {"content": (" " if i else "") + w}, "token_ids": [tid],
                                           "finish_reason": None}]})
                    send({"id": rid, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                send({"id": rid, "object": "chat.completion.chunk", "choices": [],
                      "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": len(out_ids),
                                "total_tokens": len(prompt_ids) + len(out_ids),
                                "prompt_tokens_details": {"cached_tokens": cached}}})
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def cache_usage(self) -> float:
        n = len(self.cache.slot_key)
        return (n - len(self.cache.free)) / n if n else 0.0

    def lookup_and_insert(self, prompt_ids: list[int], out_ids: list[int]) -> int:
        """Serve one request through the vLLM prefix-cache model: chained block keys over the
        full computed token sequence (prompt + output minus the last sampled token)."""
        bs = self.bs
        n_prompt, n_out = len(prompt_ids), len(out_ids)
        computed = n_prompt + max(n_out, 1) - 1
        chain = [(h,) for h in block_hashes((prompt_ids + out_ids)[:computed], bs)]
        prompt_keys = chain[: n_prompt // bs]
        out_keys = chain[len(prompt_keys):]
        return self.cache.run_request(prompt_keys, n_prompt, out_keys, n_out)

    def start(self) -> FakeVLLM:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"
