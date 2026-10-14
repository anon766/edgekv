"""The agents' connection to the serving engine: an OpenAI-compatible chat endpoint (vLLM 0.29).

Everything the recorder needs is asked of the server itself, so the recording is a measurement
of the engine and not of our bookkeeping:
  - `stream=True` + `stream_options.include_usage`: first-token time and the final usage block
  - `return_token_ids=True`: the exact prompt and output token ids the engine used (vLLM 0.29
    supports this on chat completions), from which block hashes are computed
  - `usage.prompt_tokens_details.cached_tokens` (needs `--enable-prompt-tokens-details`):
    the engine's own count of prefix-cache hits
  - `/tokenize` with the same messages: a parity cross-check, not the primary count
Structured outputs use `response_format={"type":"json_schema",...}` (vLLM guided decoding).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


def parse_json_lenient(text: str) -> dict | None:
    """json.loads, then two repairs for what a grammar-constrained Qwen2.5 actually emits:
    (1) the first JSON object followed by anything; (2) an object whose closing braces never
    came because the model ran out of tokens emitting whitespace (smoke 14032055: a valid
    body, then tabs until max_tokens, finish_reason=length). Returns None if neither works."""
    try:
        v = json.loads(text)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    s = text.strip()
    try:
        v, _ = json.JSONDecoder().raw_decode(s)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    if s.count('"') % 2 == 1:
        s += '"'
    s += "}" * max(0, s.count("{") - s.count("}"))
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


@dataclass
class ChatResult:
    text: str
    parsed: dict | None
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None
    ttft_s: float
    latency_s: float
    submit_wall: float
    first_token_wall: float | None
    done_wall: float
    finish_reason: str | None
    request_id: str | None
    raw_usage: dict = field(default_factory=dict)
    error: str | None = None


def canonical_messages_sha(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ChatClient:
    def __init__(self, base_url: str, model: str, timeout_s: float = 1800.0, max_inflight: int | None = None):
        self.base = base_url.rstrip("/")
        self.model = model
        self.timeout = httpx.Timeout(timeout_s, connect=30.0)
        self._client = httpx.AsyncClient(timeout=self.timeout)
        self._sem = asyncio.Semaphore(max_inflight) if max_inflight else None

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, messages: list[dict], *, json_schema: dict | None = None, schema_name: str = "out",
                   max_tokens: int = 128, temperature: float = 0.0, seed: int = 0,
                   extra_body: dict | None = None, request_id: str | None = None) -> ChatResult:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True,
        }
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "schema": json_schema}}
        if extra_body:
            body.update(extra_body)
        headers = {"X-Request-Id": request_id} if request_id else {}
        text_parts: list[str] = []
        prompt_ids: list[int] = []
        out_ids: list[int] = []
        usage: dict = {}
        first_tok: float | None = None
        finish = None
        rid = request_id
        err = None
        if self._sem:
            await self._sem.acquire()
        submit = time.time()
        try:
            async with self._client.stream("POST", f"{self.base}/v1/chat/completions", json=body, headers=headers) as r:
                if r.status_code != 200:
                    err = f"http {r.status_code}: {(await r.aread())[:300]!r}"
                else:
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            ev = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        rid = ev.get("id", rid)
                        if ev.get("prompt_token_ids"):
                            prompt_ids = list(ev["prompt_token_ids"])
                        for ch in ev.get("choices") or []:
                            delta = ch.get("delta") or {}
                            content = delta.get("content")
                            if content:
                                if first_tok is None:
                                    first_tok = time.time()
                                text_parts.append(content)
                            if ch.get("token_ids"):
                                if first_tok is None:
                                    first_tok = time.time()
                                out_ids.extend(ch["token_ids"])
                            if ch.get("finish_reason"):
                                finish = ch["finish_reason"]
                        if ev.get("usage"):
                            usage = ev["usage"]
        except (httpx.HTTPError, OSError) as e:
            err = repr(e)
        finally:
            if self._sem:
                self._sem.release()
        done = time.time()
        text = "".join(text_parts)
        parsed = None
        if json_schema is not None and text:
            parsed = parse_json_lenient(text)
        ptd = (usage.get("prompt_tokens_details") or {}) if usage else {}
        return ChatResult(
            text=text, parsed=parsed, prompt_token_ids=prompt_ids, output_token_ids=out_ids,
            prompt_tokens=int(usage.get("prompt_tokens", len(prompt_ids)) or 0),
            completion_tokens=int(usage.get("completion_tokens", len(out_ids)) or 0),
            cached_tokens=(int(ptd["cached_tokens"]) if ptd.get("cached_tokens") is not None else None),
            ttft_s=(first_tok - submit) if first_tok else float("nan"), latency_s=done - submit,
            submit_wall=submit, first_token_wall=first_tok, done_wall=done, finish_reason=finish,
            request_id=rid, raw_usage=usage, error=err)

    async def tokenize(self, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
        r = await self._client.post(f"{self.base}/tokenize", json={"model": self.model, "messages": messages,
                                                                    "add_generation_prompt": add_generation_prompt})
        r.raise_for_status()
        return list(r.json()["tokens"])

    async def models(self) -> list[str]:
        r = await self._client.get(f"{self.base}/v1/models")
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]
