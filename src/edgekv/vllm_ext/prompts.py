"""Synthetic prompts for a workload that has only block hashes (AgentX).

AgentX records each request as a chain of 64-token block hashes (session-namespaced by
upstream's loader) plus the input length. We have no text, so each hash becomes the same 64
deterministic token ids every time it appears: two requests whose chains share a prefix then
share exactly that token prefix, which is what vLLM's prefix cache keys on, and the offload
chunk (64 tokens) is one AgentX block. Ids stay inside [lo, vocab - lo) to avoid special
tokens. The final block is cut (or padded with ids seeded from the last hash) to `in_tokens`.
Decoded output tokens are NOT part of the next prompt's chain (see simdrive --max-tokens).
"""
from __future__ import annotations

import random

TPB = 64


def block_ids(h: int, vocab: int, tpb: int = TPB, lo: int = 1000) -> list[int]:
    rng = random.Random(h & 0xFFFFFFFFFFFFFFFF)
    hi = vocab - lo
    return [rng.randrange(lo, hi) for _ in range(tpb)]


def synth_prompt(chain: tuple[int, ...] | list[int], in_tokens: int, vocab: int, tpb: int = TPB, lo: int = 1000) -> list[int]:
    ids: list[int] = []
    for h in chain:
        ids.extend(block_ids(h, vocab, tpb, lo))
        if len(ids) >= in_tokens:
            break
    if in_tokens > len(ids):
        tail = block_ids((chain[-1] if chain else 0) ^ 0x7A11, vocab, in_tokens - len(ids), lo)
        ids.extend(tail)
    return ids[:max(1, in_tokens)]


def chain_mismatch(chain, in_tokens: int, tpb: int = TPB) -> int:
    """|in_tokens - 64 * len(chain)|: how far the recorded length is from the chain's."""
    return abs(in_tokens - tpb * len(chain))
