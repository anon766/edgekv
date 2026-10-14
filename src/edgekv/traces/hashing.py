"""Block hashing for prompts, shared by the trace generators and the simulator bridge.

vLLM's prefix cache keys a block by the hash of its tokens AND its parent block's hash, so
two blocks are equal only when everything before them is too, and a trailing partial block
is never cached. We reproduce that structure (not vLLM's exact hash function) so that
"prompt B starts with prompt A" implies "hashes(B) starts with hashes(A)". Lifted from
labgen/agent_runner.py on the labgen-stateful-context branch so that the runner, the
converter and the tests share one definition.
"""
from __future__ import annotations

import zlib
from collections.abc import Sequence


def block_hashes(token_ids: Sequence[int], tok_per_block: int) -> list[int]:
    """Chained hashes of the FULL blocks of a token sequence; the partial tail gets none."""
    out: list[int] = []
    prev = 0
    for i in range(0, len(token_ids) - tok_per_block + 1, tok_per_block):
        chunk = token_ids[i:i + tok_per_block]
        prev = zlib.crc32(b"".join((x & 0xFFFFFFFF).to_bytes(4, "little", signed=False)
                                   for x in chunk), prev)
        out.append(prev)
    return out


def common_prefix_blocks(a: Sequence[int], b: Sequence[int]) -> int:
    """Number of leading block hashes two chains share."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def common_prefix_tokens(a: Sequence[int], b: Sequence[int], tok_per_block: int) -> int:
    """Tokens of `b` that a cache keyed on full `tok_per_block` blocks would already hold
    after serving `a` (ignoring capacity): the shared full-block prefix, in tokens."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return (n // tok_per_block) * tok_per_block
