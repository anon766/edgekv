"""Replay a `session_runner` JSONL log through a model of vLLM V1's prefix cache.

This is the simulator half of the APC validation gate (E1 task 4): the same
request sequence that a real vLLM server just served, pushed through a block-level
cache with vLLM's own rules, so the simulated cached-token count can be compared
with what the server reported -- per round, not just in aggregate.

Rules modelled (vLLM 0.29, `vllm/v1/core/`):
  * block-granular hashing: only FULL blocks (16 tokens) are cacheable
  * a hit is the longest resident prefix, capped so at least one prompt token is
    computed (`max_cache_hit_length = num_tokens - 1`)
  * the final sampled token is never fed back through the model, so its KV is
    never computed: a finished request has prompt + output - 1 computed tokens, and
    only full blocks of THOSE are hashed (caught by the fixture: a request ending
    exactly on a block boundary left its last block uncached)
  * on request finish, blocks are freed tail-first onto an LRU queue; the partial
    last block is never hashed and is reused first
  * eviction takes the LRU head; single request in flight (`--max-active-sessions 1`)
Prompt construction follows `session_runner`'s `PromptBuilder`: round i+1 keeps the
first `prefix_len` tokens of (prompt_i ++ output_i) and appends fresh never-repeating
tokens, so block identity is (session, block index, version) and a block's key
survives exactly while the truncation point stays past its end.

This is NOT `edgekv.sim.engine` -- that is the tiered simulator, still a stub. It
is the narrowest model that can be checked against the server; when the tiered
engine exists, run the same log through it and expect the same numbers in
`server_only` with one tier.

    python -m edgekv.calib.apc_sim --log run.jsonl --num-blocks 45875 [--block-size 16]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import OrderedDict


class VllmPrefixCache:
    def __init__(self, num_blocks: int, block_size: int = 16):
        self.bs = block_size
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.slot_key: dict[int, tuple | None] = dict.fromkeys(range(num_blocks))
        self.cached: dict[tuple, int] = {}   # key -> slot
        self.evictions = 0

    def _take_slot(self) -> int:
        if not self.free:
            raise RuntimeError("no free block: request larger than the cache")
        slot, _ = self.free.popitem(last=False)
        k = self.slot_key[slot]
        if k is not None:
            del self.cached[k]
            self.slot_key[slot] = None
            self.evictions += 1
        return slot

    def run_request(self, prompt_keys: list[tuple], num_prompt_tokens: int,
                    output_keys: list[tuple], num_output_tokens: int) -> int:
        """Serve one request to completion. Returns cached prompt tokens."""
        bs = self.bs
        max_hit_blocks = (num_prompt_tokens - 1) // bs
        hit_slots = []
        for k in prompt_keys[:max_hit_blocks]:
            s = self.cached.get(k)
            if s is None:
                break
            hit_slots.append(s)
            self.free.pop(s, None)          # referenced: not evictable while running
        hit = len(hit_slots)

        computed = num_prompt_tokens + max(num_output_tokens, 1) - 1   # last token: sampled, not computed
        n_full = computed // bs
        n_alloc = math.ceil(computed / bs) - hit
        new_slots = [self._take_slot() for _ in range(n_alloc)]

        # keys for the blocks this request will have hashed by the time it finishes:
        chain = prompt_keys + output_keys           # full blocks only; len == n_full
        assert len(chain) == n_full, (len(chain), n_full)
        ordered = hit_slots + new_slots             # chain order, partial last (if any)
        hashed, partial = ordered[:n_full], ordered[n_full:]
        for slot, k in zip(hashed[hit:], chain[hit:], strict=True):
            if k in self.cached and self.cached[k] != slot:
                continue                            # duplicate of an already-cached block
            self.slot_key[slot] = k
            self.cached[k] = slot

        # free tail-first: partial block reused first (front), hashed blocks LRU (back)
        for slot in partial:
            self.free[slot] = None
            self.free.move_to_end(slot, last=False)
        for slot in reversed(hashed):
            self.free[slot] = None                  # appended: tail of chain evicts first
        return hit * bs


class SessionChain:
    """Block keys of one session's context, following PromptBuilder exactly."""

    def __init__(self, sid: str, bs: int):
        self.sid, self.bs, self.version = sid, bs, 0
        self.keys: list[tuple] = []     # full-block keys of the current context
        self.ctx_len = 0

    def _fresh(self, idx: int) -> tuple:
        self.version += 1
        return (self.sid, idx, self.version)

    def prompt(self, prefix_len: int, input_len: int) -> tuple[list[tuple], int]:
        keep = min(prefix_len // self.bs, len(self.keys))
        n_prompt = prefix_len + input_len
        keys = self.keys[:keep] + [self._fresh(i) for i in range(keep, n_prompt // self.bs)]
        return keys, n_prompt

    def finish(self, prompt_keys: list[tuple], n_prompt: int, n_out: int) -> list[tuple]:
        computed = n_prompt + max(n_out, 1) - 1          # see VllmPrefixCache.run_request
        out_keys = [self._fresh(i) for i in range(len(prompt_keys), computed // self.bs)]
        self.keys = prompt_keys + out_keys
        self.ctx_len = n_prompt + n_out
        return out_keys


def replay(records: list[dict], num_blocks: int, bs: int) -> dict:
    cache = VllmPrefixCache(num_blocks, bs)
    chains: dict[str, SessionChain] = {}
    rows = []
    for r in records:
        sid = str(r["session_id"])
        ch = chains.setdefault(sid, SessionChain(sid, bs))
        keys, n_prompt = ch.prompt(int(r["prefix_len"]), int(r["input_len"]))
        assert n_prompt == int(r["prompt_len"]), (n_prompt, r["prompt_len"])
        n_out = int(r.get("output_len_actual") or 0)
        out_keys = ch.finish(keys, n_prompt, n_out)     # chain state advances; keys are fixed
        sim_cached = cache.run_request(keys, n_prompt, out_keys, n_out)
        rows.append({"session_id": sid, "round_idx": r["round_idx"], "prompt_len": n_prompt,
                     "server_cached": r.get("server_cached_prompt_tokens"),
                     "sim_cached": sim_cached})
    srv = [x for x in rows if x["server_cached"] is not None]
    tot_prompt = sum(x["prompt_len"] for x in srv)
    srv_hit = sum(x["server_cached"] for x in srv) / tot_prompt if tot_prompt else float("nan")
    sim_hit = sum(x["sim_cached"] for x in srv) / tot_prompt if tot_prompt else float("nan")
    exact = sum(1 for x in srv if x["sim_cached"] == x["server_cached"])
    within1 = sum(1 for x in srv if abs(x["sim_cached"] - x["server_cached"]) <= bs)
    return {
        "rounds": len(rows), "rounds_with_server_usage": len(srv),
        "num_blocks": num_blocks, "block_size": bs,
        "server_prefix_hit_rate": srv_hit, "sim_prefix_hit_rate": sim_hit,
        "delta_points": (sim_hit - srv_hit) * 100,
        "rounds_exact_match": exact, "rounds_within_one_block": within1,
        "sim_evictions": cache.evictions, "per_round": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="session_runner JSONL log")
    ap.add_argument("--num-blocks", type=int, required=True,
                    help="vLLM's GPU KV cache blocks ('GPU KV cache size: N tokens' / block_size)")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--out", default="", help="write the full result JSON here")
    a = ap.parse_args()
    with open(a.log) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = [r for r in recs if r.get("status") in ("SUCCESS", "ok") or r.get("server_prompt_tokens")]
    recs.sort(key=lambda r: r.get("submit_timestamp", 0.0))
    res = replay(recs, a.num_blocks, a.block_size)
    summary = {k: v for k, v in res.items() if k != "per_round"}
    print(json.dumps(summary, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
