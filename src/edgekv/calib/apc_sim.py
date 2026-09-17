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
    python -m edgekv.calib.apc_sim --log run.jsonl --num-blocks 9362 --concurrent   # >1 in flight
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

    def begin(self, prompt_keys: list[tuple], num_prompt_tokens: int) -> tuple[int, dict]:
        """Schedule a request: longest cached prefix, then allocate the rest of the
        prompt. Returns (cached prompt tokens, handle for end())."""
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
        n_prompt_blocks = math.ceil(num_prompt_tokens / bs)
        new_slots = [self._take_slot() for _ in range(n_prompt_blocks - hit)]
        return hit * bs, {"keys": list(prompt_keys), "n_prompt": num_prompt_tokens,
                          "slots": hit_slots + new_slots, "hit": hit}

    def end(self, h: dict, output_keys: list[tuple], num_output_tokens: int) -> None:
        """Finish a request: allocate its output blocks, hash the full blocks it
        computed, free everything tail-first."""
        bs = self.bs
        computed = h["n_prompt"] + max(num_output_tokens, 1) - 1   # last token: sampled, not computed
        n_full = computed // bs
        n_total = math.ceil(computed / bs)
        slots = h["slots"]
        if n_total > len(slots):
            slots += [self._take_slot() for _ in range(n_total - len(slots))]
        elif n_total < len(slots):           # prompt block over-allocated (cannot happen; keep safe)
            for sl in slots[n_total:]:
                self.free[sl] = None
                self.free.move_to_end(sl, last=False)
            slots = slots[:n_total]
        chain = h["keys"] + output_keys
        assert len(chain) == n_full, (len(chain), n_full)
        hashed, partial = slots[:n_full], slots[n_full:]
        for slot, k in zip(hashed[h["hit"]:], chain[h["hit"]:], strict=True):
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

    def run_request(self, prompt_keys: list[tuple], num_prompt_tokens: int,
                    output_keys: list[tuple], num_output_tokens: int) -> int:
        """Serve one request to completion (one in flight). Returns cached prompt tokens."""
        cached, h = self.begin(prompt_keys, num_prompt_tokens)
        self.end(h, output_keys, num_output_tokens)
        return cached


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


def _summarise(rows: list[dict], num_blocks: int, bs: int, evictions: int) -> dict:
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
        "sim_evictions": evictions, "per_round": rows,
    }


def _row(r: dict, sid: str, n_prompt: int, sim_cached: int) -> dict:
    return {"session_id": sid, "round_idx": r["round_idx"], "prompt_len": n_prompt,
            "server_cached": r.get("server_cached_prompt_tokens"), "sim_cached": sim_cached}


def replay(records: list[dict], num_blocks: int, bs: int) -> dict:
    """One request in flight: each record runs to completion before the next."""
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
        rows.append(_row(r, sid, n_prompt, sim_cached))
    return _summarise(rows, num_blocks, bs, cache.evictions)


def replay_concurrent(records: list[dict], num_blocks: int, bs: int) -> dict:
    """Several requests in flight: schedule at `post_timestamp` (the moment the
    request reached the server), hash + free at `complete_timestamp`. Output blocks
    are allocated at completion rather than one per 16 decoded tokens, so under
    heavy pressure the model frees slightly later than vLLM would; vLLM's own
    preemptions (see metrics_after.txt) are not modelled at all."""
    cache = VllmPrefixCache(num_blocks, bs)
    chains: dict[str, SessionChain] = {}
    events = []
    for i, r in enumerate(records):
        t0 = r.get("post_timestamp") or r["submit_timestamp"]
        events.append((t0, 1, i, "begin"))
        events.append((r["complete_timestamp"], 0, i, "end"))   # ends sort before begins at a tie
    events.sort()
    rows: dict[int, dict] = {}
    handles: dict[int, tuple] = {}
    for _, _, i, kind in events:
        r = records[i]
        sid = str(r["session_id"])
        if kind == "begin":
            ch = chains.setdefault(sid, SessionChain(sid, bs))
            keys, n_prompt = ch.prompt(int(r["prefix_len"]), int(r["input_len"]))
            assert n_prompt == int(r["prompt_len"]), (n_prompt, r["prompt_len"])
            cached, h = cache.begin(keys, n_prompt)
            n_out = int(r.get("output_len_actual") or 0)
            out_keys = ch.finish(keys, n_prompt, n_out)   # next round of this session can't
            handles[i] = (h, out_keys, n_out)              # start before this one completes
            rows[i] = _row(r, sid, n_prompt, cached)
        else:
            h, out_keys, n_out = handles.pop(i)
            cache.end(h, out_keys, n_out)
    return _summarise([rows[i] for i in range(len(records))], num_blocks, bs, cache.evictions)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="session_runner JSONL log")
    ap.add_argument("--num-blocks", type=int, required=True,
                    help="vLLM's GPU KV cache blocks ('GPU KV cache size: N tokens' / block_size)")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--out", default="", help="write the full result JSON here")
    ap.add_argument("--concurrent", action="store_true",
                    help="requests overlap (runner --max-active-sessions > 1): replay by timestamp")
    a = ap.parse_args()
    with open(a.log) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = [r for r in recs if r.get("status") in ("SUCCESS", "ok") or r.get("server_prompt_tokens")]
    recs.sort(key=lambda r: r.get("submit_timestamp", 0.0))
    res = (replay_concurrent if a.concurrent else replay)(recs, a.num_blocks, a.block_size)
    summary = {k: v for k, v in res.items() if k != "per_round"}
    print(json.dumps(summary, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
