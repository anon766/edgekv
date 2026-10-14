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

    def _hit_slots(self, prompt_keys: list[tuple], num_prompt_tokens: int) -> list[int]:
        max_hit_blocks = (num_prompt_tokens - 1) // self.bs
        out = []
        for k in prompt_keys[:max_hit_blocks]:
            s = self.cached.get(k)
            if s is None:
                break
            out.append(s)
        return out

    def fits(self, prompt_keys: list[tuple], num_prompt_tokens: int) -> bool:
        """Would vLLM's scheduler admit this request now? It needs a free block for
        every prompt block it cannot serve from cache; hit blocks that are sitting
        in the free queue count as free to re-reference, not as demand."""
        hit = len(self._hit_slots(prompt_keys, num_prompt_tokens))
        return math.ceil(num_prompt_tokens / self.bs) - hit <= len(self.free) - sum(
            1 for s in self._hit_slots(prompt_keys, num_prompt_tokens) if s in self.free)

    def begin(self, prompt_keys: list[tuple], num_prompt_tokens: int) -> tuple[int, dict]:
        """Schedule a request: longest cached prefix, then allocate the rest of the
        prompt. Returns (cached prompt tokens, handle for end())."""
        bs = self.bs
        hit_slots = self._hit_slots(prompt_keys, num_prompt_tokens)
        for s in hit_slots:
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

    def release(self, h: dict, chain: list[tuple]) -> None:
        """Preempt a running request: the full blocks it has computed so far are
        already hashed (vLLM caches on fill), everything it holds is freed
        tail-first, and it will be re-admitted later with whatever still hits."""
        slots = h["slots"]
        n_full = min(len(slots), len(chain))       # allocated-but-partial last block is unhashed
        hashed, partial = slots[:n_full], slots[n_full:]
        for slot, k in zip(hashed[h["hit"]:], chain[h["hit"]:n_full], strict=True):
            if k in self.cached and self.cached[k] != slot:
                continue
            self.slot_key[slot] = k
            self.cached[k] = slot
        for slot in partial:
            self.free[slot] = None
            self.free.move_to_end(slot, last=False)
        for slot in reversed(hashed):
            self.free[slot] = None
        h["slots"] = []
        h["hit"] = 0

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

    def peek(self, prefix_len: int, input_len: int) -> tuple[list[tuple], int]:
        """`prompt()` without advancing the version counter (for admission checks);
        the fresh keys are placeholders that can never be in the cache."""
        keep = min(prefix_len // self.bs, len(self.keys))
        n_prompt = prefix_len + input_len
        keys = self.keys[:keep] + [(self.sid, i, -1) for i in range(keep, n_prompt // self.bs)]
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


def _content_keys(r: dict, bs: int) -> tuple[list[tuple], list[tuple]] | None:
    """Block keys from the RECORDED token ids (the runner stores `block_hashes_16`,
    `prompt_token_ids`, `output_token_ids`), so two sessions that share a system prompt share
    keys -- as vLLM's content-hashed prefix cache does. `SessionChain` (the session_runner
    convention, also E2's) cannot express that: smoke 14032055 showed three channels hitting a
    304-token shared prefix the chain model predicted as misses. Returns (prompt_keys,
    out_keys) or None when the record has no token ids."""
    ids = r.get("prompt_token_ids")
    if not ids:
        return None
    from edgekv.traces.hashing import block_hashes
    n_prompt = int(r["prompt_len"])
    n_out = int(r.get("output_len_actual") or 0)
    keys = [("h", h) for h in (r.get("block_hashes_16") or block_hashes(ids, bs))][: n_prompt // bs]
    computed_ids = list(ids) + list(r.get("output_token_ids") or [])[: max(n_out, 1) - 1]
    all_keys = [("h", h) for h in block_hashes(computed_ids, bs)]
    return keys, all_keys[len(keys):]


def replay_concurrent(records: list[dict], num_blocks: int, bs: int,
                      prefill_tok_s: float = float("inf"), content_keys: bool = False) -> dict:
    """Several requests in flight. What the sequential replay gets for free -- WHEN a
    request's hit is computed and when its blocks are live -- now has to be
    reconstructed from the runner's client-side timestamps:

      admit    = first_token - uncached_prompt_tokens / prefill_tok_s, floored at
                 post_timestamp. vLLM computes the hit at admission, and a request
                 waits in its FCFS queue for the chunked-prefill token budget, not just
                 for blocks; the log shows "Running 1, Waiting 3, KV usage 23%".
      prefill  = uncached prompt blocks allocated linearly over [admit, first_token]
      decode   = output blocks allocated linearly over [first_token, complete]
      end      = hash + free at complete_timestamp.

    `prefill_tok_s` places admission before the first token. The default, infinity,
    admits AT the first token: on the 4-session run that matched the server on
    163/203 rounds (+0.01 pt) against 155/203 (+0.36 pt) for the physically
    motivated 7,000 tok/s, so the first-token time is the better proxy for when
    vLLM's scheduler actually computed the hit. The uncached count used for timing
    is the server's own, so this is a timing model, not a hit model. vLLM's
    preemptions are modelled the way V1 does them: when a block is needed and none is
    free, the latest-admitted other request is preempted (its computed blocks stay
    cached, its slots are freed) and re-admitted at its next event."""
    cache = VllmPrefixCache(num_blocks, bs)
    chains: dict[str, SessionChain] = {}
    events = []
    for i, r in enumerate(records):
        post = r.get("post_timestamp") or r["submit_timestamp"]
        t_first = post + (r.get("first_token_ms") or 0.0) / 1000.0
        t_end = r["complete_timestamp"]
        uncached = int(r["prompt_len"]) - int(r.get("server_cached_prompt_tokens") or 0)
        t_adm = max(post, t_first - uncached / prefill_tok_s)
        n_out = int(r.get("output_len_actual") or 0)
        events.append((t_adm, 1, i, "admit", 0))
        # exact block budget: prompt blocks beyond the hit during prefill, then the
        # blocks the output adds (computed = prompt + out - 1) during decode
        n_prompt_blocks = math.ceil(int(r["prompt_len"]) / bs)
        n_hit_blocks = int(r.get("server_cached_prompt_tokens") or 0) // bs   # timing only
        n_new_blocks = n_prompt_blocks - n_hit_blocks
        for k in range(1, n_new_blocks):          # block 0 comes with admission
            events.append((t_adm + (t_first - t_adm) * k / n_new_blocks, 2, i, "grow", 1))
        n_total_blocks = math.ceil((int(r["prompt_len"]) + max(n_out, 1) - 1) / bs)
        n_out_blocks = n_total_blocks - n_prompt_blocks
        for k in range(1, n_out_blocks + 1):
            events.append((t_first + (t_end - t_first) * k / (n_out_blocks + 1), 2, i, "grow", 1))
        events.append((t_end, 0, i, "end", 0))
    events.sort()
    rows: dict[int, dict] = {}
    live: dict[int, dict] = {}
    order: list[int] = []            # admission order; vLLM preempts the latest admitted
    preemptions = 0

    def take_slot_or_preempt(me: int) -> int:
        nonlocal preemptions
        while not cache.free:
            victims = [j for j in order if j != me and live[j]["slots"] and not live[j]["preempted"]]
            if not victims:
                raise RuntimeError("cache smaller than one request")
            j = victims[-1]
            cache.release(live[j], live[j]["keys"] + live[j]["out_keys"])
            live[j]["preempted"] = True
            preemptions += 1
        return cache._take_slot()

    def readmit(i: int) -> None:
        h = live[i]
        hit_slots = cache._hit_slots(h["keys"], h["n_prompt"])
        for sl in hit_slots:
            cache.free.pop(sl, None)
        h["slots"] = hit_slots
        h["hit"] = len(hit_slots)
        h["preempted"] = False

    for _, _, i, kind, _n in events:
        r = records[i]
        sid = str(r["session_id"])
        if kind == "admit":
            n_out = int(r.get("output_len_actual") or 0)
            ck = _content_keys(r, bs) if content_keys else None
            if ck is not None:
                keys, out_keys = ck
                n_prompt = int(r["prompt_len"])
            else:
                ch = chains.setdefault(sid, SessionChain(sid, bs))
                keys, n_prompt = ch.prompt(int(r["prefix_len"]), int(r["input_len"]))
                assert n_prompt == int(r["prompt_len"]), (n_prompt, r["prompt_len"])
                out_keys = ch.finish(keys, n_prompt, n_out)
            hit_slots = cache._hit_slots(keys, n_prompt)
            for sl in hit_slots:
                cache.free.pop(sl, None)
            live[i] = {"keys": keys, "n_prompt": n_prompt, "slots": list(hit_slots),
                       "hit": len(hit_slots), "out_keys": out_keys, "n_out": n_out,
                       "preempted": False}
            order.append(i)
            if len(hit_slots) < math.ceil(n_prompt / bs):
                live[i]["slots"].append(take_slot_or_preempt(i))
            rows[i] = _row(r, sid, n_prompt, len(hit_slots) * bs)
        elif kind == "grow":
            if live[i]["preempted"]:
                readmit(i)
            live[i]["slots"].append(take_slot_or_preempt(i))
        else:
            h = live.pop(i)
            order.remove(i)
            if h["preempted"]:
                live[i] = h
                readmit(i)
                live.pop(i)
            # end() tops up any blocks the growth model has not allocated yet
            while len(h["slots"]) < math.ceil((h["n_prompt"] + max(h["n_out"], 1) - 1) / bs):
                live[i] = h
                h["slots"].append(take_slot_or_preempt(i))
                live.pop(i)
            cache.end(h, h["out_keys"], h["n_out"])
    forced = preemptions
    res = _summarise([rows[i] for i in range(len(records))], num_blocks, bs, cache.evictions)
    res["preemptions"] = forced
    res["prefill_tok_s"] = prefill_tok_s
    res["keys"] = "content" if content_keys else "session_chain"
    return res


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
    ap.add_argument("--prefill-tok-s", type=float, default=float("inf"),
                    help="admission = first_token - uncached/this; default inf = at first token")
    a = ap.parse_args()
    with open(a.log) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    recs = [r for r in recs if r.get("status") in ("SUCCESS", "ok") or r.get("server_prompt_tokens")]
    recs.sort(key=lambda r: r.get("submit_timestamp", 0.0))
    res = (replay_concurrent(recs, a.num_blocks, a.block_size, a.prefill_tok_s) if a.concurrent
           else replay(recs, a.num_blocks, a.block_size))
    summary = {k: v for k, v in res.items() if k != "per_round"}
    print(json.dumps(summary, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
