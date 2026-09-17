"""The vLLM prefix-cache model behind the APC gate. Wrong here = a gate that passes
for the wrong reason, so the rules are pinned one at a time."""
from edgekv.calib.apc_sim import SessionChain, VllmPrefixCache, replay

BS = 16


def _rec(sid, i, prefix, inp, out, cached=None):
    return {"session_id": sid, "round_idx": i, "prefix_len": prefix, "input_len": inp,
            "prompt_len": prefix + inp, "output_len_actual": out,
            "server_cached_prompt_tokens": cached, "submit_timestamp": i, "status": "ok"}


def test_second_round_hits_full_blocks_of_previous_context():
    # round 0: 100 prompt + 20 out = 120 tokens, 119 computed -> 7 full blocks hashed
    # round 1 keeps 120 as prefix, adds 40: hits 7 blocks = 112 tokens
    r = replay([_rec("a", 0, 0, 100, 20), _rec("a", 1, 120, 40, 0)], num_blocks=1000, bs=BS)
    assert [x["sim_cached"] for x in r["per_round"]] == [0, 112]


def test_last_sampled_token_is_not_cached():
    # 100 prompt + 28 output = 128 = 8 blocks exactly, but the 128th token is only
    # sampled, never computed, so block 8 is short by one and not hashed: next round
    # hits 7 blocks. Caught on TraceLab's fixture (12 of 208 rounds).
    r = replay([_rec("a", 0, 0, 100, 28), _rec("a", 1, 128, 40, 0)], num_blocks=1000, bs=BS)
    assert r["per_round"][1]["sim_cached"] == 112


def test_at_least_one_token_is_computed():
    # a fully cached, block-aligned prompt must still leave one block to compute
    r = replay([_rec("a", 0, 0, 64, 0), _rec("a", 1, 64, 0, 0)], num_blocks=1000, bs=BS)
    assert r["per_round"][1]["sim_cached"] == 48


def test_truncation_invalidates_blocks_past_the_cut():
    # round 1 keeps only 50 tokens of a 100-token context: 3 full blocks survive
    r = replay([_rec("a", 0, 0, 100, 0), _rec("a", 1, 50, 30, 0)], num_blocks=1000, bs=BS)
    assert r["per_round"][1]["sim_cached"] == 48


def test_lru_eviction_across_sessions():
    # 10 blocks total. Session a fills 6, session b fills 6 -> a's blocks are evicted
    # tail-first; a's second round then hits nothing beyond what survived.
    recs = [_rec("a", 0, 0, 96, 0), _rec("b", 0, 0, 96, 0), _rec("a", 1, 96, 16, 0)]
    r = replay(recs, num_blocks=10, bs=BS)
    assert r["sim_evictions"] >= 2
    assert r["per_round"][2]["sim_cached"] < 96


def test_partial_block_is_reused_before_hashed_blocks():
    c = VllmPrefixCache(num_blocks=4, block_size=BS)
    ch = SessionChain("s", BS)
    keys, n = ch.prompt(0, 40)                       # 2 full + partial
    out = ch.finish(keys, n, 0)
    c.run_request(keys, n, out, 0)
    partial_slot = next(iter(c.free))               # front of the queue
    assert c.slot_key[partial_slot] is None
