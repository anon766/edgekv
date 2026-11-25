"""The out-of-tree OffloadingSpec vLLM loads for EdgeKV.

    vllm serve ... --kv-transfer-config '{"kv_connector": "OffloadingConnector", "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "EdgeKVOffloadingSpec", "spec_module_path": "edgekv.vllm_ext.spec",
            "cpu_bytes_to_use": 8589934592, "block_size": 64,
            "eviction_policy": "DeclaredNeedCachePolicy", "cache_policy_module_path": "edgekv.vllm_ext.policy",
            "secondary_tiers": [{"type": "LinkShapedFsTier", "module_path": "edgekv.vllm_ext.link_tier",
                                 "root_dir": "/tmp/edgekv_server", "link_profile": "campus_wan_phoenix", "K": 1.0,
                                 "counters_path": "<run dir>/link_counters.json"}],
            "edgekv": {"mode": "lazy", "placement_profile": "edgekv", "fetch_profile": "edgekv",
                       "calibration": "pace_gpu_vllm033", "model": "qwen2.5-7b",
                       "device": "server_gpu", "link_profile": "campus_wan_phoenix", "K": 1.0,
                       "recompute_scale": 1.0, "amortisation_k": 2.0, "headroom_chunks": 64,
                       "jit_slack": 1.0, "sample_pool": 256, "log_dir": "<run dir>"}}}'

Everything but the "edgekv" block is vLLM's own TieringOffloadingSpec configuration; the spec
only swaps the manager class while the parent builds the tiers, then hands the manager its
cost tables and decision log. The engine-core process must be able to import edgekv
(PYTHONPATH=<repo>/src) and find calibration/ (EDGEKV_ROOT=<repo>).
"""
from __future__ import annotations

import pathlib
from unittest import mock

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import OffloadingManager
from vllm.v1.kv_offload.tiering import spec as tiering_spec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

from .costs import CostTables
from .decisions import DecisionLog
from .manager import EdgeKVOffloadingManager

logger = init_logger(__name__)


class EdgeKVOffloadingSpec(TieringOffloadingSpec):
    def __init__(self, config):
        super().__init__(config)
        self.edgekv_cfg = dict(self.extra_config.get("edgekv", {}))
        placement = self.edgekv_cfg.get("placement_profile", "edgekv")
        fetch = self.edgekv_cfg.get("fetch_profile", "edgekv")
        if placement not in ("stock", "edgekv") or fetch not in ("stock", "edgekv"):
            raise ValueError("EdgeKV placement_profile/fetch_profile must each be 'stock' or 'edgekv'")
        self.edgekv_cfg["placement_profile"] = placement
        self.edgekv_cfg["fetch_profile"] = fetch
        if fetch == "edgekv" and placement == "stock":
            self.eviction_policy = "TrackingLRUCachePolicy"
            self.cache_policy_module_path = "edgekv.vllm_ext.policy"
        elif placement == "stock":
            self.eviction_policy = "lru"
        if "edgekv" not in self.extra_config:
            logger.warning("kv_connector_extra_config has no 'edgekv' block; using defaults (lazy, campus_wan_phoenix)")
        if not self.secondary_tier_configs:
            raise ValueError("EdgeKVOffloadingSpec needs one server tier (LinkShapedFsTier or RemoteKVTier) in secondary_tiers")

    def get_manager(self) -> OffloadingManager:
        if self._manager is not None:
            return self._manager
        if self.edgekv_cfg["placement_profile"] == "stock" and self.edgekv_cfg["fetch_profile"] == "stock":
            logger.info("EdgeKV ablation profile: placement=stock fetch=stock; using vLLM TieringOffloadingManager")
            return super().get_manager()
        with mock.patch.object(tiering_spec, "TieringOffloadingManager", EdgeKVOffloadingManager):
            mgr = super().get_manager()
        assert isinstance(mgr, EdgeKVOffloadingManager), type(mgr)
        cfg = self.edgekv_cfg
        tier0 = self.secondary_tier_configs[0]
        costs = CostTables(calibration=cfg.get("calibration", "pace_gpu"),
                           model=cfg.get("model", "qwen2.5-7b"),
                           device=cfg.get("device", "server_gpu"),
                           link_profile=cfg.get("link_profile", tier0.get("link_profile", "campus_wan_phoenix")),
                           K=float(cfg.get("K", tier0.get("K", 1.0))),
                           recompute_scale=float(cfg.get("recompute_scale", 1.0)),
                           chunk_tokens=int(self.tokens_per_hash * self.blocks_per_chunk),
                           kv_bytes_per_chunk=int(self.kv_bytes_per_chunk) or None,
                           amortisation_k=float(cfg.get("amortisation_k", 2.0)))
        log_dir = cfg.get("log_dir")
        log = DecisionLog(pathlib.Path(log_dir, "decisions.jsonl") if log_dir else None)
        mgr.configure(cfg, costs, log)
        if log_dir:
            try:
                costs.dump(pathlib.Path(log_dir, "cost_table.json"), max_chunks=max(64, self.num_chunks))
            except OSError:
                logger.exception("cost_table.json not written")
        logger.info("EdgeKV spec: %d staging chunks x %d B, tier0=%s, mode=%s, calibration=%s (sha %s)",
                    self.num_chunks, self.kv_bytes_per_chunk, tier0.get("type"), mgr.mode,
                    costs.calibration, costs.calib_sha[:12])
        return mgr
