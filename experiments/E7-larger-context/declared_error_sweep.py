"""Declared-time error sweep on LabGen traces (2026-11-22).

Adds extra error levels for Dax's declared-return policy (PredictedReuseDrop "declared") to the
tier_sweep registry, then runs tier_sweep as usual (native regime keeps the error on).
  dec_uXX_sK : e ~ U(-XX%, +XX%) on every step, no tail, error seed K
  dec_fm30 / dec_fp30 : every step declared 30% early / 30% late
Usage: python declared_error_sweep.py <tier_sweep args>  (policies may use the names above)."""
import sys
from edgekv.analysis import tier_sweep as ts
from edgekv.sim.policies.predicted_reuse import DeclaredNoise, PredictedReuseDrop

for x in (10, 20, 30, 50, 100):
    for k in (0, 1, 2):
        name = f"dec_u{x}_s{k}"
        ts.POLICIES[name] = (lambda x, k: lambda ev: PredictedReuseDrop(
            "declared", noise=DeclaredNoise(k, p_outlier=0.0, inlier=x / 100), tag=f"u{x}s{k}"))(x, k)
        ts.ORACLE_POLICIES.add(name)
for name, e in (("dec_fm30", -0.30), ("dec_fp30", 0.30)):
    ts.POLICIES[name] = (lambda e: lambda ev: PredictedReuseDrop("declared", noise=DeclaredNoise(fixed_e=e),
                                                                  tag=f"fixed{e:+.2f}"))(e)
    ts.ORACLE_POLICIES.add(name)

for _k in [k for k in ts.POLICIES if k.startswith("dec_")]:
    ts.POLICY_NAMES[ts.POLICIES[_k]([]).name] = _k

if __name__ == "__main__":
    sys.argv = ["tier_sweep"] + sys.argv[1:]
    ts.main()
