"""Recorded battery-cycler data as the instrument stream.

Source: the Severson 2019 / Attia 2020 LFP fast-charging datasets (Toyota Research
Institute "MATR" batches), MATLAB v7.3 (HDF5) files whose layout the authors documented in
github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation:

    batch.policy_readable[i]   e.g. "3.6C(80%)-3.6C"        charging protocol
    batch.cycle_life[i]        cycles to 80 % of nominal capacity
    batch.barcode[i], batch.channel_id[i]
    batch.summary[i]           per-cycle: cycle, QDischarge, QCharge, IR, Tmax, Tavg, Tmin, chargetime
    batch.cycles[i]            within-cycle arrays per cycle: t (min), Qc, I, V, T, Qd, dQdV, Qdlin, Tdlin

Ingest converts each cell to one compact .npz so the runner (which lives in the vLLM
environment, numpy only) never needs h5py, and writes an index.json carrying the source
URL, sha256 and LICENCE of every raw file. `load_cells()` refuses an index without a
licence string: a dataset we cannot name the terms of is not evidence (docs/03-workloads.md).

Timing: the files hold within-cycle time `t` in MINUTES from the start of the cycle and a
per-cycle `chargetime`; there is no absolute wall timestamp per cycle. The runner's physical
schedule is therefore the cumulative sum of recorded cycle durations (t[-1] of each cycle),
which is recorded timing per cycle but an assumption of back-to-back cycling between them
(the papers' protocol: continuous cycling with 1 s-5 min rests, see Severson Methods).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

SUMMARY_KEYS = ("cycle", "QDischarge", "QCharge", "IR", "Tmax", "Tavg", "Tmin", "chargetime")
CYCLE_KEYS = ("t", "Qc", "I", "V", "T", "Qd", "dQdV", "Qdlin", "Tdlin")   # 2019 batch names dQdV "discharge_dQdV"


@dataclass
class CycleRecord:
    cycle: int
    qd: float                 # discharge capacity, Ah
    qc: float                 # charge capacity, Ah
    ir: float                 # internal resistance, ohm
    t_max: float
    t_avg: float
    t_min: float
    charge_time_min: float
    duration_min: float       # t[-1] of the within-cycle record
    n_samples: int            # points logged in this cycle (raw-stream size proxy)
    raw_bytes: int            # n_samples * 6 fields * 8 B: what the cycler actually streamed
    qdlin: np.ndarray         # 1,000 points, 3.5 -> 2.0 V (Severson's uniform vector)
    tdlin: np.ndarray
    dqdv: np.ndarray


@dataclass
class CellRecord:
    cell_id: str              # "<batch>_c<idx>"
    batch: str
    protocol: str             # policy_readable
    cycle_life: int
    barcode: str
    channel: int | None
    cycles: list[CycleRecord] = field(default_factory=list)

    @property
    def n_cycles(self) -> int:
        return len(self.cycles)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ ingest (needs h5py)

def _str(f, ref) -> str:
    """MATLAB char arrays arrive as uint16 vectors; an empty/missing MATLAB value arrives as a
    uint32 (1, 6) reference stub (seen for barcode/channel_id in the 2019-01-24 batch) -> ''."""
    arr = np.asarray(f[ref][()])
    if arr.dtype != np.uint16:
        return ""
    return "".join(chr(int(c)) for c in arr.ravel() if 0 < int(c) < 0x110000)


def _int_or_none(f, ref) -> int | None:
    arr = np.asarray(f[ref][()])
    if arr.dtype.kind != "f" or arr.size != 1:
        return None
    v = float(arr.ravel()[0])
    return int(v) if np.isfinite(v) else None


def ingest_mat(mat_path: str | pathlib.Path, out_dir: str | pathlib.Path,
               source_url: str = "", licence: str = "", max_cells: int | None = None) -> list[str]:
    """Convert one MATR .mat (v7.3) into per-cell .npz files; returns the cell ids written.
    Appends to out_dir/index.json (cell -> npz path, batch, protocol, cycle_life, raw sha)."""
    import h5py  # local import: only the ingest side needs it

    mat_path = pathlib.Path(mat_path)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_name = re.sub(r"\.mat$", "", mat_path.name)
    raw_sha = sha256_file(mat_path)
    written: list[str] = []
    index_p = out_dir / "index.json"
    index = json.loads(index_p.read_text()) if index_p.exists() else {"sources": {}, "cells": {}}
    index["sources"][mat_path.name] = {"path": str(mat_path), "sha256": raw_sha,
                                       "source_url": source_url, "licence": licence,
                                       "bytes": mat_path.stat().st_size}

    with h5py.File(mat_path, "r") as f:
        b = f["batch"]
        n = b["summary"].shape[0]
        for i in range(n if max_cells is None else min(n, max_cells)):
            cell_id = f"{batch_name}_c{i}"
            _cl = float(np.asarray(f[b["cycle_life"][i, 0]][()]).ravel()[0])
            cl = int(_cl) if np.isfinite(_cl) else -1          # -1 = not reached / excluded (2018 batch has NaNs)
            policy = _str(f, b["policy_readable"][i, 0])
            barcode = _str(f, b["barcode"][i, 0])
            channel = _int_or_none(f, b["channel_id"][i, 0]) if "channel_id" in b else None
            summ = f[b["summary"][i, 0]]
            s = {k: np.asarray(summ[k][()]).ravel() for k in SUMMARY_KEYS if k in summ}
            cyc = f[b["cycles"][i, 0]]
            n_cyc = cyc["I"].shape[0]
            dqdv_key = "dQdV" if "dQdV" in cyc else ("discharge_dQdV" if "discharge_dQdV" in cyc else None)
            per_cycle = {k: [] for k in ("duration_min", "n_samples")}
            qdlin, tdlin, dqdv = [], [], []
            for j in range(n_cyc):
                t = np.asarray(f[cyc["t"][j, 0]][()]).ravel()
                per_cycle["duration_min"].append(float(t[-1]) if t.size else 0.0)
                per_cycle["n_samples"].append(int(t.size))
                qdlin.append(np.asarray(f[cyc["Qdlin"][j, 0]][()]).ravel().astype(np.float32))
                tdlin.append(np.asarray(f[cyc["Tdlin"][j, 0]][()]).ravel().astype(np.float32))
                dqdv.append(np.asarray(f[cyc[dqdv_key][j, 0]][()]).ravel().astype(np.float32) if dqdv_key
                            else np.zeros(0, np.float32))
            L = min(len(v) for v in qdlin) if qdlin else 0
            np.savez_compressed(
                out_dir / f"{cell_id}.npz",
                cycle_life=cl, protocol=policy, barcode=barcode, channel=-1 if channel is None else channel,
                batch=batch_name, n_cycles=n_cyc,
                **{f"summary_{k}": v.astype(np.float64) for k, v in s.items()},
                duration_min=np.asarray(per_cycle["duration_min"], dtype=np.float64),
                n_samples=np.asarray(per_cycle["n_samples"], dtype=np.int64),
                qdlin=np.stack([v[:L] for v in qdlin]) if L else np.zeros((0, 0), np.float32),
                tdlin=np.stack([v[:L] for v in tdlin]) if L else np.zeros((0, 0), np.float32),
                dqdv=np.stack([v[:L] for v in dqdv]) if L else np.zeros((0, 0), np.float32),
            )
            index["cells"][cell_id] = {"npz": f"{cell_id}.npz", "batch": batch_name, "protocol": policy,
                                       "cycle_life": cl, "n_cycles": int(n_cyc), "source": mat_path.name}
            written.append(cell_id)
    index_p.write_text(json.dumps(index, indent=1))
    return written


def save_cells(cells: list[CellRecord], out_dir: str | pathlib.Path, source: str = "synthetic",
               licence: str = "synthetic test data") -> pathlib.Path:
    """Write CellRecords in the ingest's npz/index format (tests and fixtures)."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = {"sources": {source: {"path": source, "sha256": "", "source_url": "", "licence": licence, "bytes": 0}},
             "cells": {}}
    for c in cells:
        L = c.cycles[0].qdlin.size if c.cycles else 0
        np.savez_compressed(
            out_dir / f"{c.cell_id}.npz", cycle_life=c.cycle_life, protocol=c.protocol, barcode=c.barcode,
            channel=-1 if c.channel is None else c.channel, batch=c.batch, n_cycles=len(c.cycles),
            summary_cycle=np.array([x.cycle for x in c.cycles], float),
            summary_QDischarge=np.array([x.qd for x in c.cycles], float),
            summary_QCharge=np.array([x.qc for x in c.cycles], float),
            summary_IR=np.array([x.ir for x in c.cycles], float),
            summary_Tmax=np.array([x.t_max for x in c.cycles], float),
            summary_Tavg=np.array([x.t_avg for x in c.cycles], float),
            summary_Tmin=np.array([x.t_min for x in c.cycles], float),
            summary_chargetime=np.array([x.charge_time_min for x in c.cycles], float),
            duration_min=np.array([x.duration_min for x in c.cycles], float),
            n_samples=np.array([x.n_samples for x in c.cycles], np.int64),
            qdlin=np.stack([x.qdlin[:L] for x in c.cycles]) if L else np.zeros((0, 0), np.float32),
            tdlin=np.stack([x.tdlin[:L] for x in c.cycles]) if L else np.zeros((0, 0), np.float32),
            dqdv=np.stack([x.dqdv[:L] for x in c.cycles]) if L else np.zeros((0, 0), np.float32))
        index["cells"][c.cell_id] = {"npz": f"{c.cell_id}.npz", "batch": c.batch, "protocol": c.protocol,
                                     "cycle_life": c.cycle_life, "n_cycles": len(c.cycles), "source": source}
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    return out_dir / "index.json"


# ------------------------------------------------------------------ load (numpy only)

def licence_check(index: dict) -> None:
    missing = [k for k, v in index.get("sources", {}).items() if not v.get("licence")]
    if missing:
        raise RuntimeError(f"index.json has no licence recorded for {missing}; record the terms "
                           f"shown on the dataset page (or the fallback decision) before using it")


def load_cells(index_json: str | pathlib.Path, cell_ids: list[str] | None = None,
               require_licence: bool = True, summary_only: bool = False) -> dict[str, CellRecord]:
    """Load cells into memory. A cell with its per-cycle vectors is ~25 KB x cycles, so the four
    MATR batches (185 cells, ~180k cycles) are ~5 GB plus object overhead -- which is what
    killed `stats` twice (exit 137 on the login node, OOM at 16 GB under Slurm, 2026-10-13).
    `summary_only=True` keeps the scalars and drops the per-cycle vectors; `iter_cells`
    streams one cell at a time."""
    return dict(iter_cells(index_json, cell_ids, require_licence, summary_only))


def iter_cells(index_json: str | pathlib.Path, cell_ids: list[str] | None = None,
               require_licence: bool = True, summary_only: bool = False):
    index_json = pathlib.Path(index_json)
    index = json.loads(index_json.read_text())
    if require_licence:
        licence_check(index)
    empty = np.zeros(0, np.float32)
    for cid, meta in index["cells"].items():
        if cell_ids is not None and cid not in cell_ids:
            continue
        z = np.load(index_json.parent / meta["npz"], allow_pickle=False)
        n = int(z["n_cycles"])
        s = {k: z[f"summary_{k}"] for k in SUMMARY_KEYS if f"summary_{k}" in z}
        vec = {}
        for k in ("qdlin", "tdlin", "dqdv"):
            arr = None if summary_only else z[k]
            vec[k] = arr if arr is not None and arr.ndim == 2 else None
        cycles = []
        for j in range(n):
            ns = int(z["n_samples"][j])
            cycles.append(CycleRecord(
                cycle=int(s["cycle"][j]) if "cycle" in s and j < len(s["cycle"]) else j + 1,
                qd=float(s["QDischarge"][j]) if "QDischarge" in s and j < len(s["QDischarge"]) else float("nan"),
                qc=float(s["QCharge"][j]) if "QCharge" in s and j < len(s["QCharge"]) else float("nan"),
                ir=float(s["IR"][j]) if "IR" in s and j < len(s["IR"]) else float("nan"),
                t_max=float(s["Tmax"][j]) if "Tmax" in s and j < len(s["Tmax"]) else float("nan"),
                t_avg=float(s["Tavg"][j]) if "Tavg" in s and j < len(s["Tavg"]) else float("nan"),
                t_min=float(s["Tmin"][j]) if "Tmin" in s and j < len(s["Tmin"]) else float("nan"),
                charge_time_min=float(s["chargetime"][j]) if "chargetime" in s and j < len(s["chargetime"]) else float("nan"),
                duration_min=float(z["duration_min"][j]),
                n_samples=ns, raw_bytes=ns * 6 * 8,
                qdlin=vec["qdlin"][j] if vec["qdlin"] is not None else empty,
                tdlin=vec["tdlin"][j] if vec["tdlin"] is not None else empty,
                dqdv=vec["dqdv"][j] if vec["dqdv"] is not None else empty,
            ))
        yield cid, CellRecord(cell_id=cid, batch=str(z["batch"]), protocol=str(z["protocol"]),
                              cycle_life=int(z["cycle_life"]), barcode=str(z["barcode"]),
                              channel=None if int(z["channel"]) < 0 else int(z["channel"]), cycles=cycles)


def protocol_table(cells: dict[str, CellRecord]) -> dict[str, list[str]]:
    """protocol -> cell ids recorded under it (the coverage the static replay can serve)."""
    t: dict[str, list[str]] = {}
    for cid, c in cells.items():
        t.setdefault(c.protocol, []).append(cid)
    return t


def stream_stats(cells: dict[str, CellRecord]) -> dict:
    """What the instrument stream looks like, measured from the files (for docs/16 and the
    v3 footprint): samples and bytes per cycle, cycle durations, charge times."""
    dur = np.array([cy.duration_min for c in cells.values() for cy in c.cycles if cy.duration_min > 0])
    ns = np.array([cy.n_samples for c in cells.values() for cy in c.cycles if cy.n_samples > 0])
    ct = np.array([cy.charge_time_min for c in cells.values() for cy in c.cycles if np.isfinite(cy.charge_time_min)])
    q = lambda a, p: float(np.percentile(a, p)) if a.size else float("nan")  # noqa: E731
    return {
        "cells": len(cells),
        "cycles": int(sum(c.n_cycles for c in cells.values())),
        "cycle_duration_min": {"p10": q(dur, 10), "p50": q(dur, 50), "p90": q(dur, 90)},
        "charge_time_min": {"p10": q(ct, 10), "p50": q(ct, 50), "p90": q(ct, 90)},
        "samples_per_cycle": {"p10": q(ns, 10), "p50": q(ns, 50), "p90": q(ns, 90)},
        "raw_bytes_per_cycle_p50": q(ns, 50) * 6 * 8,
        "qdlin_points": int(next(iter(cells.values())).cycles[0].qdlin.size) if cells else 0,
        "protocols": len(protocol_table(cells)),
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--mat", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--source-url", default="https://data.matr.io/1/")
    a.add_argument("--licence", default="", help="licence text/identifier shown on the dataset page")
    a.add_argument("--max-cells", type=int, default=None)
    s = sub.add_parser("stats")
    s.add_argument("--index", required=True)
    s.add_argument("--no-licence-check", action="store_true")
    s.add_argument("--json-out", default=None)
    args = ap.parse_args()
    if args.cmd == "ingest":
        for m in args.mat:
            ids = ingest_mat(m, args.out, args.source_url, args.licence, args.max_cells)
            print(f"{m}: {len(ids)} cells -> {args.out}")
    else:
        cells = load_cells(args.index, require_licence=not args.no_licence_check, summary_only=True)
        st = stream_stats(cells)
        pt = protocol_table(cells)
        st["protocol_coverage"] = {"protocols": len(pt),
                                   "cells_per_protocol_p50": float(np.median([len(v) for v in pt.values()])),
                                   "cells_per_protocol_max": max(len(v) for v in pt.values())}
        st["index"] = str(args.index)
        out = json.dumps(st, indent=1)
        print(out)
        if args.json_out:
            pathlib.Path(args.json_out).write_text(out + "\n")


if __name__ == "__main__":
    main()
