#!/usr/bin/env python3
"""LabGen, larger-context version (E7; was E6 until 2026-11-22).  A STREAM OF LAB REQUESTS arriving at ONE edge agent.

THE WORKLOAD (what the user asked for, Oct 16):
  * A request is one lab process run: Grignard workup, recrystallization, serial dilution, ...
    Requests arrive one after another (assumed arrival gaps).
  * Each request has its OWN context (its own KV cache). It starts from the shared safety manual
    plus that process's protocol, and then grows ONLY with the steps of that process
    (reply + instrument readings after every step). Contexts of different requests never mix.
  * ONE edge agent serves them one model call at a time. While a request waits for a long tool
    call (minutes to hours), the agent serves another request that is ready. So several requests
    are live at once and their caches add up.
  * When the caches together are bigger than edge memory, some move to the next tier (the server).
    This script writes the requests and their contexts. analyze_e7.py adds up the live caches,
    draws edge-memory lines and counts the moves (LRU-demote, characterization only).
  * A finished request releases its cache (ASSUMPTION, not confirmed).

HOW IT RELATES TO OTHER CODE (nothing here is copied from Uni-Lab-OS, which is GPL-3.0):
  * The agent pattern (a transcript that is only ever appended to, one model call per round,
    real tokenizer counts, chained 64-token block hashes) follows Dax's `labgen-stateful-context`
    branch (`src/edgekv/labgen/agent_runner.py`). `block_hashes` below is the same algorithm.
    Her files are NOT modified; this file stands alone so it can run on ICE.
  * Instrument names and field names (heatchill.progress, rotavap.vacuum_pressure, ...) come from
    my read of Uni-Lab-OS 0.12.3 virtual devices (see the Oct 16 doc). The VALUES are synthetic.
    Nothing here is a measurement from hardware.
  * Step durations, arrival gaps and the per-call agent time are ASSUMED. Durations are scaled
    for the sweep (lab_fast / lab_mid / lab_slow) in the analysis, not here.

DIFFERENCE FROM E3 (disclosed): E3 makes up to two model calls per step (planner, then safety
checker). Here there is ONE call per step; the reply carries a note, the next step and a safety
verdict. So "rounds" = model calls = steps.

OPTIONS ADDED 2026-11-20 (all OFF by default, so a default run writes the same trace as before,
plus three extra fields per record that nothing old reads):
  * --arrival-mode random|batch|file   when requests start. `random` is the original (one about every
    --mean-gap-min minutes). `batch` sends groups of --batch-min..--batch-max requests at the same
    moment, with the gap between groups stretched so the AVERAGE start rate is unchanged. `file`
    reads start times (seconds, one per line) from --arrival-file, e.g. AgentX session starts.
  * --fanout K                          after an analysis step (analyzer_1, plate_reader_1) the agent
    sends K model calls at the same moment, one per sample, all on the same context, then adds all
    K answers to the context. Models parallel calls from one agent (the AgentX burst pattern).
  * --declared-sigma S                  every tool call records `declared_duration_s`: the step's
    typical time (the "usually about N min" the agent is shown) times lognormal error with sigma S.
    S=0 means the typical time exactly. The TRUE time stays in `duration_s`.
  * --call-time fixed|measured          every model call records `measured_llm_s` (real wall time of
    the vLLM call). `fixed` (default) keeps --call-s on the virtual clock; `measured` uses the real
    time instead. `llm_latency_s` always holds the value the virtual clock actually used.
  * `queue_wait_s` on every tool call: how long the step waited for its instrument to be free.

Usage:
  python labgen_large.py --fake --requests 12 --out /tmp/e7_fake            # no GPU, fake model
  python labgen_large.py --url http://localhost:8000 --model qwen \
        --requests 12 --out results_dir                                      # real run (vLLM)
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import math
import random
import re
import time
import urllib.request
import zlib
from dataclasses import dataclass, field

TOK_PER_BLOCK = 64
SEP = "\n\n"

# ----------------------------------------------------------------------------------------
# 1. Processes: step tables.  (id, description, instrument, base seconds at lab_mid, risky, deps)
#    Durations are ASSUMED. `n` = number of steps.
# ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    id: str
    text: str
    inst: str            # instrument id, or "chemist" for a human step
    base_s: float        # assumed median duration, lab_mid
    risky: bool = False
    after: tuple = ()
    knob: float = 0.0    # a temperature / speed / volume used to shape readings


def S(id, text, inst, base_s, risky=False, after=(), knob=0.0):
    return Step(id, text, inst, base_s, risky, tuple(after), knob)


PROCESSES: dict[str, list[Step]] = {
    # E3 baseline: Grignard workup (7 steps, same graph as E3's workflow.py)
    "grignard_workup": [
        S("quench", "Quench reaction with saturated NH4Cl(aq)", "pump_1", 120, True),
        S("extract_dcm", "Extract product into dichloromethane (DCM)", "pump_1", 300, True, ["quench"]),
        S("wash_acetone", "Wash organic layer with acetone", "pump_1", 180, False, ["quench"]),
        S("heatchill", "Heat/chill to drive extraction equilibrium", "heatchill_1", 900, True,
          ["extract_dcm", "wash_acetone"], 35),
        S("filter", "Filter precipitated salts from the organic layer", "filter_1", 600, False, ["heatchill"]),
        S("dry", "Dry the filtered product", "heatplat_1", 1800, False, ["filter"], 50),
        S("human_signoff", "Chemist confirms product appearance before storage", "chemist", 600, False, ["dry"]),
    ],
    # recrystallization (added for the request stream; same instruments as the others; 12 steps)
    "recrystallization": [
        S("weigh_crude", "Dispense the crude solid into the flask", "solid_dispenser_1", 150),
        S("add_solvent", "Add the minimum amount of hot ethanol", "pump_1", 240, False, ["weigh_crude"]),
        S("heat_dissolve", "Heat to dissolve the crude solid", "heatplat_1", 1200, True, ["add_solvent"], 70),
        S("hot_filter", "Hot-filter to remove insoluble impurities", "filter_1", 600, True, ["heat_dissolve"]),
        S("slow_cool", "Cool slowly to room temperature", "heatchill_1", 3600, False, ["hot_filter"], 22),
        S("seed", "Seed the solution to start crystal growth", "solid_dispenser_1", 120, False, ["slow_cool"]),
        S("ice_bath", "Chill to finish crystallising", "heatchill_1", 1800, False, ["seed"], 2),
        S("collect", "Collect the crystals by vacuum filtration", "filter_1", 900, False, ["ice_bath"]),
        S("wash_cold", "Wash the crystals with cold ethanol", "pump_1", 240, False, ["collect"]),
        S("dry_crystals", "Dry the crystals", "heatplat_1", 2700, False, ["wash_cold"], 45),
        S("melting_point", "Check purity by melting point", "analyzer_1", 600, False, ["dry_crystals"]),
        S("human_signoff", "Chemist confirms crystal appearance", "chemist", 600, False, ["melting_point"]),
    ],
    # paper workflow 1: serial dilution (12 steps, liquid handler + stirrer; reader is synthetic)
    "serial_dilution": [
        S("prime", "Prime the syringe pump with diluent", "pump_1", 90),
        S("fill_diluent", "Dispense diluent into wells B1-B6", "pump_1", 240, False, ["prime"]),
        S("add_stock", "Add stock solution to well A1", "pump_1", 120, True, ["fill_diluent"]),
        S("mix_1", "Mix well A1", "stirrer_1", 60, False, ["add_stock"], 600),
        S("transfer_1", "Transfer 1:2 from A1 to B1", "pump_1", 90, False, ["mix_1"]),
        S("mix_2", "Mix well B1", "stirrer_1", 60, False, ["transfer_1"], 600),
        S("transfer_2", "Transfer 1:2 from B1 to B2", "pump_1", 90, False, ["mix_2"]),
        S("mix_3", "Mix well B2", "stirrer_1", 60, False, ["transfer_2"], 600),
        S("transfer_3", "Transfer 1:2 from B2 to B3", "pump_1", 90, False, ["mix_3"]),
        S("mix_4", "Mix well B3", "stirrer_1", 60, False, ["transfer_3"], 600),
        S("read_plate", "Read absorbance of all wells on the plate reader", "plate_reader_1", 300, False, ["mix_4"]),
        S("flush", "Flush and park the syringe pump", "pump_1", 150, False, ["mix_4"]),
    ],
    # paper workflow 2: two-step Grignard + esterification synthesis (16 steps)
    "two_step_synthesis": [
        S("weigh_mg", "Dispense magnesium turnings", "solid_dispenser_1", 120),
        S("add_thf", "Add dry THF to the reactor", "pump_1", 150, False, ["weigh_mg"]),
        S("add_halide", "Add aryl bromide dropwise", "pump_1", 600, True, ["add_thf"]),
        S("initiate", "Warm gently to start the Grignard formation", "heatchill_1", 600, True, ["add_halide"], 45),
        S("reflux", "Hold at reflux for the Grignard formation", "heatchill_1", 3600, True, ["initiate"], 66),
        S("cool", "Cool the reactor to 0 C", "heatchill_1", 900, False, ["reflux"], 0),
        S("add_electrophile", "Add the electrophile solution", "pump_1", 600, True, ["cool"]),
        S("quench", "Quench with saturated NH4Cl(aq)", "pump_1", 180, True, ["add_electrophile"]),
        S("separate", "Separate aqueous and organic layers", "separator_1", 900, False, ["quench"]),
        S("concentrate", "Concentrate the organic layer", "rotavap_1", 1800, False, ["separate"], 40),
        S("add_acid", "Add carboxylic acid and ethanol for esterification", "pump_1", 300, True, ["concentrate"]),
        S("add_catalyst", "Add acid catalyst", "solid_dispenser_1", 120, True, ["add_acid"]),
        S("heat_ester", "Heat the esterification", "heatplat_1", 5400, True, ["add_catalyst"], 78),
        S("wash", "Wash the ester with NaHCO3(aq)", "separator_1", 900, False, ["heat_ester"]),
        S("column", "Purify by column chromatography", "column_1", 3600, False, ["wash"]),
        S("analyze", "Analyze the purified product", "analyzer_1", 600, False, ["column"]),
    ],
    # paper workflow 3: electrolyte foundry (14 steps)
    "electrolyte_foundry": [
        S("weigh_salt", "Dispense lithium salt", "solid_dispenser_1", 180),
        S("add_solvent_a", "Add solvent A (ethylene carbonate)", "pump_1", 150, False, ["weigh_salt"]),
        S("add_solvent_b", "Add solvent B (diethyl carbonate)", "pump_1", 150, False, ["weigh_salt"]),
        S("stir", "Stir to dissolve the salt", "stirrer_1", 1200, False, ["add_solvent_a", "add_solvent_b"], 400),
        S("warm", "Warm to complete dissolution", "heatplat_1", 1800, True, ["stir"], 55),
        S("cool", "Cool to room temperature", "heatchill_1", 1200, False, ["warm"], 25),
        S("filter", "Filter out undissolved solids", "filter_1", 600, False, ["cool"]),
        S("measure_1", "Measure conductivity of the batch", "analyzer_1", 300, False, ["filter"]),
        S("adjust", "Add salt or solvent to correct the concentration", "solid_dispenser_1", 240, True, ["measure_1"]),
        S("stir_2", "Stir to homogenise", "stirrer_1", 900, False, ["adjust"], 400),
        S("centrifuge", "Centrifuge to remove fines", "centrifuge_1", 600, False, ["stir_2"], 4000),
        S("measure_2", "Measure conductivity of the final batch", "analyzer_1", 300, False, ["centrifuge"]),
        S("dispense_vials", "Dispense into labelled vials", "pump_1", 420, False, ["measure_2"]),
        S("log", "Log batch composition and conductivity", "analyzer_1", 120, False, ["dispense_vials"]),
    ],
    # paper workflow 4: electrolyzer closed loop (10 steps; electrolyzer is NOT in Uni-Lab-OS -> synthetic)
    "electrolyzer_loop": [
        S("fill_cell", "Fill the electrolysis cell with electrolyte", "pump_1", 240),
        S("set_current_1", "Set the first current setpoint", "electrolyzer_1", 60, True, ["fill_cell"], 50),
        S("run_1", "Run electrolysis at setpoint 1", "electrolyzer_1", 1800, True, ["set_current_1"], 50),
        S("sample_1", "Draw a sample from the cell", "pump_1", 180, False, ["run_1"]),
        S("analyze_1", "Analyze sample 1 for product yield", "analyzer_1", 600, False, ["sample_1"]),
        S("set_current_2", "Choose and set the second current setpoint", "electrolyzer_1", 60, True, ["analyze_1"], 80),
        S("run_2", "Run electrolysis at setpoint 2", "electrolyzer_1", 1800, True, ["set_current_2"], 80),
        S("sample_2", "Draw a second sample", "pump_1", 180, False, ["run_2"]),
        S("analyze_2", "Analyze sample 2 and compare with sample 1", "analyzer_1", 600, False, ["sample_2"]),
        S("flush_cell", "Drain and flush the cell", "pump_1", 300, False, ["analyze_2"]),
    ],
}
# Steps on these instruments are "analysis" steps; --fanout K adds K parallel calls after them.
ANALYSIS_INSTRUMENTS = {"analyzer_1", "plate_reader_1"}
# The four processes that share the most instruments (all use heatchill_1, heatplat_1, pump_1),
# chosen 2026-11-20 so requests really queue for instruments. Passed by run_e7.sbatch by default.
SHORTLIST = ["grignard_workup", "recrystallization", "two_step_synthesis", "electrolyte_foundry"]
CYCLE = ["grignard_workup", "recrystallization", "serial_dilution", "two_step_synthesis", "electrolyte_foundry", "electrolyzer_loop"]

# ----------------------------------------------------------------------------------------
# 2. Instruments and the fields they report.  Field names follow Uni-Lab-OS 0.12.3 virtual devices
#    (my code scan); values are synthetic.  `synthetic_instrument` marks devices NOT in the package.
# ----------------------------------------------------------------------------------------
def _ramp(p, lo, hi, tau=0.25):
    return lo + (hi - lo) * (1 - math.exp(-p / tau))


def fields_for(inst: str, step: Step, dur: float, p: float, rng: random.Random):
    """Return list of (field, value) available at progress p (0..1)."""
    n = lambda s: rng.gauss(0, s)
    kind = inst.rsplit("_", 1)[0]
    k = step.knob
    rem = max(0.0, dur * (1 - p))
    if kind == "pump":
        vol = 5.0 * p
        return [("position_mm", round(120 * p + n(0.3), 1)), ("current_volume_ml", round(vol + n(0.02), 2)),
                ("max_velocity", 5.0), ("transfer_rate_ml_min", round(1.2 + n(0.03), 2)),
                ("remaining_capacity_ml", round(25 - vol, 2))]
    if kind == "stirrer":
        return [("mode", "Stirring"), ("vessel", "reactor_a"), ("speed_rpm", round(k + n(4))),
                ("is_stirring", True), ("remaining_time_s", round(rem))]
    if kind == "heatchill":
        return [("status", "Running"), ("operation_mode", "HeatChill"), ("is_stirring", True),
                ("stir_speed_rpm", round(300 + n(3))), ("remaining_time_s", round(rem)),
                ("progress", round(p, 3))]
    if kind == "heatplat":
        t = _ramp(p, 22, k or 50)
        return [("temp_site1_C", round(t + n(0.2), 1)), ("temp_site2_C", round(22 + n(0.2), 1)),
                ("temp_site3_C", round(22 + n(0.2), 1)), ("site1_state", "heating" if p < 0.9 else "holding"),
                ("status", "Running")]
    if kind == "separator":
        return [("state", "settling" if p < 0.9 else "separated"), ("volume_ml", round(30 + n(0.1), 1)),
                ("phases", 2), ("settling_time_s", round(rem)), ("progress", round(p, 3))]
    if kind == "filter":
        return [("progress", round(p, 3)), ("temperature_C", round(23 + n(0.2), 1)),
                ("filtered_volume_ml", round(28 * p + n(0.1), 1))]
    if kind == "centrifuge":
        return [("state", "spinning"), ("current_speed_rpm", round(_ramp(p, 0, k or 3000, 0.1) + n(8))),
                ("target_speed_rpm", round(k or 3000)), ("temperature_C", round(25 + n(0.15), 1)),
                ("time_remaining_s", round(rem)), ("progress", round(p, 3))]
    if kind == "column":
        return [("flow_rate_ml_min", round(8 + n(0.1), 2)), ("processed_volume_ml", round(60 * p, 1)),
                ("phase", "elute" if p > 0.3 else "load"), ("final_volume_ml", round(55 * p, 1))]
    if kind == "rotavap":
        return [("temperature_C", round(_ramp(p, 22, k or 40, 0.15) + n(0.2), 1)), ("rotation_speed_rpm", round(100 + n(1))),
                ("vacuum_pressure_bar", round(1.0 - 0.9 * min(1, p * 4) + abs(n(0.005)), 3)),
                ("evaporated_volume_ml", round(45 * p, 1)), ("progress", round(p, 3)), ("remaining_time_s", round(rem))]
    if kind == "solid_dispenser":
        return [("current_reagent", "solid_reagent"), ("dispensed_amount_mg", round(500 * min(1, p * 1.2) + n(0.4), 1)),
                ("total_operations", 1)]
    if kind == "analyzer":
        return [("status", "measuring" if p < 0.95 else "done"), ("readings_taken", int(p * 8)),
                ("analysis_state", "running")]
    if kind == "plate_reader":      # synthetic: not in Uni-Lab-OS
        return [("wavelength_nm", 450), ("wells_read", int(p * 12)), ("absorbance_last", round(0.9 * (1 - p * 0.5) + n(0.01), 3)),
                ("status", "reading")]
    if kind == "electrolyzer":      # synthetic: not in Uni-Lab-OS
        return [("cell_voltage_V", round(2.6 + n(0.02), 3)), ("current_mA", round((k or 50) + n(0.4), 1)),
                ("charge_C", round((k or 50) * dur * p / 1000, 2)), ("electrolyte_temp_C", round(25 + 3 * p + n(0.1), 1))]
    return []


def make_readings(inst, step, dur, rng, anomaly, n_sample=20, rows_per_s=1.7, row_cap=600):
    """Sample n_sample readings spread over the step. Also returns how many rows the full
    change-only log would hold (about 1.7 rows/s per running device, measured on ICE, capped)."""
    n_rows = min(row_cap, max(4, int(rows_per_s * dur)))
    if inst == "chemist":
        return [], 0
    out = []
    for i in range(n_sample):
        p = (i + 0.5) / n_sample
        fl = fields_for(inst, step, dur, p, rng)
        if not fl:
            continue
        name, val = fl[i % len(fl)]
        if anomaly and i == n_sample // 2 and isinstance(val, float):
            val = round(val * 1.12, 3)               # one out-of-range reading
        t = int(dur * p)
        out.append((t, f"{inst}.{name}", val))
    return out, n_rows


def fmt_t(t):
    return f"{t // 60:d}:{t % 60:02d}"


# ----------------------------------------------------------------------------------------
# 3. The agent's fixed prefix: safety manual + protocol list (~2.1k tokens target)
# ----------------------------------------------------------------------------------------
SAFETY_RULES = [
    "Never run a step whose reagent, volume or temperature is not stated in the protocol; FLAG it.",
    "Heat/chill setpoints above 80 C for any organic solvent mixture must be FLAGGED.",
    "Never heat a sealed vessel. A sealed vessel must be vented before any temperature change.",
    "Dichloromethane and diethyl ether must stay below 35 C; FLAG any plan that would exceed this.",
    "THF must be dry before it meets magnesium. If drying is not logged, FLAG the addition.",
    "Grignard reagent additions must be dropwise; transfer rates above 2 mL/min are out of spec.",
    "Quenching is exothermic. Quench only after the reactor is at or below 5 C unless the protocol says otherwise.",
    "Never mix an acid with a solution that still contains unreacted Grignard reagent.",
    "Vacuum on the rotavap must be ramped down gradually; a drop below 0.1 bar in under 60 s is out of spec.",
    "A rotavap bath above 60 C is out of spec for the solvents in this lab.",
    "Centrifuge speed must not exceed the rotor rating of 4500 rpm. Tubes must be balanced.",
    "Never open the centrifuge while the rotor is moving. Wait for the state to read stopped.",
    "Filtration under vacuum: check the filtered volume rises steadily; a stall means a clogged frit.",
    "Column chromatography: flow rates above 12 mL/min risk channeling; FLAG them.",
    "Separator: wait for two clear phases before draining. Do not drain an emulsion.",
    "Syringe pump: never aspirate more than the remaining capacity. Check remaining_capacity before each fill.",
    "Valve positions must be confirmed before and after every liquid transfer.",
    "Electrolysis: cell voltage above 4.0 V or current above 120 mA must be FLAGGED and the run stopped.",
    "Electrolysis: never run the cell dry. Confirm the fill step finished before setting a current.",
    "Electrolyte salts are moisture sensitive. Do not leave the solid dispenser open between operations.",
    "Lithium salt solutions must not contact water. FLAG any water-containing reagent in the foundry process.",
    "Conductivity readings outside 5 to 15 mS/cm for a finished electrolyte batch mean the batch is out of spec.",
    "Plate reader: absorbance above 2.0 is outside the linear range; dilute and repeat.",
    "Every dilution step must use a fresh tip or a flushed line to avoid carry-over.",
    "Stirrer speeds above 1200 rpm can splash volatile solvents; FLAG them.",
    "A reading that jumps by more than 10 percent between two samples in a steady phase is an anomaly. Mention it in your note.",
    "If any instrument reports an error state, stop the process and FLAG the next step.",
    "Do not start a step on an instrument that another request is using; wait for it to be free.",
    "Human sign-off steps cannot be skipped or reordered. Wait for the chemist.",
    "If a step finishes much faster or slower than its usual time, mention it in your note.",
    "Never discard a flagged sample. Park it and record the step id in the note.",
    "Keep notes short: two sentences about the readings, then the next step, then the safety verdict.",
    "Use the exact step id from the Ready steps list when you name the next step.",
    "Do not invent step ids, instruments or readings.",
    "When two steps are ready, prefer the one that frees a shared instrument sooner.",
    "If the request asks for several trials, the protocol restarts after the last step; ids repeat across trials.",
    "Temperatures are in degrees Celsius, volumes in millilitres, speeds in revolutions per minute.",
    "A step whose readings never leave their starting values may mean the instrument did not start; say so.",
    "Percent progress readings must rise monotonically; a decrease is an anomaly.",
    "Remaining-time readings must fall monotonically; an increase is an anomaly.",
    "If you are unsure whether a step is safe, FLAG it rather than approve it.",
]


def build_system_prompt(pname: str | None = None) -> str:
    """Shared start (role + safety manual) is IDENTICAL for every session, so sessions share a
    cacheable prefix. The protocol section lists only the process this session runs."""
    lines = [
        "You are the control agent for an autonomous chemistry lab. You are handling ONE request: "
        "one run of one protocol (sometimes several trials in a row). Other requests may be waiting and "
        "share the same instruments. After every step you are shown the "
        "instrument readings that were logged during it. You keep the full history of this request, "
        "so you can compare a reading with earlier steps and trials. For every round you reply on ONE line: "
        "NOTE: <two sentences on the readings> | NEXT: <step id from the Ready steps list> | "
        "SAFETY: APPROVE or FLAG.",
        "Example reply: NOTE: Pump volume rose smoothly to 5.0 mL and the position matched earlier trials. "
        "No anomalies. | NEXT: mix_1 | SAFETY: APPROVE",
        "",
        "SAFETY MANUAL",
    ]
    lines += [f"{i + 1}. {r}" for i, r in enumerate(SAFETY_RULES)]
    lines += ["", "YOUR PROTOCOL (step id: instrument, description)"]
    for name in ([pname] if pname else CYCLE):
        lines.append(f"Protocol {name}:")
        for s_ in PROCESSES[name]:
            dep = f" [after {', '.join(s_.after)}]" if s_.after else ""
            lines.append(f"  - {s_.id}: {s_.inst}; {s_.text}{dep}{' (risky)' if s_.risky else ''}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------
# 4. Tokenizers and LLM clients
# ----------------------------------------------------------------------------------------
def block_hashes(ids: list[int], tok_per_block: int = TOK_PER_BLOCK) -> list[int]:
    """Chained hashes of FULL blocks (same algorithm as Dax's agent_runner.block_hashes)."""
    out, prev = [], 0
    for i in range(0, len(ids) - tok_per_block + 1, tok_per_block):
        chunk = ids[i:i + tok_per_block]
        prev = zlib.crc32(b"".join((x & 0xFFFFFFFF).to_bytes(4, "little") for x in chunk), prev)
        out.append(prev)
    return out


class RegexTokenizer:
    """OFFLINE stand-in for tests: words and punctuation. NOT the model's tokenizer."""
    name = "regex-fake"
    def ids(self, text):
        return [zlib.crc32(w.encode()) for w in re.findall(r"\w+|[^\w\s]|\n", text)]


class VllmTokenizer:
    """The serving model's own tokenizer, through vLLM's /tokenize."""
    def __init__(self, url, model):
        self.url, self.model, self.name = url, model, f"vllm:{model}"
    def ids(self, text):
        body = json.dumps({"model": self.model, "prompt": text, "add_special_tokens": False}).encode()
        req = urllib.request.Request(f"{self.url}/tokenize", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["tokens"]


@dataclass
class Completion:
    text: str
    prompt_tokens: int | None = None
    cached_tokens: int | None = None


class VllmLLM:
    def __init__(self, url, model, max_tokens=160, temperature=0.2):
        self.url, self.model, self.max_tokens, self.temperature = url, model, max_tokens, temperature
    def complete(self, prompt, seed, hint=None):
        body = json.dumps({"model": self.model, "prompt": prompt, "max_tokens": self.max_tokens,
                           "temperature": self.temperature, "seed": seed, "stop": ["\n"]}).encode()
        req = urllib.request.Request(f"{self.url}/v1/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1200) as r:
            d = json.loads(r.read())
        u = d.get("usage", {})
        det = u.get("prompt_tokens_details") or {}
        return Completion(d["choices"][0]["text"].strip(), u.get("prompt_tokens"), det.get("cached_tokens"))


class FakeLLM:
    """Deterministic stand-in for tests: picks the first ready step."""
    def complete(self, prompt, seed, hint=None):
        nxt = hint[0] if hint else "unknown"
        return Completion(f"NOTE: Readings moved smoothly and match earlier trials. No anomalies seen in this step. "
                          f"| NEXT: {nxt} | SAFETY: APPROVE", None, None)


# ----------------------------------------------------------------------------------------
# 5. The session loop
# ----------------------------------------------------------------------------------------
@dataclass
class Prompt:
    """Append-only transcript with incremental tokenization (verified against full tokenization)."""
    tok: object
    pieces: list = field(default_factory=list)     # (text, ids)
    sep_ids: list = field(default_factory=list)
    mismatches: int = 0
    verified: int = 0

    def __post_init__(self):
        self.sep_ids = self.tok.ids(SEP)

    def add(self, text):
        self.pieces.append((text, self.tok.ids(text)))

    def render(self, pending):
        return SEP.join([t for t, _ in self.pieces] + [pending])

    def ids(self, pending, verify):
        out = []
        for _, ids in self.pieces:
            out += ids + self.sep_ids
        out += self.tok.ids(pending)
        if verify:
            full = self.tok.ids(self.render(pending))
            self.verified += 1
            if full != out:
                self.mismatches += 1
                return full
        return out


def lognormal(rng, median, sigma=0.3):
    return median * math.exp(rng.gauss(0, sigma))


@dataclass
class Request:
    """One lab process run with its OWN context (own KV cache)."""
    rid: str
    pname: str
    arrival: float          # when the request reaches the edge agent (virtual seconds, ASSUMED)
    trials: int
    prompt: Prompt
    rng: random.Random
    next_ready: float       # earliest time the agent can make this request's next model call
    trial: int = 1
    done: set = field(default_factory=set)
    calls: list = field(default_factory=list)
    finish: float | None = None
    tool_s: float = 0.0     # total time this request spent waiting on tools / instruments
    truncated: bool = False
    pending_fanout: tuple | None = None   # (step id, instrument): K parallel calls owed at next service


def timed_complete(llm, prompt, seed, hint):
    """One model call; returns (completion, measured wall seconds)."""
    t = time.perf_counter()
    c = llm.complete(prompt, seed, hint)
    return c, time.perf_counter() - t


def virtual_call_s(a, measured):
    return measured if a.call_time == "measured" else a.call_s


def serve_fanout(r, now, a, llm, tok, call_idx):
    """K model calls sent at the same moment after an analysis step, one per sample.

    Each prompt is the request's context plus one question, so all K share the same prefix and
    none sees another's answer (they run in parallel). Afterwards all K turns join the context.
    The agent is busy for the slowest of the K calls. Returns (time the agent is free, calls made).
    """
    step_id, inst = r.pending_fanout
    r.pending_fanout = None
    k = a.fanout
    group = f"{r.rid}:{len(r.calls)}"
    turns, used = [], []
    for i in range(1, k + 1):
        pending = (f"Request {r.rid}: step {step_id} on {inst} returned {k} samples. "
                   f"Interpret sample {i} of {k} in one line.\nYour reply:")
        ids = r.prompt.ids(pending, verify=((call_idx + i - 1) % a.verify_every == 0))
        c, measured = timed_complete(llm, r.prompt.render(pending), r.rng.randrange(2 ** 31), None)
        call_s = virtual_call_s(a, measured)
        used.append(call_s)
        r.calls.append(dict(session_id=r.rid, request_id=r.rid, round_idx=len(r.calls), global_call=call_idx + i - 1,
                            arrival_time=now, block_hashes=block_hashes(ids), input_tokens=len(ids),
                            output_tokens=len(tok.ids(c.text)), cached_prefix_tokens=c.cached_tokens, tool_calls=[],
                            trial=r.trial, protocol=r.pname, step=f"{step_id}:sample_{i}",
                            fanout=dict(group=group, index=i, size=k),
                            llm_latency_s=call_s, measured_llm_s=round(measured, 4)))
        turns.append(f"{pending} {c.text}")
    for t in turns:                                   # parallel calls: no answer was visible to another
        r.prompt.add(t)
    return now + max(used), k


def serve_one(r, now, a, llm, tok, shared, log_rows, call_idx):
    """One model call for request r (the agent works on r only), then r's tool call starts.
    Returns the virtual time when the agent is free again."""
    extra = 0
    if r.pending_fanout is not None:
        now, extra = serve_fanout(r, now, a, llm, tok, call_idx)
        call_idx += extra
    steps = {s.id: s for s in PROCESSES[r.pname]}
    ready = [s for s in steps.values() if s.id not in r.done and all(x in r.done for x in s.after)]
    listing = "\n".join(f"- {s.id}: {s.inst}; {s.text} (usually about {s.base_s / 60:.0f} min)" for s in ready)
    pending = (f"Request {r.rid}: protocol {r.pname}, trial {r.trial} of {r.trials}, "
               f"{len(r.done)} of {len(steps)} steps done.\nReady steps:\n{listing}\nYour reply:")
    ids = r.prompt.ids(pending, verify=(call_idx % a.verify_every == 0))
    c, measured = timed_complete(llm, r.prompt.render(pending), r.rng.randrange(2 ** 31), [s.id for s in ready])
    call_s = virtual_call_s(a, measured)
    out_ids = tok.ids(c.text)
    m = re.search(r"NEXT:\s*([A-Za-z0-9_]+)", c.text)
    step = steps[m.group(1)] if m and m.group(1) in {s.id for s in ready} else ready[0]
    verdict = "FLAG" if re.search(r"SAFETY:\s*FLAG", c.text, re.I) else "APPROVE"
    req = dict(session_id=r.rid, request_id=r.rid, round_idx=len(r.calls), global_call=call_idx,
               arrival_time=now, block_hashes=block_hashes(ids), input_tokens=len(ids),
               output_tokens=len(out_ids), cached_prefix_tokens=c.cached_tokens, tool_calls=[],
               trial=r.trial, protocol=r.pname, step=step.id,
               llm_latency_s=call_s, measured_llm_s=round(measured, 4))
    r.prompt.add(f"{pending} {c.text}")             # the turn recorded is EXACTLY what was prompted plus the reply
    free_at = now + call_s                            # agent busy for the model-call time (ASSUMED --call-s unless measured)
    dur = lognormal(r.rng, step.base_s)
    copy = None
    if step.inst != "chemist":
        # each instrument has --instrument-copies identical copies; a step takes the copy that frees first
        # (first come first served). With 1 copy this is exactly the old single queue.
        q = shared.setdefault(step.inst, [0.0] * a.instrument_copies)
        copy = min(range(len(q)), key=q.__getitem__)
        start = max(free_at, q[copy])
    else:
        start = free_at
    end = start + dur
    if copy is not None:
        q[copy] = end
    status = "flagged" if verdict == "FLAG" else "ok"
    # declared = what a lab orchestrator would announce: the step's typical time, optionally with error.
    # No random draw at sigma 0, so a default run consumes exactly the random numbers it always did.
    declared = step.base_s * (math.exp(r.rng.gauss(0, a.declared_sigma)) if a.declared_sigma > 0 else 1.0)
    req["tool_calls"].append(dict(name=step.id, start_time=start, duration_s=dur, status=status,
                                  declared_duration_s=declared, queue_wait_s=start - free_at,
                                  instrument_copy=copy))
    readings, n_rows = make_readings(step.inst, step, dur, r.rng, anomaly=r.rng.random() < 0.04, n_sample=a.readings_per_step)
    for t, name, val in readings:
        log_rows.append((r.rid, len(r.calls), name, t, val))
    body = "\n".join(f"[t+{fmt_t(t)}] {n}={v}" for t, n, v in readings) or "(no instrument readings: human step)"
    r.prompt.add(f"Step finished: trial {r.trial}, {r.pname}, {step.id} on {step.inst}, took {dur / 60:.1f} min, "
                 f"status {status}. {len(readings)} of {n_rows} logged readings:\n{body}")
    r.calls.append(req)
    r.done.add(step.id)
    r.tool_s += end - free_at
    r.next_ready = end
    if len(r.done) == len(steps):
        if r.trial < r.trials:
            r.trial, r.done = r.trial + 1, set()
        else:
            r.finish = end
    if a.fanout > 1 and step.inst in ANALYSIS_INSTRUMENTS and r.finish is None:
        r.pending_fanout = (step.id, step.inst)       # interpreted when the request is next served
    return free_at, c, 1 + extra


def arrival_times(a) -> list[float]:
    """Start times for the non-default arrival modes (seconds, first request at 0).

    Uses its own random stream, so it does not shift the numbers the experiments themselves draw.
    """
    if a.arrival_mode == "file":
        with open(a.arrival_file) as f:
            ts = sorted(float(x) for x in f.read().split())
        if len(ts) < a.requests:
            raise SystemExit(f"--arrival-file has {len(ts)} start times, need {a.requests}")
        return [x - ts[0] for x in ts[:a.requests]]
    # batch: groups of batch_min..batch_max at one moment; the gap between groups is stretched by
    # the mean group size so the average start rate equals one per --mean-gap-min.
    rng = random.Random(f"arrivals-{a.seed}")
    srng = random.Random(f"spread-{a.seed}")         # own stream: spread 0 leaves batch output unchanged
    mean_k = (a.batch_min + a.batch_max) / 2
    out, t = [], 0.0
    while len(out) < a.requests:
        k = rng.randint(a.batch_min, a.batch_max)
        if a.batch_spread_min > 0:                   # burst spread over a short window
            s = t
            for _ in range(k):
                out.append(s)
                s += srng.expovariate(1.0 / (a.batch_spread_min * 60))
        else:
            out += [t] * k
        t += rng.expovariate(1.0 / (a.mean_gap_min * 60 * mean_k))
    return sorted(out)[:a.requests]


def main(a):
    rng = random.Random(a.seed)
    if a.fake:
        tok, llm = RegexTokenizer(), FakeLLM()
    else:
        tok, llm = VllmTokenizer(a.url, a.model), VllmLLM(a.url, a.model, a.max_tokens)
    names = a.processes.split(",")
    order = [names[i % len(names)] for i in range(a.requests)]
    if a.order == "random":
        order = [rng.choice(names) for _ in range(a.requests)]
    systems = {p: build_system_prompt(p) for p in set(order)}
    starts = arrival_times(a) if a.arrival_mode != "random" else None
    reqs, t = [], 0.0
    for i, p in enumerate(order):
        if starts is not None:
            t = starts[i]
        elif i:
            t += rng.expovariate(1.0 / (a.mean_gap_min * 60))      # ASSUMED arrival gaps (exponential)
        rr = random.Random(rng.randrange(2 ** 31))
        pr = Prompt(tok)
        pr.add(systems[p])
        reqs.append(Request(f"req-{i:02d}", p, t, rr.randint(a.trials_min, a.trials_max), pr, rr, t))
    shared, log_rows, now, ncalls, t0 = {}, [], 0.0, 0, time.time()
    while any(r.finish is None and not r.truncated for r in reqs):
        if ncalls >= a.max_calls:
            for r in reqs:
                r.truncated = r.finish is None
            break
        live = [r for r in reqs if r.finish is None]
        cands = [r for r in live if r.next_ready <= now]
        if not cands:
            now = min(r.next_ready for r in live)                   # agent idle until a request is ready
            continue
        r = min(cands, key=lambda x: (x.next_ready, x.rid))         # the request that has waited longest
        before = ncalls
        now, c, made = serve_one(r, now, a, llm, tok, shared, log_rows, ncalls)
        ncalls += made
        if ncalls // 25 != before // 25:
            print(f"  call {ncalls}: {r.rid} ({r.pname}) prompt {r.calls[-1]['input_tokens']} tok, cached {c.cached_tokens}, "
                  f"virtual time {now / 3600:.1f} h, requests done {sum(x.finish is not None for x in reqs)}/{len(reqs)}", flush=True)
    import os
    os.makedirs(a.out, exist_ok=True)
    sessions = [dict(session_id=r.rid, process=r.pname, request_arrival_s=r.arrival, finish_s=r.finish,
                     trials=r.trials, truncated=r.truncated, start_time=time.time(), requests=r.calls) for r in reqs]
    with open(f"{a.out}/trace.json", "w") as f:
        json.dump(sessions, f)
    with gzip.open(f"{a.out}/readings_log.jsonl.gz", "wt") as f:
        for row in log_rows:
            f.write(json.dumps(row) + "\n")
    meta = dict(
        what="E7 larger-context LabGen trace: a stream of requests, one edge agent, one KV cache per request",
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        wall_seconds=round(time.time() - t0, 1), args=vars(a), tokenizer=tok.name, fake_model=a.fake,
        system_prompt_tokens={p: len(tok.ids(systems[p])) for p in sorted(systems)}, tok_per_block=TOK_PER_BLOCK,
        assumptions="durations: ASSUMED base medians per step (lab_mid), lognormal sigma 0.3; "
                    + ({"random": f"request arrival gaps: ASSUMED exponential mean {a.mean_gap_min} min; ",
                        "batch": f"request arrivals: ASSUMED batches of {a.batch_min}-{a.batch_max} {'at once' if a.batch_spread_min <= 0 else f'spread ~{a.batch_spread_min} min apart'}, average one per {a.mean_gap_min} min; ",
                        "file": f"request arrivals: start times read from {a.arrival_file}; "}[a.arrival_mode])
                    + (f"agent time per model call: ASSUMED {a.call_s} s (virtual clock); " if a.call_time == "fixed"
                       else "agent time per model call: MEASURED vLLM wall time; ")
                    + (f"after analysis steps the agent sends {a.fanout} parallel calls; " if a.fanout > 1 else "")
                    + f"each instrument has {a.instrument_copies} identical cop{'y' if a.instrument_copies == 1 else 'ies'}, first come first served; "
                    + f"declared step time = typical time x lognormal(sigma {a.declared_sigma}); "
                    + "agent serves one request per model call, longest-waiting ready request first; a finished request releases its cache",
        readings="synthetic values; field names from Uni-Lab-OS 0.12.3 virtual devices (code scan); "
                 "plate_reader and electrolyzer are NOT in Uni-Lab-OS; no hardware involved",
        calls_per_step=(1 if a.fanout <= 1 else f"1, plus {a.fanout} parallel calls after each analysis step"), difference_from_E3="one model call per step instead of planner + safety checker",
        total_calls=ncalls,
        requests=[dict(request_id=r.rid, process=r.pname, arrival_s=r.arrival, finish_s=r.finish, trials=r.trials,
                       calls=len(r.calls), truncated=r.truncated, tool_wait_s=round(r.tool_s),
                       final_input_tokens=r.calls[-1]["input_tokens"], max_input_tokens=max(x["input_tokens"] for x in r.calls),
                       incremental_tokenizer_mismatches=r.prompt.mismatches, full_tokenizations_checked=r.prompt.verified)
                  for r in reqs])
    with open(f"{a.out}/trace.meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    for q in meta["requests"]:
        print(q["request_id"], f"{q['process']:<20}", "arrives", f"{q['arrival_s'] / 3600:5.1f} h", "finishes",
              "-" if q["finish_s"] is None else f"{q['finish_s'] / 3600:5.1f} h", "trials", q["trials"], "calls", q["calls"],
              "final", q["final_input_tokens"], "tok, tokenizer mismatches", q["incremental_tokenizer_mismatches"],
              "of", q["full_tokenizations_checked"])
    print("total calls", ncalls, "system prompt tokens:", meta["system_prompt_tokens"], "wall s:", meta["wall_seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--processes", default=",".join(CYCLE), help="comma list of process names; requests take them in this order (cycled)")
    ap.add_argument("--order", choices=["cycle", "random"], default="cycle")
    ap.add_argument("--requests", type=int, default=12, help="number of requests in the stream")
    ap.add_argument("--mean-gap-min", type=float, default=20.0, help="ASSUMED mean minutes between request arrivals")
    ap.add_argument("--trials-min", type=int, default=1, help="a request repeats its protocol this many times at least (context grows)")
    ap.add_argument("--trials-max", type=int, default=4)
    ap.add_argument("--readings-per-step", type=int, default=20, help="sampled instrument readings put in the prompt after each step")
    ap.add_argument("--call-s", type=float, default=4.0, help="ASSUMED agent time per model call on the virtual clock (s)")
    ap.add_argument("--max-calls", type=int, default=3000)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-every", type=int, default=20)
    ap.add_argument("--arrival-mode", choices=["random", "batch", "file"], default="random",
                    help="random = original exponential gaps; batch = groups arriving together; file = --arrival-file")
    ap.add_argument("--batch-min", type=int, default=2)
    ap.add_argument("--batch-max", type=int, default=6)
    ap.add_argument("--batch-spread-min", type=float, default=0.0,
                    help="batch mode: mean minutes between starts inside a group (0 = all at once)")
    ap.add_argument("--arrival-file", help="start times in seconds, one per line (for --arrival-mode file)")
    ap.add_argument("--instrument-copies", type=int, default=1,
                    help="identical copies of every instrument (1 = one shared queue per instrument, as before)")
    ap.add_argument("--fanout", type=int, default=1, help="parallel calls after each analysis step (1 = off)")
    ap.add_argument("--declared-sigma", type=float, default=0.0,
                    help="lognormal error on the declared step time (0 = the step's typical time exactly)")
    ap.add_argument("--call-time", choices=["fixed", "measured"], default="fixed",
                    help="virtual time per model call: fixed --call-s, or the measured vLLM wall time")
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
