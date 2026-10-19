# What link does an autonomous lab actually sit on? — a short survey (2026-10-12)

**Why this exists.** E2 sweeps the edge↔server link from 10 Mb/s to 9.6 Gb/s around one
measured point (campus WAN over the GT VPN: 74.7 Mb/s down, 121 Mb/s up, 14 ms RTT).
Before reading anything off that axis we need to know where real autonomous-lab
deployments fall on it, and whether the sweep covers the whole range. This note collects
what the literature and vendor/operator documentation say, class by class, with the
numbers quoted as found. Nothing here is our measurement except the RTT table in §2,
which was taken from a PACE login node on 2026-10-12.

**Method.** Web search on 2026-10-12 across: self-driving-lab system papers (UniLabOS,
ChemOS 2.0, AlabOS, LAP, Coscientist), lab-automation protocols (SiLA 2, OPC UA),
industrial wireless studies (private 5G vs Wi-Fi 6), university network service pages,
Science-DMZ / light-source facility documents, satellite and research-vessel operator
reports, and public speed-test aggregates. Where a figure is a vendor claim it is marked
as such. Links at the end.

## 1. The range, by deployment class

| class | where the big GPU is relative to the instruments | down / up bandwidth | RTT | sources |
|---|---|---|---|---|
| **A. Same building, wired** | server room or GPU workstation on the lab LAN | 1 Gb/s to the desk is the campus norm; 10 Gb/s ports available in many research buildings; building uplinks 10 Gb/s; campus cores 40–100 Gb/s | < 1 ms | UNMC, Imperial, Mines, Lehigh, Cambridge |
| **B. Campus → regional cloud / HPC** | cloud region or university HPC across the WAN | per-flow throughput is set by firewalls, VPNs and TCP, not the backbone: our VPN measurement is 75 / 121 Mb/s; Science-DMZ paths for data-intensive labs are 10–100 Gb/s (Case Western 40 Gb/s DTN, Utah 100 Gb/s, APS→ALCF 4 × 100 Gb/s) | **15 ms** GT → AWS us-east-1, OpenAI and Anthropic APIs; 71 ms → AWS us-west-2 (measured, §2) | ESnet, Case Western, Utah CHPC, APS 2024 strategy; §2 |
| **C. In-lab wireless** | same as A or B, but the instrument side is Wi-Fi or private 5G | Wi-Fi 6 and private 5G SA both carried a mobile-robot control stream at ~62–67 ms end-to-end in one lab study, Wi-Fi with ~7× the jitter and losing its edge at ≥ 3 streams; vendors claim < 10 ms for private 5G; Wi-Fi degrades as device count grows | 10–70 ms end-to-end incl. application | CMC lab study; Firecell / iFactory (vendor); IoT reviews |
| **D. Commodity broadband / cellular** | startup, container or clinic lab on a business line or a cellular modem | US mobile median 235 Mb/s down / **13 Mb/s up** (T-Mobile, 1H 2024); field cellular ~5 Mb/s down in a UAV study; global fixed median ~100 Mb/s down (2025) | 48 ms median mobile; 80 % of field-cellular RTTs < 150 ms | Ookla via Benton / IEEE ComSoc; UAV connectivity study |
| **E. Satellite / remote station** | field lab, polar station, research vessel | Starlink 25–220 Mb/s down, **8–25 Mb/s up** (advertised and measured); McMurdo pre-Starlink: 17 Mb/s shared by ~1,000 people; UNOLS research vessels in the 2023 ONR trial: **8 / 8** and **20 / 20 Mb/s** | Starlink 95 % of RTTs < 50 ms, ~100 ms where no ground station; GEO VSAT ~600 ms (not re-measured here) | UAV study, RIPE/arXiv Starlink studies, WHOI/UNOLS, Polar Journal / DCD |

**Where the sweep sits.** The measured campus profile lands in class B, at the low end of
what a campus path can do and with a *reversed* asymmetry (upload faster than download).
Classes A and the upper half of B are covered by the ×2 … ×128 profiles (to 9.6 Gb/s) and
by the `server_only` control (27 GB/s local DRAM). Classes D and E are **not** covered:
their upload side, which is the *offload* direction, is 5–25 Mb/s, below every profile
except `constrained_10m`, and their download side is 20–200 Mb/s. Four profiles were
added on 2026-10-12 to close that gap (§3).

## 2. Round-trip time from this campus to the places a lab's GPU could be

TCP handshake to port 443, median of 9, from `login-phoenix-gnr-2.pace.gatech.edu`
(PACE blocks ICMP; a handshake is one RTT plus a few µs of kernel work):

| endpoint | median RTT |
|---|---|
| AWS us-east-1 (N. Virginia) | 15.8 ms |
| OpenAI API / Anthropic API | 15.1 / 14.9 ms |
| Georgia Tech web (same campus, different network) | 14.7 ms |
| GCP storage front end (Atlanta edge) | 1.9 ms |
| AWS us-west-2 (Oregon) | 70.9 ms |

So the 14 ms RTT in the measured profile is the regional-cloud number, not a VPN artefact;
what the VPN depressed is bandwidth. A lab whose GPU is in the wrong coast's region pays
~70 ms; a lab in a cloud-provider metro pays ~2 ms. RTT matters little in our model
(one RTT per pipelined transfer; `campus_rtt1ms` tests this), so the range 2–70 ms is
covered by the existing points.

## 3. What the system papers say about where compute runs

- **UniLabOS** (2512.21766) separates an *intranet* (LAN: safety interlocks, actuation,
  time-sensitive control on edge nodes, ROS 2 / DDS, no central broker) from an
  *extranet* (WAN: scheduling, aggregation, cross-site coordination on the Bohrium
  cloud). Instruments attach to edge nodes over "wired or wireless interfaces"; the
  design goal is that edge nodes keep running when the WAN drops. No bandwidth or latency
  numbers are given.
- **ChemOS 2.0** (Matter 2024) puts orchestration on a *fog device* on the lab LAN;
  instruments are SiLA 2 servers on their own computers.
- **AlabOS / A-Lab** (2405.13930): managers talk through a MongoDB instance "hosted on
  either a local computer or a cloud-based server"; RabbitMQ for dispatch.
- **Coscientist** (Nature 2023): the planner is GPT-4 **via the OpenAI API**, i.e. the
  LLM is in the cloud; experiments ran through Emerald Cloud Lab's API.
- **LAP** (2606.03755) argues JSON-RPC-over-HTTPS control latency is "unacceptable" for
  tight instrument loops and keeps the agent↔instrument hop local.
- **Protocols:** SiLA 2 is gRPC over HTTP/2 and since 2.1.1 supports a server-initiated
  outbound connection so an instrument behind a firewall can be driven from the cloud
  over one TLS session on port 443. OPC UA end-to-end latencies of 2.6–24.7 ms were
  measured in an aggregation setup; OPC UA is "a poor fit for sub-100 ms control".
- **Cloud LLM APIs** add their own first-token latency: 150–400 ms p50 for current
  OpenAI/Anthropic models from the US East Coast (DeployBase, March 2026).

The pattern across these is the one EdgeKV assumes: control stays local, planning and
heavy compute go to a cloud or HPC across a WAN, and the LLM today is usually a cloud
API. What none of them report is the link's bandwidth, which is why our measured point
and the class table above are the only quantitative anchors.

## 4. Profiles added to the sweep from this survey (all unmeasured sweep points)

| profile | down / up | RTT | stands for |
|---|---|---|---|
| `cellular_field` | 30 / 5 Mb/s | 60 ms | class D, cellular modem in the field |
| `starlink` | 100 / 15 Mb/s | 40 ms | class E, LEO satellite |
| `broadband_business` | 300 / 30 Mb/s | 20 ms | class D, business fibre/cable line |
| `vessel_vsat` | 20 / 20 Mb/s | 600 ms | class E, research vessel on GEO VSAT (2023 UNOLS trial bandwidth; GEO latency) |

Together with the existing `constrained_10m` (10 / 10, 100 ms) and the ×2 … ×128
series, the axis now spans 5 Mb/s to 15.5 Gb/s on the upload side and 1 ms to 600 ms of
RTT, which brackets every class above.

## 4a. What the sweep says across that range (seed 0; `experiments/E2-tier-sweep/result.md` §5b.10, `fig12_link_speed_v2.png`)

RTT is irrelevant in the model (1 ms and 14 ms give identical results); upload bandwidth
decides. Offload-by-default breaks even with plain LRU between 8× and 16× the measured
campus link (about 1–2 Gb/s up, 0.6–1.2 Gb/s down: a wired lab LAN) and matches local
spill only on a 10 GbE-class path. Stall-offload breaks even at 32–128× and never beats
LRU by more than 6 %. On every class D–E profile (cellular, satellite, vessel, business
line) link-crossing policies lose by 10⁴–10⁵×; local spill is unaffected at 0.2× LRU.

## 5. Caveats

- Several numbers are advertised peaks (Starlink maritime, private-5G vendors) or
  single-vantage snapshots (LLM API TTFT); they are quoted to bound a class, not to
  characterise it.
- No self-driving-lab paper found reports its own link bandwidth; the class table is
  built from the networks such labs sit on, not from SDL measurements.
- The Antarctic and vessel figures are 2022–2023 and were changing quickly (Starlink).
- Our own measured profile is over a VPN and is a lower bound on the campus path; an
  off-VPN re-measurement is still owed (`docs/12-problem-statement.md` §6).

## Sources

- UniLabOS — https://arxiv.org/pdf/2512.21766
- LAP: An Agent-to-Instrument Protocol — https://arxiv.org/pdf/2606.03755
- ChemOS 2.0 (Matter) — https://www.cell.com/matter/fulltext/S2590-2385(24)00195-4
- AlabOS — https://arxiv.org/pdf/2405.13930
- Coscientist (Nature 2023, PMC) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10733136
- SiLA 2 cloud connectivity (UniteLabs docs) — https://docs.unitelabs.io/get-started/setup/network-requirements/ ; Wikipedia overview — https://en.wikipedia.org/wiki/Standardization_in_Lab_Automation
- OPC UA aggregation latency — https://arxiv.org/pdf/2601.10929 ; OPC UA vs others — https://arxiv.org/pdf/2603.24703
- Private 5G vs Wi-Fi for a lab robot (CMC) — https://www.techscience.com/cmc/v89n2/68844/html ; 5G on the farm — https://arxiv.org/pdf/2301.01600 ; vendor claims — https://firecell.io/latency-optimisation-tips-for-private-5g/
- UAV cellular vs Starlink — https://arxiv.org/html/2605.27755v1 ; Starlink performance — https://arxiv.org/pdf/2310.09242 ; https://labs.ripe.net/author/nitinder-mohan/a-multifaceted-look-at-starlink-performance-the-good-the-bad-and-the-ugly/
- McMurdo bandwidth — https://polarjournal.ch/en/2022/09/22/starlink-has-upgraded-the-antarctics-internet/ ; https://www.datacenterdynamics.com/en/news/spacexs-starlink-now-serving-us-antarctic-research-station/
- UNOLS vessel bandwidth trial — https://ndsf.whoi.edu/increased-bandwidth-on-unols-fleet ; https://www.unols.org/sites/default/files/2023-11/202310rvt_apxxxi.pdf
- Science DMZ — https://www.es.net/assets/pubs_presos/sc13sciDMZ-final.pdf ; Case Western — https://case.edu/utech/departments/research-computing-and-infrastructure-services/services/science-dmz ; Utah CHPC — https://www.chpc.utah.edu/documentation/data_services.php ; APS strategy 2024 — https://www.aps.anl.gov/files/APS-Uploads/XSD/XSD-Strategic-Plans/APSScientificComputingStrategy-2024-09-11-FINAL.pdf
- Campus wired service pages — UNMC https://www.unmc.edu/research-resources/it-research-data/lab-network.html ; Imperial https://www.imperial.ac.uk/computing/csg/services/networks ; Cambridge https://help.uis.cam.ac.uk/node/8802 ; Lehigh https://lts.lehigh.edu/about/technical-infrastructure/network-infrastructure ; Mines https://its.mines.edu/general-network-information
- US speed aggregates — https://benton.org/node/330985 ; https://techblog.comsoc.org/2024/07/18/highlights-of-ooklas-1st-half-2024-u-s-connectivity-report/
- Cloud LLM API TTFT — https://deploybase.ai/articles/llm-api-latency-comparison-time-to-first-token
- Edge-continuum LLM inference measurements — https://arxiv.org/html/2609.08307v1
