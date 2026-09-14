# Trace-access outreach

**Send these in week 1.** Turnaround is weeks; the cost of asking is one email; a
single real autonomous-lab agent trace would be this project's strongest asset and
the only way to validate `labgen` against reality rather than against our own
assumptions.

| # | Target | Contact route | What we're asking for | Sent | Status |
|---|---|---|---|---|---|
| 1 | UniLabOS authors (arXiv 2512.21766 — Jing Gao, Junhan Chang et al.) | corresponding author on the paper; also GitHub issue on `deepmodeling/Uni-Lab-OS` | Execution traces from any of their four deployments (liquid-handling workstation, modular organic synthesis, distributed electrolyte foundry, decentralized closed-loop). Action durations + LLM call boundaries are enough; no prompt contents needed | | not sent |
| 2 | LIRA authors (Commun. Chem. s42004-025-01770-1) | corresponding author | Timing traces from the SDL perception/reasoning loop | | not sent |
| 3 | CacheWise authors (arXiv 2606.16824) | corresponding author | Whether the *system* (not just traces) will be released, and on what timeline | | not sent |
| 4 | TokenCake authors (arXiv 2510.18586 — Zhuohang Bian, Feiyang Wu, Teng Ma, Youwei Zhuo) | corresponding author | Code availability, or the parameters needed to reproduce their headline result — this directly de-risks our `control-PASS` gate | | not sent |
| 5 | CacheScout authors (arXiv 2608.14624) | corresponding author | Same as above | | not sent |
| 6 | SDL / autolab community: ORNL autonomous labs, Bluesky/Ophyd (NSLS-II), ChemOS 2.0 | mailing lists, GitHub | Any agent- or orchestration-level traces with instrument action durations | | not sent |
| 7 | TraceLab / UW SyFI | GitHub issue | Whether they have or plan non-coding agent traces | | not sent |
| 8 | **CacheWise — LICENSE request** | GitHub issue on `cachewise-project/cachewise-coding-traces` | **The repo ships no LICENSE file.** Ask them to add one. Without it we cannot publish results derived from their traces. Small ask, usually granted, but it has a long tail — send in week 1, not week 6 | | **not sent — highest urgency** |

## Ready-to-send packets

`outreach/` holds one fully-written PDF per contact — see `outreach/README.md` and
start from `outreach/00-INDEX.pdf`. Regenerate with
`.venv/bin/python scripts/make_outreach_pdfs.py`.

Verified addresses, extracted from the papers on 2026-09-14:

- **UniLabOS** — `changjh@dp.tech`, `zhanglf@dp.tech`, `yanjunchi@sjtu.edu.cn`
- **LIRA** — `aicooper@liverpool.ac.uk` (Andrew I. Cooper, Liverpool)
- **TokenCake** — `youwei@pku.edu.cn`, `2501111907@stu.pku.edu.cn`

CacheScout (Rui Zhang, Liting Hu @ UCSC; Junchen Jiang @ UChicago) and TraceLab
(Kan Zhu, Baris Kasikci, Arvind Krishnamurthy, Stephanie Wang @ UW) publish no
addresses — look them up on the faculty pages named in the packets, or use the
GitHub-issue route.

**Worth knowing:** the CacheScout paper states it *"will be open-sourced along with
the benchmark suite."* If that lands before week 3 it replaces a from-prose
reimplementation with a reference implementation — the largest available schedule win
in Phase I. Ask early.

## Template

> Subject: Trace access request — edge-server KV-cache research (Georgia Tech course project)
>
> Hi <name>,
>
> I'm a graduate student at Georgia Tech. My team is studying KV-cache memory
> management for LLM agents in an edge-server setting, specifically for autonomous
> laboratory workloads where tool calls take minutes to hours rather than seconds.
>
> We've been working from <their paper>. To evaluate against realistic workloads
> rather than synthetic ones, we'd like to ask whether you have execution traces you
> could share — even coarse ones. What we need is timing structure, not content:
> per-step LLM call boundaries, input/output token counts, and tool/action durations.
> No prompt text, no results, nothing proprietary.
>
> We'd cite the source and can share our simulator and findings back. Happy to sign
> whatever data agreement makes this straightforward.
>
> Thanks,
> <name>

**Update the Status column when you hear back, including "declined" and "no reply
after 3 weeks".** If nothing lands by week 8, `labgen` proceeds validated against
TraceLab structure only, and we state that limitation explicitly in the writeup.
